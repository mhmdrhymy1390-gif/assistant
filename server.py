"""
دستیار صوتی فارسی - سرور پایتون (FastAPI)

- /            : صفحهٔ چت (index.html)
- /api/chat    : دریافت پیام، تصمیم‌گیری با مدل، جستجوی گوگل، ساخت عکس، فرمان گوشی
- ذخیرهٔ تاریخچه در Supabase (با توکن خود کاربر، تحت قانون‌های RLS)
"""
import asyncio
import json
import os
from urllib.parse import quote
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import AsyncOpenAI, BadRequestError
from pydantic import BaseModel

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"].rstrip("/")
SUPABASE_KEY = os.environ["SUPABASE_PUBLISHABLE_KEY"]
# مدل متنی: Gemini (رایگان) از طریق رابط سازگار با OpenAI
LLM_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.8-flash")
LLM_REASONING = os.getenv("LLM_REASONING", "minimal")  # Gemini: minimal سریع‌ترین، low/medium/high فکر بیشتر. برای مدل‌های غیر Gemini مقدار off بگذار
SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")  # اختیاری؛ اگر نباشد از DuckDuckGo استفاده می‌شود
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]

llm = AsyncOpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=45.0, max_retries=1)
BASE_DIR = Path(__file__).parent

app = FastAPI(title="Persian Voice Assistant")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = (
    "تو یک دستیار صوتی فارسی‌زبان هستی. جواب‌ها را کوتاه، روان و مناسب شنیدن بنویس "
    "(بدون جدول و علامت‌های اضافه). "
    "برای اطلاعات تازه یا هر چیزی که مطمئن نیستی از web_search استفاده کن. "
    "وقتی کاربر عکس خواست از generate_image استفاده کن و توضیح کاربر را دقیق و کامل، بدون اضافه کردن یا حذف کردن هیچ جزئیاتی، به انگلیسی ترجمه کن و همان را به‌عنوان prompt بفرست. "
    "وقتی کاربر خواست برنامه‌ای باز شود، تماس گرفته شود یا سایتی باز شود از phone_command استفاده کن "
    "و بعد در یک جملهٔ کوتاه بگو چه کاری انجام شد."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "جستجوی گوگل برای اطلاعات تازه",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "ساخت عکس از روی توضیح متنی",
            "parameters": {
                "type": "object",
                "properties": {"prompt": {"type": "string", "description": "ترجمهٔ دقیق و کامل توضیحات کاربر به انگلیسی؛ هیچ جزئیاتی اضافه یا کم نشود"}},
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "phone_command",
            "description": "اجرای یک فرمان روی گوشی کاربر",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["open_app", "call", "open_url"]},
                    "target": {
                        "type": "string",
                        "description": "برای open_app: youtube, whatsapp, telegram, instagram, maps, spotify, google. "
                        "برای call: شمارهٔ تلفن. برای open_url: آدرس سایت.",
                    },
                },
                "required": ["action", "target"],
            },
        },
    },
]


# ---------- Supabase ----------
def sb_headers(token: str) -> dict:
    return {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {token}"}


async def verify_user(token: str) -> dict:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.get(f"{SUPABASE_URL}/auth/v1/user", headers=sb_headers(token))
    if r.status_code != 200:
        raise HTTPException(401, "ورود معتبر نیست")
    return r.json()


async def load_history(token: str, limit: int = 20) -> list[dict]:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/messages",
            headers=sb_headers(token),
            params={"select": "role,content", "order": "created_at.desc", "limit": str(limit)},
        )
    if r.status_code != 200:
        return []
    return list(reversed(r.json()))


async def save_messages(token: str, rows: list[dict]) -> None:
    async with httpx.AsyncClient(timeout=15) as http:
        await http.post(
            f"{SUPABASE_URL}/rest/v1/messages",
            headers={**sb_headers(token), "Content-Type": "application/json", "Prefer": "return=minimal"},
            json=rows,
        )


# ---------- ابزارها ----------
def _ddg_search(query: str) -> str:
    from ddgs import DDGS

    results = DDGS().text(query, region="wt-wt", max_results=5)
    lines = [f"- {r.get('title')}: {r.get('body')} ({r.get('href')})" for r in results]
    return "\n".join(lines) or "نتیجه‌ای پیدا نشد."


async def tool_web_search(query: str) -> str:
    if not SERPER_API_KEY:
        try:
            return await asyncio.to_thread(_ddg_search, query)
        except Exception as e:  # noqa: BLE001
            return f"جستجو با خطا روبه‌رو شد: {e}"
    async with httpx.AsyncClient(timeout=20) as http:
        r = await http.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": query, "gl": "ir", "hl": "fa", "num": 5},
        )
    if r.status_code != 200:
        return "جستجو با خطا روبه‌رو شد."
    data = r.json()
    out = []
    if data.get("answerBox"):
        box = data["answerBox"]
        out.append("پاسخ سریع: " + str(box.get("answer") or box.get("snippet") or box.get("title") or ""))
    for item in data.get("organic", [])[:5]:
        out.append(f"- {item.get('title')}: {item.get('snippet')} ({item.get('link')})")
    return "\n".join(out) or "نتیجه‌ای پیدا نشد."


async def tool_generate_image(prompt: str) -> tuple[str, str | None]:
    # Pollinations: رایگان و بدون کلید (با محدودیت سرعت). تصویر مستقیم از آدرس نمایش داده می‌شود.
    url = f"https://image.pollinations.ai/prompt/{quote(prompt)}?width=1024&height=1024&nologo=true&enhance=false"
    return "عکس ساخته شد و به کاربر نمایش داده می‌شود.", url


async def run_agent(messages: list[dict]) -> tuple[str, list[str], list[dict]]:
    images: list[str] = []
    commands: list[dict] = []
    for _ in range(5):
        extra = {} if LLM_REASONING.lower() in ("", "off") else {"reasoning_effort": LLM_REASONING}
        try:
            resp = await llm.chat.completions.create(model=LLM_MODEL, messages=messages, tools=TOOLS, **extra)
        except BadRequestError:
            if not extra:
                raise
            # اگر مدل این سطح فکر کردن را قبول نکرد، با سطح پیش‌فرض خودش ادامه بده
            resp = await llm.chat.completions.create(model=LLM_MODEL, messages=messages, tools=TOOLS)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or "", images, commands

        messages.append(msg.model_dump(exclude_none=True))
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments or "{}")
            name = call.function.name
            if name == "web_search":
                result = await tool_web_search(args.get("query", ""))
            elif name == "generate_image":
                result, img = await tool_generate_image(args.get("prompt", ""))
                if img:
                    images.append(img)
            elif name == "phone_command":
                commands.append({"action": args.get("action"), "target": args.get("target")})
                result = "فرمان به گوشی کاربر فرستاده شد."
            else:
                result = "ابزار ناشناخته."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "الان نتوانستم کار را کامل کنم. دوباره بگو.", images, commands


# ---------- API ----------
class ChatIn(BaseModel):
    message: str


@app.post("/api/chat")
async def chat(body: ChatIn, authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(401, "ابتدا وارد شو")
    text = body.message.strip()
    if not text:
        raise HTTPException(400, "پیام خالی است")

    _, history = await asyncio.gather(verify_user(token), load_history(token))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history, {"role": "user", "content": text}]
    try:
        reply, images, commands = await run_agent(messages)
    except Exception as e:  # noqa: BLE001
        print("LLM ERROR:", repr(e), flush=True)
        raise HTTPException(502, f"خطا از مدل: {str(e)[:200]}")

    saved_reply = reply + ("\n[عکس ساخته شد]" if images else "")
    now = datetime.now(timezone.utc)
    await save_messages(
        token,
        [
            {"role": "user", "content": text, "created_at": now.isoformat()},
            {
                "role": "assistant",
                "content": saved_reply,
                "created_at": (now + timedelta(milliseconds=5)).isoformat(),
            },
        ],
    )
    return {"reply": reply, "images": images, "commands": commands}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")
