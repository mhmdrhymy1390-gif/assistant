"""
دستیار صوتی فارسی - سرور پایتون (FastAPI)

- /            : صفحهٔ چت (index.html)
- /api/chat    : دریافت پیام، تصمیم‌گیری با مدل، جستجوی گوگل، ساخت عکس، فرمان گوشی
- ذخیرهٔ تاریخچه در Supabase (با توکن خود کاربر، تحت قانون‌های RLS)
"""
import asyncio
import json
import os
import time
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
STORAGE_PUBLIC_PREFIX = f"{SUPABASE_URL}/storage/v1/object/public/uploads/"
LLM_VISION = os.getenv("LLM_VISION", "off").lower() == "on"      # on فقط اگر مدل چت عکس را می‌فهمد
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")     # تبدیل صدا به متن (Groq/OpenAI)
POLLINATIONS_KEY = os.getenv("POLLINATIONS_KEY", "")             # برای ویرایش عکس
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
    "و بعد در یک جملهٔ کوتاه بگو چه کاری انجام شد. "
    "هر وقت کاربر گفت چیزی را یادت بماند یا به خاطر بسپاری، یا اطلاعات ماندگاری دربارهٔ خودش گفت "
    "(مثل اسم، شغل، علاقه‌ها)، همان را با ابزار remember ذخیره کن و کوتاه تأیید کن. "
    "اگر کاربر عکسی پیوست کرده و خواست چیزی در آن عوض شود، از edit_image استفاده کن و دستور کاربر را دقیق و کامل به انگلیسی ترجمه کن. "
    "اگر دربارهٔ عکسی که قبلاً در گفتگو بوده تغییر خواست، آدرس آن عکس را (از یادداشت پیوست) در image_url بده."
)


def build_system(memories: list[str]) -> str:
    if not memories:
        return SYSTEM_PROMPT
    facts = "\n".join(f"- {m}" for m in memories)
    return SYSTEM_PROMPT + "\n\nچیزهایی که از قبل دربارهٔ کاربر یادت مانده (در جواب‌ها از آن‌ها استفاده کن):\n" + facts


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

TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "remember",
            "description": "ذخیرهٔ یک اطلاعات دربارهٔ کاربر تا همیشه یادت بماند",
            "parameters": {
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "یک جملهٔ کوتاه، مثلاً: اسم کاربر محمد است"}},
                "required": ["fact"],
            },
        },
    }
)

TOOLS.append(
    {
        "type": "function",
        "function": {
            "name": "edit_image",
            "description": "ویرایش عکس پیوست‌شده طبق دستور کاربر",
            "parameters": {
                "type": "object",
                "properties": {
                    "instruction": {"type": "string", "description": "ترجمهٔ دقیق و کامل دستور ویرایش به انگلیسی"},
                    "image_url": {"type": "string", "description": "اختیاری؛ آدرس عکس. اگر نباشد از عکس پیوست همین پیام استفاده می‌شود"},
                },
                "required": ["instruction"],
            },
        },
    }
)


# ---------- Supabase ----------
def sb_headers(token: str) -> dict:
    return {"apikey": SUPABASE_KEY, "Authorization": f"Bearer {token}"}


async def verify_user(token: str) -> dict:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.get(f"{SUPABASE_URL}/auth/v1/user", headers=sb_headers(token))
    if r.status_code != 200:
        raise HTTPException(401, "ورود معتبر نیست")
    return r.json()


def note_for(att: dict) -> str:
    label = {"image": "عکس", "audio": "صدا", "video": "ویدیو"}.get(att.get("type"), "فایل")
    return f"[پیوست {label}: {att.get('url')}]"


async def load_history(token: str, chat_id: int, limit: int = 20) -> list[dict]:
    params = {"select": "role,content,attachments", "chat_id": f"eq.{chat_id}", "order": "created_at.desc", "limit": str(limit)}
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.get(f"{SUPABASE_URL}/rest/v1/messages", headers=sb_headers(token), params=params)
        if r.status_code != 200:  # ستون attachments هنوز ساخته نشده
            params["select"] = "role,content"
            r = await http.get(f"{SUPABASE_URL}/rest/v1/messages", headers=sb_headers(token), params=params)
    if r.status_code != 200:
        return []
    out = []
    for row in reversed(r.json()):
        content = row["content"] + "".join("\n" + note_for(a) for a in (row.get("attachments") or []))
        out.append({"role": row["role"], "content": content})
    return out


async def save_messages(token: str, rows: list[dict]) -> None:
    headers = {**sb_headers(token), "Content-Type": "application/json", "Prefer": "return=minimal"}
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.post(f"{SUPABASE_URL}/rest/v1/messages", headers=headers, json=rows)
        if r.status_code not in (200, 201):  # اگر ستون attachments نیست، بدون آن ذخیره کن
            plain = [{k: v for k, v in row.items() if k != "attachments"} for row in rows]
            await http.post(f"{SUPABASE_URL}/rest/v1/messages", headers=headers, json=plain)


async def create_chat(token: str, title: str) -> int:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/chats",
            headers={**sb_headers(token), "Content-Type": "application/json", "Prefer": "return=representation"},
            json={"title": title},
        )
    if r.status_code not in (200, 201):
        raise HTTPException(500, "ساخت چت جدید ناموفق بود. جدول chats را در Supabase ساخته‌ای؟")
    return r.json()[0]["id"]


async def load_memories(token: str, limit: int = 100) -> list[str]:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.get(
            f"{SUPABASE_URL}/rest/v1/memories",
            headers=sb_headers(token),
            params={"select": "content", "order": "created_at.asc", "limit": str(limit)},
        )
    if r.status_code != 200:
        return []
    return [row["content"] for row in r.json()]


async def save_memory(token: str, fact: str) -> bool:
    async with httpx.AsyncClient(timeout=15) as http:
        r = await http.post(
            f"{SUPABASE_URL}/rest/v1/memories",
            headers={**sb_headers(token), "Content-Type": "application/json", "Prefer": "return=minimal"},
            json={"content": fact[:300]},
        )
    return r.status_code in (200, 201)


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


async def transcribe(url: str, name: str | None) -> str:
    async with httpx.AsyncClient(timeout=60) as http:
        r = await http.get(url)
    if r.status_code != 200:
        raise RuntimeError("دانلود فایل صوتی ناموفق بود")
    if len(r.content) > 24 * 1024 * 1024:
        raise RuntimeError("فایل صوتی بیش از حد بزرگ است")
    res = await llm.audio.transcriptions.create(model=STT_MODEL, file=(name or "audio.m4a", r.content))
    return res.text


async def tool_edit_image(ctx: dict, instruction: str, image_url: str | None) -> str:
    url = image_url or ctx.get("image_url")
    if not url or not url.startswith(STORAGE_PUBLIC_PREFIX):
        return "عکسی برای ویرایش پیوست نشده است."
    p, u = quote(instruction, safe=""), quote(url, safe="")
    headers = {"Authorization": f"Bearer {POLLINATIONS_KEY}"} if POLLINATIONS_KEY else {}
    attempts = [
        f"https://image.pollinations.ai/prompt/{p}?model=kontext&image={u}&nologo=true&enhance=false",
        f"https://gen.pollinations.ai/image/{p}?model=kontext&image={u}&nologo=true&enhance=false",
        f"https://gen.pollinations.ai/image/{p}?model=klein&image={u}&nologo=true&enhance=false",
    ]
    last = "؟"
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as http:
        for a in attempts:
            try:
                r = await http.get(a, headers=headers)
            except Exception as e:  # noqa: BLE001
                last = type(e).__name__
                continue
            ct = r.headers.get("content-type", "")
            if r.status_code == 200 and ct.startswith("image/"):
                ext = "jpg" if "jpeg" in ct else ("webp" if "webp" in ct else "png")
                path = f"{ctx['user_id']}/edited-{int(time.time() * 1000)}.{ext}"
                up = await http.post(
                    f"{SUPABASE_URL}/storage/v1/object/uploads/{path}",
                    headers={**sb_headers(ctx["token"]), "Content-Type": ct},
                    content=r.content,
                )
                if up.status_code not in (200, 201):
                    return f"عکس ساخته شد ولی ذخیره نشد (کد {up.status_code})."
                public = STORAGE_PUBLIC_PREFIX + path
                ctx["images"].append(public)
                ctx["saved"].append({"url": public, "type": "image", "name": "ویرایش‌شده"})
                return "عکس ویرایش شد و به کاربر نمایش داده می‌شود."
            last = str(r.status_code)
    return f"ویرایش عکس ناموفق بود (کد {last}). احتمالاً کلید POLLINATIONS_KEY لازم است."


async def run_agent(messages: list[dict], ctx: dict) -> tuple[str, list[str], list[dict]]:
    images: list[str] = ctx["images"]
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
            elif name == "edit_image":
                result = await tool_edit_image(ctx, args.get("instruction", ""), args.get("image_url"))
            elif name == "remember":
                ok = await save_memory(ctx["token"], str(args.get("fact", "")).strip())
                result = "ذخیره شد." if ok else "ذخیره نشد؛ جدول memories را در Supabase بساز."
            elif name == "phone_command":
                commands.append({"action": args.get("action"), "target": args.get("target")})
                result = "فرمان به گوشی کاربر فرستاده شد."
            else:
                result = "ابزار ناشناخته."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "الان نتوانستم کار را کامل کنم. دوباره بگو.", images, commands


# ---------- API ----------
class Attachment(BaseModel):
    url: str
    type: str
    name: str | None = None


class ChatIn(BaseModel):
    message: str = ""
    chat_id: int | None = None
    attachment: Attachment | None = None


@app.post("/api/chat")
async def chat(body: ChatIn, authorization: str = Header(default="")):
    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(401, "ابتدا وارد شو")
    text = body.message.strip()
    att = body.attachment.model_dump() if body.attachment else None
    if not text and not att:
        raise HTTPException(400, "پیام خالی است")
    if att and (not att["url"].startswith(STORAGE_PUBLIC_PREFIX) or att["type"] not in ("image", "audio", "video")):
        raise HTTPException(400, "پیوست معتبر نیست")

    chat_id = body.chat_id
    if chat_id:
        user, memories, history = await asyncio.gather(
            verify_user(token), load_memories(token), load_history(token, chat_id)
        )
    else:
        user, memories = await asyncio.gather(verify_user(token), load_memories(token))
        history = []
        chat_id = await create_chat(token, (text or "فایل پیوست")[:40])

    model_text = text or "این فایل را ببین"
    if att:
        model_text += "\n" + note_for(att)
        if att["type"] == "audio":
            try:
                model_text += f"\n[متن پیاده‌شدهٔ صدای پیوست: {await transcribe(att['url'], att.get('name'))}]"
            except Exception as e:  # noqa: BLE001
                print("STT ERROR:", repr(e), flush=True)
                model_text += f"\n[نتوانستم صدای پیوست را به متن تبدیل کنم: {str(e)[:120]}]"
        elif att["type"] == "video":
            model_text += "\n[ویدیو پیوست شد ولی من نمی‌توانم محتوای آن را ببینم یا بشنوم.]"
        elif att["type"] == "image" and not LLM_VISION:
            model_text += "\n[من نمی‌توانم محتوای این عکس را ببینم؛ فقط می‌توانم با ابزار edit_image آن را ویرایش کنم.]"

    user_msg: dict = {"role": "user", "content": model_text}
    if att and att["type"] == "image" and LLM_VISION:
        user_msg["content"] = [
            {"type": "text", "text": model_text},
            {"type": "image_url", "image_url": {"url": att["url"]}},
        ]

    ctx = {
        "token": token,
        "user_id": user["id"],
        "image_url": att["url"] if att and att["type"] == "image" else None,
        "images": [],
        "saved": [],
    }
    messages = [{"role": "system", "content": build_system(memories)}, *history, user_msg]
    try:
        reply, images, commands = await run_agent(messages, ctx)
    except Exception as e:  # noqa: BLE001
        print("LLM ERROR:", repr(e), flush=True)
        raise HTTPException(502, f"خطا از مدل: {str(e)[:200]}")

    saved_reply = reply + ("\n[عکس ساخته شد]" if images and not ctx["saved"] else "")
    now = datetime.now(timezone.utc)
    await save_messages(
        token,
        [
            {
                "role": "user",
                "content": text or "(فایل پیوست)",
                "chat_id": chat_id,
                "attachments": [att] if att else None,
                "created_at": now.isoformat(),
            },
            {
                "role": "assistant",
                "content": saved_reply,
                "chat_id": chat_id,
                "attachments": ctx["saved"] or None,
                "created_at": (now + timedelta(milliseconds=5)).isoformat(),
            },
        ],
    )
    return {"reply": reply, "images": images, "commands": commands, "chat_id": chat_id}


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "index.html")
