"""FastAPI app: web chat demo, WhatsApp webhook, Chatwoot agent-bot webhook, admin log viewer."""
import json
import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import chatwoot
from .agent import reply_dict
from .engine import build_agent
from .security import require_admin, valid_signature
from .voice import transcribe
from .whatsapp import download_media, parse_messages, send_text

ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="Raddad: Arabic WhatsApp AI assistant")
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")
agent = build_agent()
if days := int(os.getenv("RETENTION_DAYS", "0")):
    agent.db.purge(days)


class ChatIn(BaseModel):
    user_id: str
    text: str


@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "engine": os.getenv("ENGINE", "hybrid"), "llm_router": agent.router is not None}


@app.post("/chat")
def chat(body: ChatIn):
    return reply_dict(agent.handle(body.user_id, body.text, channel="web"))


@app.get("/webhook")
def verify(
    mode: str = Query(alias="hub.mode", default=""),
    token: str = Query(alias="hub.verify_token", default=""),
    challenge: str = Query(alias="hub.challenge", default=""),
):
    if mode == "subscribe" and token and token == os.getenv("WHATSAPP_VERIFY_TOKEN"):
        return PlainTextResponse(challenge)
    raise HTTPException(403)


@app.post("/webhook")
async def incoming(request: Request):
    raw = await request.body()
    if not valid_signature(raw, request.headers.get("x-hub-signature-256")):
        raise HTTPException(401, "bad signature")
    for m in parse_messages(json.loads(raw or b"{}")):
        if not agent.db.first_time(m["id"]):
            continue  # Meta re-delivered a message we already answered
        if m["type"] == "text":
            r = agent.handle(m["from"], m["text"], channel="whatsapp")
        elif m["type"] == "audio":
            text = transcribe(download_media(m["media_id"]))
            r = agent.handle(m["from"], text or "(voice note)", channel="whatsapp_voice")
        else:
            continue
        send_text(m["from"], r.reply)
    return {"ok": True}


@app.post("/chatwoot/bot")
async def chatwoot_bot(request: Request):
    ev = chatwoot.parse_event(await request.json())
    if ev is None:
        return {"ok": True, "skipped": True}
    r = agent.handle(f"cw:{ev['contact']}", ev["text"], channel="chatwoot")
    chatwoot.reply(ev["account"], ev["conversation"], r.reply)
    if r.handoff:
        chatwoot.hand_to_human(ev["account"], ev["conversation"], r.intent)
    return {"ok": True}


@app.post("/voice")
async def voice(request: Request, user_id: str = Query(...)):
    """Web demo: POST raw audio bytes (ogg/mp3/wav) -> transcript + reply."""
    text = transcribe(await request.body())
    return {"transcript": text, **reply_dict(agent.handle(user_id, text or "(voice note)", channel="web_voice"))}


@app.get("/admin/{table}", dependencies=[Depends(require_admin)])
def admin(table: str, limit: int = 100):
    if table not in {"messages", "bookings", "handoffs", "orders"}:
        raise HTTPException(404)
    return agent.db.rows(table, limit)
