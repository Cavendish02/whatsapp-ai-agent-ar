"""Chatwoot integration (Agent Bot pattern). Optional; enabled when CHATWOOT_* env vars are set.

Setup in Chatwoot (self-hosted or cloud):
  1. Connect the client's WhatsApp Cloud API number as an inbox (Chatwoot talks to Meta directly).
  2. Create an Agent Bot whose webhook URL is  https://<this-server>/chatwoot/bot , and attach it to the inbox.
  3. Put the bot's access token in CHATWOOT_BOT_TOKEN.

Flow: new conversations start as "pending" (owned by the bot). For each incoming message the
engine replies through the API. On handoff the bot posts a private note with the reason and
switches the conversation to "open", so it appears in the human agents' queue with full history.
Once a human owns it (status != pending), the bot stays silent.
"""
import os

import httpx


def enabled() -> bool:
    return bool(os.getenv("CHATWOOT_URL") and os.getenv("CHATWOOT_BOT_TOKEN"))


def _api(path: str) -> str:
    return f"{os.getenv('CHATWOOT_URL', '').rstrip('/')}/api/v1/accounts/{path}"


def _headers() -> dict:
    return {"api_access_token": os.getenv("CHATWOOT_BOT_TOKEN", "")}


def parse_event(event: dict) -> dict | None:
    """Return {account, conversation, contact, text} for an incoming customer message the bot owns."""
    if event.get("event") != "message_created" or event.get("message_type") != "incoming":
        return None
    conv = event.get("conversation") or {}
    if conv.get("status", "pending") != "pending":
        return None  # a human is handling it
    return {
        "account": (event.get("account") or {}).get("id"),
        "conversation": conv.get("id"),
        "contact": str((event.get("sender") or {}).get("id")),
        "text": event.get("content") or "",
    }


def reply(account, conversation, text: str, private: bool = False):
    httpx.post(_api(f"{account}/conversations/{conversation}/messages"), headers=_headers(),
               json={"content": text, "message_type": "outgoing", "private": private}, timeout=15)


def hand_to_human(account, conversation, reason: str):
    reply(account, conversation, f"🔁 تحويل من البوت. السبب: {reason}", private=True)
    httpx.post(_api(f"{account}/conversations/{conversation}/toggle_status"), headers=_headers(),
               json={"status": "open"}, timeout=15)
