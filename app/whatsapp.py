"""WhatsApp Cloud API helpers: parse an incoming webhook, send a text reply."""
import os

import httpx

GRAPH = "https://graph.facebook.com/v21.0"


def parse_messages(payload: dict) -> list[dict]:
    """All user messages as {id, from, type, text, media_id}."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for m in change.get("value", {}).get("messages", []) or []:
                out.append({
                    "id": m.get("id") or f"{m.get('from')}:{m.get('timestamp')}:{m.get('type')}",
                    "from": m.get("from"),
                    "type": m.get("type"),
                    "text": (m.get("text") or {}).get("body"),
                    "media_id": (m.get("audio") or {}).get("id"),
                })
    return out


def parse_incoming(payload: dict) -> list[tuple[str, str]]:
    """Return [(sender_wa_id, text)] for every text message in a webhook payload."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []) or []:
                if msg.get("type") == "text":
                    out.append((msg["from"], msg["text"]["body"]))
    return out


def parse_audio(payload: dict) -> list[tuple[str, str]]:
    """Return [(sender_wa_id, media_id)] for every voice note / audio message."""
    out = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            for msg in change.get("value", {}).get("messages", []) or []:
                if msg.get("type") == "audio":
                    out.append((msg["from"], msg["audio"]["id"]))
    return out


def download_media(media_id: str) -> bytes:
    """Two Graph calls: media id -> short-lived URL -> bytes (both need the token)."""
    headers = {"Authorization": f"Bearer {os.getenv('WHATSAPP_TOKEN', '')}"}
    meta = httpx.get(f"{GRAPH}/{media_id}", headers=headers, timeout=15)
    meta.raise_for_status()
    data = httpx.get(meta.json()["url"], headers=headers, timeout=60)
    data.raise_for_status()
    return data.content


def send_text(to: str, body: str) -> bool:
    token, phone_id = os.getenv("WHATSAPP_TOKEN"), os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    if not token or not phone_id:
        return False  # not configured: the web chat demo still works
    r = httpx.post(
        f"{GRAPH}/{phone_id}/messages",
        headers={"Authorization": f"Bearer {token}"},
        json={"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": body}},
        timeout=15,
    )
    return r.status_code < 300
