"""Production safety helpers: Meta webhook signature check, admin token, PII masking."""
import hashlib
import hmac
import os
import re

from fastapi import Header, HTTPException

_PHONE = re.compile(r"(?<!\d)(\+?\d[\d\s-]{7,}\d)(?!\d)")  # 9+ digits; order numbers (5 digits) are kept
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def valid_signature(body: bytes, header: str | None, app_secret: str | None = None) -> bool:
    """Meta signs each webhook POST with X-Hub-Signature-256 = 'sha256=' + HMAC(app secret, raw body).
    If WHATSAPP_APP_SECRET is not set the check is skipped (local demo only)."""
    secret = app_secret if app_secret is not None else os.getenv("WHATSAPP_APP_SECRET")
    if not secret:
        return True
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header[7:])


def require_admin(x_admin_token: str | None = Header(default=None)):
    """Admin endpoints need ADMIN_TOKEN in the X-Admin-Token header. No token configured = admin disabled."""
    token = os.getenv("ADMIN_TOKEN")
    if not token or not x_admin_token or not hmac.compare_digest(token, x_admin_token):
        raise HTTPException(401, "admin token required")


def mask_pii(text: str) -> str:
    """Mask phone numbers and emails before a message is stored (MASK_PII=0 to turn off)."""
    if os.getenv("MASK_PII", "1") == "0" or not text:
        return text
    text = _EMAIL.sub("[email]", text)
    return _PHONE.sub(lambda m: "[phone:" + re.sub(r"\D", "", m.group(1))[-2:] + "]", text)
