"""Vercel entry: public demo only (product page + /chat). Webhooks, admin and voice are not exposed.

Project env vars: GROQ_API_KEY (secret), USE_LLM_ROUTER=1, LLM_MODEL. Without a key the demo still
works; uncertain messages then go straight to staff."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("ENGINE", "tfidf")          # light engine: no model download in a serverless function
os.environ.setdefault("DB_PATH", "/tmp/demo.db")  # the only writable path on Vercel
os.environ.setdefault("LLM_RETRIES", "1")         # a visitor should not wait on rate-limit retries

from core.main import app  # noqa: E402

PUBLIC = {"/", "/health", "/chat", "/static"}
app.router.routes = [r for r in app.router.routes if getattr(r, "path", "") in PUBLIC]
