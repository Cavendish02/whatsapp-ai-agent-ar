"""Vercel entry: public demo only (product page + /chat). Webhooks, admin and voice are not exposed."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("ENGINE", "tfidf")          # light engine: no model download in a serverless function
os.environ.setdefault("DB_PATH", "/tmp/demo.db")  # the only writable path on Vercel

from app.main import app  # noqa: E402

PUBLIC = {"/", "/health", "/chat", "/static"}
app.router.routes = [r for r in app.router.routes if getattr(r, "path", "") in PUBLIC]
