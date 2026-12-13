"""LLM access for the optional parts of the engine (router and rephrasing).

Provider: a cloud OpenAI-compatible API (Groq free tier by default) when GROQ_API_KEY
or LLM_API_KEY is set, otherwise a local Ollama. The model never writes prices or
policies: the router only picks a tool, and rephrasing only rewords a retrieved answer.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import httpx


def _load_dotenv(path: Path = Path(__file__).resolve().parent.parent / ".env") -> None:
    """Read KEY=value lines from the repo's .env without overriding the real environment."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and k and not k.startswith("#") and v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

SYSTEM = (
    "أنت موظف خدمة عملاء لعيادة عناية بالبشرة. أعد صياغة الإجابة المعطاة بلهجة خليجية ودودة وقصيرة. "
    "لا تضف أي معلومة أو رقم غير موجود في الإجابة المعطاة."
)


def provider() -> str:
    return os.getenv("LLM_PROVIDER") or ("cloud" if _key() else "ollama")


def _key() -> str:
    return os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY") or ""


def model_name() -> str:
    if provider() == "ollama":
        return os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    return os.getenv("LLM_MODEL", "openai/gpt-oss-120b")


def chat(messages: list[dict], tools: list[dict] | None = None, timeout: float = 30) -> dict:
    """One chat call. Returns {"content": str, "tool_calls": [{"name", "arguments"}]}."""
    if provider() == "ollama":
        url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        body = {"model": model_name(), "stream": False, "messages": messages,
                "options": {"temperature": 0, "num_ctx": 2048}}
        if tools:
            body["tools"] = tools
        r = httpx.post(f"{url}/api/chat", json=body, timeout=timeout)
        r.raise_for_status()
        msg = r.json()["message"]
    else:
        base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        body = {"model": model_name(), "temperature": 0, "messages": messages}
        if tools:
            body |= {"tools": tools, "tool_choice": "required"}
        retries = int(os.getenv("LLM_RETRIES", "5"))
        for attempt in range(retries + 1):  # free tiers rate-limit: wait and retry on 429
            r = httpx.post(f"{base}/chat/completions", json=body, timeout=timeout,
                           headers={"Authorization": f"Bearer {_key()}"})
            if r.status_code != 429 or attempt == retries:
                break
            time.sleep(min(float(r.headers.get("retry-after", 2 ** attempt)), 30))
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
    calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments") or {}}
             for c in (msg.get("tool_calls") or [])]
    return {"content": (msg.get("content") or "").strip(), "tool_calls": calls}


def rephrase(question: str, answer: str) -> str:
    try:
        out = chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"سؤال العميل: {question}\nالإجابة الصحيحة: {answer}"},
        ])
        return out["content"] or answer
    except Exception:
        return answer
