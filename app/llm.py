"""Optional: rephrase the retrieved FAQ answer with a local Ollama model.

Off by default (USE_LLM=0). The model only rewrites the retrieved answer; it never
gets to answer from its own knowledge, so prices and policies stay exact.
If Ollama is unreachable, the original answer is returned unchanged.
"""
import os

import httpx

SYSTEM = (
    "أنت موظف خدمة عملاء لعيادة عناية بالبشرة. أعد صياغة الإجابة المعطاة بلهجة خليجية ودودة وقصيرة. "
    "لا تضف أي معلومة أو رقم غير موجود في الإجابة المعطاة."
)


def rephrase(question: str, answer: str) -> str:
    url = os.getenv("OLLAMA_URL", "http://localhost:11434")
    model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    try:
        r = httpx.post(
            f"{url}/api/chat",
            json={
                "model": model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"سؤال العميل: {question}\nالإجابة الصحيحة: {answer}"},
                ],
            },
            timeout=30,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip() or answer
    except Exception:
        return answer
