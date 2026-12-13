"""Builds the assistant from environment settings.

ENGINE=tfidf  -> v0.1 engine (no downloads, used by fast tests)
ENGINE=hybrid -> week-3 engine: TF-IDF + GATE-AraBert embeddings + out-of-scope gate
                 (settings chosen on dev + MASSIVE validation by eval/compare.py)
"""
import os
import random
from pathlib import Path

from .agent import Agent
from .db import DB
from .kb import KnowledgeBase

ROOT = Path(__file__).resolve().parent.parent
HYBRID = {
    "model": "Omartificial-Intelligence-Space/GATE-AraBert-v1",
    "w": 0.7,
    "threshold": 0.45,
    "gate_min": 0.3,
}


def build_agent(engine: str | None = None, db_path: str | None = None) -> Agent:
    engine = engine or os.getenv("ENGINE", "hybrid")
    kb = KnowledgeBase(Path(os.getenv("FAQ_PATH", ROOT / "data" / "faq.json")))
    db = DB(db_path or os.getenv("DB_PATH", "conversations.db"))
    use_llm = os.getenv("USE_LLM", "0") == "1"
    if engine == "tfidf":
        return Agent(kb, db, threshold=float(os.getenv("CONFIDENCE_THRESHOLD", "0.35")), use_llm=use_llm,
                     router=_router())

    from eval.massive_data import utterances
    from .retrieval import Embedder, HybridRetriever, OutOfScopeGate

    emb = Embedder(HYBRID["model"])
    positives = [t for f in kb.faqs.values() for t in [f["question"], *f.get("variants", [])]]
    gate = OutOfScopeGate(emb).fit(positives, random.Random(1).sample(utterances("train"), 3000))
    router = _router()
    return Agent(kb, db, threshold=HYBRID["threshold"], use_llm=use_llm,
                 retriever=HybridRetriever(kb, emb, HYBRID["w"]), gate=gate, gate_min=HYBRID["gate_min"],
                 router=router)


def _router():
    """USE_LLM_ROUTER=1 asks a model (cloud if a key is set, else local Ollama) to pick a tool
    for messages in the uncertain zone. Off by default; see eval/results.md."""
    if os.getenv("USE_LLM_ROUTER", "0") != "1":
        return None
    from .llm_router import LLMRouter

    return LLMRouter()
