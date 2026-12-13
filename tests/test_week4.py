"""LLM router + voice, with the LLM and Whisper mocked (no network, no models)."""
from pathlib import Path

import numpy as np

from app.agent import Agent
from app.db import DB
from app.kb import KnowledgeBase
from app.llm_router import Decision, LLMRouter
from app.retrieval import HybridRetriever
from app.whatsapp import parse_audio

ROOT = Path(__file__).resolve().parent.parent


class FakeRouter:
    def __init__(self, decision):
        self.decision, self.calls = decision, []

    def decide(self, text, candidates):
        self.calls.append((text, candidates))
        return self.decision


def agent_with(decision, zone=(0.0, 0.0, 9.0)):
    """zone hi=9 forces every FAQ-path message through the router."""
    kb = KnowledgeBase(ROOT / "data" / "faq.json")
    return Agent(kb, DB(":memory:"), retriever=HybridRetriever(kb, None), router=FakeRouter(decision), router_zone=zone)


def test_router_answer_uses_our_faq_text_not_the_llm():
    a = agent_with(Decision("answer_faq", {"faq_id": "parking"}))
    r = a.handle("u", "المواقف متوفرة ولا لا")
    assert r.faq_id == "parking" and r.reply == a.kb.faqs["parking"]["answer"] and r.tool == "llm"
    assert len(a.router.calls[0][1]) == 5  # top-5 candidates were offered


def test_router_can_start_booking_and_order():
    assert agent_with(Decision("book_appointment", {})).handle("u", "متى عندكم فراغ").tool == "book_appointment"
    r = agent_with(Decision("order_status", {"order_id": "10045"})).handle("u", "طلبت واقي شمس متى يوصل")
    assert "تم الشحن" in r.reply


def test_router_handoff_is_logged():
    a = agent_with(Decision("handoff", {"reason": "not offered"}))
    assert a.handle("u", "تسوون بوتكس").intent == "handoff_llm"
    assert a.db.rows("handoffs")[0]["reason"] == "handoff_llm"


def test_rules_still_win_before_the_router():
    a = agent_with(Decision("answer_faq", {"faq_id": "hours"}))
    assert a.handle("u", "ابي اكلم موظف").handoff
    assert a.router.calls == []


def test_llm_down_defaults_to_handoff(monkeypatch):
    for k in ("GROQ_API_KEY", "LLM_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")
    d = LLMRouter(timeout=2).decide("سؤال", [("hours", "متى تفتحون")])
    assert d.tool == "handoff"


def test_invalid_faq_id_from_llm_becomes_handoff(monkeypatch):
    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"message": {"tool_calls": [{"function": {"name": "answer_faq", "arguments": {"faq_id": "made_up"}}}]}}
    for k in ("GROQ_API_KEY", "LLM_API_KEY", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("app.llm.httpx.post", lambda *a, **k: R())
    assert LLMRouter().decide("x", [("hours", "q")]).tool == "handoff"


def test_cloud_provider_uses_openai_format(monkeypatch):
    seen = {}

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"tool_calls": [
            {"function": {"name": "answer_faq", "arguments": '{"faq_id": "hours"}'}}]}}]}

    def post(url, **k):
        seen["url"], seen["auth"] = url, k["headers"]["Authorization"]
        return R()

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.setattr("app.llm.httpx.post", post)
    d = LLMRouter().decide("متى الدوام", [("hours", "متى تفتحون")])
    assert d.tool == "answer_faq" and d.args["faq_id"] == "hours"
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer test-key"


def test_parse_audio_message():
    payload = {"entry": [{"changes": [{"value": {"messages": [
        {"from": "9665", "type": "audio", "audio": {"id": "MEDIA1"}}]}}]}]}
    assert parse_audio(payload) == [("9665", "MEDIA1")]
