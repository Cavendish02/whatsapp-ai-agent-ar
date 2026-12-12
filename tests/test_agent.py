from pathlib import Path

import pytest

from app.agent import Agent
from app.db import DB
from app.kb import KnowledgeBase
from app.normalize import normalize

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def agent():
    return Agent(KnowledgeBase(ROOT / "data" / "faq.json"), DB(":memory:"))


def test_knowledge_base_has_30_faqs(agent):
    assert len(agent.kb.faqs) == 30


def test_normalize_unifies_arabic_forms():
    assert normalize("إِستشارةٌ؟") == "استشاره"
    assert normalize("١٠٠٤٥") == "10045"
    assert normalize("هلاااا") == "هلا"


def test_faq_answer(agent):
    r = agent.handle("u1", "بكم الاستشارة؟")
    assert r.intent == "faq" and r.faq_id == "consult_price"
    assert "150" in r.reply


def test_low_confidence_hands_off(agent):
    r = agent.handle("u1", "كم درجة الحرارة اليوم")
    assert r.handoff
    assert agent.db.rows("handoffs")[0]["reason"] == "handoff_low_confidence"


def test_explicit_human_request(agent):
    assert agent.handle("u1", "ابي اكلم موظف").handoff


def test_symptom_after_treatment_goes_to_human(agent):
    assert agent.handle("u1", "صار عندي احمرار بعد الليزر").handoff


def test_order_status_with_number(agent):
    r = agent.handle("u1", "وين طلبي 10045")
    assert r.tool == "order_status" and "تم الشحن" in r.reply


def test_order_status_asks_then_answers(agent):
    assert "رقم الطلب" in agent.handle("u1", "ابي اتتبع شحنتي").reply
    assert "قيد التجهيز" in agent.handle("u1", "10046").reply


def test_unknown_order(agent):
    assert "ما لقيت" in agent.handle("u1", "حالة الطلب 99999").reply


def test_booking_slot_filling_end_to_end(agent):
    assert "أي خدمة" in agent.handle("u2", "ابي احجز موعد").reply
    assert "أي يوم" in agent.handle("u2", "ليزر").reply
    assert "أي ساعة" in agent.handle("u2", "الاحد").reply
    assert "الاسم" in agent.handle("u2", "5 العصر").reply
    r = agent.handle("u2", "سارة")
    assert r.intent == "booking_confirmed" and "BK-" in r.reply
    b = agent.db.rows("bookings")[0]
    assert (b["name"], b["service"], b["day"]) == ("سارة", "ليزر إزالة الشعر", "الاحد")


def test_booking_in_one_message(agent):
    agent.handle("u3", "احجز لي هيدرافيشل الخميس الساعة 5")
    r = agent.handle("u3", "نورة")
    assert r.intent == "booking_confirmed"


def test_booking_rejects_friday(agent):
    agent.handle("u4", "ابي موعد تنظيف")
    assert "إجازة" in agent.handle("u4", "الجمعة").reply


def test_booking_can_be_cancelled(agent):
    agent.handle("u5", "ابي احجز")
    assert agent.handle("u5", "الغاء").intent == "booking_cancelled"
    assert agent.db.rows("bookings") == []


def test_every_message_is_logged(agent):
    agent.handle("u6", "السلام عليكم")
    agent.handle("u6", "شكرا")
    msgs = agent.db.rows("messages")
    assert len(msgs) == 4
    assert {m["role"] for m in msgs} == {"user", "bot"}
