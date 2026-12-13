"""The assistant engine. One entry point: Agent.handle(user_id, text) -> Reply.

Order of decisions (first match wins):
1. An open flow (booking / waiting for an order number) continues.
2. Ask for a human, a complaint, or a symptom after treatment -> hand off.
3. Order-status intent -> order_status tool.
4. Booking intent -> slot filling, then book_appointment tool.
5. Greeting / thanks.
6. FAQ retrieval; below the confidence threshold -> hand off instead of guessing.
"""
import re
from dataclasses import asdict, dataclass

from . import tools
from .db import DB
from .kb import KnowledgeBase
from .llm import rephrase
from .normalize import normalize

HANDOFF_RE = re.compile(
    r"موظف|انسان|بشري|مدير|شكوي|اشتكي|مندوب|خدمه العملاء|"
    r"(اكلم|اتكلم مع|ابي) (احد|حد|شخص)|كلموني|اتصلو(ا)? (علي|بي)|"
    r"حساسيه|احمرار|حرق|التهاب|تورم|نزيف"
)
ORDER_KW_RE = re.compile(r"طلبي|طلب رقم|رقم الطلب|حاله الطلب|حاله طلبي|اوردر|شحنتي|تتبع")
ORDER_NUM_RE = re.compile(r"#?\b(\d{5})\b")
BOOK_RE = re.compile(
    r"احجز|حجز موعد|موعد جديد|موعد (فاضي|متاح)|اقرب موعد|اسجل موعد|"
    r"(ابي|ابغي|ابغا|ابغى|اريد|ودي|نبي|احتاج|ممكن|عايز|عاوز|عايزه|بدي) (موعد|ميعاد)"
)
NOT_BOOK_RE = re.compile(r"الغي|الغاء|اجل|تاجيل|عربون|تاخرت")
CANCEL_FLOW_RE = re.compile(r"^(الغاء|الغي|خلاص|لا شكرا|انسي|كنسل)")
GREETING_RE = re.compile(r"^(السلام عليكم|سلام|هلا|اهلا|مرحبا|هاي|hi|hello|صباح الخير|مساء الخير)( \S+)?$")
THANKS_RE = re.compile(r"^(شكرا|مشكور|يعطيك العافيه|thanks|تسلم|جزاك الله خير)")

SERVICES = [
    (r"ليزر", "ليزر إزالة الشعر"),
    (r"هيدرا", "هيدرافيشل"),
    (r"تنظيف", "تنظيف بشرة"),
    (r"تقشير", "تقشير كيميائي"),
    (r"حب الشباب|حبوب", "علاج حب الشباب"),
    (r"تصبغ|كلف", "علاج التصبغات"),
    (r"استشار|كشف", "استشارة"),
]
DAYS = r"اليوم|بكره|بكرا|غدا|بعد بكره|السبت|الاحد|الاثنين|الثلاثاء|الثلاثا|الاربعاء|الخميس|الجمعه|\d{1,2}/\d{1,2}"
TIME_RE = re.compile(r"\b(\d{1,2})(:\d{2})?\s*(الصبح|الظهر|العصر|المغرب|العشا|الليل|مساء|صباحا|م|ص)?\b|الصبح|العصر|المغرب|الليل|الظهر")

HANDOFF_MSG = "سؤالك يحتاج موظف من فريقنا. حوّلت محادثتك لهم وبيردون عليك هنا في أقرب وقت (أيام العمل من 10 الصبح إلى 10 المساء)."
MENU = "أقدر أجاوب أسئلتك عن الأسعار والخدمات والسياسات، وأحجز لك موعد، وأتابع حالة طلبك من المتجر."


@dataclass
class Reply:
    reply: str
    intent: str
    score: float | None = None
    faq_id: str | None = None
    tool: str | None = None
    handoff: bool = False


class Agent:
    def __init__(self, kb: KnowledgeBase, db: DB, threshold: float = 0.35, use_llm: bool = False,
                 retriever=None, gate=None, gate_min: float = 0.5,
                 router=None, router_zone: tuple[float, float, float] = (0.1, 0.3, 0.6)):
        """router: optional LLMRouter, asked only inside the uncertain zone
        router_zone = (min gate prob, min score, confident score)."""
        """retriever: anything with .search(text) -> Match (default: the TF-IDF KnowledgeBase).
        gate: optional OutOfScopeGate; messages with P(in scope) < gate_min are handed off."""
        self.kb, self.db, self.threshold, self.use_llm = kb, db, threshold, use_llm
        self.retriever, self.gate, self.gate_min = retriever or kb, gate, gate_min
        self.router, self.router_zone = router, router_zone

    # ---- public ----
    def handle(self, user_id: str, text: str, channel: str = "web") -> Reply:
        self.db.log(channel, user_id, "user", text)
        r = self._decide(user_id, text)
        self.db.log(channel, user_id, "bot", r.reply, r.intent, r.score)
        if r.handoff:
            self.db.add_handoff(user_id, r.intent, text)
        return r

    def classify(self, text: str) -> Reply:
        """Stateless decision for a single message (used by the eval)."""
        return self._decide("__eval__", text, stateless=True)

    # ---- internals ----
    def _decide(self, user_id: str, text: str, stateless: bool = False) -> Reply:
        t = normalize(text)
        state = {} if stateless else self.db.get_state(user_id)

        if state.get("flow") == "booking":
            if CANCEL_FLOW_RE.search(t):
                self.db.set_state(user_id, {})
                return Reply("تمام، لغيت الحجز. لو احتجت شي ثاني أنا موجود.", "booking_cancelled")
            if not HANDOFF_RE.search(t):
                return self._booking(user_id, t, text, state)
        if state.get("flow") == "order" and (m := ORDER_NUM_RE.search(t)):
            self.db.set_state(user_id, {})
            return self._order(m.group(1))

        if HANDOFF_RE.search(t):
            if not stateless:
                self.db.set_state(user_id, {})
            return Reply(HANDOFF_MSG, "handoff", handoff=True)

        num = ORDER_NUM_RE.search(t)
        if ORDER_KW_RE.search(t) or (num and len(t.split()) <= 2):
            if num:
                return self._order(num.group(1))
            if not stateless:
                self.db.set_state(user_id, {"flow": "order"})
            return Reply("أكيد، عطني رقم الطلب (5 أرقام) وأشيّك لك عليه.", "order_status", tool="order_status")

        if BOOK_RE.search(t) and not NOT_BOOK_RE.search(t):
            if stateless:
                return Reply("", "booking", tool="book_appointment")
            return self._booking(user_id, t, text, {"flow": "booking", "slots": {}}, first=True)

        if GREETING_RE.match(t):
            return Reply(f"هلا والله! معك مساعد {self.kb.business['name'].split(' (')[0]}. {MENU}", "greeting")
        if THANKS_RE.match(t):
            return Reply("العفو، في الخدمة دايمًا.", "thanks")

        emb = getattr(self.retriever, "emb", None)
        q = emb.encode_one(text) if emb is not None else None
        p = self.gate.p_in(text, q) if self.gate is not None else 1.0
        m = self.retriever.search(text, q) if q is not None else self.retriever.search(text)

        if self.router is not None:
            lo_p, lo_s, hi_s = self.router_zone
            clear_out = p < lo_p or m.score < lo_s
            clear_in = p >= self.gate_min and m.score >= hi_s
            if not clear_out and not clear_in:
                routed = self._llm_route(user_id, text, t, q, stateless)
                if routed is not None:
                    return routed

        if p < self.gate_min:
            if not stateless:
                self.db.set_state(user_id, {})
            return Reply(HANDOFF_MSG, "handoff_out_of_scope", score=p, handoff=True)
        if m.score < self.threshold:
            if not stateless:
                self.db.set_state(user_id, {})
            return Reply(HANDOFF_MSG, "handoff_low_confidence", score=m.score, faq_id=m.faq_id, handoff=True)
        answer = rephrase(text, m.answer) if self.use_llm else m.answer
        return Reply(answer, "faq", score=m.score, faq_id=m.faq_id)

    def _llm_route(self, user_id: str, text: str, t: str, q, stateless: bool) -> Reply | None:
        scores = self.retriever.scores(text, q)
        top = sorted(scores, key=scores.get, reverse=True)[:5]
        d = self.router.decide(text, [(fid, self.kb.faqs[fid]["question"]) for fid in top])
        if d.tool == "handoff" and str(d.args.get("reason", "")).startswith("llm_error"):
            return None  # model unreachable or rate-limited: fall back to the normal engine decision
        if d.tool == "answer_faq":
            fid = d.args["faq_id"]
            return Reply(self.kb.faqs[fid]["answer"], "faq", score=scores[fid], faq_id=fid, tool="llm")
        if d.tool == "book_appointment":
            if stateless:
                return Reply("", "booking", tool="book_appointment")
            return self._booking(user_id, t, text, {"flow": "booking", "slots": {}}, first=True)
        if d.tool == "order_status":
            oid = str(d.args.get("order_id") or "")
            if re.fullmatch(r"\d{5}", oid):
                return self._order(oid)
            if not stateless:
                self.db.set_state(user_id, {"flow": "order"})
            return Reply("أكيد، عطني رقم الطلب (5 أرقام) وأشيّك لك عليه.", "order_status", tool="order_status")
        if not stateless:
            self.db.set_state(user_id, {})
        return Reply(HANDOFF_MSG, "handoff_llm", handoff=True)

    def _order(self, order_id: str) -> Reply:
        res = tools.order_status(self.db, order_id)
        if not res["ok"]:
            return Reply(f"ما لقيت طلب برقم {order_id}. تأكد من الرقم، أو اكتب \"موظف\" وأحوّلك.", "order_status", tool="order_status")
        eta = f"، {res['eta']}" if res.get("eta") else ""
        return Reply(f"طلبك رقم {order_id}: {res['status']}{eta}.", "order_status", tool="order_status")

    def _booking(self, user_id: str, t: str, raw: str, state: dict, first: bool = False) -> Reply:
        slots = state.setdefault("slots", {})
        asking = state.get("asking")
        if asking == "name" and not first:
            slots["name"] = raw.strip()[:60]
        for pat, name in SERVICES:
            if "service" not in slots and re.search(pat, t):
                slots["service"] = name
        if "day" not in slots and (d := re.search(DAYS, t)):
            if d.group(0) == "الجمعه":
                self.db.set_state(user_id, {**state, "asking": "day"})
                return Reply("الجمعة إجازة للعيادة. أي يوم ثاني يناسبك من السبت للخميس؟", "booking", tool="book_appointment")
            slots["day"] = d.group(0)
        if "time" not in slots and (tm := TIME_RE.search(re.sub(r"\d{1,2}/\d{1,2}", "", t))):
            slots["time"] = tm.group(0).strip()

        for slot, question in [
            ("service", "حياك! أي خدمة تبي تحجز لها؟ (استشارة، تنظيف بشرة، هيدرافيشل، ليزر، تقشير)"),
            ("day", "أي يوم يناسبك؟ (السبت للخميس)"),
            ("time", "وأي ساعة تقريبًا؟ نشتغل من 10 الصبح إلى 10 المساء."),
            ("name", "آخر شي: الاسم اللي نسجل عليه الحجز؟"),
        ]:
            if slot not in slots:
                self.db.set_state(user_id, {**state, "flow": "booking", "slots": slots, "asking": slot})
                return Reply(question, "booking", tool="book_appointment")

        res = tools.book_appointment(self.db, user_id, **slots)
        self.db.set_state(user_id, {})
        return Reply(
            f"تم الحجز ✅ {slots['service']} يوم {slots['day']} الساعة {slots['time']} باسم {slots['name']}. "
            f"رقم الحجز {res['ref']}. تقدر تلغي أو تأجل مجانًا قبل الموعد بـ 24 ساعة.",
            "booking_confirmed",
            tool="book_appointment",
        )


def reply_dict(r: Reply) -> dict:
    return asdict(r)
