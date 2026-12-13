"""Week-4: LLM tool calling, used only when the fast engine is unsure.

The model sees the customer message and the top-5 FAQ candidates (ids + questions,
never invents answers) and must call exactly one tool:
  answer_faq(faq_id)        - one candidate answers the message
  book_appointment()        - customer wants an appointment
  order_status(order_id)    - customer asks about an order
  handoff(reason)           - anything else
The reply text always comes from our FAQ file or our tools, never from the model.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

from . import llm

SYSTEM = """أنت موجّه رسائل لمساعد عيادة عناية بالبشرة ومتجرها الإلكتروني.
مهمتك تختار أداة وحدة بس، وما تكتب رد للعميل.
- answer_faq: فقط إذا وحدة من الأسئلة المرشحة تجاوب رسالة العميل مباشرة.
- book_appointment: إذا العميل يبي يحجز أو يسأل عن موعد متاح.
- order_status: إذا يسأل عن طلب اشتراه من المتجر أو شحنة.
- handoff: إذا الخدمة مو موجودة عندنا، أو شكوى، أو أعراض بعد علاج، أو ما في سؤال مرشح يجاوبه.
إذا شكّيت، اختر handoff."""


def _tools(candidate_ids: list[str]) -> list[dict]:
    fn = lambda name, desc, props, req: {  # noqa: E731
        "type": "function",
        "function": {"name": name, "description": desc,
                     "parameters": {"type": "object", "properties": props, "required": req}},
    }
    return [
        fn("answer_faq", "Answer with one of the candidate FAQ entries.",
           {"faq_id": {"type": "string", "enum": candidate_ids}}, ["faq_id"]),
        fn("book_appointment", "Start booking an appointment.", {}, []),
        fn("order_status", "Look up an order.", {"order_id": {"type": "string"}}, []),
        fn("handoff", "Pass the conversation to a human.", {"reason": {"type": "string"}}, ["reason"]),
    ]


@dataclass
class Decision:
    tool: str
    args: dict
    raw: str = ""


class LLMRouter:
    def __init__(self, timeout: float = 30):
        self.timeout = timeout
        self.model = llm.model_name()
        self._memo: dict[tuple, Decision] = {}

    def decide(self, text: str, candidates: list[tuple[str, str]]) -> Decision:
        """candidates: [(faq_id, question)] best first."""
        key = (text, tuple(c[0] for c in candidates))
        if key in self._memo:
            return self._memo[key]
        listing = "\n".join(f"- {fid}: {q}" for fid, q in candidates)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"الأسئلة المرشحة:\n{listing}\n\nرسالة العميل: {text}"},
        ]
        try:
            out = llm.chat(messages, tools=_tools([c[0] for c in candidates]), timeout=self.timeout)
            if out["tool_calls"]:
                f = out["tool_calls"][0]
                args = f["arguments"]
                if isinstance(args, str):
                    args = json.loads(args or "{}")
                d = Decision(f["name"], args, json.dumps(f, ensure_ascii=False))
            else:
                d = Decision("handoff", {"reason": "no_tool_call"}, out["content"])
        except Exception as e:  # LLM down or bad output -> safe default
            d = Decision("handoff", {"reason": f"llm_error: {type(e).__name__}"})
        if d.tool == "answer_faq" and d.args.get("faq_id") not in {c[0] for c in candidates}:
            d = Decision("handoff", {"reason": "invalid_faq_id"}, d.raw)
        self._memo[key] = d
        return d
