"""The two tools the assistant can call. Schemas follow the OpenAI/Ollama
function-calling format so the same definitions can be handed to an LLM."""
import secrets

from .db import DB

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "book_appointment",
            "description": "Book a clinic appointment once name, service, day and time are known.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "service": {"type": "string"},
                    "day": {"type": "string"},
                    "time": {"type": "string"},
                },
                "required": ["name", "service", "day", "time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "order_status",
            "description": "Look up an online-shop order by its number.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    },
]


def book_appointment(db: DB, user_id: str, name: str, service: str, day: str, time: str) -> dict:
    ref = "BK-" + secrets.token_hex(3).upper()
    db.add_booking(ref, user_id, name, service, day, time)
    return {"ok": True, "ref": ref}


def order_status(db: DB, order_id: str) -> dict:
    order = db.get_order(order_id)
    return {"ok": True, **order} if order else {"ok": False, "order_id": order_id}
