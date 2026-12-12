"""SQLite storage: conversation log, bookings, mock orders, handoffs, per-user state."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

from .security import mask_pii

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,              -- 'user' | 'bot'
    text TEXT NOT NULL,
    intent TEXT,
    score REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bookings (
    ref TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    name TEXT, service TEXT, day TEXT, time TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    eta TEXT
);
CREATE TABLE IF NOT EXISTS handoffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    last_message TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    user_id TEXT PRIMARY KEY,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processed (   -- webhook idempotency: Meta retries deliveries
    message_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
"""

MOCK_ORDERS = [
    ("10045", "تم الشحن", "يوصل خلال يومين"),
    ("10046", "قيد التجهيز", "يُشحن خلال 24 ساعة"),
    ("10047", "تم التوصيل", None),
    ("10048", "ملغي", None),
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class DB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.executemany("INSERT OR IGNORE INTO orders VALUES (?,?,?)", MOCK_ORDERS)
        self.conn.commit()

    def log(self, channel, user_id, role, text, intent=None, score=None):
        self.conn.execute(
            "INSERT INTO messages (channel,user_id,role,text,intent,score,created_at) VALUES (?,?,?,?,?,?,?)",
            (channel, user_id, role, mask_pii(text), intent, score, now()),
        )
        self.conn.commit()

    def first_time(self, message_id: str) -> bool:
        """True the first time a WhatsApp message id is seen; False on Meta's retries."""
        cur = self.conn.execute("INSERT OR IGNORE INTO processed VALUES (?,?)", (message_id, now()))
        self.conn.commit()
        return cur.rowcount == 1

    def purge(self, days: int) -> int:
        """Delete conversation logs older than `days` (data-retention policy)."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds")
        n = self.conn.execute("DELETE FROM messages WHERE created_at < ?", (cutoff,)).rowcount
        self.conn.execute("DELETE FROM processed WHERE created_at < ?", (cutoff,))
        self.conn.commit()
        return n

    def get_state(self, user_id) -> dict:
        row = self.conn.execute("SELECT data FROM state WHERE user_id=?", (user_id,)).fetchone()
        return json.loads(row["data"]) if row else {}

    def set_state(self, user_id, data: dict):
        self.conn.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (user_id, json.dumps(data, ensure_ascii=False)))
        self.conn.commit()

    def get_order(self, order_id):
        row = self.conn.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
        return dict(row) if row else None

    def add_booking(self, ref, user_id, name, service, day, time):
        self.conn.execute("INSERT INTO bookings VALUES (?,?,?,?,?,?,?)", (ref, user_id, name, service, day, time, now()))
        self.conn.commit()

    def add_handoff(self, user_id, reason, last_message):
        self.conn.execute(
            "INSERT INTO handoffs (user_id,reason,last_message,created_at) VALUES (?,?,?,?)",
            (user_id, reason, mask_pii(last_message or ""), now()),
        )
        self.conn.commit()

    def rows(self, table: str, limit: int = 100):
        assert table in {"messages", "bookings", "handoffs", "orders"}
        return [dict(r) for r in self.conn.execute(f"SELECT * FROM {table} ORDER BY rowid DESC LIMIT ?", (limit,))]
