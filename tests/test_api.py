import hashlib
import hmac
import json
import os

os.environ["DB_PATH"] = ":memory:"
os.environ["ENGINE"] = "tfidf"  # fast; the hybrid engine is covered by eval in CI
os.environ["WHATSAPP_VERIFY_TOKEN"] = "test-verify"
os.environ["ADMIN_TOKEN"] = "test-admin"
os.environ.pop("WHATSAPP_APP_SECRET", None)

from fastapi.testclient import TestClient  # noqa: E402

from app import main  # noqa: E402

client = TestClient(main.app)
ADMIN = {"X-Admin-Token": "test-admin"}


def wa(msg_id, sender, **content):
    return {"entry": [{"changes": [{"value": {"messages": [{"id": msg_id, "from": sender, **content}]}}]}]}


def test_chat_endpoint():
    j = client.post("/chat", json={"user_id": "t1", "text": "كم رسوم الشحن"}).json()
    assert j["reply"] and "intent" in j


def test_health():
    assert client.get("/health").json()["ok"]


def test_webhook_verify():
    q = {"hub.mode": "subscribe", "hub.verify_token": "test-verify", "hub.challenge": "42"}
    assert client.get("/webhook", params=q).text == "42"
    q["hub.verify_token"] = "wrong"
    assert client.get("/webhook", params=q).status_code == 403


def test_webhook_incoming_message_is_handled_and_logged(monkeypatch):
    sent = []
    monkeypatch.setattr(main, "send_text", lambda to, body: sent.append((to, body)) or True)
    payload = wa("wamid.1", "966500000000", type="text", text={"body": "وين طلبي 10047"})
    assert client.post("/webhook", json=payload).json() == {"ok": True}
    assert sent and "تم التوصيل" in sent[0][1]
    assert any(m["channel"] == "whatsapp" for m in client.get("/admin/messages", headers=ADMIN).json())


def test_duplicate_delivery_is_answered_once(monkeypatch):
    sent = []
    monkeypatch.setattr(main, "send_text", lambda to, body: sent.append(body) or True)
    payload = wa("wamid.dup", "966500000001", type="text", text={"body": "كم رسوم الشحن"})
    client.post("/webhook", json=payload)
    client.post("/webhook", json=payload)
    assert len(sent) == 1


def test_webhook_voice_note_is_transcribed_and_answered(monkeypatch):
    sent = []
    monkeypatch.setattr(main, "send_text", lambda to, body: sent.append(body) or True)
    monkeypatch.setattr(main, "download_media", lambda mid: b"fake-ogg")
    monkeypatch.setattr(main, "transcribe", lambda audio: "وين طلبي 10045")
    client.post("/webhook", json=wa("wamid.v1", "966511111111", type="audio", audio={"id": "M1"}))
    assert sent and "تم الشحن" in sent[0]


def test_signature_is_enforced_when_app_secret_set(monkeypatch):
    monkeypatch.setenv("WHATSAPP_APP_SECRET", "s3cret")
    monkeypatch.setattr(main, "send_text", lambda to, body: True)
    body = json.dumps(wa("wamid.sig", "966522222222", type="text", text={"body": "هلا"})).encode()
    assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": "sha256=bad"}).status_code == 401
    good = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert client.post("/webhook", content=body, headers={"X-Hub-Signature-256": good}).status_code == 200


def test_admin_requires_token():
    assert client.get("/admin/messages").status_code == 401
    assert client.get("/admin/messages", headers={"X-Admin-Token": "nope"}).status_code == 401
    assert client.get("/admin/messages", headers=ADMIN).status_code == 200


def test_phone_numbers_are_masked_in_logs(monkeypatch):
    monkeypatch.setattr(main, "send_text", lambda to, body: True)
    client.post("/chat", json={"user_id": "t9", "text": "رقمي 0551234567 وايميلي a@b.com"})
    logged = [m["text"] for m in client.get("/admin/messages", headers=ADMIN).json() if m["user_id"] == "t9"]
    assert any("[phone:67]" in t and "[email]" in t for t in logged)
    assert not any("0551234567" in t for t in logged)


def test_chatwoot_bot_replies_and_hands_off(monkeypatch):
    calls = []
    monkeypatch.setattr(main.chatwoot, "reply", lambda a, c, t, private=False: calls.append(("reply", t)))
    monkeypatch.setattr(main.chatwoot, "hand_to_human", lambda a, c, reason: calls.append(("handoff", reason)))
    ev = {"event": "message_created", "message_type": "incoming", "content": "ابي اكلم موظف",
          "conversation": {"id": 7, "status": "pending"}, "account": {"id": 1}, "sender": {"id": 42}}
    client.post("/chatwoot/bot", json=ev)
    assert ("handoff", "handoff") in calls
    calls.clear()
    ev["conversation"]["status"] = "open"  # a human owns it now: bot stays silent
    assert client.post("/chatwoot/bot", json=ev).json()["skipped"] and calls == []


def test_index_serves_product_page():
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert 'dir="rtl"' in r.text and "/chat" in r.text


def test_static_logo():
    assert client.get("/static/logo.svg").status_code == 200
