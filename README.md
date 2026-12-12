# Arabic WhatsApp AI assistant (n8n + FastAPI)
Answers customers in Arabic from your FAQ, books appointments, checks order status, takes voice notes, and hands off to a human (or a Chatwoot inbox) when unsure. Built for clinics and online stores.

![demo](docs/demo.gif) <!-- TODO: record with docs/demo-script.md -->

The demo business is a **fictional** skincare clinic with an online shop (30 FAQs, made-up prices).

## Results
Three test sets. Every number, source and error is in [eval/results.md](eval/results.md).

| Metric | v0.1 (TF-IDF) | **v1.0 (hybrid + gate)** |
| --- | --- | --- |
| **Hidden set** (100 questions, never tuned on) | 78 / 100 | **77 / 100** |
| **Confident wrong answers** (hidden) | 16 | **11** |
| Out-of-scope messages (Amazon MASSIVE ar-SA test) handed to a human | 76 / 100 | **98 / 100** |
| Booking requests routed to the booking tool (hidden) | 15 / 15 | 15 / 15 |
| Latency per message (laptop CPU) | <1 ms | ~15 ms |
| Cost per message | $0 | $0 (runs locally, no API) |

v1.0 is not more accurate overall; it is **more careful**. It makes fewer wrong answers and hands almost every off-topic message to staff. Model and settings were chosen on dev + MASSIVE validation only.

## How it works
```
WhatsApp Cloud API ─▶ /webhook (signature check, de-dup) ─┐
Chatwoot inbox ─────▶ /chatwoot/bot (agent bot) ──────────┤
Web chat / n8n ─────▶ /chat ──────────────────────────────┤
Voice note ─▶ faster-whisper (local) ─────────────────────┤
                                                          ▼
   1 open flow? (booking / waiting for an order number)
   2 human / complaint / symptom after treatment ───────────▶ handoff
   3 order intent ─▶ order_status tool
   4 booking intent ─▶ slot filling ─▶ book_appointment tool
   5 out-of-scope gate (GATE-AraBert + logistic regression) ─▶ handoff
   6 FAQ: 0.7·embedding + 0.3·TF-IDF ─ score < 0.45 ─────────▶ handoff
   (optional) LLM router for the uncertain zone: picks a tool, never writes the reply
                                                          ▼
   SQLite: messages (phones/emails masked), bookings, handoffs · Chatwoot: human queue
```
- **Answers are always the client's own text.** No model writes prices or policies, so nothing is invented.
- **Handoff:** the conversation goes to a human. With Chatwoot it moves to the agents' queue with full history, and the bot stays silent after that.
- **Production basics:** Meta signature check (`WHATSAPP_APP_SECRET`), duplicate-delivery protection, admin endpoints behind `ADMIN_TOKEN`, phone/email masking in logs, `RETENTION_DAYS` purge.
- **Two flavours of n8n:**
  - `n8n/whatsapp-assistant-api.workflow.json` (v1): n8n handles WhatsApp and staff alerts, and calls this engine.
  - `n8n/whatsapp-assistant.workflow.json` (v0.1): standalone, logic in one Code node, edit FAQ from a URL.

## What didn't work
- **Tuning on the test set.** v0.1 reported 86/100; on fresh questions it was 78. Since then there's a hidden set whose errors are never printed.
- **Embeddings alone didn't raise accuracy** (hidden 78 → 77). They cut confident wrong answers (16 → 11) and fixed out-of-scope handling (76 → 98), but they also hand off 4 FAQ questions the old engine answered.
- **A local LLM on an 8 GB laptop.** Qwen2.5-3B via Ollama took 13–28 s per decision on CPU and ran out of memory next to the embedding model. The LLM router is built and unit-tested but **off by default and unmeasured**. It needs a VPS or a client-chosen API.
- **Squashing repeated letters** ("هلاااا" → "هلا") also squashed order numbers (99999 → 9). A test caught it.

## Run it
```bash
python -m venv .venv && .venv/Scripts/activate        # Mac/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app                  # web chat at http://localhost:8000
pytest                                # 31 tests
python -m eval.run_eval               # dev / hidden / MASSIVE tables
```
`ENGINE=tfidf` starts instantly with no model download. Default `ENGINE=hybrid` downloads GATE-AraBert (~540 MB) and MASSIVE train (~1 MB) on first start.
Or run `docker compose up` for the API and n8n. Deployment, WhatsApp test number and Chatwoot setup are in [docs/deploy.md](docs/deploy.md).

## My role
Built alone: engine, tools, evaluation sets and method, tests, n8n workflows, web chat, integrations.

## Author
Mohammed Abdullah · [LinkedIn](...) · [Portfolio](...)

License: MIT. MASSIVE samples © Amazon, CC BY 4.0.
