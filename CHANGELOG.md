# Changelog

## v1.1.0 (13 Dec 2026)
- **Brand:** product named Raddad (ردّاد), with a logo.
- **Product page:** Arabic (RTL) landing page with a live chat demo, plus an owner dashboard that fills in from the demo.
- **Cloud LLM router:** any OpenAI-compatible API (Groq free tier by default) or local Ollama. Picks a tool only for uncertain messages and never writes the reply. Falls back to the engine's own decision if the API fails. Hidden set 88/100, confident wrong answers 6 (see `eval/results.md`).
- **Live demo on Vercel:** slim bundle (`deploy/vercel/`) exposing only the page and `/chat`.

## v1.0.0 (12 Dec 2026)
- **Production basics:**
  - Meta webhook signature check.
  - Duplicate-delivery protection.
  - Admin endpoints behind `ADMIN_TOKEN`.
  - Phone and email masking in logs.
  - `RETENTION_DAYS` purge.
  - `/health` endpoint.
- **Chatwoot agent-bot integration** (`/chatwoot/bot`): replies while pending, hands off to the human queue with a private note.
- **n8n v1 workflow** that calls the engine API, so both flavours share one engine and one set of numbers.
- **Voice notes:**
  - WhatsApp audio is transcribed with faster-whisper, run locally.
  - New `/voice` demo endpoint.
- **LLM router** (tool calling via Ollama): built and unit-tested, **disabled by default pending hosted evaluation**.
- **Deployment guide:** `docs/deploy.md`.

## v0.3 (12 Dec 2026)
- Hybrid retrieval (GATE-AraBert + TF-IDF) and an out-of-scope gate trained on MASSIVE ar-SA train.
- Hidden set: 78 → 77 accuracy. Confident wrong answers 16 → 11. MASSIVE out-of-scope handled 76 → 98.

## v0.2 (11 Dec 2026)
- Evaluation sets: dev (200), hidden (100, errors never printed), MASSIVE ar-SA out-of-scope (100).
- CI gate on dev accuracy.

## v0.1 (11 Dec 2026)
- FAQ answers (30), booking and order-status tools, human handoff, SQLite log, web chat, n8n standalone workflow.
