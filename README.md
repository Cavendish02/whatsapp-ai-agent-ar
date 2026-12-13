<p align="center">
  <img src="docs/logo.svg" width="96" alt="Raddad logo">
</p>

<h1 align="center">Raddad · ردّاد</h1>

<p align="center">
  <b>An Arabic WhatsApp assistant for clinics and online stores.</b><br>
  Answers from the business's own FAQ, books appointments, tracks orders, understands voice notes,<br>
  and hands the conversation to staff when it isn't sure.
</p>

<p align="center">
  <a href="https://github.com/Cavendish02/whatsapp-ai-agent-ar/actions/workflows/ci.yml"><img src="https://github.com/Cavendish02/whatsapp-ai-agent-ar/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-0E3B3A" alt="Python 3.12">
  <img src="https://img.shields.io/badge/FastAPI-n8n-0E3B3A" alt="FastAPI and n8n">
  <img src="https://img.shields.io/badge/Arabic-RTL-F2B544" alt="Arabic RTL">
  <img src="https://img.shields.io/badge/license-MIT-0E3B3A" alt="MIT license">
</p>

<p align="center">
  <a href="https://raddad-gamma.vercel.app"><b>Live demo</b></a> · <a href="#run-it">Run it</a> · <a href="#results">Results</a> · <a href="#how-it-works">How it works</a> · <a href="eval/results.md">Full evaluation</a>
</p>

| Desktop | Mobile |
| --- | --- |
| ![Product page with live chat demo](docs/screenshot-desktop.jpg) | ![Live chat demo on a phone](docs/screenshot-mobile.jpg) |

![Owner dashboard that fills in live from the demo chat](docs/screenshot-dashboard.jpg)

<!-- Demo video: record with docs/demo-script.md and add docs/demo.gif here -->

The demo business, «عيادة لمسة», is **fictional** (a skincare clinic with an online shop, 30 FAQs, made-up prices).

## Results
Three test sets, 400 Arabic messages in total. Every number, source and error count is in [eval/results.md](eval/results.md).

| Metric | v0.1 (TF-IDF) | v1.0 (hybrid + gate) | **v1.1 (TF-IDF + cloud LLM router), live demo** |
| --- | --- | --- | --- |
| **Hidden set** (100 questions, never tuned on) | 78 / 100 | 77 / 100 | **88 / 100** |
| **Confident wrong answers** (hidden) | 16 | 11 | **6** |
| Out-of-scope messages (Amazon MASSIVE ar-SA test) handed to a human | 76 / 100 | **98 / 100** | 94 / 100 |
| Dev set (200, tuning allowed) | 158 / 200 | 160 / 200 | **175 / 200** |
| Latency per message | <1 ms | ~15 ms (laptop CPU) | <1 ms, or one API call (~1 s) for uncertain messages |
| Cost per message | $0 | $0 (runs locally) | $0 on Groq's free tier |

v1.0 was **more careful** rather than more accurate. v1.1 adds a cloud model (`openai/gpt-oss-120b` on Groq) that only picks a tool for messages the fast engine is unsure about: hidden accuracy 77 → **88**, confident wrong answers 11 → **6**. The reply text still always comes from the FAQ or a tool. The router prompt and zone were not tuned; hidden and MASSIVE test were run once.

## How it works
```
WhatsApp Cloud API ─▶ /webhook (signature check, de-dup) ─┐
Chatwoot inbox ─────▶ /chatwoot/bot (agent bot) ──────────┤
Web demo / n8n ─────▶ /chat ──────────────────────────────┤
Voice note ─▶ faster-whisper (local) ─────────────────────┤
                                                          ▼
   1 open flow? (booking / waiting for an order number)
   2 human / complaint / symptom after treatment ───────────▶ handoff
   3 order intent ─▶ order_status tool
   4 booking intent ─▶ slot filling ─▶ book_appointment tool
   5 out-of-scope gate (GATE-AraBert + logistic regression) ─▶ handoff
   6 FAQ: 0.7·embedding + 0.3·TF-IDF ─ score < 0.45 ─────────▶ handoff
                                                          ▼
   SQLite: messages (phones/emails masked), bookings, handoffs · Chatwoot: human queue
```

## Engineering highlights
- **Evaluation discipline.** Dev set (200) for tuning, a **hidden set (100) whose errors are never printed**, and 100 real out-of-scope utterances from Amazon MASSIVE ar-SA. CI fails if dev accuracy regresses.
- **Arabic NLP.** Dialect-aware normalization (Gulf, Egyptian, Levantine, MSA), hybrid retrieval with an Arabic sentence-embedding model, and an "is this about the business?" gate trained on MASSIVE train.
- **Answers are always the client's own text.** No model writes prices or policies, so nothing is invented.
- **Tool calling with a cloud LLM.** Booking (slot filling) and order status as tools. For messages the fast engine is unsure about, an LLM router (Groq, any OpenAI-compatible API, or local Ollama) picks one tool and **never writes the reply**. If the model is down or rate-limited, the engine falls back to its own decision.
- **Human handoff.** Complaints, symptoms and low-confidence messages go to staff. With **Chatwoot** the conversation moves to the agents' queue with full history and the bot stays silent.
- **n8n.** `n8n/whatsapp-assistant-api.workflow.json` calls this engine; `n8n/whatsapp-assistant.workflow.json` is a standalone version with the logic in one Code node.
- **Security and privacy.** Meta signature check, duplicate-delivery protection, admin endpoints behind `ADMIN_TOKEN`, phone/email masking in logs, `RETENTION_DAYS` purge, CI with **gitleaks**.
- **Product demo.** A static Arabic (RTL) product page served by FastAPI at `/`: a live chat wired to `/chat`, and an owner dashboard (conversations, bookings, staff queue) that fills in from the demo as you chat.

## Lessons learned
- **Never tune on the test set.** v0.1 scored 86/100 on the questions it was tuned on and 78 on fresh ones. That gap is why the hidden set exists.
- **Better retrieval ≠ higher accuracy.** Embeddings didn't raise hidden accuracy (78 → 77) but cut the costly mistakes: confident wrong answers 16 → 11, out-of-scope handling 76 → 98.

## Run it
```bash
python -m venv .venv && .venv/Scripts/activate        # Mac/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app.main:app                  # product page + live demo at http://localhost:8000
pytest                                # tests
python -m eval.run_eval               # dev / hidden / MASSIVE tables
```
`ENGINE=tfidf` starts instantly with no model download. The default `ENGINE=hybrid` downloads GATE-AraBert (~540 MB) and MASSIVE train (~1 MB) on first start.
**Deploy the public demo to Vercel:** `sh deploy/vercel/build.sh --prod` bundles only the page and `/chat` (no webhooks, admin or voice routes). It runs the light TF-IDF engine plus the cloud LLM router; set `GROQ_API_KEY` (sensitive), `USE_LLM_ROUTER=1` and `LLM_MODEL` as Vercel env vars. The live demo therefore runs a lighter engine than the hybrid one in the Results table.
Or run `docker compose up` for the API and n8n. Deployment, WhatsApp test number and Chatwoot setup: [docs/deploy.md](docs/deploy.md).

## Author
Built end to end by Mohammed Abdullah: engine, tools, evaluation sets and method, tests, n8n workflows, integrations and product page.
[LinkedIn](#) · [Portfolio](#) <!-- add links -->

License: MIT. MASSIVE samples © Amazon, CC BY 4.0.
