# Deploying for a client

Everything below is free except the server and Meta's per-message charges. Nothing here has been run against
a real Meta app or Chatwoot instance yet; the code paths are covered by tests with the network mocked.

## 1. Server
- Any VPS with **2 GB RAM** runs the hybrid engine (GATE-AraBert, about 600 MB in memory, CPU only).
- Add **+4 GB** if you also want the LLM router (Ollama + a 3B model). On 8 GB laptops it ran out of memory.
- `docker compose up -d` runs the API (port 8000) and n8n (port 5678).
- Put HTTPS in front (Caddy or nginx). Meta only calls HTTPS webhooks.

## 2. WhatsApp Cloud API
1. Create a Meta developer app, then add the WhatsApp product. This needs the client's (or your) Meta account.
2. **Testing:** the free test number can message up to 5 verified recipient numbers.
3. **Production:** the client's own number and business verification.
4. Webhook URL: `https://<server>/webhook`, verify token = `WHATSAPP_VERIFY_TOKEN`. Subscribe to `messages`.
5. Set `WHATSAPP_TOKEN`, `WHATSAPP_PHONE_NUMBER_ID`, and **`WHATSAPP_APP_SECRET`**. Without the secret, signatures aren't checked.
6. **Pricing:** Meta announced per-message charges for service messages from 1 Oct 2026. Check the current rate card before quoting a client.
7. **24-hour window:** after 24 h without a customer message, only approved templates can be sent (for example, appointment reminders).

## 3. Chatwoot (optional, Premium package)
1. Run Chatwoot (self-hosted docker or cloud). Add the client's WhatsApp Cloud API number as an inbox.
2. Settings → Bots → add an Agent Bot. Set its webhook to `https://<server>/chatwoot/bot` and attach it to the inbox.
3. Set `CHATWOOT_URL` and `CHATWOOT_BOT_TOKEN`.
4. **How it behaves:**
   - The bot answers "pending" conversations.
   - On handoff it adds a private note with the reason and sets the conversation to "open" for the agents.
   - It stays silent once a human owns the conversation.
5. With Chatwoot in front, point Meta's webhook at Chatwoot, not at `/webhook`.

## 4. Privacy (clinic data)
- `MASK_PII=1` (default) masks phone numbers and emails in stored messages.
- `RETENTION_DAYS=90` deletes logs older than 90 days on each start.
- `ADMIN_TOKEN`: without it, `/admin/*` is closed.
- Saudi clients: check PDPL obligations (consent, purpose, retention) with the client. This repo does not make anyone compliant by itself.

## 5. Swap in the client's data
- **FAQ:** `data/faq.json`. Add 2–4 variants per question, in the client's customers' words.
- **Orders:** replace `tools.order_status` with a call to Salla, Zid, Shopify or WooCommerce. Mock orders are in `app/db.py`.
- **Re-check:** run `python -m eval.run_eval`. Then write 50–100 real questions from the client's chat history into a new hidden set before go-live.
