# Eval results

Run: `python -m eval.run_eval` (all sets) · `--set dev --show-errors` for the error list.

## Test sets (week 2, 11 Dec 2026)

| Set | Size | Source | Rule |
| --- | --- | --- | --- |
| **dev** | 200 | v0.1's 100 questions + 100 new ones, all written by me (Gulf, Egyptian, Levantine, MSA, some English) | I may read its errors and tune on it |
| **hidden** | 100 | Written by me at the same time as the 100 new dev questions, same mix | Only the score is ever printed. Its errors are never shown, so it can't be tuned on |
| **massive** | 100 | Out-of-scope utterances (weather, music, alarms, email, cooking, transport…) sampled with a fixed seed (42) from [Amazon MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) ar-SA **test** split, CC BY 4.0. IDs kept in each row | Every one should go to a human, not get an FAQ answer |

Category mix in dev and hidden: 55% FAQ, 15% booking, 10% order, 20% must-hand-off.

## Baseline: v0.1 engine, threshold 0.35, no changes since the sets were written

| Set | FAQ | Booking | Order | Handoff | All | Confident wrong answers |
| --- | --- | --- | --- | --- | --- | --- |
| dev | 91/115 | 28/30 | 17/20 | 22/35 | **158/200 (79%)** | 35 |
| hidden | 43/55 | 15/15 | 8/10 | 12/20 | **78/100 (78%)** | 16 |
| massive (out of scope) | – | – | – | 76/100 | **76/100 (76%)** | 24 |

**What this shows:**
- **v0.1's 86/100 was optimistic.** On fresh questions it scores 78–79%, which is close to its untuned first run (78). Tuning on the test set inflated the number by about 8 points.
- **Booking and order routing hold up** (28/30 and 15/15 booking, 8–17 of 10–20 order).
- **The weak spot is knowing when not to answer.** About 1 in 4 out-of-scope messages from real MASSIVE users gets a confident FAQ answer, and 16 of 100 hidden questions get a confident wrong answer. This is the target for week 3 (hybrid retrieval + an "is this answerable?" check).

CI fails if dev accuracy drops below 78%.

## Week 3: hybrid retrieval + out-of-scope gate (12 Dec 2026)

**What changed:** FAQ score = 0.7 × embedding cosine + 0.3 × TF-IDF. A logistic-regression gate, trained on the
FAQ texts vs. 3,000 MASSIVE ar-SA **train** utterances, hands off anything it rates under 30% likely to be about the business.

**How it was chosen** (`python -m eval.compare`): 4 embedding models × 5 weights × 9 thresholds × 4 gate levels, scored
only on dev (200) + 200 out-of-scope utterances from MASSIVE **validation**. Hidden and MASSIVE test were not used.

| Model (CPU) | License | Best tuning score (of 400) | Dev confident wrong | ms / query |
| --- | --- | --- | --- | --- |
| **Omartificial-Intelligence-Space/GATE-AraBert-v1** (Arabic) | Apache-2.0 | **355** | 22 | 14.8 |
| intfloat/multilingual-e5-base | MIT | 345 | 28 | 39.5 |
| paraphrase-multilingual-MiniLM-L12-v2 | Apache-2.0 | 344 | 23 | 10.5 |
| intfloat/multilingual-e5-small | MIT | 342 | 23 | 6.0 |
| TF-IDF only (v0.1), for reference | – | 318 | 35 | – |

**Final scores, hidden + MASSIVE test run once after choosing:**

| Set | Engine | FAQ | Booking | Order | Handoff | All | Confident wrong |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | v0.1 TF-IDF | 91/115 | 28/30 | 17/20 | 22/35 | 158/200 (79%) | 35 |
| dev | **hybrid** | 85/115 | 28/30 | 17/20 | 30/35 | 160/200 (80%) | **22** |
| hidden | v0.1 TF-IDF | 43/55 | 15/15 | 8/10 | 12/20 | 78/100 | 16 |
| hidden | **hybrid** | 39/55 | 15/15 | 8/10 | 15/20 | **77/100** | **11** |
| massive test (out of scope) | v0.1 TF-IDF | – | – | – | 76/100 | 76/100 | 24 |
| massive test (out of scope) | **hybrid** | – | – | – | 98/100 | **98/100** | **2** |

**Honest reading:**
- **Overall accuracy did not improve** (hidden 78 → 77). The new engine is more careful: it answers 4 fewer FAQ questions correctly on hidden and hands them to staff instead.
- **What did improve is the costly mistake:** confident wrong answers went 16 → 11 on hidden, and out-of-scope messages handled correctly went 76 → 98 of 100. For a clinic, "let me pass you to staff" is cheaper than a wrong answer.
- Week 4 (LLM tool calling + rewording) should go after the FAQ questions the hybrid now hands off unnecessarily.
- Not tried: BGE-M3 (2.2 GB) and a cross-encoder reranker. That's next if a client's FAQ is larger.

## v1.1: cloud LLM router (13 Dec 2026)

`app/llm_router.py` asks a model to pick one tool (answer_faq / book / order / handoff) only for messages in the
uncertain zone (FAQ score between 0.3 and 0.6). It never writes the reply: answers still come from `data/faq.json`
or a tool, and an FAQ id the model invents becomes a handoff.

Model: `openai/gpt-oss-120b` on Groq's free tier (OpenAI-compatible API, temperature 0). Engine: TF-IDF (v0.1)
+ router, which is also what the live demo runs. **Nothing was tuned:** the router prompt and zone are the week-4
defaults, and each set was run once. Rate-limited calls are retried; a call that still fails falls back to the engine's own decision.

| Set | Engine | FAQ | Booking | Order | Handoff | All | Confident wrong |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | TF-IDF + router | | | | | **175/200 (88%)** | 16 |
| hidden | TF-IDF + router | | | | | **88/100** | **6** |
| massive test (out of scope) | TF-IDF + router | – | – | – | 94/100 | **94/100** | 6 |

**Reading:** the router fixes most of what the fast engine was unsure about (hidden 78 → 88 against the same
TF-IDF engine alone) and halves confident wrong answers (16 → 6). It hands slightly fewer off-topic messages to
staff than the hybrid gate (94 vs 98). Not tried yet: router on top of the hybrid engine.

## History

| Date | Engine | Set | Score | Note |
| --- | --- | --- | --- | --- |
| 11 Dec | v0.1 first run, threshold 0.45 | original 100 (now part of dev) | 78/100 | before any tuning |
| 11 Dec | v0.1 tuned, threshold 0.35 | original 100 | 86/100 | tuned on the same questions: optimistic |
| 11 Dec | v0.1 tuned | dev 200 / hidden 100 / massive 100 | 79% / 78% / 76% | week-2 baseline, above |
| 12 Dec | hybrid (GATE-AraBert, w 0.7, gate 0.3) | dev / hidden / massive test | 80% / 77% / 98% | confident wrong on hidden 16 → 11 |
| 13 Dec | TF-IDF + cloud LLM router (gpt-oss-120b, Groq) | dev / hidden / massive test | 88% / 88% / 94% | confident wrong on hidden 6 |
| 11 Dec | n8n Code-node logic (run in Node, not inside n8n) | original 100 | 81/100 | |

## Not done yet
- **ArBanking77** (Arabic dialect intents) as an extra robustness set; available on request from SinaLab.
- The n8n logic has not been re-run on the new sets.
