"""Evaluate the assistant on the test sets and print markdown tables.

Sets:
  dev      questions.jsonl + dev_extra.jsonl (200, written by the author; errors may be inspected and tuned on)
  hidden   hidden.jsonl (100, written by the author; ONLY the score is ever printed, never the errors)
  massive  massive_oos.jsonl (100 out-of-scope utterances from Amazon MASSIVE ar-SA test, CC BY 4.0)

Usage:
  python -m eval.run_eval                       # all sets, summary
  python -m eval.run_eval --set dev --show-errors
  python -m eval.run_eval --min-dev 0.80        # CI gate: exit 1 if dev accuracy drops below

Each question is judged on the assistant's first decision:
  faq:<id> exact FAQ entry · booking -> booking tool · order -> order tool · handoff -> handed to a human
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from app.agent import Agent
from app.db import DB
from app.kb import KnowledgeBase

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
SETS = {
    "dev": ["questions.jsonl", "dev_extra.jsonl"],
    "hidden": ["hidden.jsonl"],
    "massive": ["massive_oos.jsonl"],
}
CATS = ["faq", "booking", "order", "handoff"]


def load(name):
    rows = []
    for f in SETS[name]:
        rows += [json.loads(l) for l in (EVAL / f).read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


def judge(expected, r):
    if expected.startswith("faq:"):
        return r.intent == "faq" and r.faq_id == expected[4:]
    return {"booking": r.tool == "book_appointment", "order": r.tool == "order_status", "handoff": r.handoff}[expected]


def evaluate(agent, rows):
    per, errors, confident_wrong, preds = defaultdict(lambda: [0, 0]), [], 0, []
    for i, row in enumerate(rows):
        r = agent.classify(row["q"])
        cat = row["expected"].split(":")[0]
        ok = judge(row["expected"], r)
        per[cat][0] += ok
        per[cat][1] += 1
        if not ok:
            if not r.handoff:
                confident_wrong += 1
            got = f"{r.intent}:{r.faq_id}" if r.intent in ("faq", "handoff_low_confidence") else r.intent
            errors.append((row["q"], row["expected"], got, r.score))
        # the label the gate compares: the expected one when the judge accepts, else what the agent did
        pred = row["expected"] if ok else (f"{r.intent}:{r.faq_id}" if r.intent == "faq" else
                                           "handoff" if r.handoff else r.tool or r.intent)
        preds.append({"id": row.get("id", i), "slices": {"category": cat}, "expected": row["expected"],
                      "predicted": pred, "confident_wrong": int(not ok and not r.handoff)})
    correct = sum(v[0] for v in per.values())
    return {"per": per, "correct": correct, "total": len(rows), "confident_wrong": confident_wrong, "errors": errors,
            "preds": preds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=[*SETS, "all"], default="all")
    ap.add_argument("--engine", choices=["hybrid", "tfidf"], default="hybrid")
    ap.add_argument("--threshold", type=float, default=0.35, help="tfidf engine only")
    ap.add_argument("--show-errors", action="store_true")
    ap.add_argument("--min-dev", type=float, default=None)
    ap.add_argument("--predictions", type=Path, default=None,
                    help="write per-row predictions JSONL for arabic-eval-gate (never includes the hidden set)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if a.engine == "tfidf":
        from app.engine import _router

        agent = Agent(KnowledgeBase(ROOT / "data" / "faq.json"), DB(":memory:"), threshold=a.threshold,
                      router=_router())
    else:
        from app.engine import build_agent

        agent = build_agent("hybrid", ":memory:")
    print(f"engine = {a.engine}" + (f" + LLM router ({agent.router.model})" if agent.router else ""))
    names = list(SETS) if a.set == "all" else [a.set]
    results = {n: evaluate(agent, load(n)) for n in names}

    print(f"threshold = {a.threshold}\n")
    print("| Set | FAQ | Booking | Order | Handoff | All | Confident wrong |\n| --- | --- | --- | --- | --- | --- | --- |")
    for n, res in results.items():
        cells = [f"{res['per'][c][0]}/{res['per'][c][1]}" if res["per"][c][1] else "-" for c in CATS]
        print(f"| {n} | {' | '.join(cells)} | **{res['correct']}/{res['total']} ({res['correct'] / res['total']:.0%})** "
              f"| {res['confident_wrong']} |")

    if a.show_errors:
        for n, res in results.items():
            if n == "hidden":
                print("\n(hidden set: errors are never printed, by design)")
                continue
            print(f"\n### Errors: {n}\n| Question | Expected | Got | Score |\n| --- | --- | --- | --- |")
            for q, e, g, s in res["errors"]:
                print(f"| {q} | {e} | {g} | {'' if s is None else f'{s:.2f}'} |")

    if a.predictions:
        with a.predictions.open("w", encoding="utf-8") as f:
            for n, res in results.items():
                if n == "hidden":
                    continue  # hidden rows would expose its errors
                for p in res["preds"]:
                    p = {**p, "id": f"{n}-{p['id']}", "slices": {**p["slices"], "set": n}}
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")

    if a.min_dev is not None and "dev" in results:
        acc = results["dev"]["correct"] / results["dev"]["total"]
        if acc < a.min_dev:
            print(f"\nFAIL: dev accuracy {acc:.2%} < {a.min_dev:.0%}")
            sys.exit(1)


if __name__ == "__main__":
    main()
