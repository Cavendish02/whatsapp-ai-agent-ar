"""Week-3 experiment: pick retriever + out-of-scope gate on TUNING data only.

Tuning data = dev set (200) + 200 out-of-scope utterances from MASSIVE ar-SA *validation*.
The hidden set and the MASSIVE *test* sample are NOT touched here.

Usage: python -m eval.compare [--models m1,m2]
"""
import argparse
import itertools
import json
import random
import sys
import time
from pathlib import Path

from app.agent import Agent
from app.db import DB
from app.kb import KnowledgeBase
from app.retrieval import Embedder, HybridRetriever, OutOfScopeGate
from eval.massive_data import utterances
from eval.run_eval import evaluate, load

ROOT = Path(__file__).resolve().parent.parent
MODELS = [
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "intfloat/multilingual-e5-small",
    "Omartificial-Intelligence-Space/GATE-AraBert-v1",
    "intfloat/multilingual-e5-base",
]
WEIGHTS = [0.0, 0.3, 0.5, 0.7, 1.0]
THRESHOLDS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
GATE_MINS = [None, 0.3, 0.5, 0.7]


def faq_texts(kb):
    return [t for f in kb.faqs.values() for t in [f["question"], *f.get("variants", [])]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    kb = KnowledgeBase(ROOT / "data" / "faq.json")
    dev = load("dev")
    oos_val = [{"q": q, "expected": "handoff"} for q in random.Random(7).sample(utterances("validation"), 200)]
    negatives = random.Random(1).sample(utterances("train"), 3000)
    tuning = dev + oos_val

    rows = []
    for name in a.models.split(","):
        t0 = time.time()
        emb = Embedder(name)
        gate = OutOfScopeGate(emb).fit(faq_texts(kb), negatives)
        emb.encode([r["q"] for r in tuning])  # warm
        for r in tuning:
            emb.encode_one(r["q"])
        load_s = time.time() - t0
        t1 = time.time()
        emb.encode(["كم سعر الاستشارة"] * 20)
        ms = (time.time() - t1) / 20 * 1000
        for w in WEIGHTS:
            ret = HybridRetriever(kb, emb, w)
            for th, gm in itertools.product(THRESHOLDS, GATE_MINS):
                agent = Agent(kb, DB(":memory:"), threshold=th, retriever=ret,
                              gate=gate if gm else None, gate_min=gm or 0)
                d, o = evaluate(agent, dev), evaluate(agent, oos_val)
                rows.append({"model": name, "w": w, "threshold": th, "gate_min": gm,
                             "dev": d["correct"], "dev_cw": d["confident_wrong"], "oos_val": o["correct"],
                             "tuning": d["correct"] + o["correct"], "ms_per_query": round(ms, 1),
                             "load_s": round(load_s, 1)})
        best = max((r for r in rows if r["model"] == name), key=lambda r: (r["tuning"], -r["dev_cw"]))
        print(json.dumps(best, ensure_ascii=False), flush=True)

    out = Path(sys.argv[0]).resolve().parent / "compare_results.jsonl"
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    print("BEST", json.dumps(max(rows, key=lambda r: (r["tuning"], -r["dev_cw"])), ensure_ascii=False))


if __name__ == "__main__":
    main()
