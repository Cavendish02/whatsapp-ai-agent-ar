"""Week-4: choose the LLM router's 'uncertain zone' on TUNING data only
(dev 200 + 200 MASSIVE validation out-of-scope). Hidden / MASSIVE test untouched.

LLM answers are cached per question, so each zone setting only costs new calls.
Usage: python -m eval.tune_router
"""
import itertools
import json
import random
import sys
import time

from app.engine import build_agent
from app.llm_router import LLMRouter
from eval.massive_data import utterances
from eval.run_eval import evaluate, load

ZONES = [(lp, ls, hs) for lp, ls, hs in itertools.product([0.05, 0.1, 0.2], [0.25, 0.35], [0.55, 0.65, 0.75])]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    agent = build_agent("hybrid", ":memory:")
    dev = load("dev")
    oos_val = [{"q": q, "expected": "handoff"} for q in random.Random(7).sample(utterances("validation"), 200)]

    base_d, base_o = evaluate(agent, dev), evaluate(agent, oos_val)
    print(json.dumps({"zone": None, "dev": base_d["correct"], "dev_cw": base_d["confident_wrong"],
                      "oos_val": base_o["correct"]}), flush=True)

    agent.router = LLMRouter()
    rows = []
    for z in ZONES:
        agent.router_zone = z
        t0, calls0 = time.time(), len(agent.router._memo)
        d, o = evaluate(agent, dev), evaluate(agent, oos_val)
        row = {"zone": z, "dev": d["correct"], "dev_cw": d["confident_wrong"], "oos_val": o["correct"],
               "tuning": d["correct"] + o["correct"], "new_llm_calls": len(agent.router._memo) - calls0,
               "secs": round(time.time() - t0)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    best = max(rows, key=lambda r: (r["tuning"], -r["dev_cw"]))
    print("BEST", json.dumps(best))


if __name__ == "__main__":
    main()
