"""Download MASSIVE ar-SA splits (CC BY 4.0) into the local cache and return utterances.

Only the train split (gate training) and validation split (threshold tuning) are used
for building the system. The test split is used only for the out-of-scope eval set.
"""
import ast
import re
import urllib.request

from app.retrieval import CACHE

BASE = "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/ar-SA"
SCRIPT = "https://huggingface.co/datasets/AmazonScience/massive/raw/main/massive.py"
# Scenarios that overlap with a clinic/shop assistant are left out of the negatives.
OVERLAP = {"calendar", "takeaway", "recommendation", "lists", "qa", "general", "social"}


def _get(url, name):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / name
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    return p


def utterances(split: str) -> list[str]:
    import pyarrow.parquet as pq

    src = _get(SCRIPT, "massive.py").read_text(encoding="utf-8")
    scen = ast.literal_eval(re.search(r"_SCENARIOS = (\[.*?\])", src, re.S).group(1))
    rows = pq.read_table(_get(f"{BASE}/{split}/0000.parquet", f"massive-ar-SA-{split}.parquet")).to_pylist()
    return [r["utt"] for r in rows if scen[r["scenario"]] not in OVERLAP]
