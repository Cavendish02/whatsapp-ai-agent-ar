"""FAQ retrieval: character n-gram TF-IDF over each FAQ question and its variants.

Char n-grams handle Arabic spelling and dialect variation better than whole words
on a 30-item knowledge base, and they need no model download.
"""
import json
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .normalize import normalize


@dataclass
class Match:
    faq_id: str
    answer: str
    score: float


class KnowledgeBase:
    def __init__(self, path: Path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.business = data["business"]
        self.faqs = {f["id"]: f for f in data["faqs"]}
        self._ids, docs = [], []
        for f in data["faqs"]:
            for text in [f["question"], *f.get("variants", [])]:
                self._ids.append(f["id"])
                docs.append(normalize(text))
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self._matrix = self._vec.fit_transform(docs)

    def search(self, text: str) -> Match:
        sims = cosine_similarity(self._vec.transform([normalize(text)]), self._matrix)[0]
        best = int(sims.argmax())
        faq = self.faqs[self._ids[best]]
        return Match(faq["id"], faq["answer"], float(sims[best]))

    def scores(self, text: str, q_emb=None) -> dict[str, float]:
        """Best TF-IDF similarity per FAQ id (used by the LLM router to pick candidates)."""
        sims = cosine_similarity(self._vec.transform([normalize(text)]), self._matrix)[0]
        best: dict[str, float] = {}
        for fid, s in zip(self._ids, sims):
            best[fid] = max(best.get(fid, -1.0), float(s))
        return best
