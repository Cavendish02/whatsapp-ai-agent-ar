"""Week-3 retrieval: hybrid (TF-IDF char n-grams + sentence embeddings) and an
out-of-scope gate. Both are optional; without sentence-transformers the engine
falls back to the v0.1 TF-IDF retriever.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from .kb import KnowledgeBase, Match
from .normalize import normalize

CACHE = Path(os.getenv("DATA_CACHE", Path.home() / ".cache" / "wa-agent-ar"))


class Embedder:
    """Thin wrapper so e5 models get their required 'query: ' prefix."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")
        self.prefix = "query: " if "e5" in model_name else ""

        self._memo: dict[str, np.ndarray] = {}

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.prefix + t for t in texts], normalize_embeddings=True, batch_size=64)

    def encode_one(self, text: str) -> np.ndarray:
        if text not in self._memo:
            if len(self._memo) > 5000:
                self._memo.clear()
            self._memo[text] = self.encode([text])[0]
        return self._memo[text]


class HybridRetriever:
    """score = w * embedding cosine + (1 - w) * TF-IDF cosine, max over each FAQ's question + variants."""

    def __init__(self, kb: KnowledgeBase, embedder: Embedder | None, w: float = 0.6):
        self.kb, self.emb, self.w = kb, embedder, w
        self._ids = kb._ids
        self._unique = list(dict.fromkeys(self._ids))
        if embedder is not None:
            docs = []
            for f in kb.faqs.values():
                docs += [f["question"], *f.get("variants", [])]
            self._doc_emb = embedder.encode(docs)

    def scores(self, text: str, q_emb: np.ndarray | None = None) -> dict[str, float]:
        tf = cosine_similarity(self.kb._vec.transform([normalize(text)]), self.kb._matrix)[0]
        if self.emb is None or self.w == 0:
            row = tf
        else:
            if q_emb is None:
                q_emb = self.emb.encode([text])[0]
            row = self.w * (self._doc_emb @ q_emb) + (1 - self.w) * tf
        best: dict[str, float] = {}
        for fid, s in zip(self._ids, row):
            best[fid] = max(best.get(fid, -1.0), float(s))
        return best

    def search(self, text: str, q_emb: np.ndarray | None = None) -> Match:
        best = self.scores(text, q_emb)
        fid = max(best, key=best.get)
        return Match(fid, self.kb.faqs[fid]["answer"], best[fid])


class OutOfScopeGate:
    """Logistic regression on embeddings: P(message is about this business).

    Trained on the business's own FAQ texts (positives) vs. general assistant
    requests from MASSIVE ar-SA *train* split (negatives). Never sees eval sets.
    """

    def __init__(self, embedder: Embedder):
        self.emb = embedder
        self.clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)

    def fit(self, positives: list[str], negatives: list[str]):
        X = np.vstack([self.emb.encode(positives), self.emb.encode(negatives)])
        y = np.array([1] * len(positives) + [0] * len(negatives))
        self.clf.fit(X, y)
        return self

    def p_in(self, text: str, q_emb: np.ndarray | None = None) -> float:
        if q_emb is None:
            q_emb = self.emb.encode([text])[0]
        return float(self.clf.predict_proba(q_emb.reshape(1, -1))[0, 1])
