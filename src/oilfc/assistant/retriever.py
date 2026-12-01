"""TF-IDF, dense and hybrid retrieval over the passages, one object (ADR 0012)."""

from pathlib import Path

import numpy as np

from oilfc.assistant.corpus import load_passages
from oilfc.assistant.embed import embed_passages
from oilfc.assistant.search import HEADING_WEIGHT, MIN_SCORE, NGRAMS, Hit, Index

RRF_K = 60
METHODS = ("tfidf", "dense", "hybrid")


def _order(scores: np.ndarray) -> np.ndarray:
    """Indices from best to worst, ties by passage order (deterministic)."""
    return np.lexsort((np.arange(len(scores)), -scores))


class Retriever:
    """Index of one corpus. `encoder` is optional: without it only the TF-IDF method works."""

    def __init__(self, passages, encoder=None, cache: Path | None = None):
        self.tfidf = Index(passages, NGRAMS, HEADING_WEIGHT)
        self.passages, self.encoder = passages, encoder
        self.emb = embed_passages(passages, encoder, cache) if encoder is not None else None

    @classmethod
    def from_root(cls, root: Path, encoder=None, cache: Path | None = None):
        return cls(load_passages(Path(root)), encoder, cache)

    def scores(self, question: str, method: str) -> tuple[np.ndarray, np.ndarray]:
        """(ranking scores, refusal scores) per passage. The refusal score is the cosine used for the threshold."""
        q = self.tfidf.vectorizer.transform([question])
        sparse = (self.tfidf.matrix @ q.T).toarray().ravel()
        if method == "tfidf":
            return sparse, sparse
        dense = self.emb @ self.encoder.encode([question])[0]
        if method == "dense":
            return dense, dense
        rank = np.empty(len(sparse))
        fused = np.zeros(len(sparse))
        for s in (sparse, dense):
            rank[_order(s)] = np.arange(1, len(s) + 1)
            fused += 1.0 / (RRF_K + rank)
        return fused, dense

    def search(
        self, question: str, k: int = 3, method: str = "tfidf", min_score: float = MIN_SCORE
    ) -> list[Hit]:
        """Top `k` passages, or [] if the refusal score of the best one is below `min_score`."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        rank_s, refuse_s = self.scores(question, method)
        order = _order(rank_s)[:k]
        if len(order) == 0 or refuse_s[order[0]] < min_score:
            return []
        return [Hit(self.passages[i], float(refuse_s[i])) for i in order]
