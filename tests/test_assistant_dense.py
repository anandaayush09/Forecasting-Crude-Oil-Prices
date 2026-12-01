"""Embedding retrieval (ADR 0012) with a hashing encoder, so no model is downloaded."""

import hashlib
import re

import numpy as np

from oilfc.assistant.corpus import Passage
from oilfc.assistant.embed import embed_passages
from oilfc.assistant.retriever import Retriever

DIM = 256


class HashEncoder:
    """Bag-of-words hashing into DIM dimensions, L2-normalised: similar words give similar vectors."""

    revision = "hash-v1"

    def encode(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % DIM] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


PS = [
    Passage(
        "a.md", "Holm", "Holm correction over thirty tests controls the family wise error rate."
    ),
    Passage("b.md", "GARCH", "GARCH with Student t errors is a volatility benchmark model."),
    Passage(
        "c.md", "Live", "Forecast files are written once with a SHA-256 hash and never overwritten."
    ),
]


def test_dense_and_hybrid_find_the_right_passage_and_are_deterministic():
    r = Retriever(PS, HashEncoder())
    for m in ("tfidf", "dense", "hybrid"):
        a = r.search("how are forecast files hashed and overwritten", 2, m, min_score=0.0)
        assert a[0].passage.path == "c.md" and a == r.search(
            "how are forecast files hashed and overwritten", 2, m, min_score=0.0
        )


def test_refusal_uses_the_cosine_of_the_top_passage():
    r = Retriever(PS, HashEncoder())
    assert r.search("recipe for chicken curry", 1, "dense", min_score=0.2) == []
    assert r.search("Holm correction tests", 1, "dense", min_score=0.2)[0].passage.path == "a.md"
    assert r.search("recipe for chicken curry", 1, "hybrid", min_score=0.2) == []


def test_the_cache_is_reused_and_rebuilt_when_passages_change(tmp_path):
    cache = tmp_path / "emb.npz"
    enc = HashEncoder()
    a = embed_passages(PS, enc, cache)
    calls = []
    enc.encode = lambda t, _e=enc.encode: (calls.append(len(t)), _e(t))[1]
    assert np.array_equal(embed_passages(PS, enc, cache), a) and not calls
    embed_passages(PS[:2], enc, cache)
    assert calls == [2]


def test_tfidf_works_without_an_encoder_and_dense_does_not():
    r = Retriever(PS)
    assert r.search("Holm", 1, "tfidf", min_score=0.0)[0].passage.path == "a.md"
    try:
        r.search("Holm", 1, "dense")
    except (TypeError, AttributeError):
        return
    raise AssertionError("dense without an encoder must fail")
