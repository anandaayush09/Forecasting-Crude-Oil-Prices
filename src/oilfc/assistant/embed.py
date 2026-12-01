"""Sentence embeddings for the research assistant (ADR 0012).

The default encoder is all-MiniLM-L6-v2 loaded with `transformers`, pinned to a commit, run on the CPU.
Anything with `encode(list[str]) -> ndarray (n, d)` of L2-normalised rows can replace it (tests use a
hashing encoder, so no model is needed). Passage embeddings are cached outside the repository.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from oilfc.assistant.corpus import Passage

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 256


class MiniLMEncoder:
    """Mean-pooled, L2-normalised embeddings from the pinned MiniLM revision (downloads on first use)."""

    revision = REVISION

    def __init__(self, repo: str = MODEL, revision: str = REVISION, local_only: bool = False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(
            repo, revision=revision, local_files_only=local_only
        )
        self.model = AutoModel.from_pretrained(
            repo, revision=revision, local_files_only=local_only
        ).eval()

    def encode(self, texts: list[str], batch: int = 32) -> np.ndarray:
        torch, out = self._torch, []
        for i in range(0, len(texts), batch):
            enc = self.tok(
                texts[i : i + batch],
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            with torch.no_grad():
                h = self.model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(v, dim=1).numpy())
        return np.vstack(out).astype(np.float32)


def passage_key(p: Passage) -> str:
    return hashlib.sha256(f"{p.path}\n{p.heading}\n{p.text}".encode()).hexdigest()


def embed_passages(passages: list[Passage], encoder, cache: Path | None = None) -> np.ndarray:
    """Embeddings of `passages` (rows in the same order), cached with the encoder revision and passage hashes."""
    keys = [passage_key(p) for p in passages]
    rev = getattr(encoder, "revision", "custom")
    if cache is not None and Path(cache).is_file():
        z = np.load(cache, allow_pickle=False)
        if str(z["revision"]) == rev and json.loads(str(z["keys"])) == keys:
            return z["emb"]
    emb = encoder.encode([f"{p.heading}. {p.text}" for p in passages])
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, emb=emb, revision=np.array(rev), keys=np.array(json.dumps(keys)))
    return emb
