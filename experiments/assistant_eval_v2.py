"""Evaluate TF-IDF, dense and hybrid retrieval on the gold questions (ADR 0012).

    python experiments/assistant_eval_v2.py --split dev    # tuning allowed: picks the method and the threshold
    python experiments/assistant_eval_v2.py --split test   # run once, with docs/assistant_v2_settings.json

dev uses all version 1 questions (answerable and unanswerable, both halves). test uses the version 2
questions. The embedding model is downloaded on the first run (see ADR 0012) and cached outside the repository.
Writes results/tables/assistant_v2_<split>.csv.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.assistant.embed import MiniLMEncoder  # noqa: E402
from oilfc.assistant.retriever import METHODS, Retriever, _order  # noqa: E402

SETTINGS = ROOT / "docs" / "assistant_v2_settings.json"
CACHE = Path.home() / ".cache" / "oilfc_assistant" / "passages_minilm.npz"
GOLD = yaml.safe_load((ROOT / "docs" / "assistant_gold.yaml").read_text(encoding="utf-8"))
SIMPLER = {"tfidf": 0, "dense": 1, "hybrid": 2}  # tie order of ADR 0012


def questions(split):
    if split == "dev":
        return GOLD["questions"], GOLD["unanswerable"]
    return GOLD["questions_v2"], GOLD["unanswerable_v2"]


def top_scores(r, qs, method):
    """Per question: rank of the first expected file in the top 5 (or None), and the refusal score of the top passage."""
    out = []
    for g in qs:
        rank_s, refuse_s = r.scores(g["q"], method)
        order = _order(rank_s)[:5]
        exp = g.get("expected")
        rank = (
            next((i for i, j in enumerate(order, 1) if r.passages[j].path in exp), None)
            if exp
            else None
        )
        out.append((rank, float(refuse_s[order[0]])))
    return out


def best_threshold(ans_scores, neg_scores):
    """Threshold maximising answered share of answerable + refused share of unanswerable (midpoint of ties)."""
    allv = np.sort(np.unique(np.r_[ans_scores, neg_scores]))
    cand = np.r_[allv[0] - 1e-6, (allv[:-1] + allv[1:]) / 2, allv[-1] + 1e-6]
    obj = [(np.mean(np.array(ans_scores) >= t) + np.mean(np.array(neg_scores) < t)) for t in cand]
    best = np.flatnonzero(np.isclose(obj, max(obj)))
    return float(np.median(cand[best]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    split = ap.parse_args().split
    r = Retriever.from_root(ROOT, MiniLMEncoder(), CACHE)
    ans, neg = questions(split)
    rows = []
    for m in METHODS:
        a, n = top_scores(r, ans, m), top_scores(r, neg, m)
        ranks = np.array([x[0] if x[0] else np.inf for x in a])
        rows.append({"method": m, "n_answerable": len(a), "recall_at_1": (ranks <= 1).mean(), "recall_at_3": (ranks <= 3).mean(),
                     "recall_at_5": (ranks <= 5).mean(), "mrr": float(np.mean(1 / ranks)),
                     "_ans": [x[1] for x in a], "_neg": [x[1] for x in n]})  # fmt: skip
    t = pd.DataFrame(rows)
    if split == "dev":
        best = max(rows, key=lambda x: (round(x["mrr"], 6), -SIMPLER[x["method"]]))["method"]
        row = next(x for x in rows if x["method"] == best)
        thr = best_threshold(row["_ans"], row["_neg"])
        chosen = {"method": best, "min_score": round(thr, 4)}
    else:
        chosen = json.loads(SETTINGS.read_text())
        row = next(x for x in rows if x["method"] == chosen["method"])
        thr = chosen["min_score"]
    t["answered_share_of_answerable"] = [
        np.mean(np.array(x["_ans"]) >= (thr if x["method"] == chosen["method"] else np.nan))
        if x["method"] == chosen["method"]
        else np.nan
        for x in rows
    ]  # noqa: E501
    t["refused_share_of_unanswerable"] = [
        np.mean(np.array(x["_neg"]) < thr) if x["method"] == chosen["method"] else np.nan
        for x in rows
    ]
    t["n_unanswerable"] = len(neg)
    t["chosen"] = [x["method"] == chosen["method"] for x in rows]
    t["min_score"] = thr
    out = t.drop(columns=["_ans", "_neg"])
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))
    out.to_csv(ROOT / "results" / "tables" / f"assistant_v2_{split}.csv", index=False)
    if split == "dev":
        print(
            "chosen on development:",
            chosen,
            "(write it to docs/assistant_v2_settings.json before the test run)",
        )


if __name__ == "__main__":
    main()
