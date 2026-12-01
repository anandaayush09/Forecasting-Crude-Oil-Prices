"""Ask the project's own documents a question (ADR 0011 and 0012). Local, read-only.

    python experiments/ask.py "Which TTM model revision is pinned?" [-k 3] [--method tfidf|dense|hybrid]

Prints the best passages with their file, heading and score, or says that the documents hold no answer.
The default is hybrid retrieval (TF-IDF and a small embedding model, settings in docs/assistant_v2_settings.json).
If the embedding model is not in the local cache, the tool falls back to TF-IDF without downloading anything.
The tool quotes the documents. It can be out of date, so check the cited file.
"""

import argparse
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.assistant.embed import MiniLMEncoder  # noqa: E402
from oilfc.assistant.retriever import METHODS, Retriever  # noqa: E402
from oilfc.assistant.search import MIN_SCORE  # noqa: E402

CACHE = Path.home() / ".cache" / "oilfc_assistant" / "passages_minilm.npz"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=3, help="number of passages (default 3)")
    ap.add_argument("--method", choices=METHODS, default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # documents hold non-ASCII symbols
    settings = json.loads((ROOT / "docs" / "assistant_v2_settings.json").read_text())
    method, threshold = args.method or settings["method"], settings["min_score"]
    try:
        if method == "tfidf":
            raise RuntimeError("tfidf requested")
        r = Retriever.from_root(ROOT, MiniLMEncoder(local_only=True), CACHE)
    except Exception:
        if method != "tfidf":
            print("(embedding model not in the local cache: using TF-IDF)", file=sys.stderr)
        r, method, threshold = Retriever.from_root(ROOT), "tfidf", MIN_SCORE
    hits = r.search(args.question, args.k, method, threshold)
    if not hits:
        print("The documents do not contain an answer to this question.")
        return
    for i, h in enumerate(hits, 1):
        print(f"[{i}] {h.passage.path}  >  {h.passage.heading}  (score {h.score:.2f})")
        print(textwrap.indent(textwrap.fill(h.passage.text, 100), "    "))
        print()


if __name__ == "__main__":
    main()
