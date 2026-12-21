"""Merge per-model prediction files from `--models` runs into one file per cell.

    python experiments/dl_merge_models.py <input folder> <output folder> <prefix>

A run with `--models a,b` writes `<prefix>_predictions_<asset>_<h>d[_cleancomp]_m-<names>.csv`, one
file per Kaggle cell, so each model's result is saved as soon as its cell finishes. The reports expect
one file per asset and horizon with every model in it, so this joins the pieces on the origin date:
`y` and `benchmark` must agree across pieces, and only origins present for every column are kept (the
same rule as a single run, which drops any origin with a missing forecast). The merged files are named
`<prefix>_predictions_<asset>_<h>d.csv`, so the reports read them unchanged.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SHARED = ("y", "benchmark")


def merge_pieces(pieces: list[pd.DataFrame]) -> pd.DataFrame:
    """Join prediction frames on the origin date. Raises if the shared columns differ between pieces."""
    base = pieces[0]
    out = base.copy()
    for other in pieces[1:]:
        both = base.index.intersection(other.index)
        for c in SHARED:
            if not np.allclose(base.loc[both, c], other.loc[both, c], rtol=1e-9):
                raise ValueError(f"column {c!r} differs between pieces")
        new = [c for c in other.columns if c not in out.columns]
        out = out.join(other[new], how="outer")
    return out.dropna()


def main():
    src, dst, prefix = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    cells: dict[tuple[str, int], list[Path]] = {}
    for f in sorted(src.glob(f"{prefix}_predictions_*.csv")):
        m = re.match(rf"{prefix}_predictions_(brent|wti)_(\d+)d(?:_cleancomp)?_m-.+\.csv$", f.name)
        if m:  # smoke files and whole-family files are skipped
            cells.setdefault((m.group(1), int(m.group(2))), []).append(f)
    if not cells:
        sys.exit(f"no per-model prediction files for {prefix} in {src}")
    dst.mkdir(parents=True, exist_ok=False)  # never merge into a folder that already holds results
    for (asset, h), files in sorted(cells.items()):
        merged = merge_pieces([pd.read_csv(f, index_col=0) for f in files])
        merged.to_csv(dst / f"{prefix}_predictions_{asset}_{h}d.csv")
        print(
            f"{asset} {h}d: {len(files)} files -> {merged.shape[1] - 2} models, {len(merged)} origins"
        )


if __name__ == "__main__":
    main()
