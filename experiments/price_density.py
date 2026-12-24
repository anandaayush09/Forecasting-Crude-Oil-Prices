"""One cell of the price-density backtest (protocol v3): quantiles for one asset and horizon.

    python experiments/price_density.py --asset brent --h 22 [--out results/price_density] [--smoke]

Writes {out}/{asset}_{h}d_density.csv, one row per origin with the quantiles of the three methods
(`price_density_study`). It never overwrites a file. The panel is cut before 2025-07-01 inside the
function. This is the heavy part (seven boosted quantile fits per month), so it runs on Kaggle with one
process per cell (--jobs 1); experiments/price_density_score.py scores the folder of results.
--smoke keeps the origins of the last two years only and writes `_smoke` files.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.price_density import price_density_study  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True, choices=["brent", "wti"])
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "price_density"))
    ap.add_argument("--jobs", type=int, default=1, help="LightGBM threads")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.asset}_{args.h}d_density{'_smoke' if args.smoke else ''}.csv"
    if path.exists():
        sys.exit(f"{path} exists; not overwritten")
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    kwargs = {"test_start": "2023-07-01"} if args.smoke else {}
    study = price_density_study(panel, args.asset, args.h, n_jobs=args.jobs, **kwargs)
    study.to_csv(path)
    print(
        f"wrote {path} ({len(study)} origins {study.index[0].date()} to {study.index[-1].date()})"
    )


if __name__ == "__main__":
    main()
