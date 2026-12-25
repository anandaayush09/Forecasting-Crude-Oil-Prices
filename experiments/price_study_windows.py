"""Window sensitivity of the price study (protocol v3): rolling windows beside the expanding one.

    python experiments/price_study_windows.py [--jobs 4]

Rule for the short windows, fixed before any of them was run, because the 504 validation rows and 500 fit
rows of the expanding window do not fit inside them: the last quarter of the window chooses the shrinkage
weights and the rest, less h purged rows, fits. LightGBM settings are unchanged, so with few fit rows
(a window of 252 at 66 or 130 days) its validation fit is close to a constant.

Writes results/price_study/{asset}_{h}d_w{window}.csv (never overwritten) and
results/tables/price_windows.csv, scored against no_change on the origins of the expanding study. No claim:
p-values are unadjusted. Appends to results/tables/trial_ledger.csv. Targets end before 2025-07-01.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.price_study import price_study, score_cell  # noqa: E402

PRED = ROOT / "results" / "price_study"
TABLES = ROOT / "results" / "tables"
WINDOWS = (1000, 504, 252)
HORIZONS = (1, 5, 22, 66, 130)
SPEC = "price-study-1-window"


def cell(asset: str, h: int, window: int) -> pd.DataFrame:
    """Scores of one asset, horizon (trading days) and window, on the origins of the expanding study."""
    expanding = pd.read_csv(PRED / f"{asset}_{h}d.csv", index_col=0, parse_dates=True)
    path = PRED / f"{asset}_{h}d_w{window}.csv"
    if path.exists():
        study = pd.read_csv(path, index_col=0, parse_dates=True)
    else:
        panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
        panel.index = pd.to_datetime(panel.index)
        study = price_study(panel, asset, h, window=window).loc[expanding.index]
        study.to_csv(path)
    print(f"{asset} {h}d window {window} done", flush=True)
    return score_cell(study, h).assign(asset=asset, window=str(window))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    short = pd.concat(
        Parallel(n_jobs=args.jobs)(
            delayed(cell)(asset, h, window)
            for asset in ("brent", "wti")
            for h in HORIZONS
            for window in WINDOWS
        ),
        ignore_index=True,
    )
    full = pd.read_csv(TABLES / "price_study_primary.csv").assign(window="expanding")
    table = pd.concat([full[short.columns], short], ignore_index=True)
    table = table[
        ["asset", "h", "window", *[c for c in short.columns if c not in ("asset", "h", "window")]]
    ]
    table.to_csv(TABLES / "price_windows.csv", index=False)

    ledger = TABLES / "trial_ledger.csv"
    new = short[["asset", "h", "model", "n", "mse_ratio", "p_fixed_m", "window"]].assign(
        spec=SPEC, run_date=str(pd.Timestamp.now().date())
    )
    new["model"] = new["model"] + "_w" + new.pop("window")
    pd.concat([pd.read_csv(ledger), new], ignore_index=True).to_csv(ledger, index=False)

    primary = table[table["model"] == "ridge_lgbm_mean"]
    wide = primary.pivot(index=["asset", "h"], columns="window", values=["mse_ratio", "p_fixed_m"])
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
