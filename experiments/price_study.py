"""Development backtest of the price study (protocol v3): Brent primary, WTI robustness, 5 horizons.

    python experiments/price_study.py [--assets brent wti] [--horizons 1 5 22 66 130]

Writes results/price_study/{asset}_{h}d.csv (origin-level forecasts, never overwritten) and
results/tables/price_study_primary.csv (scores; the claim is ridge_lgbm_mean against no_change, Holm over the
10 asset-horizon tests, one-sided). Appends every run to results/tables/trial_ledger.csv. Targets end before
2025-07-01; the clean holdout is not read. A cell whose CSV exists is scored again, not refitted.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.multiplicity import holm_adjust  # noqa: E402
from oilfc.eval.price_study import price_study, score_cell  # noqa: E402

PRED = ROOT / "results" / "price_study"
TABLES = ROOT / "results" / "tables"
SPEC = "price-study-1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", nargs="+", default=["brent", "wti"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 22, 66, 130])
    args = ap.parse_args()
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    PRED.mkdir(parents=True, exist_ok=True)

    scores = []
    for asset in args.assets:
        for h in args.horizons:
            path = PRED / f"{asset}_{h}d.csv"
            if path.exists():
                study = pd.read_csv(path, index_col=0, parse_dates=True)
            else:
                study = price_study(panel, asset, h)
                study.to_csv(path)
            print(
                f"{asset} {h}d: {len(study)} origins {study.index[0].date()} to {study.index[-1].date()}"
            )
            s = score_cell(study, h)
            s.insert(0, "asset", asset)
            scores.append(s)
    table = pd.concat(scores, ignore_index=True)

    primary = table["model"] == "ridge_lgbm_mean"
    table["p_holm_primary"] = float("nan")
    if primary.sum() == 10:  # the Holm family is the full 2 x 5 grid
        table.loc[primary, "p_holm_primary"] = holm_adjust(table.loc[primary, "p_fixed_m"])
    # Audit rule of protocol v3: a large win at short horizons or any significant win at long ones.
    table["audit"] = primary & (
        ((table["h"] <= 5) & (table["mse_ratio"] < 0.8))
        | ((table["h"] >= 66) & (table["p_holm_primary"] < 0.05))
    )
    TABLES.mkdir(exist_ok=True)
    table.to_csv(TABLES / "price_study_primary.csv", index=False)

    ledger = TABLES / "trial_ledger.csv"
    new = table[["asset", "h", "model", "n", "mse_ratio", "p_fixed_m"]].assign(
        spec=SPEC, run_date=str(pd.Timestamp.now().date())
    )
    if ledger.exists():
        new = pd.concat([pd.read_csv(ledger), new], ignore_index=True)
    new.to_csv(ledger, index=False)

    cols = ["asset", "h", "model", "n", "mse_ratio", "p_fixed_m", "p_holm_primary", "audit"]
    print(table.loc[primary, cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
