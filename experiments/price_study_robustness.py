"""Robustness tests of the price study (protocol v3): second loss, non-overlapping origins, Clark-West,
SPA and the model confidence set.

    python experiments/price_study_robustness.py

Reads results/price_study/{asset}_{h}d.csv and results/tables/price_study_primary.csv (for the bandwidth of
each cell), refits nothing, and writes results/tables/price_robustness.csv and price_across_models.csv.
Appends one ledger row per scored configuration. None of these tables carries a claim: the claim is the
primary table. Targets end before 2025-07-01.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.price_robustness import across_models, robustness_cell  # noqa: E402

PRED = ROOT / "results" / "price_study"
TABLES = ROOT / "results" / "tables"
HORIZONS = (1, 5, 22, 66, 130)
SPEC = "price-study-1-robustness"


def main():
    primary = pd.read_csv(TABLES / "price_study_primary.csv")
    bandwidth = primary.groupby(["asset", "h"])["m"].first()

    cells, sets = [], []
    for asset in ("brent", "wti"):
        for h in HORIZONS:
            study = pd.read_csv(PRED / f"{asset}_{h}d.csv", index_col=0, parse_dates=True)
            cells.append(robustness_cell(study, h, int(bandwidth[asset, h])).assign(asset=asset))
            sets.append(across_models(study, h).assign(asset=asset))
            print(f"{asset} {h}d done", flush=True)

    ledger_rows = []
    for name, table in (
        ("robustness", pd.concat(cells, ignore_index=True)),
        ("across_models", pd.concat(sets, ignore_index=True)),
    ):
        table = table[["asset", *[c for c in table.columns if c != "asset"]]]
        table.to_csv(TABLES / f"price_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
        ledger_rows.append(table[["asset", "h", "model"]])
    ledger = TABLES / "trial_ledger.csv"
    new = pd.concat(ledger_rows, ignore_index=True).drop_duplicates()
    new = new.assign(spec=SPEC, run_date=str(pd.Timestamp.now().date()))
    pd.concat([pd.read_csv(ledger), new], ignore_index=True).to_csv(ledger, index=False)


if __name__ == "__main__":
    main()
