"""Score the price-density backtest (protocol v3): pinball, interval score, CRPS on the grid, coverage.

    python experiments/price_density_score.py [--src results/price_density]

Reads {src}/{asset}_{h}d_density.csv for the 10 cells and writes results/tables/price_density_scores.csv,
price_density_coverage.csv and price_density_conditional.csv (central 90 percent coverage by volatility
quintile and by episode). The scores are descriptive: protocol v3 puts no claim on them. Appends the
configurations to results/tables/trial_ledger.csv.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.price_density import (  # noqa: E402
    central_coverage_by_group,
    coverage_scores,
    score_densities,
)
from oilfc.eval.price_extras import EPISODES  # noqa: E402

TABLES = ROOT / "results" / "tables"
HORIZONS = (1, 5, 22, 66, 130)
SPEC = "price-density-1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "results" / "price_density"))
    args = ap.parse_args()
    src = Path(args.src)

    scores, coverage, conditional = [], [], []
    for asset in ("brent", "wti"):
        for h in HORIZONS:
            study = pd.read_csv(src / f"{asset}_{h}d_density.csv", index_col=0, parse_dates=True)
            covid = (study.index >= EPISODES["covid"][0]) & (study.index <= EPISODES["covid"][1])
            for scale, variant, part in (
                ("price", "full", study),
                ("log", "full", study),
                ("price", "without_covid", study.loc[~covid]),
                ("log", "without_covid", study.loc[~covid]),
            ):
                scores.append(score_densities(part, h, scale, variant).assign(asset=asset))
            coverage.append(coverage_scores(study, h).assign(asset=asset))
            quintile = pd.qcut(study["sigma"], 5, labels=False).to_numpy()
            groups = {f"vol_q{k + 1}": quintile == k for k in range(5)}
            for name, (a, b) in EPISODES.items():
                groups[name] = ((study.index >= a) & (study.index <= b)).astype(bool)
            groups["all"] = np.ones(len(study), dtype=bool)
            conditional.append(central_coverage_by_group(study, groups).assign(asset=asset, h=h))

    tables = {
        "scores": pd.concat(scores),
        "coverage": pd.concat(coverage),
        "conditional": pd.concat(conditional),
    }
    ledger_rows = []
    for name, table in tables.items():
        table = table[["asset", *[c for c in table.columns if c != "asset"]]]
        table.to_csv(TABLES / f"price_density_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).head(40).to_string(index=False)}")
        ledger_rows.append(
            table[["asset", "h", "method"]].drop_duplicates().assign(model=lambda d: d["method"])
        )
    new = (
        pd.concat(ledger_rows, ignore_index=True)[["asset", "h", "model"]]
        .drop_duplicates()
        .assign(spec=SPEC, run_date=str(pd.Timestamp.now().date()))
    )
    ledger = TABLES / "trial_ledger.csv"
    pd.concat([pd.read_csv(ledger), new], ignore_index=True).to_csv(ledger, index=False)


if __name__ == "__main__":
    main()
