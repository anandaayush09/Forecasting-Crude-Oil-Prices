"""Secondary scores of the price study (protocol v3): futures, direction, negative-price day, episodes.

    python experiments/price_study_extras.py

Reads results/price_study/{asset}_{h}d.csv (run experiments/price_study.py first), refits nothing, and writes
results/tables/price_{futures,direction,negative,episodes}.csv. Appends one ledger row per scored
configuration to results/tables/trial_ledger.csv. None of these tables carries a claim: the claim is the
primary table. Targets end before 2025-07-01.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.holdout import development_only  # noqa: E402
from oilfc.eval.price_extras import (  # noqa: E402
    FUTURES_COLUMN,
    direction_scores,
    episode_scores,
    futures_scores,
    negative_price_scores,
)
from oilfc.eval.price_study import clean_prices  # noqa: E402

PRED = ROOT / "results" / "price_study"
TABLES = ROOT / "results" / "tables"
HORIZONS = (1, 5, 22, 66, 130)
SPEC = "price-study-1-extras"


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    panel = development_only(panel, "2025-07-01")

    futures, direction, negative, episodes = [], [], [], []
    for asset in ("brent", "wti"):
        _, returns = clean_prices(panel, asset)
        for h in HORIZONS:
            study = pd.read_csv(PRED / f"{asset}_{h}d.csv", index_col=0, parse_dates=True)
            direction.append(
                direction_scores(study.assign(last_return=returns.reindex(study.index)), h).assign(
                    asset=asset
                )
            )
            episodes.append(episode_scores(study, h).assign(asset=asset))
            if asset == "wti":
                negative.append(
                    negative_price_scores(study, panel["wti_spot"], h).assign(asset=asset)
                )
                if h in FUTURES_COLUMN:
                    futures.append(futures_scores(study, panel, h).assign(asset=asset))

    tables = {
        "futures": pd.concat(futures),
        "direction": pd.concat(direction),
        "negative": pd.concat(negative),
        "episodes": pd.concat(episodes),
    }
    ledger_rows = []
    for name, table in tables.items():
        table = table[["asset", *[c for c in table.columns if c != "asset"]]]
        table.to_csv(TABLES / f"price_{name}.csv", index=False)
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
        keys = [c for c in ("asset", "h", "model", "variant", "window") if c in table.columns]
        ledger_rows.append(table[keys].assign(kind=name, spec=SPEC))
    ledger = TABLES / "trial_ledger.csv"
    new = pd.concat(ledger_rows, ignore_index=True)[["asset", "h", "model", "spec"]].assign(
        run_date=str(pd.Timestamp.now().date())
    )
    pd.concat([pd.read_csv(ledger), new], ignore_index=True).to_csv(ledger, index=False)


if __name__ == "__main__":
    main()
