"""Sensitivity to B-017: the scale-based densities with the volatility prediction clipped to its training range.

    python experiments/price_density_clip.py

Refits `student_t` and `filtered_hist` for the 10 cells with `clip_vol=True` (the boosted quantiles do not
use the volatility model and are not refitted), and compares them with the unclipped results in
results/price_density/. Writes results/tables/price_density_clip.csv: mean pinball loss on the price and
log scales, the largest volatility scale and the largest 99 percent quantile over price. Appends to the
trial ledger. Nothing here is a claim and no committed table changes.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.price_density import density_losses, price_density_study  # noqa: E402

PRED = ROOT / "results" / "price_density"
TABLES = ROOT / "results" / "tables"


def main():
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    rows = []
    for asset in ("brent", "wti"):
        for h in (1, 5, 22, 66, 130):
            base = pd.read_csv(PRED / f"{asset}_{h}d_density.csv", index_col=0, parse_dates=True)
            clip = price_density_study(panel, asset, h, clip_vol=True, with_lgbm=False)
            assert clip.index.equals(base.index)
            for version, study in (("unclipped", base), ("clipped", clip)):
                for method in ("student_t", "filtered_hist"):
                    rows.append(
                        {
                            "asset": asset,
                            "h": h,
                            "version": version,
                            "method": method,
                            "n": len(study),
                            "pinball_price": density_losses(study, method, "price")[
                                "pinball"
                            ].mean(),
                            "pinball_log": density_losses(study, method, "log")["pinball"].mean(),
                            "max_sigma": study["sigma"].max(),
                            "max_q99_over_price": (study[f"{method}|0.99"] / study["price"]).max(),
                        }
                    )
            print(f"{asset} {h}d done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(TABLES / "price_density_clip.csv", index=False)
    ledger = TABLES / "trial_ledger.csv"
    new = table.loc[table["version"] == "clipped", ["asset", "h", "method"]].rename(
        columns={"method": "model"}
    )
    new = new.assign(spec="price-density-1-clip", run_date=str(pd.Timestamp.now().date()))
    pd.concat([pd.read_csv(ledger), new], ignore_index=True).to_csv(ledger, index=False)


if __name__ == "__main__":
    main()
