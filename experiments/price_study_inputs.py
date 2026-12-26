"""Protocol v4: does one more free input block lower the price error against no-change?

    python experiments/price_study_inputs.py [--blocks weekly macro news]

Download the block first (`python -m oilfc.data.inputs_v4`). Writes origin-level forecasts to
results/price_study_inputs/{asset}_{h}d_{block}.csv (never overwritten; the news block also saves its own
base), the scores of every saved cell to results/tables/price_inputs.csv and one ledger row per new fit.
Exploratory and development only: targets end before 2025-07-01.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.data.inputs_v4 import MACRO, WEEKLY, available, load  # noqa: E402
from oilfc.eval.multiplicity import holm_adjust  # noqa: E402
from oilfc.eval.price_study import clean_prices, price_study, score_cell  # noqa: E402
from oilfc.eval.stat_tests import dm_fixed_m_better_p  # noqa: E402
from oilfc.features.inputs_v4 import macro_features, news_features, weekly_features  # noqa: E402

PRED = ROOT / "results" / "price_study_inputs"
BASE = ROOT / "results" / "price_study"  # v3 forecasts, the base of the macro and weekly blocks
TABLES = ROOT / "results" / "tables"
SPEC = "price-study-4"
ASSETS = ("brent", "wti")
HORIZONS = (1, 5, 22, 66, 130)
MODELS = ("ridge", "lgbm", "ridge_lgbm_mean")
NEWS_SAMPLE = {"train_start": "2017-01-01", "test_start": "2021-07-01"}
NEWS_MAX_CLAIM_H = 22  # longer horizons have too few separate windows on the news sample
FAMILY = 26  # main tests: 2 assets x (5 weekly + 5 macro + 3 news)


def block_features(block: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    if block == "weekly":
        return weekly_features({n: load(n)[n] for n in WEEKLY}, index)
    if block == "macro":
        return macro_features({n: load(n) for n in MACRO}, index)
    return news_features(load("news_tone")["value"], load("news_volume")["value"], index)


def fit_cell(panel, asset: str, h: int, block: str) -> bool:
    """Fit and save one cell; False if it was already there."""
    path = PRED / f"{asset}_{h}d_{block}.csv"
    if path.exists():
        return False
    sample = NEWS_SAMPLE if block == "news" else {}
    index = clean_prices(panel, asset)[1].index
    extra = block_features(block, index)
    if block == "news":
        # The news columns start a few days late, and the base has to train on the same rows.
        first = max(pd.Timestamp(sample["train_start"]), extra.dropna().index[0])
        sample = {**sample, "train_start": first}
        price_study(panel, asset, h, **sample).to_csv(PRED / f"{asset}_{h}d_news_base.csv")
    price_study(panel, asset, h, extra=extra, **sample).to_csv(path)
    return True


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True)


def score(asset: str, h: int, block: str) -> pd.DataFrame:
    """Each model with the block against no_change, and against itself without the block."""
    study = read(PRED / f"{asset}_{h}d_{block}.csv")
    base = read(
        PRED / f"{asset}_{h}d_news_base.csv" if block == "news" else BASE / f"{asset}_{h}d.csv"
    )
    common = study.index.intersection(base.index)
    study, base = study.loc[common], base.loc[common]
    table = score_cell(study, h, models=MODELS)
    for i, model in enumerate(table["model"]):
        with_block = ((study[model] - study["actual"]) ** 2).to_numpy()
        without = ((base[model] - base["actual"]) ** 2).to_numpy()
        m = table.at[i, "m"]
        table.loc[i, "mse_ratio_to_base"] = with_block.mean() / without.mean()
        table.loc[i, "p_vs_base"] = (
            np.nan if pd.isna(m) else dm_fixed_m_better_p(without, with_block, int(m))
        )
    table.insert(0, "asset", asset)
    table.insert(0, "block", block)
    table["first_origin"], table["last_origin"] = common[0].date(), common[-1].date()
    return table


def claim_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Holm over the whole family of 26. Tests not run yet count as p = 1, so a value only falls later."""
    table = table.copy()
    main = (table["model"] == "ridge_lgbm_mean") & ~(
        (table["block"] == "news") & (table["h"] > NEWS_MAX_CLAIM_H)
    )
    p = table.loc[main, "p_fixed_m"].fillna(1.0).to_numpy()
    adjusted = holm_adjust(np.r_[p, np.ones(FAMILY - len(p))])[: len(p)]
    table["p_holm_main"] = np.nan
    table.loc[main, "p_holm_main"] = adjusted
    table["success"] = (
        (table["p_holm_main"] < 0.05) & (table["mse_ratio"] < 1) & (table["mse_ratio_to_base"] < 1)
    )
    # audit rule of protocol v3: a large win at short horizons or any significant win at long ones
    table["audit"] = main & (
        ((table["h"] <= 5) & (table["mse_ratio"] < 0.8))
        | ((table["h"] >= 66) & (table["p_holm_main"] < 0.05))
    )
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", nargs="+", default=["weekly", "macro", "news"])
    args = ap.parse_args()
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    PRED.mkdir(parents=True, exist_ok=True)

    fitted = []
    for block in args.blocks:
        if not available(block):
            print(f"{block}: data not downloaded, skipped")
            continue
        for asset in ASSETS:
            for h in HORIZONS:
                if fit_cell(panel, asset, h, block):
                    fitted.append((block, asset, h))
                print(f"{block} {asset} {h}d done", flush=True)

    scores = [
        score(asset, h, block)
        for block in ("weekly", "macro", "news")
        for asset in ASSETS
        for h in HORIZONS
        if (PRED / f"{asset}_{h}d_{block}.csv").exists()
    ]
    if not scores:
        return
    table = claim_columns(pd.concat(scores, ignore_index=True))
    table.to_csv(TABLES / "price_inputs.csv", index=False)

    new = [
        row for row in table.to_dict("records") if (row["block"], row["asset"], row["h"]) in fitted
    ]
    if new:
        ledger = TABLES / "trial_ledger.csv"
        rows = pd.DataFrame(new)[["asset", "h", "model", "n", "mse_ratio", "p_fixed_m"]].assign(
            spec=[f"{SPEC}-{r['block']}" for r in new], run_date=str(pd.Timestamp.now().date())
        )
        old = pd.read_csv(ledger, float_precision="round_trip")
        pd.concat([old, rows], ignore_index=True).to_csv(ledger, index=False)

    cols = [
        "block",
        "asset",
        "h",
        "n",
        "mse_ratio",
        "p_holm_main",
        "mse_ratio_to_base",
        "p_vs_base",
    ]
    print(table.loc[table["model"] == "ridge_lgbm_mean", cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
