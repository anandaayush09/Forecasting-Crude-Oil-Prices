"""The deep candidates of the price study (protocol v3): `mlp` and `patch_transformer`, 10 cells each.

    python experiments/price_study_deep.py --job brent 22 mlp [--device cuda] [--out DIR] [--smoke]
    python experiments/price_study_deep.py                      # any missing job, then the scores

Network settings and the split rule were fixed before the first run (`oilfc.eval.price_deep`). A job writes
{out}/{asset}_{h}d_{model}.csv on the origins of the expanding study and never overwrites it. The networks
run on Kaggle (notebooks/kaggle_price_deep.ipynb); copy its files into results/price_study and run the
script without --job to write results/tables/price_deep.csv (scores and robustness against no_change),
price_across_models_all.csv (SPA and model confidence set over all candidates),
price_deep_{direction,episodes,negative,futures}.csv and the trial ledger rows. No claim: the primary
system is unchanged. Targets end before 2025-07-01. --smoke keeps the last year of origins and one seed.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from oilfc.eval.holdout import development_only  # noqa: E402
from oilfc.eval.price_deep import DEEP_MODELS, price_deep_study  # noqa: E402
from oilfc.eval.price_extras import (  # noqa: E402
    FUTURES_COLUMN,
    direction_scores,
    episode_scores,
    futures_scores,
    negative_price_scores,
)
from oilfc.eval.price_study import MODELS, clean_prices, score_cell  # noqa: E402

PRED = ROOT / "results" / "price_study"
TABLES = ROOT / "results" / "tables"
CELLS = [(a, h) for a in ("brent", "wti") for h in (1, 5, 22, 66, 130)]
SPEC = "price-study-1-deep"


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    return development_only(panel, "2025-07-01")


def job_file(asset: str, h: int, model: str, out: Path = PRED) -> Path:
    return out / f"{asset}_{h}d_{model}.csv"


def run_job(asset: str, h: int, model: str, device="cpu", out: Path = PRED, smoke=False) -> None:
    """Fit one model for one asset and horizon (trading days) on the origins of the expanding study."""
    path = job_file(asset, h, f"{model}_smoke" if smoke else model, out)
    if path.exists():
        print(f"{path} exists; not overwritten")
        return
    origins = pd.read_csv(PRED / f"{asset}_{h}d.csv", index_col=0, parse_dates=True).index
    seeds = range(5)
    if smoke:
        origins, seeds = origins[origins.year == origins[-1].year], range(1)
    study = price_deep_study(
        load_panel(), asset, h, origins, seeds=seeds, device=device, models=(model,)
    )
    out.mkdir(parents=True, exist_ok=True)
    study.to_csv(path)
    print(f"wrote {path}", flush=True)


def score(out: Path = PRED) -> None:
    """Scores of both models in all 10 cells from the job files in `out`."""
    # imported here because it needs `arch`, which the offline Kaggle image that runs the jobs lacks
    from oilfc.eval.price_robustness import across_models, robustness_cell

    panel = load_panel()
    bandwidth = pd.read_csv(TABLES / "price_study_primary.csv").groupby(["asset", "h"])["m"].first()
    every = (*MODELS[1:], *DEEP_MODELS)
    tables = {n: [] for n in ("deep", "across", "direction", "episodes", "negative", "futures")}
    for asset, h in CELLS:
        base = pd.read_csv(PRED / f"{asset}_{h}d.csv", index_col=0, parse_dates=True)
        deep = [
            pd.read_csv(job_file(asset, h, m, out), index_col=0, parse_dates=True)[
                [m, f"weight_{m}"]
            ]
            for m in DEEP_MODELS
        ]
        study = base.join(deep)
        if study[list(DEEP_MODELS)].isna().any().any():
            raise ValueError(f"{asset} {h}d: the deep file does not cover every origin")
        scores = score_cell(study, h, models=DEEP_MODELS)
        robust = robustness_cell(study, h, int(bandwidth[asset, h]), models=DEEP_MODELS)
        scores = scores.merge(robust.drop(columns="n"), on=["model", "h"])
        scores["mean_weight"] = [study[f"weight_{m}"].mean() for m in scores["model"]]
        tables["deep"].append(scores.assign(asset=asset))
        tables["across"].append(across_models(study, h, models=every).assign(asset=asset))
        _, returns = clean_prices(panel, asset)
        signed = study.assign(last_return=returns.reindex(study.index))
        tables["direction"].append(
            direction_scores(signed, h, models=DEEP_MODELS).assign(asset=asset)
        )
        for m in DEEP_MODELS:
            tables["episodes"].append(
                episode_scores(study, h, model=m).assign(model=m, asset=asset)
            )
        if asset == "wti":
            for m in DEEP_MODELS:
                rows = negative_price_scores(study, panel["wti_spot"], h, model=m)
                tables["negative"].append(rows.assign(model=m, asset=asset))
            if h in FUTURES_COLUMN:
                rows = futures_scores(study, panel, h, models=DEEP_MODELS)
                tables["futures"].append(rows.assign(asset=asset))

    ledger_rows = []
    for name, parts in tables.items():
        table = pd.concat(parts, ignore_index=True)
        table = table[["asset", *[c for c in table.columns if c != "asset"]]]
        file = "price_across_models_all" if name == "across" else f"price_deep_{name}"
        file = "price_deep" if name == "deep" else file
        table.to_csv(TABLES / f"{file}.csv", index=False)
        ledger_rows.append(table[["asset", "h", "model"]].drop_duplicates())
    ledger = TABLES / "trial_ledger.csv"
    new = pd.concat(ledger_rows, ignore_index=True).drop_duplicates()
    new = new[new["model"].isin(DEEP_MODELS)].assign(
        spec=SPEC, run_date=str(pd.Timestamp.now().date())
    )
    pd.concat([pd.read_csv(ledger, float_precision="round_trip"), new], ignore_index=True).to_csv(
        ledger, index=False
    )

    cols = ["asset", "h", "model", "n", "mse_ratio", "p_fixed_m", "mean_weight"]
    print(pd.concat(tables["deep"])[cols].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", nargs=3, metavar=("ASSET", "H", "MODEL"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=PRED)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.job:
        asset, h, model = args.job
        run_job(asset, int(h), model, args.device, args.out, args.smoke)
        return
    for asset, h in CELLS:
        for model in DEEP_MODELS:
            run_job(asset, h, model, args.device, args.out)
    score(args.out)


if __name__ == "__main__":
    main()
