"""Score frozen live price forecasts once the price h trading days later is published."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from oilfc.live.records import MANIFEST, verify_forecast

COLUMNS = ["asset", "origin_date", "horizon", "model", "forecast", "realised", "squared_error", "absolute_error",
           "pinball", "crps_grid", "interval_score_90", "covered_90", "run_utc"]  # fmt: skip


def density_scores(levels, quantiles, actual: float) -> dict:
    """Mean pinball loss, CRPS from the quantile grid (between the outer levels only), and the interval
    score and coverage of the central 90 percent interval (levels 0.05 and 0.95)."""
    levels, q = np.asarray(levels, dtype=float), np.asarray(quantiles, dtype=float)
    loss = np.maximum(levels * (actual - q), (levels - 1) * (actual - q))
    low, high = q[list(levels).index(0.05)], q[list(levels).index(0.95)]
    score = (high - low) + 20 * max(low - actual, 0.0) + 20 * max(actual - high, 0.0)
    return {
        "pinball": float(loss.mean()),
        "crps_grid": float(2 * np.sum((loss[1:] + loss[:-1]) / 2 * np.diff(levels))),
        "interval_score_90": float(score),
        "covered_90": float(low <= actual <= high),
    }


def score_price(forecast_dir: Path, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per (asset, origin, horizon, model or density). Scores are NaN until the target price exists.
    Raises if a file fails its hash check."""
    rows = []
    for path in sorted(Path(forecast_dir).glob("*.json")):
        if not verify_forecast(path):
            raise ValueError(f"{path.name} does not match its stored hash or the {MANIFEST}")
        c = json.loads(path.read_text(encoding="utf-8"))["content"]
        price = panel[f"{c['asset']}_spot"]
        price = price.where(price > 0).dropna()
        for h, rec in c["horizons"].items():
            pos = (
                price.index.searchsorted(pd.Timestamp(c["origin_date"]), side="right") + int(h) - 1
            )
            actual = float(price.iloc[pos]) if pos < len(price) else np.nan
            base = {"asset": c["asset"], "origin_date": c["origin_date"], "horizon": int(h),
                    "realised": actual, "run_utc": c["run_utc"]}  # fmt: skip
            for model, f in rec["price"].items():
                error = actual - f
                rows.append(base | {"model": model, "forecast": f, "squared_error": error**2,
                                    "absolute_error": abs(error)})  # fmt: skip
            for name, q in rec["quantiles"].items():
                scores = (
                    density_scores(c["quantile_levels"], q, actual) if np.isfinite(actual) else {}
                )
                rows.append(base | {"model": name} | scores)
    return pd.DataFrame(rows, columns=COLUMNS)


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Per asset, horizon and model over scored origins: errors as ratios to no-change, density scores as means."""
    done = scores.dropna(subset=["realised"])
    if done.empty:
        return done
    g = done.groupby(["asset", "horizon", "model"])
    t = g[
        [
            "squared_error",
            "absolute_error",
            "pinball",
            "crps_grid",
            "interval_score_90",
            "covered_90",
        ]
    ].mean()
    t.insert(0, "origins", g.size())
    for loss, name in (("squared_error", "mse_ratio"), ("absolute_error", "mae_ratio")):
        base = t[loss].xs("no_change", level="model")
        t[name] = t[loss] / base.reindex(t.index.droplevel("model")).to_numpy()
    t.loc[t.index.get_level_values("model").str.startswith(("no_change_", "lgbm_conformal")),
          ["squared_error", "absolute_error", "mse_ratio", "mae_ratio"]] = np.nan  # fmt: skip
    return t.drop(columns=["squared_error", "absolute_error"]).reset_index()
