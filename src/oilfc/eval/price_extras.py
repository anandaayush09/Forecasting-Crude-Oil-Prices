"""Secondary scores of the price study (protocol v3): futures benchmark, direction, the negative-price day
and episodes. They read the origin-level forecasts of `oilfc.eval.price_study`; nothing is refitted.
"""

import numpy as np
import pandas as pd
from scipy import stats

from oilfc.eval.stat_tests import dm_better_p

NEGATIVE_DAY = pd.Timestamp("2020-04-20")  # EIA WTI spot -36.98
FUTURES_END = pd.Timestamp("2024-04-05")  # EIA stopped publishing the contracts
FUTURES_COLUMN = {22: "wti_fut1", 66: "wti_fut4"}
EPISODES = {
    "oil_glut": ("2014-07-01", "2016-02-29"),
    "covid": ("2020-02-01", "2020-06-30"),
    "war_2022": ("2022-02-01", "2022-09-30"),
}


def _ratio_and_p(study: pd.DataFrame, model: str, h: int, base: str = "no_change") -> dict:
    se_base = (study[base] - study["actual"]) ** 2
    se = (study[model] - study["actual"]) ** 2
    return {
        "n": len(study),
        "mse_ratio": float(se.mean() / se_base.mean()),
        "p_hln": dm_better_p(se_base.to_numpy(), se.to_numpy(), h)
        if len(study) > 3 * h
        else np.nan,
    }


def futures_scores(
    study: pd.DataFrame,
    panel: pd.DataFrame,
    h: int,
    models=("drift", "ar_direct", "ridge", "lgbm", "ridge_lgbm_mean"),
) -> pd.DataFrame:
    """WTI futures as a benchmark on the origins where both it and the model exist (h = 22 or 66 only).

    The forecast of the price h days ahead is the settlement of contract 1 (h = 22) or 4 (h = 66) on the
    origin date. Only origins with a fresh published settlement up to 2024-04-05 enter, and every model and
    benchmark is scored on that same set. Ratios are to no_change.
    """
    col = FUTURES_COLUMN[h]
    fut = panel[col].reindex(study.index)
    fresh = (
        (panel[f"{col}_age"].reindex(study.index) == 0) & (fut > 0) & (study.index <= FUTURES_END)
    )
    common = study.loc[fresh].assign(futures=fut[fresh])
    rows = [{"model": m, "h": h, **_ratio_and_p(common, m, h)} for m in ("futures", *models)]
    return pd.DataFrame(rows)


def _hit(forecast_up: np.ndarray, actual_up: np.ndarray) -> np.ndarray:
    return (forecast_up == actual_up).astype(float)


def pesaran_timmermann(forecast_up: np.ndarray, actual_up: np.ndarray) -> tuple[float, float]:
    """Pesaran-Timmermann directional test: statistic and one-sided p (NaN for a forecast of constant sign).

    The test treats origins as independent. With overlapping h-day targets its p-value is far too small
    (a long-horizon forecast that mostly says "down" in a falling sample looks significant), so read the
    block-bootstrap p against always-up instead.
    """
    n = len(actual_up)
    py, px = actual_up.mean(), forecast_up.mean()
    if px in (0.0, 1.0) or py in (0.0, 1.0):
        return float("nan"), float("nan")
    p = _hit(forecast_up, actual_up).mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_star = (
        (2 * py - 1) ** 2 * px * (1 - px) / n
        + (2 * px - 1) ** 2 * py * (1 - py) / n
        + 4 * px * py * (1 - px) * (1 - py) / n**2
    )
    denom = v_p - v_star
    if denom <= 0:
        return float("nan"), float("nan")
    stat = (p - p_star) / np.sqrt(denom)
    return float(stat), float(stats.norm.sf(stat))


def _block_bootstrap_p(diff: np.ndarray, block: int, reps: int = 1000, seed: int = 0) -> float:
    """One-sided p that the mean of `diff` is above zero, circular block bootstrap of the centred series."""
    n = len(diff)
    rng = np.random.default_rng(seed)
    centred = diff - diff.mean()
    starts = rng.integers(0, n, size=(reps, -(-n // block)))
    idx = (starts[:, :, None] + np.arange(block)) % n
    boot = centred[idx.reshape(reps, -1)[:, :n]].mean(axis=1)
    return float((np.sum(boot >= diff.mean()) + 1) / (reps + 1))


def direction_scores(
    study: pd.DataFrame, h: int, models=("ridge_lgbm_mean", "ridge", "lgbm", "ar_direct")
) -> pd.DataFrame:
    """Hit rate of the sign of the forecast change against always-up and last-sign rules.

    study needs a `last_return` column (log return of the origin day). A zero change counts as not up.
    `p_vs_always_up` is the block-bootstrap p (block length h) that the model's hit rate exceeds always-up.
    """
    price, actual = study["price"].to_numpy(), study["actual"].to_numpy()
    actual_up = actual > price
    always_up = np.ones(len(study), dtype=bool)
    last_sign = (study["last_return"] > 0).to_numpy()
    rows = [
        {"model": "always_up", "hit_rate": _hit(always_up, actual_up).mean()},
        {"model": "last_sign", "hit_rate": _hit(last_sign, actual_up).mean()},
    ]
    base_hit = _hit(always_up, actual_up)
    for m in models:
        up = study[m].to_numpy() > price
        hit = _hit(up, actual_up)
        stat, p_pt = pesaran_timmermann(up, actual_up)
        rows.append(
            {
                "model": m,
                "hit_rate": hit.mean(),
                "share_up": up.mean(),
                "pt_stat": stat,
                "p_pt": p_pt,
                "p_vs_always_up": _block_bootstrap_p(hit - base_hit, h),
            }
        )
    out = pd.DataFrame(rows)
    out.insert(0, "h", h)
    out["n"] = len(study)
    return out


def _spans_negative_day(study: pd.DataFrame, price_index: pd.DatetimeIndex, h: int) -> np.ndarray:
    """True for origins whose window from the origin to the target date contains the negative-price day."""
    pos = price_index.get_indexer(study.index)
    start = study.index.to_numpy()
    end = price_index[pos + h].to_numpy()
    return (start < np.datetime64(NEGATIVE_DAY)) & (end >= np.datetime64(NEGATIVE_DAY))


def negative_price_scores(
    study: pd.DataFrame, raw_price: pd.Series, h: int, model: str = "ridge_lgbm_mean"
) -> pd.DataFrame:
    """The WTI negative-price rule: primary (day dropped), drop every origin touching the day, and dollar differences.

    raw_price: the EIA WTI spot including the negative day. `dollar_differences` keeps the day: an origin
    whose window contains it is scored against the price h trading days ahead on the full calendar,
    with the forecasts as made (they come from the series without the day), in dollars.
    """
    valid = raw_price.where(raw_price > 0).dropna().index
    touching = _spans_negative_day(study, valid, h)
    rows = [{"variant": "primary_drop_day", **_ratio_and_p(study, model, h)}]
    rows.append(
        {"variant": "drop_touching_origins", **_ratio_and_p(study.loc[~touching], model, h)}
    )

    full = raw_price.dropna()
    keep = study.copy()
    pos = full.index.get_indexer(keep.index)
    keep["actual"] = full.to_numpy()[pos + h]
    rows.append({"variant": "keep_day_dollar_differences", **_ratio_and_p(keep, model, h)})
    out = pd.DataFrame(rows)
    out.insert(0, "h", h)
    out["origins_touching"] = int(touching.sum())
    return out


def episode_scores(study: pd.DataFrame, h: int, model: str = "ridge_lgbm_mean") -> pd.DataFrame:
    """Ratio to no_change on the full window, each episode, and the full window without that episode.

    The Diebold-Mariano p-value is the Harvey-corrected one-sided p, a descriptive number on short
    samples; episode results carry no claim.
    """
    rows = [{"window": "full", **_ratio_and_p(study, model, h)}]
    for name, (a, b) in EPISODES.items():
        inside = (study.index >= pd.Timestamp(a)) & (study.index <= pd.Timestamp(b))
        if inside.sum() > 3 * h:
            rows.append({"window": name, **_ratio_and_p(study.loc[inside], model, h)})
        if (~inside).sum() > 3 * h:
            rows.append({"window": f"without_{name}", **_ratio_and_p(study.loc[~inside], model, h)})
    out = pd.DataFrame(rows)
    out.insert(0, "h", h)
    return out
