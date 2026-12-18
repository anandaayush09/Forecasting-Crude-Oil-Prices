"""Live price forecasts (protocol v3, secondary track): point forecasts and quantiles for the latest origin.

Each model is a correction on the last price: P[t] * exp(w * f), where f predicts log(P[t+h] / P[t]) and
w in [0, 1] is chosen on a past validation block. w = 0 is the no-change forecast. Models are refitted
monthly: training stops at targets realised before the first trading day of the origin's month.
The settings below are fixed before the first forecast and are not tuned on price results.
"""

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from oilfc.eval.targets import TRADING_DAYS, forward_realized_vol
from oilfc.features.price import price_features
from oilfc.models.baselines.vol import forecast_log_linear, har_design, leverage_design

SPEC_VERSION = "price-1"
FIRST_ORIGIN_AFTER = pd.Timestamp("2026-12-07")  # the protocol-v3-frozen tag
HORIZONS = (5, 22)
MODELS = ("no_change", "ridge", "lgbm", "ridge_lgbm_mean")
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
WEIGHTS = np.linspace(0.0, 1.0, 21)
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0)
SEEDS = range(5)
VAL_ROWS = 504  # two years
MIN_FIT_ROWS = 500
TRACKER_RATE = 0.05  # quantile step, as a share of the standard deviation of the calibration errors
LGBM = dict(n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, min_child_samples=50, verbose=-1)  # fmt: skip
VOL_COLS = ["log_rv_5", "log_rv_22", "log_rv_63", "neg_ret_1", "neg_ret_5", "neg_ret_22", "log_ovx"]


def _lgbm(X, y, Xnew, **kwargs) -> np.ndarray:
    """Mean prediction over the seeds."""
    preds = [LGBMRegressor(random_state=s, **LGBM, **kwargs).fit(X, y).predict(Xnew) for s in SEEDS]
    return np.mean(preds, axis=0)


def _ridge(alpha, X, y, Xnew) -> np.ndarray:
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X, y).predict(Xnew)


def _weight(pred: np.ndarray, price: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """Shrinkage weight with the lowest price MSE on the validation block, and that MSE."""
    mse = [float(np.mean((price * (np.exp(w * pred) - np.exp(target))) ** 2)) for w in WEIGHTS]
    best = int(np.argmin(mse))  # ties go to the smaller weight
    return float(WEIGHTS[best]), mse[best]


def tracked_quantile(errors: np.ndarray, q: float) -> float:
    """Offset for a q-quantile forecast from its past errors (actual minus forecast, oldest first).

    Starts from the q-quantile of the first half (split conformal) and then follows the errors of the
    second half one at a time, moving up after a miss above and down after one below.
    """
    half = len(errors) // 2
    theta = float(np.quantile(errors[:half], q))
    step = TRACKER_RATE * float(np.std(errors[:half]))
    for e in errors[half:]:
        theta += step * (q - float(e <= theta))
    return theta


def price_forecast(panel: pd.DataFrame, asset: str, h: int, origin=None) -> dict:
    """Forecasts of the price h trading days after the latest (or the given) origin.

    panel: daily panel with `{asset}_spot` and the feature columns. Only rows up to the origin are read.
    Days with a non-positive price (WTI, 2020-04-20) are dropped and returns run from the last valid one.
    """
    if origin is not None:
        panel = panel.loc[:origin]
    price = panel[f"{asset}_spot"]
    price = price.where(price > 0).dropna()
    returns = np.log(price).diff().dropna()
    price = price.reindex(returns.index)
    X = price_features(panel, returns)
    y = np.log(price.shift(-h) / price).to_numpy()
    complete = X.notna().all(axis=1).to_numpy()
    n = len(X)
    if not complete[-1]:
        raise ValueError(
            f"{asset}: missing inputs at {X.index[-1].date()}: {list(X.columns[X.iloc[-1].isna()])}"
        )

    cut = int(np.argmax(X.index.to_period("M") == X.index[-1].to_period("M")))
    rows = np.flatnonzero(complete[: max(cut - h, 0)])  # targets realised before this month
    val = rows[-VAL_ROWS:]
    fit = (
        rows[rows < val[0] - h] if len(val) else rows
    )  # purge: no fit target reaches the validation block
    if len(val) < VAL_ROWS or len(fit) < MIN_FIT_ROWS:
        raise ValueError(f"{asset}: only {len(rows)} complete training rows for horizon {h}")

    values = price.to_numpy()
    now = float(values[-1])
    last = X.iloc[[-1]]
    out = {"no_change": now}

    scores = {
        a: _weight(_ridge(a, X.iloc[fit], y[fit], X.iloc[val]), values[val], y[val])
        for a in RIDGE_ALPHAS
    }
    alpha = min(scores, key=lambda a: scores[a][1])
    weights = {"ridge": scores[alpha][0]}
    out["ridge"] = now * float(
        np.exp(weights["ridge"] * _ridge(alpha, X.iloc[rows], y[rows], last)[0])
    )
    weights["lgbm"] = _weight(_lgbm(X.iloc[fit], y[fit], X.iloc[val]), values[val], y[val])[0]
    out["lgbm"] = now * float(np.exp(weights["lgbm"] * _lgbm(X.iloc[rows], y[rows], last)[0]))
    out["ridge_lgbm_mean"] = (out["ridge"] + out["lgbm"]) / 2

    # Density benchmark: no change in the median, Student-t spread scaled by the headline volatility forecast
    design = har_design(returns, panel["ovx"].reindex(returns.index).shift(1)).join(
        leverage_design(returns)
    )
    target_vol = np.log(forward_realized_vol(returns, h))
    log_vol = forecast_log_linear(
        design, target_vol, [(np.arange(cut - h), np.arange(n))], VOL_COLS, variance_correction=True
    )
    sigma = np.exp(log_vol.to_numpy()) * np.sqrt(h / TRADING_DAYS)
    z = y[rows] / sigma[rows]
    df, _, scale = stats.t.fit(z[np.isfinite(z)], floc=0)
    student = stats.t.ppf(QUANTILES, df, 0, scale) * sigma[-1]

    # Quantile candidate: boosted quantiles fitted before the validation block, offsets tracked through it
    both = pd.concat([X.iloc[val], last])
    conformal = []
    for q in QUANTILES:
        pred = _lgbm(X.iloc[fit], y[fit], both, objective="quantile", alpha=q)
        conformal.append(pred[-1] + tracked_quantile(y[val] - pred[:-1], q))

    return {
        "price": {m: round(out[m], 6) for m in MODELS},
        "weights": weights,
        "ridge_alpha": alpha,
        "student_t_df": round(float(df), 4),
        "quantiles": {
            "no_change_student_t": [round(float(v), 6) for v in now * np.exp(student)],
            "lgbm_conformal": [round(float(v), 6) for v in now * np.exp(np.sort(conformal))],
        },
        "training_rows": len(rows),
    }


def price_record(
    panel: pd.DataFrame, asset: str, origin=None, code_version: str | None = None
) -> dict:
    """The record of one asset and origin, ready for `oilfc.live.records.write_forecast`."""
    price = panel[f"{asset}_spot"]
    price = price.where(price > 0).dropna()
    if origin is not None:
        price = price.loc[:origin]
    return {
        "asset": asset,
        "origin_date": str(price.index[-1].date()),
        "ovx_date_used": str(price.index[-2].date()),
        "horizons": {str(h): price_forecast(panel, asset, h, origin=origin) for h in HORIZONS},
        "quantile_levels": list(QUANTILES),
        "code_version": code_version,
        "spec_version": SPEC_VERSION,
    }
