"""Development backtest of the price study (protocol v3, `price_study`).

One row per origin: the last price, the realised price h trading days later and the price forecast of every
model. Models are refitted at the first trading day of each month on targets realised before that day, with
the same settings, shrinkage weights and purge as the live track (`oilfc.live.price`), so one origin of the
backtest equals the live forecast made from the same data. The panel is cut before the holdout first, so no
target or input on or after 2025-07-01 is read.

Benchmarks fitted here, all on the rows the models use: `no_change` (the last price), `drift` (mean past
h-day log return), `ar_direct` (OLS of the h-day log return on the 1, 5 and 22-day log returns).
Prices are point-sampled levels on the EIA spot series. A day with a non-positive price (WTI, 2020-04-20) is
dropped and returns run from the last valid price, the same for every model and benchmark.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from oilfc.eval.holdout import development_only
from oilfc.eval.stat_tests import dm_better_p, dm_fixed_m_better_p, select_fixed_m
from oilfc.features.price import price_features
from oilfc.live.price import (
    MIN_FIT_ROWS,
    RIDGE_ALPHAS,
    VAL_ROWS,
    _lgbm,
    _ridge,
    _weight,
)

MODELS = ("no_change", "drift", "ar_direct", "ridge", "lgbm", "ridge_lgbm_mean")
AR_COLS = ["ret_1", "ret_5", "ret_22"]


def clean_prices(panel: pd.DataFrame, asset: str) -> tuple[pd.Series, pd.Series]:
    """Valid (positive) spot prices and their log returns, on the same dates."""
    price = panel[f"{asset}_spot"]
    price = price.where(price > 0).dropna()
    returns = np.log(price).diff().dropna()
    return price.reindex(returns.index), returns


def price_study(
    panel: pd.DataFrame,
    asset: str,
    h: int,
    test_start="2012-01-01",
    holdout_start="2025-07-01",
    window: int | None = None,
    extra: pd.DataFrame | None = None,
    train_start=None,
) -> pd.DataFrame:
    """Backtest of the price study for one asset and horizon (trading days).

    panel: the release-aligned daily panel with `{asset}_spot` and the feature columns.
    Returns a frame indexed by origin date with `price`, `actual` (price h valid days later), `weight_ridge`,
    `weight_lgbm`, and one price forecast column per model in MODELS. Origins start at `test_start`, have
    every input complete and a target before `holdout_start`. Information timing: a row's inputs are public
    by the close of its date; the fit for a month uses only rows whose target was realised before that month.

    window: None for the expanding window. A number keeps only the last `window` such rows at each refit; the
    last quarter of them chooses the shrinkage weights and the rest, less h purged rows, fits, with no
    500-row minimum.

    extra: more feature columns indexed by origin date (protocol v4), already limited to what was public at
    each date. train_start: the first row any fit may use, for an input with a short history.
    """
    panel = development_only(panel, holdout_start)
    price, returns = clean_prices(panel, asset)
    X = price_features(panel, returns)
    if extra is not None:
        X = X.join(extra).replace([np.inf, -np.inf], np.nan)
    y = np.log(price.shift(-h) / price).to_numpy()
    values = price.to_numpy()
    complete = X.notna().all(axis=1).to_numpy()
    month = X.index.to_period("M")
    origin_ok = complete & np.isfinite(y) & (X.index >= pd.Timestamp(test_start))

    n_val = window // 4 if window else VAL_ROWS
    min_fit = 1 if window else MIN_FIT_ROWS

    out = []
    for m in pd.unique(month[origin_ok]):
        in_month = np.flatnonzero(origin_ok & (month == m))
        cut = int(np.argmax(month == m))
        rows = np.flatnonzero(complete[: max(cut - h, 0)])
        if train_start is not None:
            rows = rows[X.index[rows] >= pd.Timestamp(train_start)]
        if window:
            if len(rows) < window:
                continue
            rows = rows[-window:]
        val = rows[-n_val:]
        fit = rows[rows < val[0] - h] if len(val) else rows
        if len(val) < n_val or len(fit) < min_fit:
            continue
        Xo = X.iloc[in_month]
        now = values[in_month]

        scores = {
            a: _weight(_ridge(a, X.iloc[fit], y[fit], X.iloc[val]), values[val], y[val])
            for a in RIDGE_ALPHAS
        }
        alpha = min(scores, key=lambda a: scores[a][1])
        w_ridge = scores[alpha][0]
        ridge = now * np.exp(w_ridge * _ridge(alpha, X.iloc[rows], y[rows], Xo))
        w_lgbm = _weight(_lgbm(X.iloc[fit], y[fit], X.iloc[val]), values[val], y[val])[0]
        lgbm = now * np.exp(w_lgbm * _lgbm(X.iloc[rows], y[rows], Xo))
        ar = LinearRegression().fit(X.iloc[rows][AR_COLS], y[rows]).predict(Xo[AR_COLS])

        out.append(
            pd.DataFrame(
                {
                    "price": now,
                    "actual": values[in_month] * np.exp(y[in_month]),
                    "weight_ridge": w_ridge,
                    "weight_lgbm": w_lgbm,
                    "no_change": now,
                    "drift": now * np.exp(y[rows].mean()),
                    "ar_direct": now * np.exp(ar),
                    "ridge": ridge,
                    "lgbm": lgbm,
                    "ridge_lgbm_mean": (ridge + lgbm) / 2,
                },
                index=X.index[in_month],
            )
        )
    if not out:
        raise ValueError(f"{asset} h={h}: no origin has enough training rows")
    return pd.concat(out)


def score_cell(study: pd.DataFrame, h: int, reps: int = 20000, models=MODELS[1:]) -> pd.DataFrame:
    """Price MSE and MAE of every model against no_change on the origins of one cell.

    Ratios below 1 favour the model. `p_fixed_m` is the one-sided Coroneo-Iacone p-value that the model has
    the lower squared price error (bandwidth from the size check of protocol v3; NaN when no bandwidth
    passes, a horizon without a significance claim). `p_hln` is the Diebold-Mariano p-value with the
    Harvey correction, a sensitivity. Nothing is adjusted for multiplicity here.
    """
    m, size = select_fixed_m(len(study), h, reps=reps)
    base_se = (study["no_change"] - study["actual"]) ** 2
    base_ae = (study["no_change"] - study["actual"]).abs()
    rows = []
    for model in models:
        se = (study[model] - study["actual"]) ** 2
        ae = (study[model] - study["actual"]).abs()
        rows.append(
            {
                "model": model,
                "h": h,
                "n": len(study),
                "mse_ratio": float(se.mean() / base_se.mean()),
                "mae_ratio": float(ae.mean() / base_ae.mean()),
                "m": m,
                "size_at_m": size,
                "p_fixed_m": float("nan")
                if m is None
                else dm_fixed_m_better_p(base_se.to_numpy(), se.to_numpy(), m),
                "p_hln": dm_better_p(base_se.to_numpy(), se.to_numpy(), h),
            }
        )
    return pd.DataFrame(rows)
