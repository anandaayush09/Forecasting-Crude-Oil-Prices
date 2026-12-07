"""Shrunk residual forecasting on top of a linear anchor (the AR-MoE idea, without the transformer).

The anchor is an OLS forecast of log volatility (for example HAR + OVX). A learned model predicts
what the anchor misses, and a weight alpha in [0, 1], chosen on a time-ordered validation block,
shrinks that correction toward zero. With alpha = 0 the forecast is exactly the anchor, so the
procedure cannot do much worse than its benchmark, and any gain is a clean increment.
"""

from collections.abc import Callable

import numpy as np
import pandas as pd

ALPHAS = np.linspace(0.0, 1.0, 11)
MIN_TRAIN_ROWS = (
    250  # a split with fewer complete training rows is skipped (its forecasts stay NaN)
)


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]


def _predict_ols(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ beta


def _alpha_loss(y_log: np.ndarray, pred_log: np.ndarray, kind: str) -> float:
    """Validation loss used to choose alpha: squared log error, or QLIKE of the volatility forecast."""
    if kind == "mse":
        return float(np.mean((y_log - pred_log) ** 2))
    if kind == "qlike":
        z = np.exp(2 * (y_log - pred_log))  # (realised / forecast) ** 2
        return float(np.mean(z - np.log(z) - 1))
    raise ValueError(f"alpha_loss must be 'mse' or 'qlike', got {kind!r}")


def residual_forecast(
    X: pd.DataFrame,
    y_log: pd.Series,
    splits,
    anchor_cols: list[str],
    feature_cols: list[str],
    model_factory: Callable,
    val_fraction: float = 0.2,
    variance_correction: bool = False,
    residual_refit_every: int = 1,
    purge: int = 0,
    alpha_loss: str = "mse",
    anchor_shift: pd.Series | None = None,
) -> pd.DataFrame:
    """Anchor + alpha * learned residual, for every test origin.

    For each (train, test) split:
      1. Keep the complete training rows; split them in time: fit part, then validation block.
      2. Fit the anchor (OLS on anchor_cols) and the residual model (model_factory(), features
         feature_cols, target = anchor residual) on the fit part only.
      3. Choose alpha on the validation block by squared error of anchor + alpha * residual.
      4. Refit the anchor and the residual model on all training rows; predict the test rows.
    variance_correction: add s2 to both the anchor and the final forecast, where s2 is the variance of
    the validation-block error of anchor + alpha * residual (training data only). This makes the
    log-volatility forecast suitable for QLIKE (see vol.forecast_log_linear).
    residual_refit_every: steps 2, 3 and the residual-model part of step 4 (and s2) run on every
    k-th usable split and are reused in between, while the anchor is refit on all training rows at
    every split. With monthly splits and k = 12 the anchor refits monthly (like the benchmarks) and
    the expensive model yearly. A reused model only ever saw rows older than its own refit.
    purge: drop the last `purge` rows of the fit part before fitting, so that no fit target reaches into
    the validation block (a target h rows ahead needs purge = h; 0 keeps the original behaviour, B-015).
    alpha_loss: "mse" (default) picks alpha by squared error in log volatility; "qlike" by the QLIKE
    loss of the volatility forecast exp(anchor + alpha * residual), the loss the forecasts are scored on.
    anchor_shift: log shift of the benchmark the forecast is composed with (for example its variance
    correction s2, a constant per split, read on the split's first test row). It is added to the anchor
    when alpha is chosen and in the returned anchor and pred, so that alpha is picked on the forecast that
    is scored and alpha = 0 is exactly that benchmark (D3). None keeps the original behaviour.
    Splits with fewer than MIN_TRAIN_ROWS complete training rows are skipped.
    Returns a DataFrame indexed like X with columns anchor, residual, alpha, pred (log volatility),
    NaN outside the test blocks.
    """
    if residual_refit_every < 1:
        raise ValueError("residual_refit_every must be at least 1")
    out = pd.DataFrame(np.nan, index=X.index, columns=["anchor", "residual", "alpha", "pred"])
    need = sorted(set(anchor_cols) | set(feature_cols))
    cache = None  # (final residual model, alpha, s2) from the last residual refit
    usable = 0
    for train, test in splits:
        data = X.iloc[train][need].join(y_log.iloc[train].rename("y")).dropna()
        if len(data) < MIN_TRAIN_ROWS:
            continue
        beta = _ols(data[anchor_cols].to_numpy(), data["y"].to_numpy())
        shift = 0.0 if anchor_shift is None else float(anchor_shift.iloc[test[0]])
        if not np.isfinite(shift):
            shift = 0.0
        if usable % residual_refit_every == 0:
            n_val = max(int(len(data) * val_fraction), 1)
            fit, val = data.iloc[: len(data) - n_val - purge], data.iloc[-n_val:]

            beta_fit = _ols(fit[anchor_cols].to_numpy(), fit["y"].to_numpy())
            res_fit = fit["y"].to_numpy() - _predict_ols(beta_fit, fit[anchor_cols].to_numpy())
            model = model_factory().fit(fit[feature_cols].to_numpy(), res_fit)
            anchor_val = _predict_ols(beta_fit, val[anchor_cols].to_numpy()) + shift
            corr_val = model.predict(val[feature_cols].to_numpy())
            errors = [
                _alpha_loss(val["y"].to_numpy(), anchor_val + a * corr_val, alpha_loss)
                for a in ALPHAS
            ]
            alpha = float(ALPHAS[int(np.argmin(errors))])
            s2 = 0.0
            if variance_correction:
                s2 = float(np.var(val["y"].to_numpy() - anchor_val - alpha * corr_val))

            res_all = data["y"].to_numpy() - _predict_ols(beta, data[anchor_cols].to_numpy())
            model = model_factory().fit(data[feature_cols].to_numpy(), res_all)
            cache = (model, alpha, s2)
        usable += 1
        model, alpha, s2 = cache

        te = X.iloc[test][need]
        ok = te.notna().all(axis=1).to_numpy()
        anchor = np.full(len(te), np.nan)
        corr = np.full(len(te), np.nan)
        anchor[ok] = _predict_ols(beta, te.loc[ok, anchor_cols].to_numpy()) + s2 + shift
        corr[ok] = model.predict(te.loc[ok, feature_cols].to_numpy())
        rows = out.index[test]
        out.loc[rows, "anchor"] = anchor
        out.loc[rows, "residual"] = corr
        out.loc[rows, "alpha"] = alpha
        out.loc[rows, "pred"] = anchor + alpha * corr
    return out
