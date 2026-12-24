"""Development backtest and scores of the price densities (protocol v3, `price_density`).

Three sets of price quantiles per origin at the protocol levels, all built from data public at the origin:
`student_t` (no change in the median, Student-t spread scaled by the headline volatility forecast),
`filtered_hist` (the same scale with the empirical quantiles of the past standardised changes instead of a
fitted t) and `lgbm_conformal` (boosted quantiles with the offsets tracked through a past validation
block). They use the same monthly refit, purge and settings as the live track (`oilfc.live.price`), so an
origin of the backtest equals the live density from the same data. Quantiles are sorted; the share of
origins where the raw boosted quantiles crossed is returned in `crossed`.
"""

import numpy as np
import pandas as pd
from scipy import stats

from oilfc.eval.holdout import development_only
from oilfc.eval.price_study import clean_prices
from oilfc.eval.risk import christoffersen_cc, christoffersen_ind, kupiec_pof, pinball
from oilfc.eval.stat_tests import dm_better_p
from oilfc.eval.targets import TRADING_DAYS, forward_realized_vol
from oilfc.features.price import price_features
from oilfc.live.price import MIN_FIT_ROWS, QUANTILES, VAL_ROWS, VOL_COLS, _lgbm, tracked_quantile
from oilfc.models.baselines.vol import forecast_log_linear, har_design, leverage_design

METHODS = ("student_t", "filtered_hist", "lgbm_conformal")


def quantile_columns(method: str) -> list[str]:
    return [f"{method}|{q}" for q in QUANTILES]


def price_density_study(
    panel: pd.DataFrame,
    asset: str,
    h: int,
    test_start="2012-01-01",
    holdout_start="2025-07-01",
    n_jobs: int = 1,
    clip_vol: bool = False,
    with_lgbm: bool = True,
) -> pd.DataFrame:
    """Backtest of the price densities for one asset and horizon (trading days).

    Returns a frame indexed by origin date with `price`, `actual`, `sigma` (the headline volatility
    forecast for the horizon, as a return standard deviation), `df` (fitted t degrees of freedom),
    `crossed` and the quantile columns of every method in METHODS. Information timing as in
    `oilfc.eval.price_study.price_study`: a month is fitted on rows whose target was realised before it.

    clip_vol: clip the volatility regression's prediction to the range of its training targets, so one
    extreme input cannot extrapolate (B-014); off by default. with_lgbm=False skips the boosted quantiles
    (the slow part) and leaves their columns out.
    """
    panel = development_only(panel, holdout_start)
    price, returns = clean_prices(panel, asset)
    X = price_features(panel, returns)
    y = np.log(price.shift(-h) / price).to_numpy()
    values = price.to_numpy()
    complete = X.notna().all(axis=1).to_numpy()
    month = X.index.to_period("M")
    n = len(X)
    origin_ok = complete & np.isfinite(y) & (X.index >= pd.Timestamp(test_start))

    design = har_design(returns, panel["ovx"].reindex(returns.index).shift(1)).join(
        leverage_design(returns)
    )
    # A 1-day realised volatility is the absolute return, whose log is undefined on flat days, so the
    # 1-day scale comes from the 5-day volatility model (annualised, then scaled by the horizon).
    vol_h = max(h, 5)
    target_vol = np.log(forward_realized_vol(returns, vol_h))
    levels = np.array(QUANTILES)

    out = []
    for m in pd.unique(month[origin_ok]):
        in_month = np.flatnonzero(origin_ok & (month == m))
        cut = int(np.argmax(month == m))
        rows = np.flatnonzero(complete[: max(cut - h, 0)])
        val = rows[-VAL_ROWS:]
        fit = rows[rows < val[0] - h] if len(val) else rows
        if len(val) < VAL_ROWS or len(fit) < MIN_FIT_ROWS:
            continue
        now = values[in_month]

        log_vol = forecast_log_linear(
            design,
            target_vol,
            [(np.arange(cut - vol_h), np.arange(n))],
            VOL_COLS,
            variance_correction=True,
            clip_to_train_range=clip_vol,
        )
        sigma = np.exp(log_vol.to_numpy()) * np.sqrt(h / TRADING_DAYS)
        z = y[rows] / sigma[rows]
        z = z[np.isfinite(z)]
        df, _, scale = stats.t.fit(z, floc=0)
        s = sigma[in_month][:, None]
        student = stats.t.ppf(levels, df, 0, scale)[None, :] * s
        hist = np.quantile(z, levels)[None, :] * s

        methods = [("student_t", student), ("filtered_hist", hist)]
        crossed = np.zeros(len(in_month), dtype=bool)
        if with_lgbm:
            both = pd.concat([X.iloc[val], X.iloc[in_month]])
            raw = np.empty((len(in_month), len(levels)))
            for j, q in enumerate(levels):
                pred = _lgbm(
                    X.iloc[fit], y[fit], both, objective="quantile", alpha=q, n_jobs=n_jobs
                )
                raw[:, j] = pred[len(val) :] + tracked_quantile(y[val] - pred[: len(val)], q)
            crossed = (np.diff(raw, axis=1) < 0).any(axis=1)
            methods.append(("lgbm_conformal", np.sort(raw, axis=1)))

        data = {
            "price": now,
            "actual": values[in_month] * np.exp(y[in_month]),
            "sigma": sigma[in_month],
            "df": df,
            "crossed": crossed,
        }
        for method, log_q in methods:
            for j, col in enumerate(quantile_columns(method)):
                data[col] = now * np.exp(log_q[:, j])
        out.append(pd.DataFrame(data, index=X.index[in_month]))
    if not out:
        raise ValueError(f"{asset} h={h}: no origin has enough training rows")
    return pd.concat(out)


def _quantile_matrix(study: pd.DataFrame, method: str) -> np.ndarray:
    return study[quantile_columns(method)].to_numpy()


def density_losses(study: pd.DataFrame, method: str, scale: str = "price") -> pd.DataFrame:
    """Per-origin losses of one method: summed pinball over the levels, the 90 percent interval score and a
    CRPS approximated from the quantile grid (twice the mean pinball loss).

    scale="price" scores the quantiles in dollars. scale="log" scores log(quantile / last price) against
    the realised log change: quantile losses are invariant to the monotone transform, so this is a valid
    score of the same quantiles, and it is not dominated by the few origins where a volatility spike makes
    a dollar quantile enormous. The grid has 7 levels, so the CRPS is coarse and ranks methods on the same
    grid only.
    """
    q = _quantile_matrix(study, method)
    y = study["actual"].to_numpy()[:, None]
    if scale == "log":
        p = study["price"].to_numpy()[:, None]
        q, y = np.log(q / p), np.log(y / p)
    elif scale != "price":
        raise ValueError(scale)
    pin = pinball(y, q, np.array(QUANTILES)[None, :])
    lo, hi = q[:, QUANTILES.index(0.05)], q[:, QUANTILES.index(0.95)]
    yy = y[:, 0]
    interval = (hi - lo) + 20 * np.maximum(lo - yy, 0) + 20 * np.maximum(yy - hi, 0)
    return pd.DataFrame(
        {"pinball": pin.sum(axis=1), "interval_90": interval, "crps_grid": 2 * pin.mean(axis=1)},
        index=study.index,
    )


def score_densities(
    study: pd.DataFrame, h: int, scale: str = "price", variant: str = "full"
) -> pd.DataFrame:
    """Mean losses of each method, the ratio to `student_t` and the one-sided Harvey-corrected
    Diebold-Mariano p-value that the method has the lower pinball loss than `student_t`.

    `study` is scored as given; `variant` only labels the rows (for example a window without an episode).
    Loss scores carry no claim in protocol v3; they are descriptive.
    """
    base = density_losses(study, "student_t", scale)
    rows = []
    for method in METHODS:
        loss = density_losses(study, method, scale)
        row = {"method": method, "h": h, "scale": scale, "variant": variant, "n": len(study)}
        for col in loss.columns:
            row[col] = float(loss[col].mean())
            row[f"{col}_ratio"] = float(loss[col].mean() / base[col].mean())
        row["p_pinball_hln"] = (
            float("nan")
            if method == "student_t" or len(study) <= 3 * h
            else dm_better_p(base["pinball"].to_numpy(), loss["pinball"].to_numpy(), h)
        )
        row["crossing_rate"] = float(study["crossed"].mean()) if method == "lgbm_conformal" else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def coverage_scores(study: pd.DataFrame, h: int, taus=(0.01, 0.05, 0.95, 0.99)) -> pd.DataFrame:
    """Share of actual prices below each quantile and the Kupiec, independence and conditional-coverage p-values.

    The tests assume independent origins, which overlapping h-day targets violate, so a rejection at
    h > 1 is stronger evidence than the p-value says in one direction and weaker in the other;
    read the hit rates first.
    """
    rows = []
    for method in METHODS:
        q = _quantile_matrix(study, method)
        for tau in taus:
            hits = (study["actual"].to_numpy() < q[:, QUANTILES.index(tau)]).astype(int)
            rows.append(
                {
                    "method": method,
                    "h": h,
                    "tau": tau,
                    "n": len(hits),
                    "hit_rate": float(hits.mean()),
                    "p_kupiec": kupiec_pof(hits, tau)[1],
                    "p_independence": christoffersen_ind(hits)[1],
                    "p_conditional": christoffersen_cc(hits, tau)[1],
                }
            )
    return pd.DataFrame(rows)


def central_coverage_by_group(study: pd.DataFrame, groups: dict[str, np.ndarray]) -> pd.DataFrame:
    """Coverage of the central 90 percent interval (5 to 95 percent quantiles) inside each named group of origins."""
    rows = []
    for method in METHODS:
        q = _quantile_matrix(study, method)
        lo, hi = q[:, QUANTILES.index(0.05)], q[:, QUANTILES.index(0.95)]
        inside = ((study["actual"].to_numpy() >= lo) & (study["actual"].to_numpy() <= hi)).astype(
            float
        )
        for name, mask in groups.items():
            if mask.sum():
                rows.append(
                    {
                        "method": method,
                        "group": name,
                        "n": int(mask.sum()),
                        "coverage_90": inside[mask].mean(),
                    }
                )
    return pd.DataFrame(rows)
