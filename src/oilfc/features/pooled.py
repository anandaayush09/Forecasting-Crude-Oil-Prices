"""Per-series inputs for the pooled net of Stage B (ADR 0004) and the long-history net (ADR 0016)."""

import numpy as np
import pandas as pd

from oilfc.eval.targets import forward_realized_vol
from oilfc.features.vol import daily_channels, lag_window
from oilfc.models.baselines.vol import leverage_design

# Brent and WTI use OVX, EUR per USD uses EVZ, the other companions have no implied volatility index.
ANCHOR_WITH_IV = [
    "log_rv_5", "log_rv_22", "log_rv_63", "neg_ret_1", "neg_ret_5", "neg_ret_22", "log_ovx",
]  # fmt: skip
ANCHOR_WITHOUT_IV = [c for c in ANCHOR_WITH_IV if c != "log_ovx"]
# `log_iv` is the series' own implied volatility, 0 where it has none, and `iv_missing` is 1 there.
POOL_CHANNELS = ["ret_1", "abs_ret", "log_rv_5", "log_rv_22", "log_iv", "log_vix", "iv_missing"]
# ADR 0016: one series over its whole history. OVX enters as its gap to recent volatility and VIX as
# log(VIX / 20); before an index exists the value is 0 and the flag beside it is 1.
LONG_CHANNELS = [
    "ret_1", "abs_ret", "log_rv_5", "log_rv_22", "log_rv_63", "iv_gap", "log_vix", "iv_missing",
    "vix_missing",
]  # fmt: skip


def pooled_channels(
    returns: pd.Series,
    iv: pd.Series | None,
    vix: pd.Series,
    series: str,
    series_names: list[str],
) -> pd.DataFrame:
    """Anchor design columns, the POOL_CHANNELS and a one-hot column per series, for one series.

    returns: daily log returns of the series, indexed by the date each return is public.
    iv: the series' own implied volatility (index level, not logged) on the same dates, NaN where the
    index does not exist; None for a series without one. vix: the VIX level on the same dates.
    Implied volatility and VIX are delayed one trading day (the strict timing of the headline), so
    every value at t uses information up to and including t. The one-hot columns are constants: through
    the first layer of the net they act as a learned embedding of the series.
    """
    panel = pd.DataFrame(
        {
            "ovx": np.nan if iv is None else iv.reindex(returns.index),
            "vix": vix.reindex(returns.index),
        }
    )
    out = daily_channels(panel, returns, ovx_lag=1).join(leverage_design(returns))
    out["iv_missing"] = out["log_ovx"].isna().astype(float)
    out["log_iv"] = out["log_ovx"].fillna(0.0)
    for name in series_names:
        out[f"is_{name}"] = float(name == series)
    return out


def long_history_channels(panel: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    """The LONG_CHANNELS and the anchor design columns of one series, from its first return.

    panel needs `ovx` and `vix` (index levels, not logged); returns are daily log returns indexed by the
    date each is public. OVX and VIX are delayed one trading day (the strict timing of the headline), so
    every value at t uses information up to and including t. `log_ovx` stays NaN before the index exists,
    so that the headline anchor never sees a filled value.
    """
    out = daily_channels(panel, returns, ovx_lag=1).join(leverage_design(returns))
    out["iv_missing"] = out["log_ovx"].isna().astype(float)
    out["vix_missing"] = out["log_vix"].isna().astype(float)
    out["iv_gap"] = (out["log_ovx"] - out["log_rv_22"]).fillna(0.0)
    out["log_vix"] = (out["log_vix"] - np.log(20.0)).fillna(0.0)
    return out


def pooled_table(frame: pd.DataFrame, returns: pd.Series, h: int) -> pd.DataFrame:
    """Adds the target `y` (log realised volatility over the next h returns) and `end`, the date of the
    last return that target uses. A training row is usable by a test origin only if its `end` lies before
    that origin."""
    out = frame.copy()
    out["y"] = np.log(forward_realized_vol(returns, h))
    out["end"] = pd.Series(returns.index, index=returns.index).shift(-h)
    return out


def long_history_tables(panel: pd.DataFrame, returns: pd.Series, h: int, seq_len: int):
    """The series with OVX, the earlier rows and the window column names of one series (ADR 0016).

    The first table keeps every date of `returns` (the splits are positions into it) but has no target
    before OVX starts, so those rows never train as part of it and are never scored. The second holds
    only those earlier rows.
    """
    frame = long_history_channels(panel, returns)
    window = lag_window(frame, LONG_CHANNELS, seq_len)
    table = pooled_table(frame[ANCHOR_WITH_IV].join(window), returns, h)
    before = table.index < frame["log_ovx"].first_valid_index()
    with_ovx = table.copy()
    with_ovx.loc[before, "y"] = np.nan
    with_ovx.loc[before, "end"] = pd.NaT
    return with_ovx, table[before], list(window.columns)
