"""Features of the price study and the live price track (protocol v3)."""

import numpy as np
import pandas as pd

from oilfc.features.exog import exogenous_features, fx_features
from oilfc.models.baselines.vol import har_design


def price_features(panel: pd.DataFrame, returns: pd.Series) -> pd.DataFrame:
    """One row per return date; every value at t is public by the close of t.

    returns: daily log returns of the asset. panel: the release-aligned daily panel, so inventories, the
    dollar, GPR and EPU already carry their release lags. OVX is taken from the previous trading day.
    Stock, GPR and EPU series are current files, not real-time vintages.
    """
    index = returns.index
    out = har_design(returns, panel["ovx"].reindex(index).shift(1))
    for w in (1, 5, 22):
        out[f"ret_{w}"] = returns.rolling(w).sum()
    out["t10y2y"] = panel["t10y2y"].reindex(index).ffill()
    exog = exogenous_features(panel, index)[["log_vix", "stocks_chg_4w", "log_gpr", "log_epu"]]
    out = out.join(exog).join(fx_features(panel, index)[["usd_chg_22"]])
    return out.replace([np.inf, -np.inf], np.nan)
