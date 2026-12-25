"""The two deep candidates of the price study (protocol v3): `mlp` and `patch_transformer`.

Both see the last 64 days with complete inputs of what ridge and LightGBM see (`price_features`), predict
the h-day log return f, and correct no_change with a shrinkage weight: P[t] * exp(w * f). `mlp` is the
control without attention. Networks are refitted once a year, at the first trading day of the month of the
year's first origin, on targets realised before it. The weight is chosen on the last 504 such rows with a
net fitted on the earlier rows less h. The 500-row fit minimum of the linear models does not apply: the
64-day window removes rows. Network settings are those of the volatility residual experiment
(experiments/vol_residual_seq.py), none tuned on a price result.
"""

import numpy as np
import pandas as pd

from oilfc.eval.holdout import development_only
from oilfc.eval.price_study import clean_prices
from oilfc.features.price import price_features
from oilfc.features.vol import lag_window
from oilfc.live.price import VAL_ROWS, _weight
from oilfc.models.dl.residual_seq import SeqResidualRegressor

DEEP_MODELS = ("mlp", "patch_transformer")
SEQ_LEN = 64
NET = dict(d_model=32, n_heads=4, n_layers=2, patch_len=8, mlp_hidden=48, dropout=0.1, lr=3e-3,
           weight_decay=1e-2, batch_size=256, patience=15)  # fmt: skip
ARCH = {"mlp": "mlp", "patch_transformer": "transformer"}


def price_deep_study(
    panel: pd.DataFrame,
    asset: str,
    h: int,
    origins: pd.DatetimeIndex,
    holdout_start="2025-07-01",
    seeds=range(5),
    epochs: int = 80,
    device: str = "cpu",
    models=DEEP_MODELS,
) -> pd.DataFrame:
    """Forecasts of the networks in `models` at `origins` (sorted dates, h in trading days).

    Returns a frame indexed by origin with `price`, `actual`, and per model its price forecast and
    `weight_{model}`. Information timing: inputs are public by the close of the origin, and a year's nets
    and weights use only targets realised before that year's first origin month. The panel is cut before
    `holdout_start` first.
    """
    panel = development_only(panel, holdout_start)
    price, returns = clean_prices(panel, asset)
    X = price_features(panel, returns)
    y = np.log(price.shift(-h) / price).to_numpy()
    values = price.to_numpy()
    window = lag_window(X[X.notna().all(axis=1)], list(X.columns), SEQ_LEN).dropna()
    ok = X.index.isin(window.index)
    window = window.reindex(X.index).to_numpy(dtype=np.float32)
    where = X.index.get_indexer(origins)
    if (where < 0).any() or not ok[where].all() or not np.isfinite(y[where]).all():
        raise ValueError(f"{asset} h={h}: an origin has no complete window or no realised target")

    out = []
    for year in pd.unique(origins.year):
        group = origins[origins.year == year]
        pos = X.index.get_indexer(group)
        cut = X.index.searchsorted(group[0].replace(day=1))
        rows = np.flatnonzero(ok[: max(cut - h, 0)])
        val = rows[-VAL_ROWS:]
        fit = rows[rows < val[0] - h] if len(val) else rows
        if len(val) < VAL_ROWS or not len(fit):
            raise ValueError(f"{asset} h={h} {year}: only {len(rows)} training rows")
        now = values[pos]
        cols = {"price": now, "actual": now * np.exp(y[pos])}
        for name in models:
            kwargs = dict(
                arch=ARCH[name], seq_len=SEQ_LEN, n_channels=X.shape[1], seeds=seeds,
                epochs=epochs, device=device, **NET,
            )  # fmt: skip
            net = SeqResidualRegressor(**kwargs).fit(window[fit], y[fit])
            w = _weight(net.predict(window[val]), values[val], y[val])[0]
            net = SeqResidualRegressor(**kwargs).fit(window[rows], y[rows])
            cols[f"weight_{name}"] = w
            cols[name] = now * np.exp(w * net.predict(window[pos]))
        out.append(pd.DataFrame(cols, index=group))
    return pd.concat(out)
