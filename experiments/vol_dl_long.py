"""Does a longer training history help the volatility transformer? (ADR 0016)

    python experiments/vol_dl_long.py --asset brent --h 22 --device cuda --models corr_long
    python experiments/vol_dl_long.py --smoke      # 13 monthly splits, 1 seed, 5 epochs, CPU is fine

Four arms, one patch transformer with the Stage A settings. `corr_*` multiply the headline by
exp(alpha * correction); `own_*` forecast by themselves around the training mean. `*_short` train on
the days that have OVX (from 2007), `*_long` also on the earlier days (from 1987). Alpha, early
stopping and the forecasts use only days with OVX, so the twins differ by the earlier rows alone.
Development data only. Writes results/dl_long/ (predictions per origin and the run settings) and prints
no scores: `dl_long_report.py` scores once all files exist.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from vol_dl_addendum import load  # noqa: E402

from oilfc.eval.holdout import assert_development_only, development_only  # noqa: E402
from oilfc.eval.rolling import expanding_splits  # noqa: E402
from oilfc.features.pooled import (  # noqa: E402
    ANCHOR_WITH_IV,
    ANCHOR_WITHOUT_IV,
    LONG_CHANNELS,
    long_history_channels,
    long_history_tables,
    pooled_table,
)
from oilfc.models.baselines.vol import forecast_log_linear  # noqa: E402
from oilfc.models.dl.residual_seq import SeqResidualRegressor  # noqa: E402
from oilfc.models.ml.pooled import LongHistory, pooled_residual_forecast  # noqa: E402

# arm: (what it forecasts, whether the days before OVX also train the net)
ARMS = {
    "corr_short": ("corr", False),
    "own_short": ("own", False),
    "corr_long": ("corr", True),
    "own_long": ("own", True),
}
BOUND = {"corr": 0.5, "own": 3.0}  # largest correction in log volatility


def run_arm(arm, with_ovx, early, window_cols, splits, log_bench, raw, deep, refit_every):
    """Log volatility forecast and alpha of one arm on every test origin."""
    kind, long = ARMS[arm]
    tables = {"with_ovx": with_ovx} | ({"early": early} if long else {})
    anchors = (
        {"with_ovx": ANCHOR_WITH_IV, "early": ANCHOR_WITHOUT_IV}
        if kind == "corr"
        else {"with_ovx": [], "early": []}  # no columns: each series is centred on its own mean
    )
    flag = window_cols.index("iv_missing__0")

    def factory():
        net = SeqResidualRegressor(arch="transformer", bound=BOUND[kind], **deep)
        return LongHistory(net, flag, remove_level=kind == "corr")

    res = pooled_residual_forecast(
        tables, anchors, window_cols, "with_ovx", splits, factory,
        residual_refit_every=refit_every, purge=True, alpha_loss="qlike",
        anchor_shift=log_bench - raw if kind == "corr" else None,
    )  # fmt: skip
    base = log_bench if kind == "corr" else forecast_log_linear(with_ovx, with_ovx["y"], splits, [])
    return base + res["alpha"] * res["residual"], res["alpha"].dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default="brent", choices=["brent", "wti"])
    ap.add_argument("--h", type=int, default=22)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--residual-every", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seq-len", type=int, default=22)
    ap.add_argument("--test-start", default="2012-01-01")
    ap.add_argument("--holdout-start", default="2025-07-01", help="never evaluated here")
    ap.add_argument("--panel", default=str(ROOT / "data" / "processed" / "panel_daily.parquet"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dl_long"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", default="", help="comma-separated arms (default all four)")
    a = ap.parse_args()

    import torch

    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    seeds = tuple(range(1 if a.smoke else a.seeds))
    epochs = 5 if a.smoke else a.epochs
    arms = a.models.split(",") if a.models else list(ARMS)
    if set(arms) - set(ARMS):
        raise SystemExit(f"unknown arms {sorted(set(arms) - set(ARMS))}; choose from {list(ARMS)}")
    print(f"device={device} seeds={seeds} epochs={epochs} h={a.h} asset={a.asset}", flush=True)

    panel, r = load(a.asset, a.panel)
    r = development_only(r, a.holdout_start)
    assert_development_only(r.index, a.holdout_start)
    with_ovx, early, window_cols = long_history_tables(panel, r, a.h, a.seq_len)
    y = pooled_table(pd.DataFrame(index=r.index), r, a.h)["y"]
    splits = expanding_splits(r.index, pd.Timestamp(a.test_start), a.h, 1)
    if a.smoke:
        splits = splits[: a.residual_every + 1]
    frame = long_history_channels(panel, r)
    log_bench = forecast_log_linear(frame, y, splits, ANCHOR_WITH_IV, variance_correction=True)
    raw = forecast_log_linear(frame, y, splits, ANCHOR_WITH_IV)
    print(
        f"{len(splits)} monthly splits, {len(window_cols)} window columns, "
        f"{int(with_ovx['y'].notna().sum())} rows with OVX, {len(early)} earlier rows",
        flush=True,
    )

    deep = dict(
        seq_len=a.seq_len, n_channels=len(LONG_CHANNELS), epochs=epochs, seeds=seeds,
        device=device, loss="qlike", patch_len=2,
    )  # fmt: skip
    logs, seconds = {}, {}
    for arm in arms:
        t0 = time.time()
        logs[arm], alpha = run_arm(
            arm, with_ovx, early, window_cols, splits, log_bench, raw, deep, a.residual_every
        )
        seconds[arm] = time.time() - t0
        print(f"{arm}: {seconds[arm]:.0f}s, mean alpha {alpha.mean():.2f}", flush=True)

    df = pd.concat(
        {"y": np.exp(y), "benchmark": np.exp(log_bench)} | {k: np.exp(v) for k, v in logs.items()},
        axis=1,
    ).dropna()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = (
        f"{a.asset}_{a.h}d"
        + (f"_m-{a.models.replace(',', '-')}" if a.models else "")
        + ("_smoke" if a.smoke else "")
    )
    df.to_csv(out / f"dl_long_predictions_{tag}.csv")
    (out / f"dl_long_{tag}.json").write_text(
        json.dumps({"args": vars(a), "device": device, "seeds": list(seeds), "epochs": epochs,
                    "n_splits": len(splits), "seconds": seconds, "adr": "0016"}, indent=2)
    )  # fmt: skip
    print(f"wrote {len(df)} forecast origins to {out / f'dl_long_predictions_{tag}.csv'}")


if __name__ == "__main__":
    main()
