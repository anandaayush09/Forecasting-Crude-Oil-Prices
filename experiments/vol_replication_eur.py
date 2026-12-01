"""Replication of the headline on EUR per USD with the EVZ index (ADR 0013).

    .venv/Scripts/python.exe experiments/vol_replication_eur.py

Same code and same rule as for Brent and WTI (`vol_ovx_timing.forecasts`): the headline against naive, HAR,
leverage HAR, GARCH-t and GJR-t at 5, 22 and 66 days, EVZ of the previous trading day, nothing re-tuned.
Needs data/raw/eur.parquet and data/raw/evz.parquet (built by `oilfc.data.build`). Development data only.
Writes results/tables/replication_eur.csv. Run once.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from vol_ovx_timing import forecasts  # noqa: E402

from oilfc.eval.losses import qlike  # noqa: E402
from oilfc.eval.multiplicity import holm_adjust  # noqa: E402
from oilfc.eval.stat_tests import dm_hln  # noqa: E402

HEADLINE = "lhar_ovx_bc_lag1"
BENCH = ["naive", "har_bc", "lhar_bc", "garch_t", "gjr_t"]
HORIZONS = (5, 22, 66)


def eur_panel(raw: Path) -> pd.DataFrame:
    """Columns `eur_spot` (USD per EUR) and `ovx` (the EVZ index in points, so the shared code needs no change)."""
    eur = pd.read_parquet(raw / "eur.parquet")["eur"]
    evz = pd.read_parquet(raw / "evz.parquet")["evz"]
    panel = pd.DataFrame({"eur_spot": eur, "ovx": evz})
    panel.index = pd.to_datetime(panel.index)
    return panel


def compare(df: pd.DataFrame, h: int) -> pd.DataFrame:
    """Headline against each comparator on the common origins: gain in QLIKE (%) and the two-sided DM p-value."""
    q = {m: qlike(df["y"], df[m]) for m in [HEADLINE, *BENCH]}
    rows = []
    for b in BENCH:
        rows.append({"horizon": h, "benchmark": b, "n": len(df), "qlike_headline": q[HEADLINE].mean(),
                     "qlike_benchmark": q[b].mean(),
                     "gain_pct": 100 * (1 - q[HEADLINE].mean() / q[b].mean()),
                     "dm_p": dm_hln(q[b], q[HEADLINE], h)[1]})  # fmt: skip
    return pd.DataFrame(rows)


def main():
    panel = eur_panel(ROOT / "data" / "raw")
    t = pd.concat([compare(forecasts("eur", h, panel), h) for h in HORIZONS], ignore_index=True)
    t["dm_p_holm"] = holm_adjust(t["dm_p"].to_numpy())
    t.to_csv(ROOT / "results" / "tables" / "replication_eur.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    five = t[t.horizon == 5]
    ok = bool((five.gain_pct > 0).all() and (five.dm_p_holm < 0.05).all())
    print(
        f"5-day replication rule (lower QLIKE than all five and Holm p < 0.05 against all five): {ok}"
    )


if __name__ == "__main__":
    main()
