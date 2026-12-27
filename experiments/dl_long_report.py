"""The tests fixed in ADR 0016, and its linear control.

    python experiments/dl_long_report.py [folder]

Reads the per-origin predictions written by vol_dl_long.py (default results/dl_long/): one file for
each of the 4 arms in each of the 6 cells. It scores nothing until all 24 exist, and stops unless the
forecast origins and the headline forecasts equal those of the clean re-run of ADR 0004.

Main family (12 one-sided DM tests, Holm): `corr_long` and `own_long` against the headline, with
Hansen's SPA per cell over the two (block length h, 1,000 repetitions, seed 0); an arm helps in a cell
only if both p-values are below 0.05. Second family (12 tests, Holm): each long arm against its short
twin. The short arms and the linear control against the headline are reported outside both.
Writes results/tables/dl_long.csv. Development data only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from dl_addendum_report import one_sided_p  # noqa: E402

from oilfc.eval.holdout import assert_development_only, development_only  # noqa: E402
from oilfc.eval.losses import qlike  # noqa: E402
from oilfc.eval.multiplicity import holm_adjust  # noqa: E402
from oilfc.eval.rolling import expanding_splits  # noqa: E402
from oilfc.eval.spa import spa_pvalue  # noqa: E402
from oilfc.eval.targets import forward_realized_vol  # noqa: E402
from oilfc.features.pooled import ANCHOR_WITH_IV, long_history_channels  # noqa: E402

ARMS = ("corr_short", "own_short", "corr_long", "own_long")
CELLS = [(a, h) for a in ("brent", "wti") for h in (5, 22, 66)]
REFERENCE = ROOT / "results" / "dl_addendum_cleancomp"
# (family, model, what it is tested against)
TESTS = [
    ("main", "corr_long", "benchmark"),
    ("main", "own_long", "benchmark"),
    ("longer history", "corr_long", "corr_short"),
    ("longer history", "own_long", "own_short"),
    ("reported", "corr_short", "benchmark"),
    ("reported", "own_short", "benchmark"),
    ("reported", "linear_long", "benchmark"),
]


def linear_control(panel: pd.DataFrame, r: pd.Series, h: int, splits) -> pd.Series:
    """Log volatility forecast of the headline regression fitted on every day from 1987.

    OVX is 0 with `iv_missing` = 1 before the index exists. The variance correction is the variance of
    the training errors on the days with OVX, the days the forecasts are made for.
    """
    cols = [*ANCHOR_WITH_IV, "iv_missing"]
    X = long_history_channels(panel, r)[cols].copy()
    X["log_ovx"] = X["log_ovx"].fillna(0.0)
    y = np.log(forward_realized_vol(r, h))
    out = pd.Series(np.nan, index=X.index)
    for train, test in splits:
        data = X.iloc[train].join(y.iloc[train].rename("y")).dropna()
        design = np.column_stack([np.ones(len(data)), data[cols].to_numpy()])
        beta = np.linalg.lstsq(design, data["y"].to_numpy(), rcond=None)[0]
        errors = data["y"].to_numpy() - design @ beta
        s2 = float(np.var(errors[data["iv_missing"].to_numpy() == 0]))
        block = X.iloc[test]
        out.iloc[test] = np.column_stack([np.ones(len(block)), block.to_numpy()]) @ beta + s2
    return out


def read_cell(folder: Path, reference: Path, asset: str, h: int) -> pd.DataFrame:
    """y, benchmark and the four arms of one cell, checked against each other and the reference."""
    cell = None
    for arm in ARMS:
        df = pd.read_csv(folder / f"dl_long_predictions_{asset}_{h}d_m-{arm}.csv", index_col=0)
        if cell is None:
            cell = df
            continue
        same = df.index.equals(cell.index) and np.allclose(
            df[["y", "benchmark"]], cell[["y", "benchmark"]], rtol=1e-9
        )
        if not same:
            sys.exit(f"{asset} {h}d: {arm} has other origins or another headline than {ARMS[0]}")
        cell[arm] = df[arm]
    ref = pd.read_csv(reference / f"dl_addendum_predictions_{asset}_{h}d.csv", index_col=0)
    if not (cell.index.equals(ref.index) and np.allclose(cell["benchmark"], ref["benchmark"])):
        sys.exit(f"{asset} {h}d: the origins or the headline differ from {reference.name}")
    if not np.isfinite(cell.to_numpy()).all():
        sys.exit(f"{asset} {h}d: a forecast is missing")
    return cell


def score(cells: dict[tuple[str, int], pd.DataFrame]) -> pd.DataFrame:
    """One row per test and cell. Each frame has y, benchmark and every model named in TESTS."""
    rows, spa = [], {}
    for (asset, h), df in cells.items():
        q = {c: qlike(df["y"], df[c]) for c in df.columns if c != "y"}
        for family, model, reference in TESTS:
            p = one_sided_p(q[reference], q[model], h)
            rows.append({
                "asset": asset, "horizon": h, "family": family, "model": model,
                "reference": reference, "n": len(df), "qlike": q[model].mean(),
                "qlike_reference": q[reference].mean(),
                "gain_pct": 100 * (1 - q[model].mean() / q[reference].mean()),
                "dm_p": p if p == p else 1.0,  # identical forecasts are no evidence
            })  # fmt: skip
        main = {m: q[m] for f, m, _ in TESTS if f == "main"}
        spa[(asset, h)] = spa_pvalue(q["benchmark"], pd.DataFrame(main), block_size=h)
    t = pd.DataFrame(rows)
    t["dm_p_holm"] = np.nan
    for family in ("main", "longer history"):
        member = t["family"] == family
        t.loc[member, "dm_p_holm"] = holm_adjust(t.loc[member, "dm_p"].to_numpy())
    t["spa_p_cell"] = [spa[(a, h)] for a, h in zip(t["asset"], t["horizon"], strict=True)]
    t["helps"] = (t["family"] == "main") & (t["dm_p_holm"] < 0.05) & (t["spa_p_cell"] < 0.05)
    return t


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "dl_long"
    missing = [
        f"{a}_{h}d_m-{arm}"
        for a, h in CELLS
        for arm in ARMS
        if not (folder / f"dl_long_predictions_{a}_{h}d_m-{arm}.csv").exists()
    ]
    if missing:
        sys.exit(f"{len(missing)} of 24 prediction files are missing, nothing scored: {missing}")

    panel = pd.read_parquet(ROOT / "data" / "processed" / "panel_daily.parquet")
    panel.index = pd.to_datetime(panel.index)
    cells = {}
    for asset, h in CELLS:
        df = read_cell(folder, REFERENCE, asset, h)
        price = panel[f"{asset}_spot"]
        r = development_only(np.log(price.where(price > 0).dropna()).diff().dropna(), "2025-07-01")
        assert_development_only(r.index, "2025-07-01")
        splits = expanding_splits(r.index, pd.Timestamp("2012-01-01"), h, 1)
        control = np.exp(linear_control(panel, r, h, splits))
        control.index = control.index.strftime("%Y-%m-%d")
        df["linear_long"] = control.reindex(df.index)
        cells[(asset, h)] = df

    t = score(cells)
    t.to_csv(ROOT / "results" / "tables" / "dl_long.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 20)
    print(t.round(4).to_string(index=False))
    print("arms that help (Holm p < 0.05 and SPA p < 0.05):", int(t["helps"].sum()))
    longer = (t["family"] == "longer history") & (t["dm_p_holm"] < 0.05)
    print("long arms that beat their short twin (Holm p < 0.05):", int(longer.sum()))


if __name__ == "__main__":
    main()
