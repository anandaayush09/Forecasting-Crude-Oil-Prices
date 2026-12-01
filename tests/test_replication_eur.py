"""EUR per USD replication (ADR 0013): panel layout and the comparison table, on synthetic data."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "rep", ROOT / "experiments" / "vol_replication_eur.py"
)
rep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rep)


def test_the_panel_has_the_columns_the_shared_code_expects(tmp_path):
    idx = pd.bdate_range("2010-01-01", periods=50)
    pd.DataFrame({"eur": np.linspace(1.2, 1.3, 50)}, index=idx).to_parquet(tmp_path / "eur.parquet")
    pd.DataFrame({"evz": np.linspace(8, 9, 50)}, index=idx).to_parquet(tmp_path / "evz.parquet")
    p = rep.eur_panel(tmp_path)
    assert (
        list(p.columns) == ["eur_spot", "ovx"] and p.index.is_monotonic_increasing and len(p) == 50
    )


def test_the_comparison_reports_a_positive_gain_when_the_headline_is_closer():
    rng = np.random.default_rng(0)
    n = 400
    y = np.exp(rng.normal(-2.3, 0.3, n))
    df = pd.DataFrame({"y": y, rep.HEADLINE: y * np.exp(rng.normal(0, 0.05, n))})
    for b in rep.BENCH:
        df[b] = y * np.exp(rng.normal(0, 0.4, n))
    t = rep.compare(df, 5)
    assert list(t.benchmark) == rep.BENCH and (t.gain_pct > 0).all() and (t.dm_p < 0.05).all()
