"""Arm C sensitivity re-runs: the D1/D2 flags of the window script and the per-model merge of D3 runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from dl_merge_models import merge_pieces  # noqa: E402
from vol_ovx_timing import forecasts  # noqa: E402


def _panel(n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2005-01-03", periods=n)
    price = 60 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    ovx = 35 * np.exp(rng.normal(0, 0.2, n))
    return pd.DataFrame({"brent_spot": price, "ovx": ovx}, index=idx)


@pytest.fixture(scope="module")
def panel():
    return _panel()


def test_flags_are_off_by_default_and_change_only_the_models_they_touch(panel):
    default = forecasts("brent", 5, panel, 504)
    off = forecasts("brent", 5, panel, 504, robust_garch=False, clip=False)
    pd.testing.assert_frame_equal(default, off)
    on = forecasts("brent", 5, panel, 504, robust_garch=True, clip=True)
    assert list(on.columns) == list(default.columns)
    assert np.isfinite(on.to_numpy()).all()
    # the naive forecast and the raw OVX columns do not depend on either fix
    common = default.index.intersection(on.index)
    for col in ("y", "naive", "ovx_raw_lag0", "ovx_raw_lag1"):
        pd.testing.assert_series_equal(default.loc[common, col], on.loc[common, col])


def _piece(models: dict[str, float], index) -> pd.DataFrame:
    df = pd.DataFrame({"y": 1.0, "benchmark": 2.0}, index=index)
    for name, value in models.items():
        df[name] = value
    return df


def test_merge_joins_models_on_the_origin_date_and_keeps_common_origins():
    idx = pd.date_range("2020-01-01", periods=5)
    a = _piece({"gru_seq": 1.1}, idx)
    b = _piece({"mlp_seq": 1.2}, idx[1:])  # one origin fewer
    merged = merge_pieces([a, b])
    assert list(merged.columns) == ["y", "benchmark", "gru_seq", "mlp_seq"]
    assert list(merged.index) == list(idx[1:])


def test_merge_refuses_pieces_with_a_different_benchmark():
    idx = pd.date_range("2020-01-01", periods=3)
    a = _piece({"gru_seq": 1.1}, idx)
    b = _piece({"mlp_seq": 1.2}, idx)
    b["benchmark"] = 2.5
    with pytest.raises(ValueError, match="benchmark"):
        merge_pieces([a, b])
