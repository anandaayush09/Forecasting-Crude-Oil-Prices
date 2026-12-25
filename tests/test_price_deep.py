import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_live_price import _panel

pytest.importorskip("torch", reason="the deep-learning tests need requirements-dl.txt")
from oilfc.eval import price_deep as module  # noqa: E402
from oilfc.eval.price_deep import DEEP_MODELS, price_deep_study  # noqa: E402


def _origins(start, end):
    idx = _panel().index
    return idx[(idx >= start) & (idx <= end)]


def test_nothing_after_an_origin_changes_its_forecast():
    origins = _origins("2020-12-01", "2021-01-29")
    kwargs = dict(seeds=(0,), epochs=1)
    a = price_deep_study(_panel(), "brent", 5, origins, **kwargs)
    later = _panel()
    later.loc[later.index > origins[-1], "brent_spot"] *= 3.0
    b = price_deep_study(later, "brent", 5, origins, **kwargs)
    cols = [c for m in DEEP_MODELS for c in (m, f"weight_{m}")]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert (a[list(DEEP_MODELS)] > 0).all().all()
    assert a[[f"weight_{m}" for m in DEEP_MODELS]].isin(np.linspace(0, 1, 21)).all().all()


def test_the_validation_fit_is_purged_and_refits_are_yearly(monkeypatch):
    sizes = []

    class Stub:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            assert np.isfinite(X).all() and np.isfinite(y).all()
            sizes.append(len(X))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(module, "SeqResidualRegressor", Stub)
    origins = _origins("2020-11-02", "2021-02-26")  # two calendar years
    out = price_deep_study(_panel(), "brent", 5, origins)
    assert len(sizes) == 2 * 2 * len(DEEP_MODELS)  # years x (weight fit, final fit) x models
    for fit, everything in zip(sizes[::2], sizes[1::2], strict=True):
        assert everything - fit == module.VAL_ROWS + 5
    assert (out["mlp"] == out["price"]).all()


def test_the_job_script_loads_without_arch():
    """Jobs run on an offline Kaggle image that has no `arch`."""
    script = Path(__file__).parents[1] / "experiments" / "price_study_deep.py"
    code = f"import runpy, sys; sys.modules['arch'] = None; runpy.run_path({str(script)!r})"
    subprocess.run([sys.executable, "-c", code], check=True)
