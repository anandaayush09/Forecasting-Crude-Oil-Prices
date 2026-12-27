"""ADR 0016: a longer training history for the volatility transformer."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from oilfc.eval.rolling import expanding_splits
from oilfc.features.pooled import ANCHOR_WITH_IV, ANCHOR_WITHOUT_IV, long_history_tables
from oilfc.models.baselines.vol import forecast_log_linear
from oilfc.models.ml.pooled import LongHistory, pooled_residual_forecast

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

H, SEQ = 5, 8
OVX_START = 500


def _data(n=1400):
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2004-01-01", periods=n)
    vol = 0.02 * np.exp(0.3 * np.sin(np.arange(n) / 40))
    r = pd.Series(rng.normal(0, vol), index=idx)
    panel = pd.DataFrame(
        {"ovx": 100 * vol * np.sqrt(252) * np.exp(rng.normal(0, 0.1, n)), "vix": 20.0}, index=idx
    )
    panel.iloc[:OVX_START, 0] = np.nan  # no implied volatility index yet
    panel.iloc[:200, 1] = np.nan  # no VIX yet
    return panel, r


def _splits(index):
    return expanding_splits(index, index[1150], H, 1)


def test_the_earlier_rows_come_before_ovx_and_never_count_as_the_series_itself():
    panel, r = _data()
    with_ovx, early, window = long_history_tables(panel, r, H, SEQ)
    first = with_ovx.dropna(subset=["y"]).index[0]
    assert first == r.index[OVX_START + 1]  # OVX is lagged one day
    assert early.index.max() < first and early["log_ovx"].isna().all()
    assert with_ovx.index.equals(r.index)  # the splits are positions into it
    assert with_ovx.loc[with_ovx.index < first, ["y", "end"]].isna().all().all()
    assert np.isfinite(early[window].iloc[100:].to_numpy()).all()  # flags, not gaps
    assert early["iv_missing__0"].eq(1).all()


class _Spy:
    val_fraction = 0.15

    def fit(self, X, y):
        self.X, self.y = X, y
        self.n_stop = max(int(len(y) * self.val_fraction), 1)  # as in SeqResidualRegressor
        return self

    def predict(self, X):
        return np.zeros(len(X))


def test_the_twins_stop_on_the_same_rows_and_the_level_is_removed_per_group():
    rng = np.random.default_rng(1)
    for n_recent, n_early in ((983, 4111), (172, 0), (1, 50)):
        flag = np.r_[np.ones(n_early), np.zeros(n_recent)][:, None]
        y = np.r_[rng.normal(0, 0.6, n_early), rng.normal(0, 0.3, n_recent)]
        model = LongHistory(_Spy(), 0, remove_level=True).fit(flag, y).model
        assert model.n_stop == max(int(n_recent * 0.15), 1)
        if n_recent > 1:
            for group in (flag[:, 0] == 1, flag[:, 0] == 0):
                if group.any():
                    np.testing.assert_allclose(model.y[group], y[group] - np.var(y[group]))
        kept = LongHistory(_Spy(), 0, remove_level=False).fit(flag, y).model
        np.testing.assert_array_equal(kept.y, y)


class _Recorder(Ridge):
    val_fraction = 0.15
    flags: list = []

    def fit(self, X, y):
        type(self).flags.append(set(X[:, self.col]))
        return super().fit(X, y)


def _forecast(tables, window, splits, net_class):
    anchors = {"with_ovx": ANCHOR_WITH_IV, "early": ANCHOR_WITHOUT_IV}
    col = window.index("iv_missing__0")
    net_class.col = col

    def factory():
        return LongHistory(net_class(alpha=10.0), col, remove_level=True)

    return pooled_residual_forecast(
        tables, anchors, window, "with_ovx", splits, factory, residual_refit_every=3,
        purge=True, alpha_loss="qlike",
    )  # fmt: skip


def test_only_the_long_arm_trains_on_days_without_ovx_and_both_score_the_same_dates():
    panel, r = _data()
    with_ovx, early, window = long_history_tables(panel, r, H, SEQ)
    splits = _splits(r.index)
    seen, out = {}, {}
    for name, tables in (("short", {"with_ovx": with_ovx}), ("long", {"early": early})):
        net = type(name, (_Recorder,), {"flags": []})
        out[name] = _forecast({"with_ovx": with_ovx} | tables, window, splits, net)
        seen[name] = set().union(*net.flags)
    assert seen["short"] == {0.0} and seen["long"] == {0.0, 1.0}
    assert out["short"]["residual"].notna().equals(out["long"]["residual"].notna())


def test_rows_whose_target_reaches_the_test_block_do_not_move_the_forecast():
    panel, r = _data()
    with_ovx, early, window = long_history_tables(panel, r, H, SEQ)
    splits = _splits(r.index)[:1]
    first_test = r.index[splits[0][1][0]]
    tables = {"with_ovx": with_ovx, "early": early}
    clean = _forecast(tables, window, splits, type("A", (_Recorder,), {"flags": []}))
    bad = {name: t.copy() for name, t in tables.items()}
    bad["with_ovx"].loc[bad["with_ovx"]["end"] >= first_test, "y"] = 50.0
    dirty = _forecast(bad, window, splits, type("B", (_Recorder,), {"flags": []}))
    assert clean["residual"].notna().any()
    pd.testing.assert_frame_equal(clean, dirty)


def test_a_net_that_corrects_nothing_gives_the_headline_and_the_training_mean(monkeypatch):
    pytest.importorskip("torch")
    import vol_dl_long

    class Zero(_Spy):
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(vol_dl_long, "SeqResidualRegressor", Zero)
    panel, r = _data()
    with_ovx, early, window = long_history_tables(panel, r, H, SEQ)
    splits = _splits(r.index)
    y = np.log(r.pow(2).rolling(H).mean().shift(-H) * 252) / 2
    frame = with_ovx
    log_bench = forecast_log_linear(frame, y, splits, ANCHOR_WITH_IV, variance_correction=True)
    raw = forecast_log_linear(frame, y, splits, ANCHOR_WITH_IV)
    args = (with_ovx, early, window, splits, log_bench, raw, {}, 3)
    corr, _ = vol_dl_long.run_arm("corr_long", *args)
    test = splits[0][1]
    np.testing.assert_allclose(corr.iloc[test], log_bench.iloc[test])
    own, _ = vol_dl_long.run_arm("own_long", *args)
    train = splits[0][0]
    np.testing.assert_allclose(own.iloc[test], with_ovx["y"].iloc[train].mean())


def test_identical_forecasts_are_no_evidence_and_a_better_one_helps():
    from dl_long_report import TESTS, score

    rng = np.random.default_rng(2)
    n, h = 600, 5
    truth = 0.3 * np.exp(0.4 * rng.normal(size=n))
    base = np.full(n, truth.mean())
    models = {m: base for _, m, _ in TESTS}
    frame = pd.DataFrame(
        {"y": truth * np.exp(0.05 * rng.normal(size=n)), "benchmark": base} | models
    )
    same = score({("brent", h): frame})
    assert not same["helps"].any() and (same["dm_p"] == 1.0).all()
    better = score({("brent", h): frame.assign(own_long=truth)})
    assert list(better.loc[better["helps"], "model"]) == ["own_long"]
