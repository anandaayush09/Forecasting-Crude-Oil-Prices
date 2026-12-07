import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge

from oilfc.eval.rolling import expanding_splits
from oilfc.models.ml.residual import residual_forecast


def _lgbm():
    return LGBMRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, verbose=-1)


def _data(signal=True, n=1800, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2000-01-03", periods=n)
    x, z = rng.normal(size=n), rng.normal(size=n)
    extra = 0.8 * np.sin(2 * z) if signal else 0.0
    y = 1.0 + 0.5 * x + extra + rng.normal(0, 0.1, n)
    return pd.DataFrame({"x": x, "z": z}, index=idx), pd.Series(y, index=idx)


def _splits(X):
    return expanding_splits(X.index, X.index[1200], 1, 3)[:4]


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


def test_a_learnable_residual_is_picked_up_and_beats_the_anchor():
    X, y = _data(signal=True)
    splits = _splits(X)
    out = residual_forecast(X, y, splits, ["x"], ["x", "z"], _lgbm).dropna()
    assert (out["alpha"] >= 0.7).all()
    assert _mse(y.loc[out.index], out["pred"]) < 0.4 * _mse(y.loc[out.index], out["anchor"])


def test_pure_noise_features_are_shrunk_toward_the_anchor():
    X, y = _data(signal=False)
    out = residual_forecast(X, y, _splits(X), ["x"], ["x", "z"], _lgbm).dropna()
    assert out["alpha"].mean() < 0.35
    assert _mse(y.loc[out.index], out["pred"]) < 1.03 * _mse(y.loc[out.index], out["anchor"])


def test_alpha_zero_means_the_forecast_is_exactly_the_anchor():
    X, y = _data(signal=False)
    out = residual_forecast(X, y, _splits(X), ["x"], ["x", "z"], _lgbm).dropna()
    zero = out["alpha"] == 0
    assert np.allclose(out.loc[zero, "pred"], out.loc[zero, "anchor"])


def test_predictions_exist_only_in_test_blocks_and_never_use_test_targets():
    X, y = _data(signal=True)
    splits = _splits(X)
    base = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    test_pos = np.concatenate([t for _, t in splits])
    assert base.iloc[test_pos].notna().all().all()
    assert base.drop(base.index[test_pos]).isna().all().all()
    y2 = y.copy()
    y2.iloc[test_pos] = 99.0  # targets inside the test blocks
    again = residual_forecast(X, y2, splits[:1], ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    first = splits[0][1]
    assert np.allclose(again["pred"].iloc[first], base["pred"].iloc[first])


def test_missing_training_rows_are_dropped_not_filled():
    X, y = _data(signal=True)
    X.iloc[[10, 11, 500], 0] = np.nan
    out = residual_forecast(X, y, _splits(X), ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    assert out["pred"].dropna().shape[0] > 0


def test_variance_correction_shifts_anchor_and_forecast_by_the_same_training_constant():
    X, y = _data(signal=True)
    splits = _splits(X)
    plain = residual_forecast(X, y, splits, ["x"], ["x", "z"], _lgbm)
    corr = residual_forecast(X, y, splits, ["x"], ["x", "z"], _lgbm, variance_correction=True)
    shift = (corr["pred"] - plain["pred"]).dropna()
    assert (shift > 0).all()
    assert np.allclose(
        corr["anchor"] - plain["anchor"], corr["pred"] - plain["pred"], equal_nan=True
    )
    first = splits[0][1]
    assert np.allclose(
        shift.loc[X.index[first]], shift.loc[X.index[first[0]]]
    )  # one constant per block


def test_a_split_with_too_little_training_data_is_skipped_not_crashed():
    X, y = _data(signal=True)
    splits = expanding_splits(X.index, X.index[100], 1, 3)[:1]  # only 99 rows to train on
    out = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    assert out["pred"].isna().all()


def _monthly_splits(X, n=6):
    return expanding_splits(X.index, X.index[1200], 1, 1)[:n]


def test_refit_every_one_is_the_default():
    X, y = _data(signal=True)
    splits = _monthly_splits(X, 3)
    default = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    explicit = residual_forecast(
        X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), residual_refit_every=1
    )
    pd.testing.assert_frame_equal(default, explicit)


def test_the_residual_model_refits_every_k_splits_but_the_anchor_refits_every_split():
    X, y = _data(signal=True)
    splits = _monthly_splits(X, 6)
    calls = []

    def counting():
        calls.append(1)
        return Ridge(alpha=1.0)

    slow = residual_forecast(X, y, splits, ["x"], ["x", "z"], counting, residual_refit_every=3)
    assert len(calls) == 4  # two refits, each fits a validation model and a final model
    fast = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    assert np.allclose(slow["anchor"], fast["anchor"], equal_nan=True)  # anchor: same monthly OLS
    pos = [t for _, t in splits]
    alpha = [slow["alpha"].iloc[t[0]] for t in pos]
    assert alpha[0] == alpha[1] == alpha[2]
    assert alpha[3] == alpha[4] == alpha[5]
    # inside a group the correction comes from the older model, so it differs from a monthly refit
    assert not np.allclose(slow["residual"].iloc[pos[2]], fast["residual"].iloc[pos[2]])


def test_a_cached_residual_model_never_sees_rows_newer_than_its_refit():
    X, y = _data(signal=True)
    splits = _monthly_splits(X, 3)
    base = residual_forecast(
        X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), residual_refit_every=3
    )
    y2 = y.copy()
    newer = splits[1][0]  # training rows that split 1 has and split 0 does not
    y2.iloc[splits[0][0][-1] + 1 : newer[-1] + 1] = 99.0
    again = residual_forecast(
        X, y2, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), residual_refit_every=3
    )
    block = splits[1][1]
    assert np.allclose(again["residual"].iloc[block], base["residual"].iloc[block])
    assert np.allclose(again["alpha"].iloc[block], base["alpha"].iloc[block])


def test_refit_every_below_one_is_rejected():
    X, y = _data(signal=True)
    with pytest.raises(ValueError):
        residual_forecast(
            X, y, _splits(X), ["x"], ["x", "z"], lambda: Ridge(), residual_refit_every=0
        )


def test_the_new_options_are_off_by_default_and_change_nothing_when_set_to_their_defaults():
    X, y = _data(signal=True)
    splits = _splits(X)
    a = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    b = residual_forecast(
        X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), purge=0, alpha_loss="mse"
    )
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_purge_removes_the_last_rows_of_the_fit_part_before_the_validation_block():
    X, y = _data(signal=True)
    splits = _splits(X)[:1]
    sizes = {}

    class Recorder(Ridge):
        def fit(self, X, y, **kw):
            sizes.setdefault("n", []).append(len(X))
            return super().fit(X, y, **kw)

    residual_forecast(X, y, splits, ["x"], ["x", "z"], Recorder)
    residual_forecast(X, y, splits, ["x"], ["x", "z"], Recorder, purge=22)
    first_plain, _, first_purged, _ = sizes["n"]  # each call fits the fit part, then all rows
    assert first_plain - first_purged == 22


def test_qlike_alpha_loss_runs_and_rejects_unknown_names():
    X, y = _data(signal=True)
    out = residual_forecast(
        X, y, _splits(X), ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), alpha_loss="qlike"
    ).dropna()
    assert out["alpha"].between(0, 1).all()
    with pytest.raises(ValueError, match="alpha_loss"):
        residual_forecast(
            X, y, _splits(X), ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), alpha_loss="mae"
        )


def test_anchor_shift_is_added_to_anchor_and_alpha_zero_gives_the_shifted_benchmark():
    from oilfc.models.baselines.vol import forecast_log_linear

    X, y = _data(signal=False)
    splits = _splits(X)
    bench = forecast_log_linear(X, y, splits, ["x"], variance_correction=True)
    raw = forecast_log_linear(X, y, splits, ["x"], variance_correction=False)
    plain = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    shifted = residual_forecast(
        X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), anchor_shift=bench - raw
    ).dropna()
    # the anchor of the composed forecast is the benchmark itself
    assert np.allclose(shifted["anchor"], bench.loc[shifted.index])
    # default behaviour is untouched
    assert np.allclose(plain["anchor"].dropna(), raw.loc[plain["anchor"].dropna().index])
    zero = shifted["alpha"] == 0
    assert zero.any() and np.allclose(shifted.loc[zero, "pred"], bench.loc[shifted.index][zero])


def test_a_nan_anchor_shift_counts_as_zero():
    X, y = _data(signal=False)
    splits = _splits(X)
    nan = pd.Series(np.nan, index=X.index)
    a = residual_forecast(
        X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0), anchor_shift=nan
    )
    b = residual_forecast(X, y, splits, ["x"], ["x", "z"], lambda: Ridge(alpha=1.0))
    assert np.allclose(a.fillna(0), b.fillna(0))
