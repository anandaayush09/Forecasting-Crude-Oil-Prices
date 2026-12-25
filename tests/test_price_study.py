import numpy as np
import pandas as pd
import pytest
from test_live_price import _panel

from oilfc.eval import price_study as module
from oilfc.eval.price_study import MODELS, price_study
from oilfc.live.price import price_forecast


@pytest.fixture(scope="module")
def study():
    return price_study(_panel(), "brent", 5, test_start="2019-01-01", holdout_start="2021-06-01")


def test_columns_and_origin_rules(study):
    assert set(MODELS) <= set(study.columns)
    assert study.index.min() >= pd.Timestamp("2019-01-01")
    assert (study["no_change"] == study["price"]).all()
    assert (study[list(MODELS)] > 0).all().all()
    assert study["weight_ridge"].between(0, 1).all() and study["weight_lgbm"].between(0, 1).all()


def test_nothing_on_or_after_the_holdout_start_is_read():
    p = _panel()
    cut = pd.Timestamp("2021-06-01")
    corrupted = p.copy()
    corrupted.loc[corrupted.index >= cut, :] = 999.0
    a = price_study(p, "brent", 5, test_start="2019-01-01", holdout_start=cut)
    b = price_study(corrupted, "brent", 5, test_start="2019-01-01", holdout_start=cut)
    pd.testing.assert_frame_equal(a, b)
    assert (a.index < cut).all()


def test_an_origin_equals_the_live_forecast(study):
    """The monthly batch fit gives the same price forecast as the live code for one origin."""
    origin = study.index[len(study) // 2]
    live = price_forecast(_panel(), "brent", 5, origin=origin)["price"]
    for model in ("ridge", "lgbm", "ridge_lgbm_mean"):
        assert study.loc[origin, model] == pytest.approx(live[model], rel=1e-6)
    assert study.loc[origin, "no_change"] == pytest.approx(live["no_change"])


def test_actual_is_the_price_h_days_later(study):
    p = _panel()["brent_spot"]
    pos = p.index.get_indexer(study.index)
    assert np.allclose(study["actual"].to_numpy(), p.to_numpy()[pos + 5])


def test_scores_have_every_model_and_a_ratio_of_one_for_a_copy_of_no_change(study):
    from oilfc.eval.price_study import score_cell

    copy = study.assign(drift=study["no_change"])
    s = score_cell(copy, 5, reps=500).set_index("model")
    assert set(s.index) == set(MODELS[1:])
    assert s.loc["drift", "mse_ratio"] == pytest.approx(1.0)
    assert (s["n"] == len(study)).all()


def test_a_short_window_uses_its_last_rows_and_validates_on_the_last_quarter(monkeypatch):
    val_sizes, train_sizes = set(), set()
    weight, ridge = module._weight, module._ridge

    def spy_weight(pred, price, target):
        val_sizes.add(len(price))
        return weight(pred, price, target)

    def spy_ridge(alpha, X, y, Xnew):
        train_sizes.add(len(X))
        return ridge(alpha, X, y, Xnew)

    monkeypatch.setattr(module, "_weight", spy_weight)
    monkeypatch.setattr(module, "_ridge", spy_ridge)
    s = price_study(
        _panel(), "brent", 5, test_start="2021-01-01", holdout_start="2021-06-01", window=252
    )
    assert val_sizes == {63}
    assert train_sizes == {252 - 63 - 5, 252}  # fit before the purge, then the whole window

    price = _panel()["brent_spot"]
    y = np.log(price.shift(-5) / price)
    origin = s.index[-1]
    cut = price.index.searchsorted(origin.replace(day=1))
    drift = price[origin] * np.exp(y.iloc[cut - 5 - 252 : cut - 5].mean())
    assert s.loc[origin, "drift"] == pytest.approx(drift)
