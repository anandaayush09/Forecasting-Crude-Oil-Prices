import numpy as np
import pandas as pd
import pytest
from test_live_price import _panel

from oilfc.eval.price_density import (
    METHODS,
    central_coverage_by_group,
    coverage_scores,
    density_losses,
    price_density_study,
    quantile_columns,
    score_densities,
)
from oilfc.live.price import QUANTILES, price_forecast

START, HOLDOUT = "2019-01-01", "2020-09-01"


@pytest.fixture(scope="module")
def study():
    return price_density_study(_panel(), "brent", 5, test_start=START, holdout_start=HOLDOUT)


def test_quantiles_are_sorted_positive_and_before_the_holdout(study):
    for method in METHODS:
        q = study[quantile_columns(method)].to_numpy()
        assert (q > 0).all() and (np.diff(q, axis=1) >= 0).all()
    assert study.index.max() < pd.Timestamp(HOLDOUT)


def test_an_origin_equals_the_live_density(study):
    origin = study.index[len(study) // 2]
    live = price_forecast(_panel(), "brent", 5, origin=origin)["quantiles"]
    got_t = study.loc[origin, quantile_columns("student_t")].to_numpy(dtype=float)
    got_l = study.loc[origin, quantile_columns("lgbm_conformal")].to_numpy(dtype=float)
    assert got_t == pytest.approx(live["no_change_student_t"], rel=1e-4)
    assert got_l == pytest.approx(live["lgbm_conformal"], rel=1e-4)


def test_nothing_on_or_after_the_holdout_start_is_read():
    p = _panel()
    cut = pd.Timestamp(HOLDOUT)
    corrupted = p.copy()
    corrupted.loc[corrupted.index >= cut, :] = 999.0
    a = price_density_study(p.loc[: cut - pd.Timedelta(days=1)], "brent", 5, START, HOLDOUT)
    b = price_density_study(corrupted, "brent", 5, START, HOLDOUT)
    pd.testing.assert_frame_equal(a, b)


def test_scores_and_coverage_have_every_method(study):
    s = score_densities(study, 5).set_index("method")
    assert set(s.index) == set(METHODS) and s.loc["student_t", "pinball_ratio"] == pytest.approx(
        1.0
    )
    c = coverage_scores(study, 5)
    assert set(c["method"]) == set(METHODS) and c["hit_rate"].between(0, 1).all()
    g = central_coverage_by_group(study, {"all": np.ones(len(study), dtype=bool)})
    assert g["coverage_90"].between(0, 1).all()


def test_a_perfect_forecast_has_zero_pinball_and_interval_loss():
    idx = pd.bdate_range("2020-01-01", periods=5)
    df = pd.DataFrame({"actual": 50.0}, index=idx)
    for m in METHODS:
        for col in quantile_columns(m):
            df[col] = 50.0
    loss = density_losses(df, "student_t")
    assert (loss == 0).all().all()
    assert len(QUANTILES) == 7


def test_log_scale_losses_do_not_blow_up_when_one_quantile_is_enormous():
    idx = pd.bdate_range("2020-01-01", periods=4)
    df = pd.DataFrame({"actual": 50.0, "price": 50.0}, index=idx)
    for m in METHODS:
        for col in quantile_columns(m):
            df[col] = 50.0
    df.loc[idx[0], quantile_columns("student_t")[-1]] = 5e10
    price = density_losses(df, "student_t", "price")["pinball"]
    log = density_losses(df, "student_t", "log")["pinball"]
    assert price.iloc[0] > 1e8 and log.iloc[0] < 1
    with pytest.raises(ValueError):
        density_losses(df, "student_t", "euro")


def test_without_lgbm_the_scale_densities_are_unchanged_and_clipping_bounds_the_scale(study):
    fast = price_density_study(_panel(), "brent", 5, START, HOLDOUT, with_lgbm=False)
    assert not any(c.startswith("lgbm_conformal") for c in fast.columns)
    cols = quantile_columns("student_t") + quantile_columns("filtered_hist")
    pd.testing.assert_frame_equal(fast[cols], study[cols])

    p = _panel()
    p.loc[pd.Timestamp("2019-06-03"), "brent_spot"] *= (
        0.01  # a crash and rebound to extrapolate from
    )
    loose = price_density_study(p, "brent", 5, START, HOLDOUT, with_lgbm=False)
    tight = price_density_study(p, "brent", 5, START, HOLDOUT, clip_vol=True, with_lgbm=False)
    assert tight["sigma"].max() < loose["sigma"].max()
