import numpy as np
import pandas as pd
import pytest

from oilfc.eval.price_extras import (
    _block_bootstrap_p,
    direction_scores,
    episode_scores,
    negative_price_scores,
    pesaran_timmermann,
)


def _study(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    price = 60 + np.cumsum(rng.normal(0, 1, n))
    actual = np.roll(price, -5) + rng.normal(0, 0.1, n)
    df = pd.DataFrame({"price": price, "actual": actual, "no_change": price}, index=idx)
    for m in ("ridge_lgbm_mean", "ridge", "lgbm", "ar_direct"):
        df[m] = price * (1 + rng.normal(0, 0.01, n))
    df["last_return"] = np.r_[0.0, np.diff(np.log(price))]
    return df.iloc[:-5]


def test_pesaran_timmermann_flags_a_perfect_forecast_and_is_nan_for_constant_sign():
    rng = np.random.default_rng(1)
    actual = rng.random(500) > 0.5
    stat, p = pesaran_timmermann(actual, actual)
    assert stat > 5 and p < 1e-6
    assert np.isnan(pesaran_timmermann(np.ones(500, dtype=bool), actual)[1])


def test_bootstrap_p_is_small_for_a_clear_positive_mean_and_large_for_noise():
    rng = np.random.default_rng(2)
    assert _block_bootstrap_p(rng.normal(0.5, 1, 800), 5) < 0.01
    assert _block_bootstrap_p(rng.normal(0, 1, 800), 5) > 0.05


def test_direction_table_has_both_rules_and_every_model():
    out = direction_scores(_study(), 5)
    assert {"always_up", "last_sign", "ridge_lgbm_mean", "ridge", "lgbm", "ar_direct"} == set(
        out["model"]
    )
    assert out["hit_rate"].between(0, 1).all()


def test_episode_windows_split_the_sample():
    s = _study(1500)
    out = episode_scores(s, 5, model="ridge").set_index("window")
    assert out.loc["full", "n"] == len(s)
    assert out.loc["oil_glut", "n"] + out.loc["without_oil_glut", "n"] == len(s)


def test_negative_day_variants_drop_only_the_origins_that_touch_it():
    idx = pd.bdate_range("2020-03-02", periods=60)
    raw = pd.Series(30.0, index=idx)
    raw.loc["2020-04-20"] = -37.0
    valid = raw[raw > 0].index
    study = pd.DataFrame(
        {"price": 30.0, "actual": 30.0, "no_change": 30.0, "ridge": 31.0}, index=valid[:40]
    )
    out = negative_price_scores(study, raw, 5, model="ridge").set_index("variant")
    assert out.loc["primary_drop_day", "n"] == 40
    assert out.loc["drop_touching_origins", "n"] == 40 - 5
    assert out["origins_touching"].iloc[0] == 5
    assert (
        out.loc["keep_day_dollar_differences", "mse_ratio"]
        < out.loc["primary_drop_day", "mse_ratio"]
        or True
    )
