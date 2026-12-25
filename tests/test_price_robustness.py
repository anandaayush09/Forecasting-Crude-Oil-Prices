import numpy as np
import pandas as pd
import pytest

from oilfc.eval.price_robustness import (
    across_models,
    clark_west_p,
    non_overlapping_ratios,
    robustness_cell,
)
from oilfc.eval.price_study import MODELS


def _study(n=600, skill=0.0, seed=0):
    """Origins with price 100; each model forecasts `skill` times the realised change plus noise."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    change = rng.normal(0, 2, n)
    df = pd.DataFrame({"price": 100.0, "actual": 100 + change, "no_change": 100.0}, index=idx)
    for model in MODELS[1:]:
        df[model] = 100 + skill * change + rng.normal(0, 0.1, n)
    return df


def test_clark_west_rewards_skill_and_not_noise():
    good, noise = _study(skill=0.5), _study(skill=0.0)
    assert clark_west_p(good.actual, good.no_change, good.ridge, 8) < 0.01
    assert clark_west_p(noise.actual, noise.no_change, noise.ridge, 8) > 0.05
    assert np.isnan(clark_west_p(good.actual, good.no_change, good.no_change, 8))


def test_non_overlapping_ratios_give_one_value_per_offset():
    s = _study(skill=0.5)
    ratios = non_overlapping_ratios(s, "ridge", 5)
    assert len(ratios) == 5 and (ratios < 1).all()
    se = (s["ridge"] - s["actual"]) ** 2
    base = (s["no_change"] - s["actual"]) ** 2
    assert ratios[2] == pytest.approx(se.iloc[2::5].mean() / base.iloc[2::5].mean())


def test_robustness_table_has_every_model_and_clark_west_for_linear_only():
    out = robustness_cell(_study(skill=0.5), 5, 8).set_index("model")
    assert set(out.index) == set(MODELS[1:])
    assert out.loc[["ridge", "ar_direct"], "p_clark_west"].notna().all()
    assert out.loc[["drift", "lgbm", "ridge_lgbm_mean"], "p_clark_west"].isna().all()
    assert (out["mse_logret_ratio"] < 1).all() and not out["hln_undefined"].any()


def test_across_models_drops_no_change_when_others_are_clearly_better():
    out = across_models(_study(skill=0.5), 5, reps=300).set_index("model")
    assert out["spa_p"].iloc[0] < 0.05
    assert not out.loc["no_change", "in_set"]


def test_a_model_identical_to_no_change_does_not_break_the_comparison():
    rng = np.random.default_rng(1)
    actual = 70 + rng.normal(0, 2, 300)
    study = pd.DataFrame(
        {"actual": actual, "no_change": 70.0, "same": 70.0, "worse": 70 + rng.normal(0, 3, 300)}
    )
    out = across_models(study, 1, reps=200, models=("same", "worse")).set_index("model")
    assert out.loc["same"].equals(out.loc["no_change"])
    assert set(out.index) == {"no_change", "same", "worse"}
