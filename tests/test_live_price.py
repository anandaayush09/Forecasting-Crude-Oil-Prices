import numpy as np
import pandas as pd
import pytest

from oilfc.live.price import MODELS, QUANTILES, price_record, tracked_quantile
from oilfc.live.price_score import density_scores, score_price, summarise
from oilfc.live.records import write_forecast


def _panel(n=1700, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-05", periods=n)
    r = rng.standard_t(6, n) * 0.015
    price = 60 * np.exp(np.cumsum(r))
    noise = lambda level, sd: level + rng.normal(0, sd, n)  # noqa: E731
    return pd.DataFrame(
        {
            "brent_spot": price,
            "wti_spot": price * np.exp(rng.normal(0, 0.002, n)),
            "ovx": noise(35, 3), "vix": noise(18, 2), "t10y2y": noise(0.5, 0.1), "usd_broad": noise(110, 1),
            "crude_stocks": noise(400_000, 1000), "gpr_daily": noise(100, 10), "epu_daily": noise(100, 10),
            "wti_fut1": noise(60, 1), "wti_fut4": noise(61, 1), "wti_fut1_age": 0.0, "wti_fut4_age": 0.0,
        },
        index=idx,
    )  # fmt: skip


@pytest.fixture(scope="module")
def record():
    return price_record(_panel(), "brent", code_version="test")


def test_every_model_gives_a_price_and_sorted_quantiles(record):
    assert set(record["horizons"]) == {"5", "22"}
    for v in record["horizons"].values():
        assert tuple(v["price"]) == MODELS and all(p > 0 for p in v["price"].values())
        assert all(0 <= w <= 1 for w in v["weights"].values())
        assert v["price"]["ridge_lgbm_mean"] == pytest.approx(
            (v["price"]["ridge"] + v["price"]["lgbm"]) / 2
        )
        for q in v["quantiles"].values():
            assert len(q) == len(QUANTILES) and q == sorted(q) and q[0] > 0


def test_nothing_after_the_origin_is_used():
    p = _panel()
    origin = p.index[-40]
    corrupted = p.copy()
    corrupted.loc[corrupted.index > origin, :] = 999.0
    assert price_record(corrupted, "brent", origin=origin) == price_record(p.loc[:origin], "brent")


def test_a_negative_price_day_is_dropped_not_traded_through():
    p = _panel()
    p.iloc[900, p.columns.get_loc("wti_spot")] = -37.0
    rec = price_record(p, "wti")
    assert all(
        np.isfinite(v) and v > 0 for h in rec["horizons"].values() for v in h["price"].values()
    )


def test_quantile_offset_covers_the_errors_it_was_built_from():
    e = np.random.default_rng(0).normal(0, 1, 4000)
    assert np.mean(e <= tracked_quantile(e, 0.95)) == pytest.approx(0.95, abs=0.03)


def test_scores_wait_for_the_target_price(record, tmp_path):
    panel = _panel()
    write_forecast(record, tmp_path)
    scores = score_price(tmp_path, panel)
    assert scores["realised"].isna().all() and summarise(scores).empty

    later = pd.bdate_range(panel.index[-1], periods=8)[1:]
    extra = pd.DataFrame([panel.iloc[-1]] * len(later), index=later)
    extra["brent_spot"] = [61.0, 62.0, 63.0, 64.0, 65.0, 66.0, 67.0]
    scores = score_price(tmp_path, pd.concat([panel, extra]))
    five = scores[scores["horizon"] == 5].set_index("model")
    assert (five["realised"] == 65.0).all()  # the fifth trading day after the origin
    assert scores.loc[scores["horizon"] == 22, "realised"].isna().all()
    table = summarise(scores).set_index("model")
    assert table.loc["no_change", "mse_ratio"] == 1.0 and np.isnan(
        table.loc["lgbm_conformal", "mse_ratio"]
    )


def test_density_scores_on_a_known_case():
    s = density_scores([0.05, 0.5, 0.95], [1.0, 2.0, 3.0], 4.0)
    assert s["covered_90"] == 0.0 and s["interval_score_90"] == pytest.approx(2.0 + 20 * 1.0)
    assert s["pinball"] == pytest.approx((0.05 * 3 + 0.5 * 2 + 0.95 * 1) / 3)
