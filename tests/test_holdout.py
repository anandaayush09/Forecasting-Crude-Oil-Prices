import numpy as np
import pandas as pd
import pytest

from oilfc.eval.holdout import (
    HoldoutError,
    assert_development_only,
    assert_targets_in_development,
    development_only,
    development_origins,
)


def _series():
    idx = pd.bdate_range("2025-06-25", "2025-07-08")
    return pd.Series(np.arange(len(idx), dtype=float), index=idx)


def test_development_only_keeps_rows_strictly_before_the_holdout_start():
    out = development_only(_series(), "2025-07-01")
    assert out.index.max() == pd.Timestamp("2025-06-30")
    assert len(out) == 4
    assert len(development_only(_series().to_frame("x"), "2025-07-01")) == 4


def test_assert_development_only_raises_on_any_holdout_row_and_passes_otherwise():
    s = _series()
    assert_development_only(development_only(s, "2025-07-01").index, "2025-07-01")
    with pytest.raises(HoldoutError, match="2025-07-01"):
        assert_development_only(s.index, "2025-07-01")


def test_development_origins_drop_origins_whose_target_reaches_the_holdout():
    cal = pd.bdate_range("2025-06-20", "2025-07-15")
    out = development_origins(cal, 5, "2025-07-01")
    first_holdout = cal.searchsorted(pd.Timestamp("2025-07-01"))
    assert len(out) == first_holdout - 5
    assert cal[cal.get_loc(out[-1]) + 5] < pd.Timestamp("2025-07-01")
    assert cal[cal.get_loc(out[-1]) + 6] >= pd.Timestamp("2025-07-01")
    assert len(development_origins(cal, 500, "2025-07-01")) == 0


def test_assert_targets_in_development_catches_a_target_that_ends_in_the_holdout():
    cal = pd.bdate_range("2025-06-20", "2025-07-15")
    ok = development_origins(cal, 5, "2025-07-01")
    assert_targets_in_development(ok, cal, 5, "2025-07-01")
    with pytest.raises(HoldoutError, match="5-row target"):
        assert_targets_in_development(cal[: len(ok) + 1], cal, 5, "2025-07-01")
    # an origin on a calendar that stops before the holdout has no target yet and is not a leak
    short = pd.bdate_range("2025-06-02", "2025-06-27")
    assert_targets_in_development(short[-3:], short, 5, "2025-07-01")
    # but if the calendar reaches the holdout, an origin whose target is past the end is late
    with pytest.raises(HoldoutError):
        assert_targets_in_development(cal[-2:], cal, 5, "2025-07-01")
