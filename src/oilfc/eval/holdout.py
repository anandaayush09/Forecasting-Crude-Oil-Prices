"""Guard for the clean holdout: development work must never see data from `clean_holdout_start` on.

The date comes from configs/protocol.yaml. Development experiments call `development_only` on the
returns they load; the final evaluation (one run, after the protocol freeze) is a separate script.
"""

import numpy as np
import pandas as pd


class HoldoutError(RuntimeError):
    """Raised when development data reaches into the clean holdout."""


def development_only(series: pd.Series | pd.DataFrame, holdout_start) -> pd.Series | pd.DataFrame:
    """Return only the rows dated before `holdout_start`."""
    return series[series.index < pd.Timestamp(holdout_start)]


def assert_development_only(index: pd.DatetimeIndex, holdout_start) -> None:
    """Raise HoldoutError if any date is on or after `holdout_start`."""
    late = index[index >= pd.Timestamp(holdout_start)]
    if len(late):
        raise HoldoutError(
            f"{len(late)} rows on or after the holdout start {holdout_start} (first: {late[0].date()})"
        )


def development_origins(calendar: pd.DatetimeIndex, h: int, holdout_start) -> pd.DatetimeIndex:
    """Origins whose h-row-ahead target date lies before `holdout_start`.

    A forecast made at calendar[i] for horizon h rows ends at calendar[i + h]. `development_only`
    filters the origin date only, so a price or volatility target built from the full series can still
    end inside the holdout. Use this for every multi-day target.
    """
    n_dev = int(calendar.searchsorted(pd.Timestamp(holdout_start)))
    return calendar[: max(n_dev - h, 0)]


def assert_targets_in_development(
    origins: pd.DatetimeIndex, calendar: pd.DatetimeIndex, h: int, holdout_start
) -> None:
    """Raise HoldoutError if the target of any origin (h rows ahead on `calendar`) is in the holdout.

    An origin whose target lies beyond the end of `calendar` counts as in the holdout when the calendar
    itself reaches into it (the target date is then at or after the last calendar date).
    """
    start = pd.Timestamp(holdout_start)
    pos = calendar.get_indexer(origins)
    if (pos < 0).any():
        raise ValueError("some origins are not on the calendar")
    end = pos + h
    inside = end < len(calendar)
    late = np.zeros(len(origins), dtype=bool)
    late[inside] = calendar[end[inside]] >= start
    late[~inside] = calendar[-1] >= start
    if late.any():
        first = origins[late][0].date()
        raise HoldoutError(
            f"{int(late.sum())} origins have a {h}-row target on or after the holdout start "
            f"{holdout_start} (first origin: {first})"
        )
