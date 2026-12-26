"""The three input blocks of protocol v4: macro first releases, weekly petroleum data and news.

Every builder takes raw source series and the origin dates, and returns one row per origin that uses only
values public by that date.
"""

import numpy as np
import pandas as pd

from oilfc.data.align import align_asof

WEEKLY_LAG_DAYS = 6  # week ending Friday, released Wednesday (Thursday in holiday weeks)
# refinery utilisation is a percentage and net imports can be negative, so neither gets a log change
WEEKLY_DIFFERENCE = ("refinery_utilisation", "crude_net_imports")
MAX_RELEASE_DELAY_DAYS = (
    150  # a later first vintage is history loaded into the archive, not a release
)


def weekly_features(series: dict[str, pd.Series], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Four-week change of each weekly series (dated by week ending), as released by each origin."""
    out = {}
    for name, s in series.items():
        s = s.dropna().sort_index()
        change = s.diff(4) if name in WEEKLY_DIFFERENCE else np.log(s).diff(4)
        out[f"{name}_chg_4w"] = align_asof(change, index, "days", WEEKLY_LAG_DAYS)[
            "value"
        ].to_numpy()
    return pd.DataFrame(out, index=index)


def first_release_changes(vintages: pd.DataFrame) -> pd.Series:
    """Monthly log change as first published, indexed by the publication date.

    vintages: rows of (date = reference month, realtime_start, realtime_end, value). Month m and month
    m - 1 are both read as they stood on the day month m first appeared, so later revisions and rebasing
    do not enter.
    """
    v = vintages.dropna(subset=["value"])
    first = v.sort_values("realtime_start").groupby("date").first()
    by_month = dict(tuple(v.groupby("date")))
    changes = {}
    for month, row in first.iterrows():  # ascending months, so a joint release keeps the latest one
        released = row["realtime_start"]
        before = by_month.get(month - pd.offsets.MonthBegin(1))
        if (released - month).days > MAX_RELEASE_DELAY_DAYS or before is None:
            continue
        known = before[
            (before["realtime_start"] <= released) & (before["realtime_end"] >= released)
        ]
        if len(known):
            changes[released] = np.log(row["value"] / known["value"].iloc[-1])
    return pd.Series(changes, dtype=float).sort_index()


def macro_features(vintages: dict[str, pd.DataFrame], index: pd.DatetimeIndex) -> pd.DataFrame:
    """Latest first-release monthly change of each series, usable from the business day after release."""
    out = {
        f"{name.lower()}_chg": align_asof(first_release_changes(v), index, "bdays", 1)[
            "value"
        ].to_numpy()
        for name, v in vintages.items()
    }
    return pd.DataFrame(out, index=index)


def news_features(tone: pd.Series, volume: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Five-origin mean of the article tone and log of the five-origin mean volume share.

    tone, volume: calendar-day series. A day's articles are used from the next day.
    """
    t = pd.Series(align_asof(tone, index, "days", 1)["value"].to_numpy(), index=index)
    v = pd.Series(align_asof(volume, index, "days", 1)["value"].to_numpy(), index=index)
    return pd.DataFrame(
        {"news_tone": t.rolling(5).mean(), "news_log_volume": np.log(v.rolling(5).mean())},
        index=index,
    )
