"""Protocol v4 inputs: only what was public at an origin may reach it."""

import numpy as np
import pandas as pd
from test_live_price import _panel

from oilfc.data.inputs_v4 import parse_gdelt_timeline, parse_vintages
from oilfc.eval.price_study import clean_prices, price_study
from oilfc.features.inputs_v4 import (
    first_release_changes,
    macro_features,
    news_features,
    weekly_features,
)


def _obs(date, start, end, value):
    return {"date": date, "realtime_start": start, "realtime_end": end, "value": value}


def _vintages():
    return parse_vintages(
        [
            _obs("2020-01-01", "2020-02-14", "2020-03-16", "100"),
            _obs("2020-01-01", "2020-03-17", "9999-12-31", "101"),  # revised with February
            _obs("2020-02-01", "2020-03-17", "2020-04-14", "102"),
            _obs("2020-02-01", "2020-04-15", "9999-12-31", "99"),
        ]
    )


def test_the_change_uses_both_months_as_known_at_the_release():
    changes = first_release_changes(_vintages())
    assert list(changes.index) == [pd.Timestamp("2020-03-17")]
    assert changes.iloc[0] == np.log(102 / 101)


def test_history_loaded_long_after_the_month_is_not_a_release():
    v = parse_vintages(
        [
            _obs("2010-01-01", "2020-01-01", "9999-12-31", "100"),
            _obs("2010-02-01", "2020-01-01", "9999-12-31", "101"),
        ]
    )
    assert first_release_changes(v).empty


def test_a_macro_release_is_usable_from_the_next_business_day():
    index = pd.bdate_range("2020-03-16", "2020-03-19")
    out = macro_features({"INDPRO": _vintages()}, index)["indpro_chg"]
    assert out.loc[:"2020-03-17"].isna().all()
    assert out.loc["2020-03-18"] == np.log(102 / 101)


def test_a_week_is_usable_six_days_after_it_ends():
    weeks = pd.date_range("2020-01-03", periods=6, freq="W-FRI")
    series = {"crude_net_imports": pd.Series([5.0, 4, 3, 2, -1, -2], index=weeks)}
    index = pd.bdate_range("2020-01-31", "2020-02-07")
    out = weekly_features(series, index)["crude_net_imports_chg_4w"]
    assert np.isnan(out.loc["2020-02-05"])  # the week ending 31 January is not out yet
    assert out.loc["2020-02-06"] == -1 - 5  # a difference, since imports can be negative


def test_news_of_a_day_is_used_from_the_next_day():
    days = pd.date_range("2020-01-01", "2020-01-20", freq="D")
    tone = pd.Series(np.arange(len(days), dtype=float), index=days)
    index = pd.bdate_range("2020-01-06", "2020-01-15")
    out = news_features(tone, tone + 1, index)["news_tone"]
    changed = tone.copy()
    changed.loc["2020-01-15":] = 1000.0
    pd.testing.assert_series_equal(out, news_features(changed, tone + 1, index)["news_tone"])


def test_the_timeline_parser_reads_dates_and_values():
    s = parse_gdelt_timeline("\ufeffDate,Series,Value\n2017-01-02,Tone,-1.5\n2017-01-01,Tone,0.5\n")
    assert list(s) == [0.5, -1.5]


def test_training_can_be_cut_at_a_start_date_and_extra_columns_enter_the_rows():
    panel = _panel(1500)
    index = clean_prices(panel, "brent")[1].index
    start = index[200]
    cut = price_study(panel, "brent", 5, test_start="2000-01-01", train_start=start)
    first = cut.index[0]
    realised = index[(index >= start) & (index < index[index >= first.replace(day=1)][0])][:-5]
    log_price = np.log(panel["brent_spot"].reindex(index))
    mean = (log_price.shift(-5) - log_price).loc[realised].mean()
    assert np.isclose(cut["drift"].iloc[0], cut["price"].iloc[0] * np.exp(mean))

    late = pd.DataFrame({"x": np.where(index >= index[300], 1.0, np.nan)}, index=index)
    shorter = price_study(panel, "brent", 5, test_start="2000-01-01", extra=late)
    assert shorter.index[0] > price_study(panel, "brent", 5, test_start="2000-01-01").index[0]
