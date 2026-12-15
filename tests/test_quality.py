import numpy as np
import pandas as pd
import pytest

from forest.data.quality import (
    JUMP_THRESHOLD,
    SUSPENSION_RUN_DAYS,
    _longest_true_run,
    issues_for,
    open_flags,
    quality_report,
    ticker_quality,
)

CALENDAR = pd.bdate_range("2020-01-01", periods=300)


def clean_prices(ticker="A.MI", dates=CALENDAR, start=10.0) -> pd.DataFrame:
    """Synthetic, well-behaved daily prices: small steady moves, positive volume."""
    n = len(dates)
    close = start * (1.001 ** np.arange(n))
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": 1000.0,
            "dividends": 0.0,
            "splits": 0.0,
        }
    )


@pytest.mark.parametrize(
    "values, expected",
    [
        ([], 0),
        ([False, False], 0),
        ([True, True, True], 3),
        ([True, False, True, True, False, True], 2),
        ([False, True, True, True, False, True, True], 3),
    ],
)
def test_longest_true_run(values, expected):
    assert _longest_true_run(pd.Series(values, dtype=bool)) == expected


def test_clean_ticker_has_no_issues():
    m = ticker_quality(clean_prices(), CALENDAR)
    assert m["rows"] == len(CALENDAR)
    assert m["missing_days"] == 0
    assert m["duplicate_dates"] == 0
    assert m["nonpositive_prices"] == m["nan_prices"] == m["high_below_low"] == 0
    assert m["jumps_over_threshold"] == 0
    assert m["longest_zero_volume_run"] == 0
    assert issues_for(m) == []


def test_missing_days_are_counted_within_the_ticker_lifetime():
    prices = clean_prices().drop(index=range(10, 30))  # 20 missing days out of 300
    m = ticker_quality(prices, CALENDAR)
    assert m["missing_days"] == 20
    assert m["missing_pct"] == pytest.approx(100 * 20 / 300, abs=0.01)
    assert "gaps" in issues_for(m)


def test_calendar_days_outside_the_ticker_history_are_not_missing():
    late_listing = clean_prices(dates=CALENDAR[100:])
    m = ticker_quality(late_listing, CALENDAR)
    assert m["missing_days"] == 0
    assert m["first_date"] == CALENDAR[100].date()


def test_duplicates_and_bad_prices_are_flagged():
    prices = clean_prices()
    prices = pd.concat([prices, prices.iloc[[5]]], ignore_index=True)
    prices.loc[10, "close"] = 0.0
    prices.loc[11, "open"] = np.nan
    prices.loc[12, ["high", "low"]] = [9.0, 11.0]
    m = ticker_quality(prices, CALENDAR)
    assert m["duplicate_dates"] == 1
    assert m["nonpositive_prices"] == 1
    assert m["nan_prices"] == 1
    assert m["high_below_low"] == 1
    assert {"duplicates", "bad_prices"} <= set(issues_for(m))


def test_unadjusted_reverse_split_shows_up_as_jump():
    # Same pattern as OPS.MI in the first download: an unadjusted 1:250 consolidation.
    prices = clean_prices(start=0.0011)
    prices.loc[150:, ["open", "high", "low", "close", "adj_close"]] *= 250
    m = ticker_quality(prices, CALENDAR)
    assert m["jumps_over_threshold"] == 1
    assert m["max_abs_return"] > 100
    assert "jumps" in issues_for(m)


def test_jump_just_below_threshold_is_not_flagged():
    prices = clean_prices()
    factor = 1 + JUMP_THRESHOLD * 0.9
    prices.loc[150:, "adj_close"] *= factor
    assert ticker_quality(prices, CALENDAR)["jumps_over_threshold"] == 0


@pytest.mark.parametrize(
    "run, flagged", [(SUSPENSION_RUN_DAYS - 1, False), (SUSPENSION_RUN_DAYS, True)]
)
def test_suspension_is_a_long_run_of_zero_volume(run, flagged):
    prices = clean_prices()
    prices.loc[100 : 100 + run - 1, "volume"] = 0
    prices.loc[200, "volume"] = 0  # an isolated zero-volume day is not a suspension
    m = ticker_quality(prices, CALENDAR)
    assert m["zero_volume_days"] == run + 1
    assert m["longest_zero_volume_run"] == run
    assert ("suspended" in issues_for(m)) is flagged


def test_short_history_is_flagged():
    m = ticker_quality(clean_prices(dates=CALENDAR[:100]), CALENDAR)
    assert m["years"] < 1
    assert "short_history" in issues_for(m)


def test_corporate_actions_are_counted():
    prices = clean_prices()
    prices.loc[[50, 150], "dividends"] = 0.3
    prices.loc[80, "splits"] = 2.0
    m = ticker_quality(prices, CALENDAR)
    assert (m["dividends"], m["splits"]) == (2, 1)


def test_quality_report_one_row_per_ticker():
    bad = clean_prices("B.MI")
    bad.loc[150:, "adj_close"] *= 2
    ohlcv = pd.concat([bad, clean_prices("A.MI")], ignore_index=True)
    report = quality_report(ohlcv, CALENDAR)
    assert report["ticker"].tolist() == ["A.MI", "B.MI"]
    assert report.columns[0] == "ticker"
    assert report["issues"].tolist() == ["", "jumps"]


def test_quality_report_normalizes_and_dedups_calendar():
    calendar = CALENDAR.append(CALENDAR[:10]) + pd.Timedelta(hours=9)
    report = quality_report(clean_prices(), calendar)
    assert report.loc[0, "missing_days"] == 0


def test_quality_report_empty_input():
    empty = clean_prices().iloc[0:0]
    report = quality_report(empty, CALENDAR)
    assert report.empty
    assert list(report.columns) == ["ticker"]


def test_open_flags_on_the_cleaned_table():
    """Increment 39: the checks of the open, on prices with a tick of 0.01."""
    close = np.array([10.00, 10.02, 10.01, 10.05, 10.03, 10.04, 10.06])
    dev = pd.DataFrame(
        {
            "date": CALENDAR[:7],
            "ticker": "A.MI",
            "open": [10.00, 10.01, 10.02, 10.03, 11.60, 10.04, 10.06],
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "adj_close": close / 2,  # an adjustment does not change the checks
            "volume": [100.0, 100, 100, 100, 100, 0, 100],
            "valid": [True] * 6 + [False],
            "tradable": [True, True, True, True, True, None, True],
        }
    )
    f = open_flags(dev)
    assert len(f) == 6  # the invalid row is left out
    assert f["tradable"].tolist() == [True] * 5 + [False]
    assert not f["missing"].any()
    assert f["open_is_prev_close"].tolist() == [False, False, True, False, False, False]
    assert f["close_is_prev_close"].sum() == 0
    assert f["open_is_close"].tolist() == [True, False, False, False, False, False]
    assert f["zero_volume"].tolist() == [False] * 5 + [True]
    assert f["outside_range"].tolist() == [False] * 4 + [True, False]
    assert f["spike"].tolist() == [False] * 4 + [True, False]  # +15% at the open, back at close
    np.testing.assert_array_equal(f["gap_ticks"], [np.nan, 1, 0, 2, 155, 1])
    np.testing.assert_array_equal(f["close_ticks"], [np.nan, 2, 1, 4, 2, 1])
