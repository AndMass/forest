import numpy as np
import pandas as pd
import pytest

from forest.config import load_config
from forest.data.cleaning import (
    add_eligibility,
    clean_development,
    jumps_to_review,
    mark_suspensions,
    remove_spikes,
    rescale_adj_close,
    truncate_unadjusted_splits,
)

CALENDAR = pd.bdate_range("2020-01-01", periods=300)


def prices(ticker="A.MI", start=10.0, volume=1000.0) -> pd.DataFrame:
    close = start * 1.001 ** np.arange(len(CALENDAR))
    df = pd.DataFrame({"date": CALENDAR, "ticker": ticker, "volume": volume})
    for col in ["open", "high", "low", "close", "adj_close"]:
        df[col] = close
    df["dividends"] = 0.0
    df["splits"] = 0.0
    return df


def scale_from(df: pd.DataFrame, pos: int, factor: float) -> pd.DataFrame:
    """Multiply every price from row `pos` on: a persistent jump."""
    df = df.copy()
    cols = ["open", "high", "low", "close", "adj_close"]
    df.loc[df.index >= pos, cols] *= factor
    return df


@pytest.fixture
def cfg():
    return load_config()


# --- suspensions -------------------------------------------------------------------


def test_long_zero_volume_run_becomes_missing():
    df = prices()
    df.loc[100:119, "volume"] = 0  # 20 days
    out, events = mark_suspensions(df, min_days=20)
    assert out.loc[100:119, "adj_close"].isna().all()
    assert out.loc[100:119, "volume"].isna().all()
    assert out["adj_close"].notna().sum() == len(df) - 20
    assert events.to_dict("records") == [
        {"ticker": "A.MI", "start": CALENDAR[100], "end": CALENDAR[119], "days": 20}
    ]


def test_short_zero_volume_run_is_kept():
    df = prices()
    df.loc[100:118, "volume"] = 0  # 19 days: an illiquid stock, not a suspension
    out, events = mark_suspensions(df, min_days=20)
    assert out["adj_close"].notna().all()
    assert events.empty


def test_zero_volume_runs_do_not_join_across_tickers():
    a, b = prices("A.MI"), prices("B.MI")
    a.loc[290:299, "volume"] = 0  # last 10 days of A
    b.loc[0:9, "volume"] = 0  # first 10 days of B
    out, events = mark_suspensions(pd.concat([a, b], ignore_index=True), min_days=20)
    assert out["adj_close"].notna().all()
    assert events.empty


# --- spikes ------------------------------------------------------------------------


def test_spike_that_reverts_becomes_missing():
    df = prices()
    df.loc[150:151, "adj_close"] *= 10  # two bad prints, then back to normal
    out, events = remove_spikes(df, threshold=0.4, revert_days=5, tol=0.2)
    assert out.loc[150:151, "adj_close"].isna().all()
    assert out["adj_close"].notna().sum() == len(df) - 2
    assert len(events) == 1
    assert events.iloc[0]["date"] == CALENDAR[150]
    assert events.iloc[0]["days"] == 2
    assert events.iloc[0]["ratio"] == pytest.approx(10, rel=0.01)


def test_downward_spike_is_also_removed():
    df = prices()
    df.loc[150, "adj_close"] *= 0.2
    out, events = remove_spikes(df, threshold=0.4, revert_days=5, tol=0.2)
    assert np.isnan(out.loc[150, "adj_close"])
    assert len(events) == 1


def test_persistent_jump_is_not_a_spike():
    df = scale_from(prices(), 150, 3.0)
    out, events = remove_spikes(df, threshold=0.4, revert_days=5, tol=0.2)
    assert out["adj_close"].notna().all()
    assert events.empty


def test_spike_that_reverts_too_late_is_kept():
    df = prices()
    df.loc[150:155, "adj_close"] *= 2  # back only on the 6th day
    out, events = remove_spikes(df, threshold=0.4, revert_days=5, tol=0.2)
    assert out["adj_close"].notna().all()
    assert events.empty


def test_jump_just_below_threshold_is_ignored():
    df = prices()
    df.loc[150, "adj_close"] *= 1.39
    out, events = remove_spikes(df, threshold=0.4, revert_days=5, tol=0.2)
    assert out["adj_close"].notna().all()
    assert events.empty


# --- unadjusted splits ---------------------------------------------------------------


def test_split_like_jump_keeps_only_later_history():
    df = scale_from(prices(), 200, 250.0)  # unadjusted 1:250 reverse split, like OPS.MI
    out, events = truncate_unadjusted_splits(df, ratio_min=4.0)
    assert out["date"].min() == CALENDAR[200]
    assert len(out) == 100
    row = events.iloc[0]
    assert row["ticker"] == "A.MI"
    assert row["date"] == CALENDAR[200]
    assert row["ratio"] == pytest.approx(250, rel=0.01)
    assert row["rows_dropped"] == 200


def test_only_the_last_split_like_jump_counts():
    df = scale_from(scale_from(prices(), 100, 0.1), 200, 20.0)
    out, events = truncate_unadjusted_splits(df, ratio_min=4.0)
    assert out["date"].min() == CALENDAR[200]
    assert events.iloc[0]["jumps"] == 2


def test_smaller_persistent_jump_is_kept_and_listed():
    df = scale_from(prices(), 200, 0.5)  # -50%: could be real, kept for a visual check
    out, events = truncate_unadjusted_splits(df, ratio_min=4.0)
    assert len(out) == len(df)
    assert events.empty
    review = jumps_to_review(out, threshold=0.4)
    assert len(review) == 1
    assert review.iloc[0]["date"] == CALENDAR[200]
    assert review.iloc[0]["change_pct"] == pytest.approx(-50, abs=0.2)


def test_jump_across_a_suspension_is_detected():
    df = scale_from(prices(), 200, 10.0)
    df.loc[150:199, ["adj_close", "close"]] = np.nan  # suspended before the jump
    out, events = truncate_unadjusted_splits(df, ratio_min=4.0)
    assert len(events) == 1
    assert out["date"].min() == CALENDAR[200]


def test_other_tickers_are_untouched_by_truncation():
    a = scale_from(prices("A.MI"), 200, 250.0)
    b = prices("B.MI")
    out, _ = truncate_unadjusted_splits(pd.concat([a, b], ignore_index=True), ratio_min=4.0)
    assert (out["ticker"] == "B.MI").sum() == len(b)


# --- dividends rescaling --------------------------------------------------------------


def test_rescaled_adj_close_matches_close_on_last_day_and_keeps_returns():
    df = prices()
    # Yahoo-style adjusted close: lower than close by future dividends.
    df["adj_close"] = df["close"] * np.linspace(0.8, 0.9, len(df))
    out, factors = rescale_adj_close(df)
    assert out["adj_close"].iloc[-1] == pytest.approx(out["close"].iloc[-1])
    np.testing.assert_allclose(
        out["adj_close"].pct_change().dropna(), df["adj_close"].pct_change().dropna()
    )
    assert factors.iloc[0]["factor"] == pytest.approx(1 / 0.9)


def test_rescale_uses_last_day_with_both_prices():
    df = prices()
    df["adj_close"] = df["close"] * 0.5
    df.loc[299, ["close", "adj_close"]] = np.nan
    out, _ = rescale_adj_close(df)
    assert out.loc[298, "adj_close"] == pytest.approx(out.loc[298, "close"])


# --- eligibility ---------------------------------------------------------------------


def test_eligibility_needs_history_and_past_turnover():
    df = prices(volume=20_000.0)  # turnover around 200-270k EUR per day
    out = add_eligibility(df, min_turnover=100_000, window=20, min_history=50)
    assert not out.loc[:49, "tradable"].any()  # fewer than 50 days of history before
    assert out.loc[50:, "tradable"].all()
    assert out.loc[50, "history_days"] == 50


def test_eligibility_uses_only_past_turnover():
    df = prices(volume=1_000.0)  # about 10k EUR per day: illiquid
    df.loc[100, "volume"] = 1e9  # one huge day must not make that same day tradable
    out = add_eligibility(df, min_turnover=100_000, window=1, min_history=10)
    assert not out.loc[100, "tradable"]
    assert out.loc[101, "tradable"]  # the day after, a 1-day window sees it
    assert not out.loc[102, "tradable"]


def test_missing_days_are_not_tradable_nor_history():
    df = prices(volume=20_000.0)
    df.loc[60:69, ["adj_close", "close", "volume"]] = np.nan
    out = add_eligibility(df, min_turnover=100_000, window=5, min_history=5)
    assert not out.loc[60:69, "tradable"].any()
    assert not out.loc[60:69, "valid"].any()
    assert out.loc[70, "history_days"] == 60


def test_illiquid_stock_is_never_tradable():
    out = add_eligibility(prices(volume=100.0), min_turnover=100_000, window=20, min_history=50)
    assert not out["tradable"].any()


# --- full cleaning ---------------------------------------------------------------------


def test_clean_development_applies_all_rules(cfg):
    a = prices("A.MI", volume=20_000.0)
    a.loc[100:129, "volume"] = 0  # suspension
    a.loc[200, "adj_close"] *= 5  # spike
    b = scale_from(prices("B.MI", volume=20_000.0), 150, 0.1)  # unadjusted split
    c = scale_from(prices("C.MI", volume=20_000.0), 150, 1.6)  # real-looking +60% jump
    clean, report = clean_development(pd.concat([a, b, c], ignore_index=True), cfg)

    assert report.suspensions["ticker"].tolist() == ["A.MI"]
    assert report.spikes["ticker"].tolist() == ["A.MI"]
    assert report.truncations["ticker"].tolist() == ["B.MI"]
    assert report.jumps_to_review["ticker"].tolist() == ["C.MI"]
    assert set(report.rescale_factors["ticker"]) == {"A.MI", "B.MI", "C.MI"}

    summary = report.summary(clean)
    assert summary["suspended_days"] == 30
    assert summary["spike_days"] == 1
    assert summary["truncated_rows"] == 150
    assert summary["jumps_kept"] == 1
    for col in ["valid", "turnover", "median_turnover_past", "history_days", "tradable"]:
        assert col in clean.columns
    # 300 days of data: nobody reaches 2 years of history, so nothing is tradable yet.
    assert summary["tradable_tickers_last_day"] == 0
