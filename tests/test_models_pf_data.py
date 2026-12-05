import numpy as np
import pandas as pd
import pytest

from forest.models.pf_data import fit_frame, long_frame, prediction_frame
from forest.models.sequences import log_returns


@pytest.fixture
def adj():
    dates = pd.bdate_range("2024-01-01", periods=12)
    a = 10 * np.exp(np.cumsum(np.full(12, 0.01)))
    b = 20 * np.exp(np.cumsum(np.linspace(-0.02, 0.02, 12)))
    frame = pd.DataFrame({"A": a, "B": b}, index=dates)
    frame.iloc[5, 1] = np.nan  # B: one missing day splits it into two segments
    return frame


def test_long_frame_splits_gaps_into_segments(adj):
    frame = long_frame(adj, encoder_len=3)
    a = frame[frame["ticker"] == "A"]
    assert a["group"].unique().tolist() == ["A#0"]
    assert a["time_idx"].tolist() == list(range(1, 12))  # day 0 has no return
    np.testing.assert_allclose(a["log_ret"], 0.01, rtol=1e-5)
    b = frame[frame["ticker"] == "B"]
    # B returns: days 1-4, then days 7-11 (days 5 and 6 touch the missing price)
    assert b.groupby("group")["time_idx"].apply(list).to_dict() == {
        "B#0": [1, 2, 3, 4],
        "B#1": [7, 8, 9, 10, 11],
    }
    assert (frame["date"] == adj.index[frame["time_idx"]]).all()


def test_long_frame_drops_segments_shorter_than_the_window(adj):
    frame = long_frame(adj, encoder_len=5)
    assert set(frame["group"]) == {"A#0", "B#1"}


def test_fit_frame_keeps_encoder_and_target_rows(adj):
    frame = long_frame(adj, encoder_len=3)
    rows, min_idx = fit_frame(frame, adj.index, adj.index[4], adj.index[6], 3, 2)
    assert min_idx == 5  # first decoder day of the sample dated day 4
    a = rows[rows["ticker"] == "A"]["time_idx"].tolist()
    assert a == list(range(2, 9))  # encoder from day 2 (4 - 3 + 1), targets up to 6 + 2


def test_prediction_frame_one_series_per_ticker_and_day(adj):
    dates = adj.index[[3, 9]]
    rows = prediction_frame(adj, dates, encoder_len=3, pred_len=2)
    returns = log_returns(adj)
    assert sorted(rows["group"].unique()) == [
        "A@2024-01-04",
        "A@2024-01-12",
        "B@2024-01-04",
        "B@2024-01-12",
    ]
    one = rows[rows["group"] == "B@2024-01-12"]
    assert one["time_idx"].tolist() == [7, 8, 9, 10, 11]
    np.testing.assert_allclose(one["log_ret"].iloc[:3], returns[7:10, 1], rtol=1e-6)
    assert (one["log_ret"].iloc[3:] == 0).all()  # placeholders, never the real future
    assert (one["date"].iloc[3:] == adj.index[9]).all()
    assert (one["origin"] == adj.index[9]).all()


def test_prediction_frame_does_not_depend_on_later_data(adj):
    day = adj.index[8]
    full = prediction_frame(adj, adj.index[[8]], 3, 2)
    cut = prediction_frame(adj.loc[:day], adj.index[[8]], 3, 2)
    pd.testing.assert_frame_equal(full, cut)


def test_prediction_frame_skips_windows_that_span_a_gap(adj):
    rows = prediction_frame(adj, adj.index[[6, 7]], 3, 2)  # B misses the price of day 5
    assert sorted(rows["group"].unique()) == ["A@2024-01-09", "A@2024-01-10"]


def test_prediction_frame_empty_when_no_window(adj):
    rows = prediction_frame(adj, adj.index[[0]], 3, 2)
    assert rows.empty and "origin" in rows.columns


@pytest.fixture
def feat(adj):
    """A feature known every day but day 3 of A."""
    values = pd.DataFrame(
        np.arange(24, dtype=float).reshape(12, 2), index=adj.index, columns=adj.columns
    )
    values.iloc[3, 0] = np.nan
    return values


def test_long_frame_adds_features_and_splits_where_one_is_missing(adj, feat):
    frame = long_frame(adj, encoder_len=3, features={"f": feat})
    assert frame.columns.tolist() == [*long_frame(adj, 3).columns, "f"]
    a = frame[frame["ticker"] == "A"]
    # A: days 1-2, then 4-11; days 1-2 are shorter than the window
    assert a.groupby("group")["time_idx"].apply(list).to_dict() == {"A#1": list(range(4, 12))}
    col = adj.columns.get_indexer(frame["ticker"])
    np.testing.assert_array_equal(frame["f"], feat.to_numpy()[frame["time_idx"], col])
    b = frame[frame["ticker"] == "B"]
    assert b.groupby("group")["time_idx"].apply(list).to_dict() == {
        "B#0": [1, 2, 3, 4],
        "B#1": [7, 8, 9, 10, 11],
    }


def test_long_frame_empty_keeps_the_feature_columns(adj, feat):
    frame = long_frame(adj, encoder_len=20, features={"f": feat})
    assert frame.empty and "f" in frame.columns


def test_prediction_frame_features_in_the_window_zero_after(adj, feat):
    rows = prediction_frame(adj, adj.index[[9]], 3, 2, features={"f": feat})
    one = rows[rows["group"] == "B@2024-01-12"]
    np.testing.assert_array_equal(one["f"].iloc[:3], feat["B"].iloc[7:10])
    assert (one["f"].iloc[3:] == 0).all()
    plain = prediction_frame(adj, adj.index[[9]], 3, 2).columns.tolist()
    assert rows.columns.tolist() == [*plain[:-1], "f", "origin"]


def test_prediction_frame_needs_every_feature_known_in_the_window(adj, feat):
    rows = prediction_frame(adj, adj.index[[4, 5, 6]], 3, 2, features={"f": feat})
    # A misses the feature on day 3, so only its window of days 4-6 is complete;
    # B misses the price of day 5, so only its window of days 2-4 is
    assert sorted(rows["group"].unique()) == ["A@2024-01-09", "B@2024-01-05"]


def test_prediction_frame_with_features_does_not_depend_on_later_data(adj, feat):
    day = adj.index[8]
    full = prediction_frame(adj, adj.index[[8]], 3, 2, features={"f": feat})
    cut = prediction_frame(adj.loc[:day], adj.index[[8]], 3, 2, features={"f": feat.loc[:day]})
    pd.testing.assert_frame_equal(full, cut)
