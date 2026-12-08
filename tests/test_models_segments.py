import numpy as np
import pandas as pd

from forest.backtest.panel import Panel
from forest.models.segments import (
    known_runs,
    prediction_runs,
    sample_count,
    session_stamps,
    stamp_positions,
    training_frame,
)
from forest.models.sequences import log_returns, log_targets, sample_positions


def returns_with_gap(days=80, tickers=3, gap=(30, 40)):
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, (days, tickers))
    r[0] = np.nan  # no return on the first day
    r[gap[0] : gap[1], 1] = np.nan  # a suspension of the second stock
    return r


def origins(frame, lookback, horizon):
    """(position, ID) of every sample NeuralProphet makes from a training frame."""
    out = set()
    for ident, part in frame.groupby("ID"):
        pos = stamp_positions(part["ds"])
        for i in range(lookback - 1, len(pos) - horizon):
            out.add((int(pos[i]), ident.split("#")[0]))
    return out


def test_stamps_round_trip():
    positions = np.array([0, 1, 7, 4500])
    stamps = session_stamps(positions)
    assert (np.diff(stamps[:2]) == pd.Timedelta(days=1)).all()
    np.testing.assert_array_equal(stamp_positions(stamps), positions)


def test_known_runs():
    v = np.array([np.nan, 1, 2, 3, np.nan, 4, 5, np.nan, 6, 7, 8, 9])
    assert known_runs(v, 1) == [(1, 4), (5, 7), (8, 12)]
    assert known_runs(v, 3) == [(1, 4), (8, 12)]
    assert known_runs(np.full(3, np.nan), 1) == []


def test_training_frame_splits_stocks_at_gaps():
    r = returns_with_gap()
    tickers = pd.Index(["A", "B", "C"])
    frame = training_frame(r, tickers, 20, 70, lookback=5, horizon=2)
    assert list(frame.columns) == ["ds", "y", "ID"]
    assert frame["y"].notna().all()
    assert sorted(frame["ID"].unique()) == ["A#0", "B#0", "B#1", "C#0"]
    pos = stamp_positions(frame["ds"])
    assert pos.min() == 20 - 5 + 1 and pos.max() == 70 + 2  # inputs before, targets after
    for _ident, part in frame.groupby("ID"):
        assert (np.diff(stamp_positions(part["ds"])) == 1).all()  # no holes inside a series


def test_training_samples_match_the_lstm():
    """Same samples as the LSTM: full input window up to t, known target at t + h."""
    rng = np.random.default_rng(2)
    prices = pd.DataFrame(np.exp(rng.normal(0, 0.01, (80, 3)).cumsum(axis=0)), columns=list("ABC"))
    prices.iloc[30:40, 1] = np.nan  # suspension
    prices.iloc[:12, 2] = np.nan  # listed later
    returns, lookback, horizon = log_returns(prices), 5, 2
    first, last = 10, 70
    frame = training_frame(returns, prices.columns, first, last, lookback, horizon)

    mask = np.zeros(len(prices), dtype=bool)
    mask[first : last + 1] = True
    history = Panel(prices, prices, prices, prices * 0.0, prices.notna())
    targets = log_targets(history, horizon, "close_price")
    rows, cols = sample_positions(returns, targets, mask, lookback)
    lstm = {(int(i), prices.columns[j]) for i, j in zip(rows, cols, strict=True)}
    assert origins(frame, lookback, horizon) == lstm
    assert sample_count(frame, lookback, horizon) == len(lstm)


def test_empty_training_frame():
    r = np.full((30, 2), np.nan)
    frame = training_frame(r, pd.Index(["A", "B"]), 10, 20, 5, 1)
    assert frame.empty and list(frame.columns) == ["ds", "y", "ID"]
    assert sample_count(frame, 5, 1) == 0


def test_prediction_runs_need_a_full_window():
    r = returns_with_gap()
    lookback = 5
    wanted = np.array([35, 42, 44, 60])
    runs = prediction_runs(r, wanted, lookback)
    covered = {}
    for col, first, values in runs:
        assert np.isfinite(values).all()
        assert len(values) >= lookback
        for t in range(first + lookback - 1, first + len(values)):
            covered.setdefault(col, set()).add(t)
        assert first + len(values) - 1 in wanted  # cut after the last session needed
    assert {35, 42, 44, 60} <= covered[0]
    # stock B: suspended until 39, its first full window of 5 returns ends on 44
    assert 44 in covered[1] and 60 in covered[1]
    assert 35 not in covered[1] and 42 not in covered[1]
    assert prediction_runs(r, np.array([], dtype=int), lookback) == []
