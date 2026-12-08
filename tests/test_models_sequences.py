import numpy as np
import pandas as pd
import pytest

from forest.backtest.panel import Panel
from forest.models.sequences import (
    Scaler,
    complete_inputs,
    gather_windows,
    log_returns,
    log_targets,
    sample_positions,
    summed_returns,
)


@pytest.fixture
def adj():
    dates = pd.bdate_range("2024-01-01", periods=8)
    a = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0]
    b = [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0, 1.0]
    return pd.DataFrame({"A": a, "B": b}, index=dates)


def as_panel(adj, open_=None):
    return Panel(
        open=adj if open_ is None else open_,
        close=adj,
        adj_close=adj,
        dividends=adj * 0.0,
        tradable=adj.notna(),
    )


def test_log_returns_and_targets(adj):
    r = log_returns(adj)
    assert np.isnan(r[0]).all()
    np.testing.assert_allclose(r[1:, 0], np.log(2))
    assert np.isnan(r[2, 1]) and np.isnan(r[3, 1])  # a gap breaks two returns
    t = log_targets(as_panel(adj), 2, "close_price")
    np.testing.assert_allclose(t[:-2, 0], np.log(4))
    assert np.isnan(t[-2:]).all()


def test_targets_from_tomorrows_open(adj):
    open_ = adj * 1.5  # every open 50% above the close of its day
    t = log_targets(as_panel(adj, open_), 2, "from_open")
    # from the open of t + 1 (1.5 x 2^(t+1)) to the close of t + 2 (2^(t+2))
    np.testing.assert_allclose(t[:-2, 0], np.log(2 / 1.5))
    assert np.isnan(t[-2:]).all()


def test_daily_forecasts_summed_over_the_horizon():
    daily = np.array([[0.01, 0.02, 0.03, 0.04], [0.5, -0.1, -0.1, 9.0]])
    np.testing.assert_allclose(summed_returns(daily, 3, "close_price"), [0.06, 0.3])
    # from tomorrow's open: the first day (the night and tomorrow's session) is left out
    np.testing.assert_allclose(summed_returns(daily, 3, "from_open"), [0.05, -0.2])


def test_complete_inputs_needs_the_whole_window(adj):
    ok = complete_inputs(log_returns(adj), 3)
    assert ok[:, 0].tolist() == [False, False, False, True, True, True, True, True]
    # B: returns missing on rows 0, 2, 3 -> first complete window ends on row 6
    assert ok[:, 1].tolist() == [False] * 6 + [True, True]


def test_sample_positions_respect_dates_and_targets(adj):
    r, t = log_returns(adj), log_targets(as_panel(adj), 1, "close_price")
    mask = np.array([True] * 8)
    rows, cols = sample_positions(r, t, mask, 3)
    # A: rows 3..6 (row 7 has no target); B: row 6 only
    assert sorted(zip(rows.tolist(), cols.tolist(), strict=True)) == [
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (6, 1),
    ]
    mask[:5] = False
    rows, _ = sample_positions(r, None, mask, 3)
    assert set(rows.tolist()) == {5, 6, 7}


def test_windows_end_on_the_sample_date():
    returns = np.arange(20, dtype=float).reshape(10, 2)  # value = 2 * row + col
    x = gather_windows(returns, np.array([4, 9]), np.array([1, 0]), 3)
    assert x.tolist() == [[5.0, 7.0, 9.0], [14.0, 16.0, 18.0]]
    assert x.dtype == np.float32


def test_scaler_round_trip():
    rng = np.random.default_rng(0)
    x, y = rng.normal(0.001, 0.02, (100, 5, 1)), rng.normal(0.002, 0.03, 100)
    s = Scaler.fit(x, y)
    assert abs(s.inputs(x).mean()) < 1e-5 and abs(s.inputs(x).std() - 1) < 1e-5
    np.testing.assert_allclose(s.to_log_return(s.targets(y).astype(float)), y, rtol=1e-5)


def test_scaler_standardizes_each_channel_by_its_own():
    rng = np.random.default_rng(0)
    x = np.stack([rng.normal(0.0, 0.02, (100, 5)), rng.normal(12.0, 3.0, (100, 5))], axis=-1)
    z = Scaler.fit(x, rng.normal(size=100)).inputs(x.astype(np.float32))
    assert z.dtype == np.float32
    np.testing.assert_allclose(z.mean(axis=(0, 1)), 0.0, atol=1e-5)
    np.testing.assert_allclose(z.std(axis=(0, 1)), 1.0, atol=1e-5)


def test_one_channel_scales_as_before():
    """Without features the inputs are the same numbers as with the scalar scaler of before."""
    rng = np.random.default_rng(1)
    x = rng.normal(0.001, 0.02, (50, 7)).astype(np.float32)
    s = Scaler.fit(x[..., None], rng.normal(size=50))
    before = ((x - float(np.mean(x))) / float(np.std(x))).astype(np.float32)
    np.testing.assert_array_equal(s.inputs(x[..., None])[..., 0], before)
