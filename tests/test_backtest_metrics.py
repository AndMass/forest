import numpy as np
import pandas as pd
import pytest

from forest.backtest.metrics import (
    annual_returns,
    cagr,
    forecast_metrics,
    max_drawdown,
    sharpe,
    trading_metrics,
)


def series(values, start="2020-01-01", freq="B"):
    return pd.Series(
        values, index=pd.date_range(start, periods=len(values), freq=freq), dtype=float
    )


def test_cagr_of_a_doubling_over_two_years():
    eq = pd.Series([100.0, 200.0], index=pd.to_datetime(["2020-01-01", "2021-12-31"]))
    assert cagr(eq) == pytest.approx(2 ** (365.25 / 730) - 1)


def test_max_drawdown():
    assert max_drawdown(series([100, 120, 90, 130, 104])) == pytest.approx(-0.25)


def test_sharpe_with_zero_risk_free_rate():
    eq = series([100, 101, 100, 102, 101])
    r = eq.pct_change().dropna()
    assert sharpe(eq) == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert np.isnan(sharpe(series([100, 100, 100])))


def test_annual_returns_start_from_previous_year_end():
    eq = pd.Series(
        [100.0, 110.0, 99.0, 120.0],
        index=pd.to_datetime(["2020-01-02", "2020-12-31", "2021-06-30", "2021-12-31"]),
    )
    ann = annual_returns(eq)
    assert ann.index.tolist() == [2020, 2021]
    assert ann.tolist() == pytest.approx([0.10, 120 / 110 - 1])


def test_trading_metrics_with_engine_totals():
    eq = pd.Series([100.0, 100.0], index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
    totals = {
        "commissions": 3.0,
        "ftt": 1.0,
        "capital_gains_tax": 2.0,
        "dividends_gross": 4.0,
        "dividend_tax": 1.04,
        "traded_value": 400.0,
        "trades": 4,
        "latent_tax": 5.0,
    }
    m = trading_metrics(eq, totals)
    years = 731 / 365.25
    assert m["turnover"] == pytest.approx(400 / 2 / 100 / years)
    assert m["final_value_after_latent_tax"] == 95.0
    assert "turnover" not in trading_metrics(eq)


@pytest.fixture
def prices():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2023-01-02", periods=40)
    cols = [f"S{i}" for i in range(8)]
    return pd.DataFrame(10 * np.exp(rng.normal(0, 0.02, (40, 8)).cumsum(0)), dates, cols)


def test_perfect_forecast(prices):
    actual = prices.shift(-1)
    universe = pd.DataFrame(True, prices.index, prices.columns)
    m = forecast_metrics(actual.iloc[:-1], prices, actual, universe)
    assert m["mae"] == pytest.approx(0.0)
    assert m["directional_accuracy"] == 1.0
    assert m["information_coefficient"] == pytest.approx(1.0)
    assert m["observations"] == 39 * 8


def test_price_unchanged_has_no_direction_or_ranking(prices):
    actual = prices.shift(-1)
    universe = pd.DataFrame(True, prices.index, prices.columns)
    m = forecast_metrics(prices.iloc[:-1], prices, actual, universe)
    assert np.isnan(m["directional_accuracy"])
    assert np.isnan(m["information_coefficient"])
    expected = np.abs(np.log(prices / actual)).iloc[:-1].to_numpy().mean()
    assert m["mae"] == pytest.approx(expected)


def test_universe_limits_the_rows(prices):
    actual = prices.shift(-1)
    universe = pd.DataFrame(False, prices.index, prices.columns)
    universe["S0"] = True
    m = forecast_metrics(actual.iloc[:-1], prices, actual, universe)
    assert m["observations"] == 39
    assert np.isnan(m["information_coefficient"])  # one stock per day: no ranking
