import numpy as np
import pandas as pd
import pytest

from forest.backtest.baselines import (
    backtest_period,
    benchmark_index,
    equal_weight_index,
    momentum_scores,
    rebalance_dates,
    run_baselines,
    write_baseline_report,
)
from forest.config import load_config


def test_rebalance_every_horizon():
    dates = pd.bdate_range("2024-01-01", periods=12)
    assert rebalance_dates(dates, 1).equals(dates)
    assert rebalance_dates(dates, 5).tolist() == [dates[0], dates[5], dates[10]]


def test_benchmark_bought_and_held_fills_missing_days():
    dates = pd.bdate_range("2024-01-01", periods=4)
    bench = pd.DataFrame({"date": dates[[0, 1, 3]], "close": [100.0, 110.0, 120.0]})
    out = benchmark_index(bench, dates, 10_000)
    assert out.tolist() == pytest.approx([10_000, 11_000, 11_000, 12_000])


def test_equal_weight_resets_at_month_end(make_panel):
    dates = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-29", "2024-03-01"])
    panel = make_panel(close={"A": [10, 10, 20, 20, 40], "B": [10, 10, 10, 10, 10]}, dates=dates)
    out = equal_weight_index(panel, dates[0], dates[-1], 100.0)
    # Jan 31: equal parts; Feb 1: A doubles -> 150; Feb 29 reset; Mar 1: A doubles -> 225
    assert out.tolist() == pytest.approx([100, 100, 150, 150, 225])


def test_equal_weight_only_buys_tradable(make_panel):
    dates = pd.bdate_range("2024-01-01", periods=3)
    panel = make_panel(
        close={"A": [10, 20, 20], "B": [10, 10, 10]},
        tradable={"A": [False, False, False]},
        dates=dates,
    )
    assert equal_weight_index(panel, dates[0], dates[-1], 100.0).tolist() == [100, 100, 100]


def test_momentum_uses_only_past_prices(random_panel):
    panel, _ = random_panel
    full = momentum_scores(panel, 252)
    day = panel.dates[1000]
    cut = momentum_scores(panel.until(day), 252)
    pd.testing.assert_series_equal(full.loc[day], cut.loc[day])
    expected = panel.adj_close.loc[day] / panel.adj_close.iloc[1000 - 252] - 1
    np.testing.assert_allclose(full.loc[day], expected)


def test_run_baselines_end_to_end(random_panel, tmp_path):
    cfg = load_config()
    panel, bench = random_panel
    report = run_baselines(cfg, panel, bench)
    start, end = backtest_period(panel, cfg)
    assert list(report.equity.columns) == ["ftse_mib", "equal_weight", "momentum_h1", "momentum_h5"]
    assert report.equity.index[0] == start == pd.Timestamp("2012-01-02")
    assert report.equity.index[-1] == end
    assert (report.equity.iloc[0] == cfg.backtest.initial_capital_eur).all()
    trading = report.trading.set_index("strategy")
    assert trading.loc["momentum_h1", "trades"] > trading.loc["momentum_h5", "trades"]
    assert trading.loc["momentum_h5", "commissions"] > 0
    assert np.isnan(trading.loc["ftse_mib", "commissions"])
    assert set(report.forecasts["window"]) == {"expanding", "rolling"}
    assert set(report.forecasts["horizon"]) == {1, 5}
    assert len(report.folds) == 26

    summary = write_baseline_report(report, tmp_path)
    assert len(summary["trading"]) == 4
    for name in [
        "equity.csv",
        "trading_metrics.csv",
        "annual_returns.csv",
        "forecast_metrics.csv",
        "folds.csv",
        "trades_momentum_h5.csv",
        "summary.json",
    ]:
        assert (tmp_path / name).exists()
