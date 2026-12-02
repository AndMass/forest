import pandas as pd

from forest.reports.backtest import plot_equity


def test_plot_equity_writes_a_png(tmp_path):
    dates = pd.bdate_range("2012-01-02", periods=300)
    equity = pd.DataFrame(
        {"a": 10_000 * 1.001 ** pd.RangeIndex(300), "b": [10_000.0] * 300}, index=dates
    )
    out = plot_equity(equity, {"a": "Strategia A"}, tmp_path / "eq.png", "Prova")
    assert out.exists() and out.stat().st_size > 0
