import numpy as np
import pandas as pd
import pytest

from forest.backtest.panel import Panel


def panel_from(
    close: dict,
    open_: dict | None = None,
    dividends: dict | None = None,
    tradable: dict | None = None,
    dates=None,
) -> Panel:
    """Small panel from per-ticker lists. Missing open = close, adj_close = close."""
    dates = (
        dates
        if dates is not None
        else pd.bdate_range("2024-01-01", periods=len(next(iter(close.values()))))
    )
    c = pd.DataFrame(close, index=dates, dtype=float)
    o = c.copy()
    for ticker, values in (open_ or {}).items():
        o[ticker] = np.asarray(values, dtype=float)
    d = pd.DataFrame(dividends or {}, index=dates, dtype=float).reindex(columns=c.columns)
    t = pd.DataFrame(tradable or {}, index=dates).reindex(columns=c.columns)
    t = t.fillna(1.0).astype(bool) if tradable is not None else c.notna()
    return Panel(open=o, close=c, adj_close=c.copy(), dividends=d.fillna(0.0), tradable=t)


@pytest.fixture
def make_panel():
    return panel_from


@pytest.fixture
def random_panel():
    """Many tickers on the full development calendar, for end-to-end runs."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2006-12-01", "2024-12-18")
    tickers = [f"T{i:02d}.MI" for i in range(15)]
    steps = rng.normal(0.0003, 0.015, size=(len(dates), len(tickers)))
    close = pd.DataFrame(20 * np.exp(np.cumsum(steps, axis=0)), index=dates, columns=tickers)
    tradable = close.notna() & (np.arange(len(dates))[:, None] >= 504)
    dividends = pd.DataFrame(0.0, index=dates, columns=tickers)
    dividends.iloc[::250, ::3] = 0.4
    panel = Panel(
        open=close * 1.001,
        close=close,
        adj_close=close.copy(),
        dividends=dividends,
        tradable=pd.DataFrame(tradable, index=dates, columns=tickers),
    )
    benchmark = pd.DataFrame(
        {"date": dates, "ticker": "FTSEMIB.MI", "close": close.mean(axis=1).to_numpy() * 1000}
    )
    return panel, benchmark
