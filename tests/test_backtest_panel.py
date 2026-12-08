"""Wide tables from the long development table, with the fields of the features."""

import numpy as np
import pandas as pd
import pytest

from forest.backtest.panel import build_panel, future_price


def long_table():
    dates = pd.bdate_range("2024-01-01", periods=3)
    rows = []
    for ticker, base in (("A.MI", 10.0), ("B.MI", 20.0)):
        for i, day in enumerate(dates):
            if ticker == "B.MI" and i == 0:
                continue  # B starts a day later
            price = base + i
            rows.append(
                {
                    "date": day,
                    "ticker": ticker,
                    "open": price - 0.5,
                    "high": price + 1,
                    "low": price - 1,
                    "close": price,
                    "adj_close": price,
                    "volume": 1000.0 * (i + 1),
                    "dividends": 0.0,
                    "tradable": True,
                }
            )
    return pd.DataFrame(rows), dates


def test_build_panel_with_features_fields():
    dev, dates = long_table()
    benchmark = pd.DataFrame({"date": dates[::-1], "close": [30000.0, 20000.0, 10000.0]})
    panel = build_panel(dev, benchmark)
    assert panel.high.loc[dates[1], "A.MI"] == 12.0
    assert panel.low.loc[dates[2], "B.MI"] == 21.0
    assert panel.volume.loc[dates[2], "A.MI"] == 3000.0
    assert pd.isna(panel.volume.loc[dates[0], "B.MI"])
    assert panel.market.tolist() == [10000.0, 20000.0, 30000.0]

    cut = panel.until(dates[1])
    assert len(cut.high) == len(cut.low) == len(cut.volume) == len(cut.market) == 2
    middle = panel.between(dates[1], dates[1])
    assert middle.market.tolist() == [20000.0]


def test_build_panel_without_benchmark():
    dev, dates = long_table()
    panel = build_panel(dev)
    assert panel.market is None and panel.until(dates[0]).market is None
    assert panel.volume.shape == panel.close.shape


def test_build_panel_without_high_low_volume():
    """The live market builds its panel from fewer columns."""
    dev, _ = long_table()
    panel = build_panel(dev.drop(columns=["high", "low", "volume"]))
    assert panel.high is None and panel.low is None and panel.volume is None


def test_future_price_from_the_close():
    dev, dates = long_table()
    panel = build_panel(dev)
    actual = future_price(panel, 1, "close_price")
    assert actual.loc[dates[0], "A.MI"] == 11.0
    assert actual.loc[dates[2]].isna().all()


def test_future_price_from_tomorrows_open_on_the_adjusted_scale():
    """Today's adjusted close moved by the return from tomorrow's adjusted open to the
    adjusted close h days later (increment 36). A dividend paid on the morning of the
    entry halves the adjustment factor of the days before it, not of the entry day."""
    dates = pd.bdate_range("2024-01-01", periods=4)
    close = [10.0, 12.0, 13.0, 15.0]
    factor = [0.5, 1.0, 1.0, 1.0]  # dividend ex-date on day 1
    dev = pd.DataFrame(
        {
            "date": dates,
            "ticker": "A.MI",
            "open": [9.0, 11.0, 12.5, 14.0],
            "close": close,
            "adj_close": np.multiply(close, factor),
            "dividends": [0.0, 5.0, 0.0, 0.0],
            "tradable": True,
        }
    )
    panel = build_panel(dev)
    actual = future_price(panel, 2, "from_open")
    # day 0: enter at the open of day 1 (11), exit at the close of day 2 (13)
    assert actual.loc[dates[0], "A.MI"] == pytest.approx(5.0 * 13.0 / 11.0)
    # day 1: enter at the open of day 2 (12.5), exit at the close of day 3 (15)
    assert actual.loc[dates[1], "A.MI"] == pytest.approx(12.0 * 15.0 / 12.5)
    assert actual.loc[dates[2:], "A.MI"].isna().all()
