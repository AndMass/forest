"""Development data as wide tables (one row per trading day, one column per ticker).

Models read only `adj_close` (split and dividend adjusted); the from_open target also
reads the open (`future_price`). The portfolio engine trades on the real `open` and
`close` and receives `dividends` in cash, as agreed for increment 4. Yahoo's real prices
and dividends are split adjusted, so shares are counted in today's units. The input
features of increment 27 also read `high`, `low`, `volume` and the FTSE MIB close
(`market`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FIELDS = ("open", "close", "adj_close", "dividends", "tradable", "high", "low", "volume", "market")


@dataclass(frozen=True)
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    adj_close: pd.DataFrame
    dividends: pd.DataFrame
    tradable: pd.DataFrame
    # Only the input features read these (increment 27); None where they are not loaded.
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None  # shares traded
    market: pd.Series | None = None  # FTSE MIB close on the same calendar

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> pd.Index:
        return self.close.columns

    def until(self, last: pd.Timestamp) -> Panel:
        """The panel up to `last` included: what is known at the close of that day."""
        return Panel(**{f: _rows(getattr(self, f), slice(None, last)) for f in FIELDS})

    def between(self, first: pd.Timestamp, last: pd.Timestamp) -> Panel:
        return Panel(**{f: _rows(getattr(self, f), slice(first, last)) for f in FIELDS})


def _rows(table: pd.DataFrame | pd.Series | None, rows: slice):
    return None if table is None else table.loc[rows]


def build_panel(dev: pd.DataFrame, benchmark: pd.DataFrame | None = None) -> Panel:
    """Pivot the long development table on the common trading calendar. High, low, volume
    and the benchmark (FTSE MIB, from load_development_benchmark) are optional: only the
    features read them, and a table without them (the live market) builds a panel without."""
    dates = pd.DatetimeIndex(np.sort(dev["date"].unique()))
    tickers = pd.Index(np.sort(dev["ticker"].unique()))

    def wide(col: str) -> pd.DataFrame:
        out = dev.pivot(index="date", columns="ticker", values=col)
        return out.reindex(index=dates, columns=tickers).astype(float)

    market = None
    if benchmark is not None:
        market = benchmark.set_index("date")["close"].reindex(dates).astype(float)
    return Panel(
        open=wide("open"),
        close=wide("close"),
        adj_close=wide("adj_close"),
        dividends=wide("dividends").fillna(0.0),
        tradable=wide("tradable").fillna(0.0).astype(bool),
        market=market,
        **{col: wide(col) for col in ("high", "low", "volume") if col in dev.columns},
    )


def future_price(panel: Panel, horizon: int, kind: str) -> pd.DataFrame:
    """The forecasting target of each date (target.kind), as an adjusted price.

    close_price: the adjusted close `horizon` trading days later. from_open (increment 36):
    today's adjusted close moved by the return from tomorrow's open to that close, both on
    the adjusted scale, so a dividend is not a loss.
    """
    later = panel.adj_close.shift(-horizon)
    if kind == "close_price":
        return later
    adj_open = panel.open * panel.adj_close / panel.close
    return panel.adj_close * later / adj_open.shift(-1)
