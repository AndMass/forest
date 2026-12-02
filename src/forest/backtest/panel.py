"""Development data as wide tables (one row per trading day, one column per ticker).

Models read only `adj_close` (split and dividend adjusted). The portfolio engine
trades on the real `open` and `close` and receives `dividends` in cash, as agreed
for increment 4. Yahoo's real prices and dividends are split adjusted, so shares
are counted in today's units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FIELDS = ("open", "close", "adj_close", "dividends", "tradable")


@dataclass(frozen=True)
class Panel:
    open: pd.DataFrame
    close: pd.DataFrame
    adj_close: pd.DataFrame
    dividends: pd.DataFrame
    tradable: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    @property
    def tickers(self) -> pd.Index:
        return self.close.columns

    def until(self, last: pd.Timestamp) -> Panel:
        """The panel up to `last` included: what is known at the close of that day."""
        return Panel(**{f: getattr(self, f).loc[:last] for f in FIELDS})

    def between(self, first: pd.Timestamp, last: pd.Timestamp) -> Panel:
        return Panel(**{f: getattr(self, f).loc[first:last] for f in FIELDS})


def build_panel(dev: pd.DataFrame) -> Panel:
    """Pivot the long development table on the common trading calendar."""
    dates = pd.DatetimeIndex(np.sort(dev["date"].unique()))
    tickers = pd.Index(np.sort(dev["ticker"].unique()))

    def wide(col: str) -> pd.DataFrame:
        out = dev.pivot(index="date", columns="ticker", values=col)
        return out.reindex(index=dates, columns=tickers).astype(float)

    return Panel(
        open=wide("open"),
        close=wide("close"),
        adj_close=wide("adj_close"),
        dividends=wide("dividends").fillna(0.0),
        tradable=wide("tradable").fillna(0.0).astype(bool),
    )


def future_price(adj_close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Adjusted close `horizon` trading days after each date (the forecasting target)."""
    return adj_close.shift(-horizon)
