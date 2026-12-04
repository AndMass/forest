"""Market data seen by the daily pipeline.

In this increment the only source is `replay`: the cleaned development data, read
through `load_development`, which refuses any date of the sealed holdout. The
pipeline pretends that the chosen day is today and sees only what was known at its
close. Today's data from Yahoo arrive with increment 18, after the holdout validation.
The ETFs of `data.etfs` sit next to the stocks; an ETF can be bought on any day it has
a price, since its liquidity comes from market makers rather than from exchange volume.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from forest.backtest.panel import Panel, build_panel
from forest.data.prepare import load_development, load_development_etfs

COLUMNS = ["date", "ticker", "open", "close", "adj_close", "dividends", "tradable", "volume"]


@dataclass(frozen=True)
class MarketData:
    panel: Panel
    volume: pd.DataFrame  # shares traded per day, same shape as the panel

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panel.dates

    def session(self, day: str | pd.Timestamp) -> pd.Timestamp:
        """`day` as a trading session of the calendar, or an error if the market was closed."""
        day = pd.Timestamp(day).normalize()
        if day not in self.dates:
            raise ValueError(f"{day.date()} is not a trading session in the data")
        return day

    def next_session(self, day: pd.Timestamp) -> pd.Timestamp | None:
        i = self.dates.get_loc(day)
        return self.dates[i + 1] if i + 1 < len(self.dates) else None

    def sessions_between(self, first: pd.Timestamp, last: pd.Timestamp) -> int:
        """Trading sessions after `first` up to `last` included."""
        return int(self.dates.get_loc(last) - self.dates.get_loc(first))

    def until(self, day: pd.Timestamp) -> MarketData:
        """What is known at the close of `day`."""
        return MarketData(panel=self.panel.until(day), volume=self.volume.loc[:day])


def market_from_development(dev: pd.DataFrame, etfs: pd.DataFrame | None = None) -> MarketData:
    if etfs is not None and len(etfs):
        etfs = etfs.assign(tradable=etfs["close"].gt(0))
        dev = pd.concat([dev[COLUMNS], etfs[COLUMNS]], ignore_index=True)
    panel = build_panel(dev)
    volume = dev.pivot(index="date", columns="ticker", values="volume")
    volume = volume.reindex(index=panel.dates, columns=panel.tickers).astype(float)
    return MarketData(panel=panel, volume=volume)


def load_replay_market(processed_dir: Path, holdout_dir: Path) -> MarketData:
    return market_from_development(
        load_development(processed_dir, holdout_dir),
        load_development_etfs(processed_dir, holdout_dir),
    )
