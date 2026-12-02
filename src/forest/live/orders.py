"""Orders proposed by the pipeline and their fixed identifiers.

Each order is identified by decision day, side and ticker, so planning the same day
twice gives the same identifiers and an order is never sent twice (see journal.py).
Prices are limits: a purchase pays at most the close plus the offset, a sale accepts
at least the close minus the offset.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import pandas as pd

BUY, SELL = "buy", "sell"
PRICE_DECIMALS = 4  # Borsa Italiana quotes up to 4 decimals; the tick table is checked in inc. 16


@dataclass(frozen=True)
class Order:
    order_id: str
    decision_date: str  # ISO date of the close the order was decided on
    ticker: str
    side: str  # buy | sell
    shares: int
    limit_price: float
    close: float  # the reference close of the decision day
    reason: str

    @property
    def value(self) -> float:
        """Most cash the order can move: shares at the limit price."""
        return self.shares * self.limit_price

    def as_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> Order:
        return Order(**d)


def order_id(decision_date: pd.Timestamp, side: str, ticker: str) -> str:
    """Short, fixed identifier: F + yymmdd + B/S + ticker without the market suffix."""
    code = re.sub(r"[^A-Z0-9]", "", ticker.upper().removesuffix(".MI"))
    return f"F{pd.Timestamp(decision_date):%y%m%d}{'B' if side == BUY else 'S'}{code}"


def limit_price(close: float, side: str, offset: float) -> float:
    """Buy at most close x (1 + offset), sell at least close x (1 - offset), on the grid."""
    scale = 10**PRICE_DECIMALS
    if side == BUY:
        return math.floor(close * (1 + offset) * scale + 1e-6) / scale
    return math.ceil(close * (1 - offset) * scale - 1e-6) / scale


def orders_table(orders: list[Order]) -> pd.DataFrame:
    """The orders as a table for the terminal and the CSV of the proposal."""
    cols = ["order_id", "side", "ticker", "shares", "limit_price", "close", "value", "reason"]
    rows = [{**o.as_dict(), "close": round(o.close, 4), "value": round(o.value, 2)} for o in orders]
    return pd.DataFrame(rows, columns=cols)
