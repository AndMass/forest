"""Brokers the pipeline can send orders to.

`Broker` is what the pipeline needs from any broker. `PaperBroker` is the simulated
one, the default: it keeps cash, positions and open orders in a JSON file and executes
the orders at the next open with the same costs and taxes as the backtest (commission
with minimum and maximum, Tobin tax on purchases, 26% on realized gains with the loss
carryforward, 26% on dividends). Directa is in directa.py (read-only until increment 16).

Differences from the backtest engine, because real orders are fixed the evening before:
- an order has a limit: a purchase whose open is above the limit, or a sale whose open
  is below it, is not executed and expires at the end of the day;
- a purchase that does not fit the cash is rejected as a whole, it is not reduced;
- an order without an opening price expires instead of waiting for the next day.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from forest.backtest.taxes import LossCarryforward
from forest.config import CostsConfig
from forest.live.orders import BUY, SELL, Order


@dataclass
class Position:
    ticker: str
    shares: int
    cost_basis: float  # what the shares cost, buy commission included, Tobin tax excluded


@dataclass
class Account:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)

    def value(self, marks: Mapping[str, float]) -> float:
        """Cash plus the positions at the given prices (usually the last close)."""
        return self.cash + sum(p.shares * float(marks[t]) for t, p in self.positions.items())


@dataclass(frozen=True)
class Execution:
    """What happened to an order, or a dividend, at a session."""

    day: str
    kind: str  # filled | expired | rejected | dividend
    ticker: str
    order_id: str = ""
    side: str = ""
    shares: int = 0
    price: float = 0.0
    commission: float = 0.0
    ftt: float = 0.0
    tax: float = 0.0
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


class Broker(Protocol):
    name: str

    def account(self) -> Account: ...

    def open_order_ids(self) -> list[str]: ...

    def known_order_ids(self) -> set[str]:
        """Every order id the broker has ever received, open or not."""
        ...

    def place(self, order: Order) -> None: ...

    def cancel_all(self) -> list[str]:
        """Cancel every open order; return their ids."""
        ...


class DuplicateOrderError(ValueError):
    """The broker already received an order with this id."""


class PaperBroker:
    """Simulated broker with its state in one JSON file."""

    name = "paper"

    def __init__(self, path: Path, costs: CostsConfig, initial_cash: float):
        self.path = Path(path)
        self.costs = costs
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.state = {
                "cash": float(initial_cash),
                "positions": {},
                "open_orders": [],
                "known_ids": [],
                "last_session": None,
                "losses": [],
                "initial_cash": float(initial_cash),
            }

    # --- Broker -------------------------------------------------------------------------
    def account(self) -> Account:
        return Account(
            cash=self.state["cash"],
            positions={t: Position(**p) for t, p in self.state["positions"].items()},
        )

    def open_orders(self) -> list[Order]:
        return [Order.from_dict(o) for o in self.state["open_orders"]]

    def open_order_ids(self) -> list[str]:
        return [o["order_id"] for o in self.state["open_orders"]]

    def known_order_ids(self) -> set[str]:
        return set(self.state["known_ids"])

    def place(self, order: Order) -> None:
        if order.order_id in self.known_order_ids():
            raise DuplicateOrderError(order.order_id)
        if order.shares <= 0 or not order.limit_price > 0:
            raise ValueError(f"invalid order {order.order_id}")
        self.state["open_orders"].append(order.as_dict())
        self.state["known_ids"].append(order.order_id)
        self._save()

    def cancel_all(self) -> list[str]:
        ids = [o["order_id"] for o in self.state["open_orders"]]
        self.state["open_orders"] = []
        self._save()
        return ids

    # --- simulation ---------------------------------------------------------------------
    @property
    def last_session(self) -> pd.Timestamp | None:
        last = self.state["last_session"]
        return None if last is None else pd.Timestamp(last)

    def settle(
        self, day: pd.Timestamp, open_prices: pd.Series, dividends: pd.Series
    ) -> list[Execution]:
        """Run the session `day`: dividends, then the open orders at the open, sales first.

        Orders decided on `day` or later stay open. Running the same day twice does nothing.
        """
        day = pd.Timestamp(day)
        if self.last_session is not None and day <= self.last_session:
            return []
        co, iso = self.costs, day.date().isoformat()
        cgt = LossCarryforward(co.capital_gains_tax, co.loss_carryforward_years)
        cgt.losses = [list(x) for x in self.state["losses"]]
        events: list[Execution] = []

        for ticker, pos in sorted(self.state["positions"].items()):
            div = float(dividends.get(ticker, 0.0) or 0.0)
            if div > 0:
                gross = pos["shares"] * div
                tax = gross * co.dividend_tax
                self.state["cash"] += gross - tax
                events.append(
                    Execution(iso, "dividend", ticker, shares=pos["shares"], price=div, tax=tax)
                )

        due = [Order.from_dict(o) for o in self.state["open_orders"]]
        due = [o for o in due if pd.Timestamp(o.decision_date) < day]
        later = [o for o in self.state["open_orders"] if pd.Timestamp(o["decision_date"]) >= day]
        for order in [o for o in due if o.side == SELL] + [o for o in due if o.side == BUY]:
            price = float(open_prices.get(order.ticker, np.nan))
            events.append(self._execute(order, price, iso, day.year, cgt))

        self.state["open_orders"] = later
        self.state["losses"] = cgt.losses
        self.state["last_session"] = iso
        self._save()
        return events

    def _execute(
        self, order: Order, price: float, iso: str, year: int, cgt: LossCarryforward
    ) -> Execution:
        co = self.costs
        base = dict(day=iso, ticker=order.ticker, order_id=order.order_id, side=order.side)
        if not np.isfinite(price) or price <= 0:
            return Execution(**base, kind="expired", note="nessun prezzo di apertura")
        if order.side == BUY and price > order.limit_price:
            return Execution(**base, kind="expired", price=price, note="apertura sopra il limite")
        if order.side == SELL and price < order.limit_price:
            return Execution(**base, kind="expired", price=price, note="apertura sotto il limite")

        n = order.shares
        value = n * price
        commission = co.commission(value)
        positions = self.state["positions"]
        if order.side == SELL:
            pos = positions.get(order.ticker)
            if pos is None or pos["shares"] < n:
                return Execution(**base, kind="rejected", note="azioni non possedute")
            basis = pos["cost_basis"] * n / pos["shares"]
            tax = cgt.realize(value - commission - basis, year)
            self.state["cash"] += value - commission - tax
            pos["shares"] -= n
            pos["cost_basis"] -= basis
            if pos["shares"] == 0:
                del positions[order.ticker]
            return Execution(
                **base, kind="filled", shares=n, price=price, commission=commission, tax=tax
            )

        ftt = value * co.financial_transaction_tax
        if value + commission + ftt > self.state["cash"] + 1e-9:
            return Execution(**base, kind="rejected", price=price, note="liquidità insufficiente")
        self.state["cash"] -= value + commission + ftt
        pos = positions.setdefault(
            order.ticker, {"ticker": order.ticker, "shares": 0, "cost_basis": 0.0}
        )
        pos["shares"] += n
        pos["cost_basis"] += value + commission
        return Execution(
            **base, kind="filled", shares=n, price=price, commission=commission, ftt=ftt
        )

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)
