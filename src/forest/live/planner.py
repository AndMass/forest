"""From a ranking and the current account to the orders for the next open.

The rules are the backtest's (docs/decisioni.md, increment 4): the `top_n` tradable
stocks with the best score, one share of which fits 1/top_n of the portfolio; stocks
that left the top are sold, new entries are bought with 1/top_n of the portfolio in
ranking order, the others are not touched. Two differences come from real orders:

- the portfolio is split on min(account value, capital_eur), so the pipeline never
  manages more than the agreed capital;
- quantities are fixed in the evening, so a purchase must fit the cash in the worst
  case: every purchase at its limit, every sale at its limit, minus commissions and the
  tax on the gain without the loss carryforward. Entries that do not fit are reduced,
  last in ranking order first, as the backtest does at the open.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forest.backtest.baselines import momentum_scores
from forest.backtest.portfolio import affordable_shares, select_top
from forest.config import CostsConfig
from forest.live.broker import Account
from forest.live.market import MarketData
from forest.live.orders import BUY, SELL, Order, limit_price, order_id


@dataclass
class Plan:
    day: pd.Timestamp
    value: float  # account value at the close
    budget: float  # money for each new entry
    target: list[str]  # the stocks the strategy wants to hold, in ranking order
    orders: list[Order] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def strategy_scores(
    strategy: str, market: MarketData, day: pd.Timestamp, lookback: int
) -> pd.Series:
    """The ranking score of every stock at the close of `day` (higher is better)."""
    if strategy == "momentum":
        return momentum_scores(market.panel.until(day), lookback).loc[day]
    raise ValueError(f"unknown strategy: {strategy}")


def plan_orders(
    account: Account,
    market: MarketData,
    day: pd.Timestamp,
    scores: pd.Series,
    *,
    top_n: int,
    capital_eur: float,
    limit_offset: float,
    costs: CostsConfig,
) -> Plan:
    panel = market.panel
    close = panel.close.loc[day]
    mark = panel.close.loc[:day].ffill().iloc[-1]
    tickers = panel.tickers
    value = account.value(mark)
    budget = min(value, capital_eur) / top_n

    picked = select_top(
        scores.reindex(tickers).to_numpy(float),
        panel.tradable.loc[day].reindex(tickers).fillna(False).to_numpy(bool),
        close.reindex(tickers).to_numpy(float),
        budget,
        top_n,
    )
    target = [str(tickers[j]) for j in picked]
    plan = Plan(day=day, value=value, budget=budget, target=target)

    funds = account.cash
    for ticker in sorted(set(account.positions) - set(target)):
        pos = account.positions[ticker]
        c = float(close.get(ticker, np.nan))
        if not np.isfinite(c) or c <= 0:
            plan.notes.append(f"{ticker}: vendita rimandata, nessuna chiusura oggi")
            continue
        lim = limit_price(c, SELL, limit_offset)
        proceeds = pos.shares * lim
        commission = costs.commission(proceeds)
        tax = costs.capital_gains_tax * max(0.0, proceeds - commission - pos.cost_basis)
        funds += proceeds - commission - tax
        plan.orders.append(
            Order(
                order_id=order_id(day, SELL, ticker),
                decision_date=day.date().isoformat(),
                ticker=ticker,
                side=SELL,
                shares=pos.shares,
                limit_price=lim,
                close=c,
                reason=f"esce dai primi {top_n}",
            )
        )

    for rank, ticker in enumerate(target, start=1):
        if ticker in account.positions:
            continue
        c = float(close[ticker])
        lim = limit_price(c, BUY, limit_offset)
        wanted = int(budget // c)
        n = affordable_shares(wanted, lim, funds, costs)
        if n == 0:
            plan.notes.append(f"{ticker}: acquisto saltato, non ci sta nella liquidità")
            continue
        if n < wanted:
            plan.notes.append(f"{ticker}: {n} azioni invece di {wanted}, per la liquidità")
        funds -= n * lim * (1 + costs.financial_transaction_tax) + costs.commission(n * lim)
        plan.orders.append(
            Order(
                order_id=order_id(day, BUY, ticker),
                decision_date=day.date().isoformat(),
                ticker=ticker,
                side=BUY,
                shares=n,
                limit_price=lim,
                close=c,
                reason=f"entra nei primi {top_n} (posizione {rank})",
            )
        )

    ids = [o.order_id for o in plan.orders]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two orders share an id: {ids}")
    return plan
