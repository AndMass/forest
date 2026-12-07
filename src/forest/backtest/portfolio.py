"""Portfolio engine: long only, top N by score, orders at the next open.

Each trading day, in this order:
1. dividends with ex-date today go to the shares held before the open, net of tax;
2. orders decided the evening before run at today's open: sales first, then
   purchases in ranking order with the cash available;
3. the portfolio is valued at the close (last valid close for suspended stocks);
4. on a rebalance day the strategy picks the N best tradable stocks by score.
   Stocks that left the top N are sold, new entries are bought with 1/N of the
   portfolio, stocks that stay are not touched. Quantities use today's close,
   since the order is entered in the evening.

Costs follow docs/decisioni.md: commission per order with minimum and maximum,
Tobin tax on every purchase, 26% on each realized gain after the loss
carryforward, 26% on dividends. The Tobin tax is not part of the cost basis.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forest.backtest.panel import Panel
from forest.backtest.taxes import LossCarryforward
from forest.config import BacktestConfig, CostsConfig

TRADE_COLUMNS = [
    "date",
    "ticker",
    "side",
    "shares",
    "price",
    "value",
    "commission",
    "ftt",
    "gain",
    "tax",
]
DIVIDEND_COLUMNS = ["date", "ticker", "shares", "gross", "tax"]


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    cash: pd.Series
    positions: pd.Series
    trades: pd.DataFrame
    dividends: pd.DataFrame
    totals: dict = field(default_factory=dict)


def affordable_shares(
    wanted: int, price: float, cash: float, costs: CostsConfig, ticker: str = ""
) -> int:
    """Most shares, up to `wanted`, whose price, commission and Tobin tax fit in `cash`."""
    unit = price * (1 + costs.ftt(ticker))
    n = min(wanted, int(cash // unit))
    while n > 0:
        if n * unit + costs.commission(n * price) <= cash:
            return n
        n = min(n - 1, int((cash - costs.commission(n * price)) // unit))
    return 0


def select_top(
    scores: np.ndarray, tradable: np.ndarray, close: np.ndarray, budget: float, top_n: int
) -> np.ndarray:
    """Columns of the `top_n` highest scores among tradable stocks one share of which fits
    the budget. Ties go to the first ticker in alphabetical order."""
    ok = tradable & np.isfinite(scores) & np.isfinite(close) & (close <= budget)
    candidates = np.flatnonzero(ok)
    order = candidates[np.argsort(-scores[candidates], kind="stable")]
    return order[:top_n]


def simulate(
    panel: Panel,
    scores: pd.DataFrame,
    rebalance_dates: Iterable[pd.Timestamp],
    bt: BacktestConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    name: str = "",
) -> BacktestResult:
    """Run the strategy from the close of `start` to the close of `end`."""
    co = bt.costs
    sub = panel.between(start, end)
    dates, tickers = sub.dates, sub.tickers
    open_ = sub.open.to_numpy(float)
    close = sub.close.to_numpy(float)
    mark = panel.close.ffill().loc[start:end].to_numpy(float)
    div = sub.dividends.to_numpy(float)
    tradable = sub.tradable.to_numpy(bool)
    score = scores.reindex(index=dates, columns=tickers).to_numpy(float)
    rebalance = np.isin(dates, pd.DatetimeIndex(list(rebalance_dates)))

    cash = float(bt.initial_capital_eur)
    shares: dict[int, int] = {}
    basis: dict[int, float] = {}
    pending_sells: set[int] = set()
    pending_buys: list[tuple[int, int]] = []
    cgt = LossCarryforward(co.capital_gains_tax, co.loss_carryforward_years)
    trades, dividends = [], []
    equity = np.empty(len(dates))
    cash_series = np.empty(len(dates))
    n_positions = np.empty(len(dates), dtype=int)

    for i, day in enumerate(dates):
        # 1. dividends on the shares held before the open
        for j, n in shares.items():
            if div[i, j] > 0:
                gross = n * div[i, j]
                tax = gross * co.dividend_tax
                cash += gross - tax
                dividends.append((day, tickers[j], n, gross, tax))

        # 2. orders at the open: sales first, a sale without a price waits for the next day,
        # and so does one whose proceeds do not cover the commission
        for j in sorted(pending_sells):
            price = open_[i, j]
            if not np.isfinite(price) or price <= 0:
                continue
            n = shares[j]
            value = n * price
            commission = co.commission(value)
            if value <= commission:
                continue
            del shares[j]
            gain = value - commission - basis.pop(j)
            tax = cgt.realize(gain, day.year)
            cash += value - commission - tax
            pending_sells.discard(j)
            trades.append((day, tickers[j], "sell", n, price, value, commission, 0.0, gain, tax))
        for j, wanted in pending_buys:
            price = open_[i, j]
            if not np.isfinite(price) or price <= 0 or j in shares:
                continue
            n = affordable_shares(wanted, price, cash, co, tickers[j])
            if n == 0:
                continue
            value = n * price
            commission = co.commission(value)
            ftt = value * co.ftt(tickers[j])
            cash -= value + commission + ftt
            shares[j] = n
            basis[j] = value + commission
            trades.append((day, tickers[j], "buy", n, price, value, commission, ftt, 0.0, 0.0))
        pending_buys = []

        # 3. value at the close
        value = cash + sum(n * mark[i, j] for j, n in shares.items())
        equity[i], cash_series[i], n_positions[i] = value, cash, len(shares)

        # 4. new orders for tomorrow's open
        if rebalance[i] and i < len(dates) - 1:
            budget = value / bt.top_n
            target = select_top(score[i], tradable[i], close[i], budget, bt.top_n)
            keep = set(target.tolist())
            pending_sells = set(shares) - keep
            pending_buys = [(j, int(budget // close[i, j])) for j in target if j not in shares]

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    dividends_df = pd.DataFrame(dividends, columns=DIVIDEND_COLUMNS)
    last = len(dates) - 1
    unrealized = sum(
        n * mark[last, j] - co.commission(n * mark[last, j]) - basis[j] for j, n in shares.items()
    )
    totals = {
        "commissions": float(trades_df["commission"].sum()),
        "ftt": float(trades_df["ftt"].sum()),
        "capital_gains_tax": float(trades_df["tax"].sum()),
        "dividends_gross": float(dividends_df["gross"].sum()),
        "dividend_tax": float(dividends_df["tax"].sum()),
        "traded_value": float(trades_df["value"].sum()),
        "trades": int(len(trades_df)),
        "latent_tax": float(cgt.tax_if_realized(unrealized, dates[last].year)),
    }
    return BacktestResult(
        name=name,
        equity=pd.Series(equity, index=dates, name=name),
        cash=pd.Series(cash_series, index=dates, name=name),
        positions=pd.Series(n_positions, index=dates, name=name),
        trades=trades_df,
        dividends=dividends_df,
        totals=totals,
    )
