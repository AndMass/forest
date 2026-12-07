"""Portfolio engine of the allocation strategy: optimal weights, changed only when it pays.

Each trading day, in this order (as in forest.backtest.portfolio):
1. dividends with ex-date today go to the shares held before the open, net of tax;
2. the orders decided the evening before run at today's open: sales first, then purchases
   with the cash available. Every execution counts for the commission of the day, whose
   counter restarts each day. A sale without a price waits for the next day;
3. the portfolio is valued at the close (last valid close for suspended stocks);
4. in the evening the optimal weights of today are compared with the current ones. The
   portfolio moves to them only if tomorrow's predicted gain, net of risk as the optimizer
   measures it, exceeds the cost of all the orders needed: commissions of the profile and
   Tobin tax ("si cambia solo se conviene"). On the first day it always moves, so that the
   capital is invested at once. Quantities are whole shares on today's close; what does
   not fit (and the dividends, until the next move) stays in cash.

Taxes follow docs/decisioni.md, as in the engine of increment 4.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from forest.allocation.config import AllocationConfig, CommissionProfile
from forest.allocation.optimize import RiskModel, utility
from forest.backtest.panel import Panel
from forest.backtest.portfolio import DIVIDEND_COLUMNS, TRADE_COLUMNS, BacktestResult
from forest.backtest.taxes import LossCarryforward
from forest.config import CostsConfig


def affordable(
    wanted: int, price: float, cash: float, fee: Callable[[float], float], ftt_rate: float
) -> int:
    """Most shares, up to `wanted`, whose price, commission and Tobin tax fit in `cash`."""
    unit = price * (1 + ftt_rate)
    n = min(wanted, int(cash // unit))
    while n > 0:
        if n * unit + fee(n * price) <= cash:
            return n
        n = min(n - 1, int((cash - fee(n * price)) // unit))
    return 0


def order_costs(
    orders: dict[int, int],
    price: np.ndarray,
    tickers: pd.Index,
    profile: CommissionProfile,
    costs: CostsConfig,
) -> float:
    """Commissions and Tobin tax of a set of orders (shares by column), sales first."""
    total, nth = 0.0, 0
    for j in sorted(orders, key=lambda j: orders[j] > 0):
        nth += 1
        value = abs(orders[j]) * price[j]
        total += profile.fee(value, nth)
        if orders[j] > 0:
            total += value * costs.ftt(tickers[j])
    return total


def simulate_allocation(
    panel: Panel,
    mu: pd.DataFrame,
    targets: pd.DataFrame,
    log_returns: pd.DataFrame,
    al: AllocationConfig,
    risk_aversion: float,
    profile: CommissionProfile,
    costs: CostsConfig,
    capital: float,
    start: pd.Timestamp,
    end: pd.Timestamp,
    name: str = "",
) -> BacktestResult:
    """Run the strategy from the close of `start` to the close of `end`. `mu` holds the
    predicted returns and `targets` the optimal weights at each close."""
    sub = panel.between(start, end)
    dates, tickers = sub.dates, sub.tickers
    open_ = sub.open.to_numpy(float)
    close = sub.close.to_numpy(float)
    mark = panel.close.ffill().loc[start:end].to_numpy(float)
    div = sub.dividends.to_numpy(float)
    mu_v = mu.reindex(index=dates, columns=tickers).to_numpy(float)
    target = targets.reindex(index=dates, columns=tickers).fillna(0.0).to_numpy(float)
    rets = log_returns.reindex(columns=tickers)
    ret_v = rets.to_numpy(float)
    first_row = rets.index.get_indexer(dates)

    cash = float(capital)
    shares: dict[int, int] = {}
    basis: dict[int, float] = {}
    pending: dict[int, int] = {}  # shares to buy (> 0) or sell (< 0) at the next open
    cgt = LossCarryforward(costs.capital_gains_tax, costs.loss_carryforward_years)
    trades, dividends = [], []
    equity = np.empty(len(dates))
    cash_series = np.empty(len(dates))
    n_positions = np.empty(len(dates), dtype=int)

    for i, day in enumerate(dates):
        # 1. dividends on the shares held before the open
        for j, n in shares.items():
            if div[i, j] > 0:
                gross = n * div[i, j]
                tax = gross * costs.dividend_tax
                cash += gross - tax
                dividends.append((day, tickers[j], n, gross, tax))

        # 2. orders at the open: sales first, then purchases by size of the order
        nth = 0
        for j in [j for j, d in pending.items() if d < 0]:
            price = open_[i, j]
            if not np.isfinite(price) or price <= 0:
                continue
            n = min(-pending.pop(j), shares[j])
            nth += 1
            value = n * price
            commission = profile.fee(value, nth)
            cost = basis[j] * n / shares[j]
            gain = value - commission - cost
            tax = cgt.realize(gain, day.year)
            cash += value - commission - tax
            shares[j] -= n
            basis[j] -= cost
            if shares[j] == 0:
                del shares[j], basis[j]
            trades.append((day, tickers[j], "sell", n, price, value, commission, 0.0, gain, tax))
        buys = [(j, d) for j, d in pending.items() if d > 0]
        for j, wanted in sorted(buys, key=lambda x: -x[1] * np.nan_to_num(open_[i, x[0]])):
            del pending[j]
            price = open_[i, j]
            if not np.isfinite(price) or price <= 0:
                continue
            ftt_rate = costs.ftt(tickers[j])
            n = affordable(wanted, price, cash, lambda v, k=nth + 1: profile.fee(v, k), ftt_rate)
            if n == 0:
                continue
            nth += 1
            value = n * price
            commission = profile.fee(value, nth)
            ftt = value * ftt_rate
            cash -= value + commission + ftt
            shares[j] = shares.get(j, 0) + n
            basis[j] = basis.get(j, 0.0) + value + commission
            trades.append((day, tickers[j], "buy", n, price, value, commission, ftt, 0.0, 0.0))

        # 3. value at the close
        value = cash + sum(n * mark[i, j] for j, n in shares.items())
        equity[i], cash_series[i], n_positions[i] = value, cash, len(shares)

        # 4. evening decision for tomorrow's open
        if i == len(dates) - 1:
            continue
        wanted = {
            j: int(target[i, j] * value // close[i, j])
            for j in np.flatnonzero(target[i] > 0)
            if np.isfinite(close[i, j]) and close[i, j] > 0
        }
        orders = {j: wanted.get(j, 0) - shares.get(j, 0) for j in set(wanted) | set(shares)}
        orders = {j: d for j, d in orders.items() if d != 0}
        if not orders:
            continue
        if shares:  # after the first day: move only if the predicted gain pays the orders
            cols = np.array(sorted(set(wanted) | set(shares)))
            r = first_row[i]
            risk = RiskModel(ret_v[max(0, r - al.covariance_days + 1) : r + 1, cols], al.shrinkage)
            m = np.nan_to_num(mu_v[i, cols], nan=0.0)
            now = np.array([shares.get(j, 0) * mark[i, j] / value for j in cols])
            best = target[i, cols]
            gain = value * (
                utility(m, risk, best, risk_aversion) - utility(m, risk, now, risk_aversion)
            )
            if gain <= order_costs(orders, close[i], tickers, profile, costs):
                continue
        pending = orders

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    dividends_df = pd.DataFrame(dividends, columns=DIVIDEND_COLUMNS)
    last = len(dates) - 1
    unrealized = sum(
        n * mark[last, j] - profile.fee(n * mark[last, j], 1) - basis[j] for j, n in shares.items()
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


def buy_and_hold(
    open_: pd.Series,
    close: pd.Series,
    capital: float,
    profile: CommissionProfile,
    costs: CostsConfig,
    ticker: str,
    name: str = "",
) -> BacktestResult:
    """One security bought with all the capital at the first open after the first close
    (decided in the evening, like the strategy) and held to the end. Meant for an
    accumulating ETF: no dividends. The tax that selling at the end would cost is
    reported apart."""
    dates = close.index
    mark = close.ffill().to_numpy(float)
    opens = open_.reindex(dates).to_numpy(float)
    equity = np.full(len(dates), float(capital))
    cash_series = equity.copy()
    positions = np.zeros(len(dates), dtype=int)
    trades, n, basis = [], 0, 0.0
    ok = np.flatnonzero(np.isfinite(opens[1:]) & (opens[1:] > 0))
    if len(ok):
        k = int(ok[0]) + 1
        price, ftt_rate = opens[k], costs.ftt(ticker)
        n = affordable(int(capital // price), price, capital, lambda v: profile.fee(v, 1), ftt_rate)
    if n:
        value = n * price
        commission = profile.fee(value, 1)
        ftt = value * ftt_rate
        cash = capital - value - commission - ftt
        basis = value + commission
        equity[k:] = cash + n * mark[k:]
        cash_series[k:] = cash
        positions[k:] = 1
        trades.append((dates[k], ticker, "buy", n, price, value, commission, ftt, 0.0, 0.0))
    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    cgt = LossCarryforward(costs.capital_gains_tax, costs.loss_carryforward_years)
    unrealized = n * mark[-1] - profile.fee(n * mark[-1], 1) - basis if n else 0.0
    totals = {
        "commissions": float(trades_df["commission"].sum()),
        "ftt": float(trades_df["ftt"].sum()),
        "capital_gains_tax": 0.0,
        "dividends_gross": 0.0,
        "dividend_tax": 0.0,
        "traded_value": float(trades_df["value"].sum()),
        "trades": int(len(trades_df)),
        "latent_tax": float(cgt.tax_if_realized(unrealized, dates[-1].year)),
    }
    return BacktestResult(
        name=name,
        equity=pd.Series(equity, index=dates, name=name),
        cash=pd.Series(cash_series, index=dates, name=name),
        positions=pd.Series(positions, index=dates, name=name),
        trades=trades_df,
        dividends=pd.DataFrame(columns=DIVIDEND_COLUMNS),
        totals=totals,
    )
