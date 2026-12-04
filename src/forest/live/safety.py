"""Safety checks on the orders of a day, before they can be confirmed or sent.

Any violation blocks all the orders of the day: the proposal is saved as blocked, with
the reasons, and nothing can be sent. The checks repeat what the planner should already
guarantee, so that a bug in the planner cannot reach the broker.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection

import numpy as np
import pandas as pd

from forest.config import CostsConfig
from forest.live.broker import Account
from forest.live.config import LimitsConfig
from forest.live.market import MarketData
from forest.live.orders import BUY, SELL, Order


def check_orders(
    orders: list[Order],
    account: Account,
    market: MarketData,
    day: pd.Timestamp,
    limits: LimitsConfig,
    limit_offset: float,
    costs: CostsConfig,
    etfs: Collection[str] = (),
) -> list[str]:
    """Every violated rule, in words; an empty list means the orders can go ahead. The
    volume rule does not apply to `etfs`: their liquidity comes from market makers."""
    errors: list[str] = []
    panel = market.panel
    if day != panel.dates[-1]:
        errors.append(f"i dati finiscono il {panel.dates[-1].date()}, non il {day.date()}")
        return errors

    if len(orders) > limits.max_orders_per_day:
        errors.append(f"{len(orders)} ordini, oltre il massimo di {limits.max_orders_per_day}")
    total = sum(o.value for o in orders)
    if total > limits.max_daily_value_eur:
        errors.append(
            f"controvalore del giorno {total:,.0f} €, oltre {limits.max_daily_value_eur:,.0f} €"
        )
    for oid, n in Counter(o.order_id for o in orders).items():
        if n > 1:
            errors.append(f"{oid}: identificativo ripetuto")
    sides = {}
    for o in orders:
        sides.setdefault(o.ticker, set()).add(o.side)
    for ticker, s in sides.items():
        if len(s) > 1:
            errors.append(f"{ticker}: acquisto e vendita nello stesso giorno")

    close = panel.close.iloc[-1]
    previous = panel.close.iloc[:-1].ffill().iloc[-1] if len(panel.dates) > 1 else close * np.nan
    avg_volume = market.volume.iloc[-limits.volume_window_days :].mean()
    tradable = panel.tradable.iloc[-1]
    for o in orders:
        errors += _order_errors(
            o,
            account,
            day,
            close,
            previous,
            avg_volume,
            tradable,
            limits,
            limit_offset,
            is_etf=o.ticker in etfs,
        )

    funds = account.cash
    for o in orders:
        commission = costs.commission(o.value)
        if o.side == SELL and o.ticker in account.positions:
            gain = o.value - commission - account.positions[o.ticker].cost_basis
            funds += o.value - commission - costs.capital_gains_tax * max(0.0, gain)
        elif o.side == BUY:
            funds -= o.value * (1 + costs.ftt(o.ticker)) + commission
    if funds < -1e-6:
        errors.append(f"gli acquisti superano la liquidità disponibile di {-funds:,.2f} €")
    return errors


def _order_errors(
    o: Order,
    account: Account,
    day: pd.Timestamp,
    close: pd.Series,
    previous: pd.Series,
    avg_volume: pd.Series,
    tradable: pd.Series,
    limits: LimitsConfig,
    limit_offset: float,
    is_etf: bool = False,
) -> list[str]:
    t = o.ticker
    errors = []
    if o.decision_date != day.date().isoformat():
        errors.append(f"{o.order_id}: deciso il {o.decision_date}, non il {day.date()}")
    if o.side not in (BUY, SELL):
        errors.append(f"{o.order_id}: lato sconosciuto {o.side!r}")
    if not isinstance(o.shares, int) or o.shares <= 0:
        errors.append(f"{o.order_id}: quantità non valida ({o.shares})")
    if not np.isfinite(o.limit_price) or o.limit_price <= 0:
        errors.append(f"{o.order_id}: prezzo limite non valido ({o.limit_price})")
        return errors
    if o.value > limits.max_order_eur:
        errors.append(
            f"{o.order_id}: {o.value:,.0f} €, oltre il massimo di {limits.max_order_eur:,.0f} €"
        )

    c = float(close.get(t, np.nan))
    if not np.isfinite(c) or c <= 0:
        errors.append(f"{t}: nessuna chiusura il {day.date()}")
        return errors
    if abs(o.close - c) > 1e-9 * c:
        errors.append(f"{t}: chiusura dell'ordine {o.close} diversa da quella dei dati {c}")
    if abs(o.limit_price / c - 1) > limit_offset + 1e-6:
        errors.append(
            f"{o.order_id}: limite {o.limit_price} oltre ±{limit_offset:.0%} dalla chiusura"
        )
    p = float(previous.get(t, np.nan))
    if np.isfinite(p) and p > 0 and abs(c / p - 1) > limits.max_daily_move:
        errors.append(f"{t}: si è mosso del {c / p - 1:+.0%} nell'ultima seduta")
    v = float(avg_volume.get(t, np.nan))
    if is_etf:
        pass  # an ETF's liquidity comes from market makers, not from exchange volume
    elif not np.isfinite(v) or v <= 0:
        errors.append(f"{t}: volume medio sconosciuto")
    elif o.shares > limits.max_volume_share * v:
        errors.append(
            f"{t}: {o.shares} azioni, oltre il {limits.max_volume_share:.0%} "
            f"del volume medio ({v:,.0f})"
        )

    held = account.positions.get(t)
    if o.side == SELL and (held is None or o.shares > held.shares):
        errors.append(f"{t}: vendita di {o.shares} azioni, possedute {held.shares if held else 0}")
    if o.side == BUY:
        if held is not None:
            errors.append(f"{t}: già in portafoglio, l'acquisto lo raddoppierebbe")
        if not bool(tradable.get(t, False)):
            errors.append(
                f"{t}: non acquistabile il {day.date()} (liquidità o storia insufficienti)"
            )
    return errors
