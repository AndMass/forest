"""Run the paper pipeline day after day on development data, without asking.

It is the same code as the daily routine (plan, confirm, send), with the confirmation
given automatically, so a period of months can be checked in a few seconds. Next to
it, the backtest engine runs the same strategy on the same period as a reference: the
two differ only by the rules of real orders (limits, worst-case sizing, capital cap).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from forest.backtest.baselines import momentum_scores
from forest.backtest.portfolio import simulate
from forest.live.broker import PaperBroker
from forest.live.pipeline import BLOCKED, PENDING, Pipeline, PipelineError


def replay(pipeline: Pipeline, start: str, end: str) -> pd.DataFrame:
    """One row per session: account value at the close, cash, positions, proposal status."""
    if not isinstance(pipeline.broker, PaperBroker):
        raise PipelineError("il replay funziona solo con il broker simulato")
    dates = pipeline.market.dates
    sessions = dates[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if len(sessions) == 0:
        raise PipelineError(f"nessuna seduta tra {start} e {end}")
    rows = []
    for day in sessions:
        prop = pipeline.plan(day)
        sent = 0
        if prop.status == PENDING:
            pipeline.confirm(day, approved=True, by="automatica")
            sent = len(pipeline.send(day))
            prop = pipeline.load_proposal(day)
        account = pipeline.broker.account()
        rows.append(
            {
                "date": day,
                "value": prop.value,
                "cash": round(account.cash, 2),
                "positions": len(account.positions),
                "status": prop.status,
                "orders": len(prop.orders),
                "sent": sent,
                "blocked_by": "; ".join(prop.violations) if prop.status == BLOCKED else "",
            }
        )
    return pd.DataFrame(rows).set_index("date")


def backtest_reference(pipeline: Pipeline, start: str, end: str) -> pd.Series:
    """The backtest engine on the same period, strategy, horizon and capital."""
    cfg, live, market = pipeline.cfg, pipeline.live, pipeline.market
    panel = market.panel
    sessions = market.dates[
        (market.dates >= pd.Timestamp(start)) & (market.dates <= pd.Timestamp(end))
    ]
    scores = momentum_scores(panel, cfg.baselines.momentum_lookback_days)
    bt = replace(cfg.backtest, initial_capital_eur=live.capital_eur)
    res = simulate(
        panel,
        scores,
        sessions[:: live.horizon_days],
        bt,
        sessions[0],
        sessions[-1],
        name="backtest",
    )
    return res.equity
