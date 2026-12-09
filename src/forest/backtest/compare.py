"""Forecast metrics and backtest of predictions already computed (the saved forecasts of
the models and their combinations), each one with and without a regime filter.

A regime filter is any function (scores, rebalance dates) -> (scores, rebalance dates):
the BOCPD filter of forest.regime puts NaN scores on the days to stay out of the market,
so the engine sells everything, and adds the days when that period starts or ends to the
rebalance dates. The portfolio engine is not touched.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pandas as pd

from forest.backtest.baselines import rebalance_dates
from forest.backtest.evaluate import strategy_name
from forest.backtest.forecasters import expected_returns
from forest.backtest.metrics import annual_returns, forecast_metrics, trading_metrics
from forest.backtest.panel import Panel, future_price
from forest.backtest.portfolio import BacktestResult, simulate
from forest.config import BacktestConfig

RegimeFilter = Callable[[pd.DataFrame, pd.DatetimeIndex], tuple[pd.DataFrame, pd.DatetimeIndex]]


@dataclass(frozen=True)
class Candidate:
    """Stitched test-year predictions of one model or combination."""

    model: str
    window: str
    horizon: int
    predicted: pd.DataFrame


@dataclass
class ComparisonReport:
    equity: pd.DataFrame
    trading: pd.DataFrame
    annual: pd.DataFrame
    forecasts: pd.DataFrame
    engine_results: dict[str, BacktestResult] = field(default_factory=dict)


def compare_predictions(
    bt: BacktestConfig,
    target: str,
    panel: Panel,
    candidates: Sequence[Candidate],
    regime_filters: dict[str, RegimeFilter] | None = None,
    progress: Callable[[str], None] | None = None,
) -> ComparisonReport:
    """Each candidate is scored as it is and once per regime filter, whose name is added
    to the strategy name (e.g. mean_expanding_h5_bocpd). `target` is target.kind."""
    regime_filters = regime_filters or {}
    curves, totals, forecasts, engine = {}, {}, [], {}
    for c in candidates:
        actual = future_price(panel, c.horizon, target)
        m = forecast_metrics(c.predicted, panel.adj_close, actual, panel.tradable)
        forecasts.append({"model": c.model, "window": c.window, "horizon": c.horizon, **m})

        dates = c.predicted.index
        scores = expected_returns(c.predicted, panel)
        rebalance = rebalance_dates(dates, c.horizon)
        variants = [("", scores, rebalance)]
        for name, regime_filter in regime_filters.items():
            variants.append((f"_{name}", *regime_filter(scores, rebalance)))
        for suffix, s, r in variants:
            label = strategy_name(c.model, c.window, c.horizon) + suffix
            res = simulate(panel, s, r, bt, dates[0], dates[-1], name=label)
            engine[label] = res
            curves[label] = res.equity
            totals[label] = res.totals
            if progress is not None:
                progress(f"{label}: valore finale {res.equity.iloc[-1]:,.0f} €")

    equity = pd.DataFrame(curves)
    trading = pd.DataFrame(
        [
            {"strategy": n, **trading_metrics(equity[n], totals[n], bt.risk_free_rate)}
            for n in equity.columns
        ]
    )
    annual = pd.DataFrame({n: annual_returns(equity[n]) for n in equity.columns})
    annual.index.name = "year"
    return ComparisonReport(
        equity=equity,
        trading=trading,
        annual=annual,
        forecasts=pd.DataFrame(forecasts),
        engine_results=engine,
    )
