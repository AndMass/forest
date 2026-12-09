"""Reference strategies the models have to beat (increment 4).

- FTSE MIB bought and held: the price index, without costs or dividends;
- equal weight: every tradable stock in equal parts, weights reset at each month
  end, on adjusted prices (dividends reinvested), without costs or taxes;
- momentum: the top N stocks by 12-month return, run through the portfolio engine
  with the same rebalancing, costs and taxes as the models;
- "price unchanged": the reference for the forecast metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from forest.backtest.folds import folds_table, make_folds
from forest.backtest.forecasters import RandomWalk, walk_forward_predict
from forest.backtest.metrics import annual_returns, forecast_metrics, trading_metrics
from forest.backtest.panel import Panel, future_price
from forest.backtest.portfolio import BacktestResult, simulate
from forest.config import Config


def backtest_period(panel: Panel, cfg: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    wf = cfg.backtest.walk_forward
    days = panel.dates[
        (panel.dates >= pd.Timestamp(wf.first_test_year, 1, 1))
        & (panel.dates < pd.Timestamp(wf.last_test_year + 1, 1, 1))
    ]
    return days[0], days[-1]


def rebalance_dates(dates: pd.DatetimeIndex, horizon: int) -> pd.DatetimeIndex:
    """Every `horizon` trading days from the first date: daily for 1, weekly for 5."""
    return dates[::horizon]


def benchmark_index(benchmark: pd.DataFrame, dates: pd.DatetimeIndex, capital: float) -> pd.Series:
    """The benchmark bought at the first close and held, on the given calendar."""
    level = benchmark.set_index("date")["close"].sort_index()
    level = level.reindex(level.index.union(dates)).ffill().reindex(dates)
    return (capital * level / level.iloc[0]).rename("ftse_mib")


def equal_weight_index(
    panel: Panel, start: pd.Timestamp, end: pd.Timestamp, capital: float
) -> pd.Series:
    """Tradable stocks in equal parts, chosen and reweighted at each month-end close."""
    adj = panel.adj_close.ffill().loc[start:end]
    tradable = panel.tradable.loc[start:end].to_numpy(bool)
    prices = adj.to_numpy(float)
    dates = adj.index
    month = dates.to_period("M")
    month_end = np.flatnonzero(np.r_[month[1:] != month[:-1], True])
    points = sorted({0, *[int(i) for i in month_end if i < len(dates) - 1]})
    values = np.empty(len(dates))
    values[0] = capital
    for k, i0 in enumerate(points):
        i1 = points[k + 1] if k + 1 < len(points) else len(dates) - 1
        members = tradable[i0]
        if members.any():
            rel = prices[i0 + 1 : i1 + 1][:, members] / prices[i0, members]
            values[i0 + 1 : i1 + 1] = values[i0] * rel.mean(axis=1)
        else:
            values[i0 + 1 : i1 + 1] = values[i0]
    return pd.Series(values, index=dates, name="equal_weight")


def momentum_scores(panel: Panel, lookback: int) -> pd.DataFrame:
    """Return over the last `lookback` trading days, on adjusted prices known at each close."""
    adj = panel.adj_close.ffill()
    return (adj / adj.shift(lookback) - 1).where(panel.adj_close.notna())


@dataclass
class BaselineReport:
    equity: pd.DataFrame
    trading: pd.DataFrame
    annual: pd.DataFrame
    forecasts: pd.DataFrame
    folds: pd.DataFrame
    engine_results: dict[str, BacktestResult] = field(default_factory=dict)


def run_baselines(cfg: Config, panel: Panel, benchmark: pd.DataFrame) -> BaselineReport:
    bt = cfg.backtest
    start, end = backtest_period(panel, cfg)
    dates = panel.dates[(panel.dates >= start) & (panel.dates <= end)]
    capital = bt.initial_capital_eur

    curves = {
        "ftse_mib": benchmark_index(benchmark, dates, capital),
        "equal_weight": equal_weight_index(panel, start, end, capital),
    }
    totals: dict[str, dict | None] = {"ftse_mib": None, "equal_weight": None}
    engine_results = {}
    scores = momentum_scores(panel, cfg.baselines.momentum_lookback_days)
    for h in cfg.target.horizons_days:
        name = f"momentum_h{h}"
        res = simulate(panel, scores, rebalance_dates(dates, h), bt, start, end, name=name)
        engine_results[name] = res
        curves[name] = res.equity
        totals[name] = res.totals

    equity = pd.DataFrame(curves)
    trading = pd.DataFrame(
        [
            {"strategy": n, **trading_metrics(equity[n], totals[n], bt.risk_free_rate)}
            for n in equity.columns
        ]
    )
    annual = pd.DataFrame({n: annual_returns(equity[n]) for n in equity.columns})
    annual.index.name = "year"

    rows, fold_tables = [], []
    for window in bt.windows:
        folds = make_folds(panel.dates, bt, window)
        fold_tables.append(folds_table(folds))
        for h in cfg.target.horizons_days:
            pred = walk_forward_predict(RandomWalk, panel, folds, h)
            actual = future_price(panel, h, cfg.target.kind)
            m = forecast_metrics(pred, panel.adj_close, actual, panel.tradable)
            rows.append({"model": RandomWalk.name, "window": window.kind, "horizon": h, **m})

    return BaselineReport(
        equity=equity,
        trading=trading,
        annual=annual,
        forecasts=pd.DataFrame(rows),
        folds=pd.concat(fold_tables, ignore_index=True),
        engine_results=engine_results,
    )


def write_baseline_report(report: BaselineReport, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report.equity.to_csv(out_dir / "equity.csv", index_label="date")
    report.trading.to_csv(out_dir / "trading_metrics.csv", index=False)
    report.annual.to_csv(out_dir / "annual_returns.csv")
    report.forecasts.to_csv(out_dir / "forecast_metrics.csv", index=False)
    report.folds.to_csv(out_dir / "folds.csv", index=False)
    for name, res in report.engine_results.items():
        res.trades.to_csv(out_dir / f"trades_{name}.csv", index=False)
        res.dividends.to_csv(out_dir / f"dividends_{name}.csv", index=False)
    summary = {
        "trading": report.trading.to_dict(orient="records"),
        "forecasts": report.forecasts.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
