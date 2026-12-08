"""The allocation strategy on one period of the saved forecasts, next to its references.

Choice period: every source of forecasts (each model and their mean), both windows, every
risk aversion of the grid, every commission profile and capital. Check period: only the
strategy chosen on the choice period, with every profile and capital. The references are
the FTSE MIB ETF bought and held, the current top 10 on the same forecasts with the current
commission profile, and the tradable stocks in equal parts without costs: the same stocks
listed today, so it shows how much of a result comes from the universe and not the forecasts.

The forecast of `horizon_days` decides. Its risk is the variance over the same days, the
daily covariance times `horizon_days`, so a risk aversion means the same on any horizon.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from forest.allocation.config import AllocationConfig, Chosen
from forest.allocation.engine import buy_and_hold, simulate_allocation
from forest.allocation.measures import calibration, signals
from forest.allocation.optimize import markowitz_targets
from forest.backtest.baselines import equal_weight_index, rebalance_dates
from forest.backtest.forecasters import expected_returns
from forest.backtest.metrics import annual_returns, forecast_metrics, trading_metrics
from forest.backtest.panel import Panel, future_price
from forest.backtest.portfolio import BacktestResult, simulate
from forest.config import Config


@dataclass
class AllocationReport:
    trading: pd.DataFrame
    equity: pd.DataFrame
    annual: pd.DataFrame
    forecasts: pd.DataFrame
    calibration: pd.DataFrame
    signals: pd.DataFrame
    engine_results: dict[str, BacktestResult] = field(default_factory=dict)


def period_dates(dates: pd.DatetimeIndex, years: tuple[int, int]) -> pd.DatetimeIndex:
    return dates[(dates.year >= years[0]) & (dates.year <= years[1])]


def run_allocation(
    cfg: Config,
    al: AllocationConfig,
    panel: Panel,
    preds: dict[tuple[str, str, int], pd.DataFrame],
    etf: pd.DataFrame | None,
    years: tuple[int, int],
    chosen: Chosen | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> AllocationReport:
    """`preds` maps (source, window, horizon) to the stitched test-year forecasts; `etf`
    holds the benchmark ETF (date, open, close) or is None if it was not downloaded."""
    sources = sorted({(s, w) for s, w, h in preds if h == al.horizon_days})
    if chosen is not None:
        sources = [(chosen.model, chosen.window)]
    aversions = [chosen.risk_aversion] if chosen is not None else list(al.risk_aversion)
    log_returns = np.log(panel.adj_close).diff()
    rows, curves, results = [], {}, {}
    forecasts, calib, sigs = [], [], []

    def add(res: BacktestResult, **info) -> None:
        results[res.name] = res
        curves[res.name] = res.equity
        metrics = trading_metrics(res.equity, res.totals, cfg.backtest.risk_free_rate)
        days = int(res.trades["date"].nunique())
        rows.append({"strategy": res.name, **info, **metrics, "trading_days": days})

    for source, window in sources:
        dates = period_dates(preds[(source, window, al.horizon_days)].index, years)
        for h in (al.horizon_days, al.info_horizon_days):
            if (source, window, h) not in preds:
                continue
            pred = preds[(source, window, h)].loc[dates]
            ret = expected_returns(pred, panel)
            key = {"source": source, "window": window, "horizon": h}
            actual = future_price(panel, h, cfg.target.kind)
            forecasts.append(
                {**key, **forecast_metrics(pred, panel.adj_close, actual, panel.tradable)}
            )
            calib.append(calibration(ret, panel, h, al.calibration_bins).assign(**key))
            sigs.append(signals(ret, panel, h, al.signal_threshold).assign(**key))

        mu = expected_returns(preds[(source, window, al.horizon_days)].loc[dates], panel)
        for lam in aversions:
            label = f"{source} {window}, avversione al rischio {lam:g}"
            per_day = lam * al.horizon_days  # variance over the horizon = days x daily
            targets = markowitz_targets(
                mu,
                log_returns,
                panel.tradable,
                dates,
                per_day,
                al.max_weight,
                al.covariance_days,
                al.min_history_days,
                al.shrinkage,
                lambda year, label=label: progress(f"{label}: pesi {year}"),
            )
            for profile in al.commissions:
                for capital in al.capitals_eur:
                    name = f"{source}_{window}_ra{lam:g}_{profile.name}_{capital:g}"
                    res = simulate_allocation(
                        panel,
                        mu,
                        targets,
                        log_returns,
                        al,
                        per_day,
                        profile,
                        cfg.backtest.costs,
                        capital,
                        dates[0],
                        dates[-1],
                        name=name,
                    )
                    add(
                        res,
                        kind="markowitz",
                        source=source,
                        window=window,
                        risk_aversion=lam,
                        commission=profile.name,
                        capital=capital,
                    )
                    progress(f"{name}: valore finale {res.equity.iloc[-1]:,.0f} €")
        for capital in al.capitals_eur:  # the current strategy, current commissions only
            bt = replace(cfg.backtest, initial_capital_eur=capital)
            name = f"{source}_{window}_top{bt.top_n}_{capital:g}"
            reb = rebalance_dates(dates, al.horizon_days)
            res = simulate(panel, mu, reb, bt, dates[0], dates[-1], name=name)
            add(res, kind=f"top{bt.top_n}", source=source, window=window, capital=capital)

    if sources:
        dates = period_dates(preds[(*sources[0], al.horizon_days)].index, years)
        for capital in al.capitals_eur:
            name = f"equal_weight_{capital:g}"
            curves[name] = equal_weight_index(panel, dates[0], dates[-1], capital).rename(name)
            metrics = trading_metrics(curves[name], None, cfg.backtest.risk_free_rate)
            rows.append({"strategy": name, "kind": "equal_weight", "capital": capital, **metrics})

    if etf is not None and sources:
        table = etf.set_index("date").reindex(dates)
        for profile in al.commissions:
            for capital in al.capitals_eur:
                name = f"etf_{profile.name}_{capital:g}"
                res = buy_and_hold(
                    table["open"],
                    table["close"],
                    capital,
                    profile,
                    cfg.backtest.costs,
                    al.benchmark_etf,
                    name=name,
                )
                add(
                    res,
                    kind="etf",
                    source=al.benchmark_etf,
                    commission=profile.name,
                    capital=capital,
                )

    equity = pd.DataFrame(curves)
    annual = pd.DataFrame({n: annual_returns(equity[n].dropna()) for n in equity.columns})
    annual.index.name = "year"
    return AllocationReport(
        trading=pd.DataFrame(rows),
        equity=equity,
        annual=annual,
        forecasts=pd.DataFrame(forecasts),
        calibration=pd.concat(calib, ignore_index=True) if calib else pd.DataFrame(),
        signals=pd.concat(sigs, ignore_index=True) if sigs else pd.DataFrame(),
        engine_results=results,
    )
