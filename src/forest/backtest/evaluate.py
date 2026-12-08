"""Walk-forward evaluation of one forecasting model: predictions, forecast metrics and
the trading backtest, for each window and horizon, comparable with the baselines."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import rebalance_dates
from forest.backtest.folds import Fold, make_folds
from forest.backtest.forecasters import (
    Forecaster,
    expected_returns,
    fold_key,
    walk_forward_predict,
)
from forest.backtest.metrics import annual_returns, forecast_metrics, trading_metrics
from forest.backtest.panel import Panel, future_price
from forest.backtest.portfolio import BacktestResult, simulate
from forest.config import Config


@dataclass
class ModelReport:
    name: str
    equity: pd.DataFrame
    trading: pd.DataFrame
    annual: pd.DataFrame
    forecasts: pd.DataFrame
    training: pd.DataFrame
    engine_results: dict[str, BacktestResult] = field(default_factory=dict)


def strategy_name(model: str, window: str, horizon: int) -> str:
    return f"{model}_{window}_h{horizon}"


def evaluate_model(
    cfg: Config,
    panel: Panel,
    make_forecaster: Callable[[], Forecaster],
    name: str,
    windows: Sequence[str] | None = None,
    horizons: Sequence[int] | None = None,
    years: Sequence[int] | None = None,
    cache_root: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> ModelReport:
    bt = cfg.backtest
    windows = list(windows or [w.kind for w in bt.windows])
    horizons = list(horizons or cfg.target.horizons_days)
    curves, totals, forecasts, training, engine = {}, {}, [], [], {}

    for window in [w for w in bt.windows if w.kind in windows]:
        folds = make_folds(panel.dates, bt, window)
        if years is not None:
            folds = [f for f in folds if f.test_year in set(years)]
        for h in horizons:
            label = strategy_name(name, window.kind, h)

            cache = cache_root / f"h{h}" if cache_root is not None else None
            logs: dict[int, dict] = {}

            def on_fold(fold: Fold, model: Forecaster, h=h, label=label, cache=cache, logs=logs):
                log = dict(getattr(model, "training_log", {}) or {})
                logs[fold.test_year] = log
                if cache is not None:
                    cache.mkdir(parents=True, exist_ok=True)
                    (cache / f"{fold_key(fold)}.json").write_text(json.dumps(log))
                if progress is not None:
                    brief = {k: v for k, v in log.items() if k != "curve"}
                    progress(f"{label} {fold.test_year}: {brief}")

            pred = walk_forward_predict(make_forecaster, panel, folds, h, cache, on_fold)
            for fold in folds:
                saved = cache / f"{fold_key(fold)}.json" if cache is not None else None
                log = logs.get(fold.test_year)
                if log is None and saved is not None and saved.exists():
                    log = json.loads(saved.read_text())
                if log:
                    row = {k: v for k, v in log.items() if k != "curve"}
                    training.append(
                        {"window": window.kind, "horizon": h, "test_year": fold.test_year, **row}
                    )
            actual = future_price(panel, h, cfg.target.kind)
            m = forecast_metrics(pred, panel.adj_close, actual, panel.tradable)
            forecasts.append({"model": name, "window": window.kind, "horizon": h, **m})

            dates = pred.index
            res = simulate(
                panel,
                expected_returns(pred, panel),
                rebalance_dates(dates, h),
                bt,
                dates[0],
                dates[-1],
                name=label,
            )
            engine[label] = res
            curves[label] = res.equity
            totals[label] = res.totals

    equity = pd.DataFrame(curves)
    trading = pd.DataFrame(
        [
            {"strategy": n, **trading_metrics(equity[n], totals[n], bt.risk_free_rate)}
            for n in equity.columns
        ]
    )
    annual = pd.DataFrame({n: annual_returns(equity[n]) for n in equity.columns})
    annual.index.name = "year"
    return ModelReport(
        name=name,
        equity=equity,
        trading=trading,
        annual=annual,
        forecasts=pd.DataFrame(forecasts),
        training=pd.DataFrame(training),
        engine_results=engine,
    )
