"""Train a model walk-forward and backtest it next to the reference strategies.

Usage:
    python scripts/run_model.py --model lstm                    # every window, horizon, year
    python scripts/run_model.py --model lstm --years 2012 --windows expanding --horizons 1

Predictions of each fold are cached in artifacts/models/<model>/<settings>/, so an
interrupted run picks up where it stopped. Results go to artifacts/backtests/<model>/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import run_baselines, write_baseline_report
from forest.backtest.evaluate import evaluate_model
from forest.backtest.panel import build_panel
from forest.config import Config, load_config
from forest.data.prepare import load_development, load_development_benchmark
from forest.device import select_device
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR
from forest.reports.backtest import plot_equity

MODELS = ("lstm",)
LABELS = {
    "ftse_mib": "FTSE MIB",
    "equal_weight": "Equipesato",
    "momentum_h1": "Momentum, ogni giorno",
    "momentum_h5": "Momentum, ogni 5 giorni",
}


def make_factory(cfg: Config, model: str):
    device = select_device(cfg.compute.device)
    if model == "lstm":
        from forest.models.recurrent import RecurrentForecaster

        params = cfg.models.lstm
        return params, lambda: RecurrentForecaster(params, "lstm", device, cfg.compute.seed)
    raise ValueError(f"unknown model {model}")


def settings_key(params, seed: int, lookback_extra: dict | None = None) -> str:
    raw = json.dumps({**asdict(params), "seed": seed, **(lookback_extra or {})}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--windows", nargs="+", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--years", nargs="+", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    benchmark = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    params, factory = make_factory(cfg, args.model)
    cache_root = ARTIFACTS_DIR / "models" / args.model / settings_key(params, cfg.compute.seed)
    out_dir = ARTIFACTS_DIR / "backtests" / args.model
    if args.years:
        out_dir = out_dir / ("years_" + "_".join(map(str, args.years)))

    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {msg}", flush=True)

    report = evaluate_model(
        cfg,
        panel,
        factory,
        args.model,
        args.windows,
        args.horizons,
        args.years,
        cache_root,
        progress,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    report.training.to_csv(out_dir / "training_log.csv", index=False)
    for name, res in report.engine_results.items():
        res.trades.to_csv(out_dir / f"trades_{name}.csv", index=False)

    trading, forecasts, equity, annual = (
        report.trading,
        report.forecasts,
        report.equity,
        report.annual,
    )
    if not args.years:  # full period: put the reference strategies next to the model
        base = run_baselines(cfg, panel, benchmark)
        write_baseline_report(base, ARTIFACTS_DIR / "backtests" / "baselines")
        trading = pd.concat([base.trading, trading], ignore_index=True)
        rw = base.forecasts[base.forecasts["window"].isin(report.forecasts["window"])]
        forecasts = pd.concat([rw, forecasts], ignore_index=True)
        equity = pd.concat([base.equity, equity], axis=1)
        annual = pd.concat([base.annual, annual], axis=1)

    trading.to_csv(out_dir / "trading_metrics.csv", index=False)
    forecasts.to_csv(out_dir / "forecast_metrics.csv", index=False)
    equity.to_csv(out_dir / "equity.csv", index_label="date")
    annual.to_csv(out_dir / "annual_returns.csv")
    labels = {**LABELS, **{c: c for c in report.equity.columns}}
    plot_equity(equity, labels, out_dir / "equity.png", f"{args.model.upper()} e riferimenti")

    cols = ["strategy", "final_value", "cagr", "sharpe", "max_drawdown", "turnover"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(trading[cols].to_string(index=False))
        print(forecasts.to_string(index=False))
    progress(f"risultati in {out_dir}")


if __name__ == "__main__":
    main()
