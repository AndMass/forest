"""Train a model walk-forward and backtest it next to the reference strategies.

Usage:
    python scripts/run_model.py --model lstm                    # every window, horizon, year
    python scripts/run_model.py --model gru --years 2012 --windows expanding --horizons 5
    python scripts/run_model.py --model tft --years 2012 --windows expanding   # trial year
    python scripts/run_model.py --model deepar --years 2012 --windows expanding  # trial year
    python scripts/run_model.py --model neuralprophet

Predictions of each fold are cached in artifacts/models/<model>/<settings>/ (models_from_open
with the from_open target), so an interrupted run picks up where it stopped. Results go to
artifacts/backtests/<model>/, every file starting with the model name
(lstm_trading_metrics.csv, lstm_trades_rolling_h5.csv, ...).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import run_baselines, write_baseline_report
from forest.backtest.evaluate import evaluate_model
from forest.backtest.panel import build_panel
from forest.backtest.predictions import models_folder
from forest.config import Config, load_config, result_settings
from forest.data.prepare import load_development, load_development_benchmark
from forest.device import select_device
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR
from forest.reports.backtest import plot_equity

RECURRENT = ("lstm", "gru")  # same network and training, only the cell changes
MODELS = (*RECURRENT, "tft", "deepar", "neuralprophet")
LABELS = {
    "ftse_mib": "FTSE MIB",
    "equal_weight": "Equipesato",
    "momentum_h1": "Momentum, ogni giorno",
    "momentum_h5": "Momentum, ogni 5 giorni",
}


def make_factory(cfg: Config, model: str, on_epoch=None, device: str | None = None):
    """Forecaster factory. Device: --device, else the model's own, else compute.device."""
    if cfg.target.kind != "close_price" and model not in RECURRENT:
        raise SystemExit(f"{model}: l'obiettivo {cfg.target.kind} per ora vale solo per LSTM e GRU")
    if model in RECURRENT:
        from forest.models.recurrent import RecurrentFactory

        params = getattr(cfg.models, model)
        device = select_device(device or params.device or cfg.compute.device)
        horizons = cfg.target.horizons_days  # used only with joint_horizons
        seed = cfg.compute.seed
        factory = RecurrentFactory(
            params,
            model,
            horizons,
            device,
            seed,
            on_epoch,
            features=cfg.features,
            target=cfg.target.kind,
        )
        return params, device, factory
    if model == "tft":
        from forest.models.tft import TFTFactory

        params = cfg.models.tft
        device = select_device(device or params.device or cfg.compute.device)
        horizon = cfg.target.max_horizon  # one network predicts every horizon up to this
        seed = cfg.compute.seed
        factory = TFTFactory(params, horizon, device, seed, on_epoch, features=cfg.features)
        return params, device, factory
    if model == "deepar":
        from forest.models.deepar import DeepARFactory

        params = cfg.models.deepar
        device = select_device(device or params.device or cfg.compute.device)
        horizon = cfg.target.max_horizon  # one network predicts every horizon up to this
        seed = cfg.compute.seed
        factory = DeepARFactory(params, horizon, device, seed, on_epoch, features=cfg.features)
        return params, device, factory
    if model == "neuralprophet":
        from forest.models.neural_prophet import NeuralProphetForecaster

        params = cfg.models.neuralprophet
        device = select_device(device or params.device or cfg.compute.device)
        seed, fe = cfg.compute.seed, cfg.features
        return params, device, lambda: NeuralProphetForecaster(params, device, seed, on_epoch, fe)
    raise ValueError(f"unknown model {model}")


def settings_key(params, seed: int, data_tag: str, device: str, features=None) -> str:
    """Cache folder name: changes with the model settings, the seed, the data or the device,
    and with the windows of `features` (FeaturesConfig) if the model reads input features."""
    params = result_settings(params, features)
    raw = json.dumps({**params, "seed": seed, "data": data_tag, "device": device}, sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--windows", nargs="+", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--years", nargs="+", type=int, default=None)
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cuda", "cpu"],
        default=None,
        help="override compute.device, e.g. to compare mps and cpu on a trial year",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    dev = load_development(PROCESSED_DIR, HOLDOUT_DIR)
    benchmark = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    panel = build_panel(dev, benchmark)  # the FTSE MIB is also an input feature
    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {msg}", flush=True)

    def on_epoch(row: dict) -> None:
        progress(
            f"  {row['test_year']} epoch {row['epoch']}: "
            f"training loss {row['train_loss']:.4f}, "
            f"validation loss {row['val_loss']:.4f} ({row['seconds']:.0f} s)"
        )

    params, device, factory = make_factory(cfg, args.model, on_epoch, args.device)
    data_tag = f"{len(dev)}_{panel.dates[-1].date()}"
    cache_root = (
        ARTIFACTS_DIR
        / models_folder(cfg.target.kind)
        / args.model
        / settings_key(params, cfg.compute.seed, data_tag, device, cfg.features)
    )
    if hasattr(factory, "network_dir"):  # one network shared by the horizons (TFT, DeepAR)
        factory.network_dir = cache_root / "networks"
    out_dir = ARTIFACTS_DIR / "backtests" / args.model
    if args.years:
        out_dir = out_dir / ("years_" + "_".join(map(str, args.years)))
    progress(f"{args.model} su {device}, cache in {cache_root}")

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

    def result(name: str) -> Path:
        return out_dir / f"{args.model}_{name}"

    out_dir.mkdir(parents=True, exist_ok=True)
    report.training.to_csv(result("training_log.csv"), index=False)
    for name, res in report.engine_results.items():  # name: <model>_<window>_h<horizon>
        res.trades.to_csv(result(f"trades_{name.removeprefix(args.model + '_')}.csv"), index=False)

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

    trading.to_csv(result("trading_metrics.csv"), index=False)
    forecasts.to_csv(result("forecast_metrics.csv"), index=False)
    equity.to_csv(result("equity.csv"), index_label="date")
    annual.to_csv(result("annual_returns.csv"))
    labels = {**LABELS, **{c: c for c in report.equity.columns}}
    plot_equity(equity, labels, result("equity.png"), f"{args.model.upper()} e riferimenti")

    cols = ["strategy", "final_value", "cagr", "sharpe", "max_drawdown", "turnover"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(trading[cols].to_string(index=False))
        print(forecasts.to_string(index=False))
    progress(f"risultati in {out_dir}")


if __name__ == "__main__":
    main()
