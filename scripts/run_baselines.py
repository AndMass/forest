"""Backtest the reference strategies on the development data (increment 4).

Usage:  python scripts/run_baselines.py
Reads data/processed/ (written by prepare_data.py) and writes metrics, equity
curves, trades and the chart in artifacts/backtests/baselines/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import run_baselines, write_baseline_report
from forest.backtest.panel import build_panel
from forest.config import load_config
from forest.data.prepare import load_development, load_development_benchmark
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR
from forest.reports.backtest import plot_equity

OUT_DIR = ARTIFACTS_DIR / "backtests" / "baselines"
LABELS = {
    "ftse_mib": "FTSE MIB",
    "equal_weight": "Equipesato",
    "momentum_h1": "Momentum, ogni giorno",
    "momentum_h5": "Momentum, ogni 5 giorni",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    benchmark = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    report = run_baselines(cfg, panel, benchmark)
    write_baseline_report(report, OUT_DIR)
    plot_equity(
        report.equity,
        LABELS,
        OUT_DIR / "equity.png",
        "Strategie di riferimento, {} € iniziali".format(
            f"{cfg.backtest.initial_capital_eur:,.0f}".replace(",", ".")
        ),
    )

    cols = ["strategy", "final_value", "cagr", "sharpe", "max_drawdown", "turnover"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(report.trading[cols].to_string(index=False))
        print(report.forecasts.to_string(index=False))
    print(f"Risultati in {OUT_DIR}")


if __name__ == "__main__":
    main()
