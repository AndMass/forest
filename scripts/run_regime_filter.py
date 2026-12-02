"""BOCPD regime filter on the development data (increment 10).

Usage:
    python scripts/run_regime_filter.py                    # regimes + filter on momentum
    python scripts/run_regime_filter.py --actions cash freeze reduce

Computes the regimes of the watched series (configs/default.yaml, regime_filter),
then backtests the momentum baseline with and without the filter, for every trigger.
Nothing is trained: it takes about a minute on a laptop CPU. Results go to
artifacts/backtests/regime_filter/. The filter on the models' predictions and on the
combinations runs in increment 11.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import backtest_period, momentum_scores, rebalance_dates
from forest.backtest.panel import build_panel
from forest.config import load_config
from forest.data.prepare import load_development, load_development_benchmark
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR
from forest.regime.config import ACTIONS, TRIGGERS, load_regime_filter
from forest.regime.filter import (
    align_to,
    market_returns,
    regime_signals,
    with_min_off_days,
)
from forest.regime.report import (
    TRIGGER_LABELS,
    compare_filters,
    plot_regime,
    stress_spells,
    stress_stats,
)
from forest.reports.backtest import plot_equity

OUT_DIR = ARTIFACTS_DIR / "backtests" / "regime_filter"
ACTION_LABELS = {"cash": "liquidità", "freeze": "posizioni ferme", "reduce": "portafoglio ridotto"}
SERIES_LABELS = {"ftse_mib": "FTSE MIB", "equal_weight": "media equipesata dei titoli"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    parser.add_argument("--triggers", nargs="+", choices=TRIGGERS, default=list(TRIGGERS))
    parser.add_argument("--actions", nargs="+", choices=ACTIONS, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    rf = load_regime_filter(args.config)
    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    benchmark = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Regimes on the series' own calendar, then the stress of each trigger on the panel.
    signals = regime_signals(market_returns(benchmark, panel, rf.series), rf)
    stresses, spells, stats = {}, [], []
    start, end = backtest_period(panel, cfg)
    for trigger in args.triggers:
        own = with_min_off_days(signals[f"stress_{trigger}"], rf.min_off_days)
        signals[f"off_{trigger}"] = own
        stresses[trigger] = align_to(own, panel.dates)
        sp = stress_spells(stresses[trigger].loc[start:end])
        spells.append(sp.assign(trigger=trigger))
        stats.append({"trigger": trigger, **stress_stats(stresses[trigger].loc[start:end])})
    signals.to_csv(OUT_DIR / "regime_signals.csv", index_label="date")
    pd.concat(spells, ignore_index=True).to_csv(OUT_DIR / "stress_spells.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT_DIR / "stress_stats.csv", index=False)
    chart_trigger = rf.trigger if rf.trigger in stresses else args.triggers[0]
    plot_regime(
        signals,
        signals[f"off_{chart_trigger}"],
        replace(rf, trigger=chart_trigger),
        OUT_DIR / "regime.png",
        f"Regimi BOCPD sul {SERIES_LABELS[rf.series]}",
    )
    print(f"[{time.perf_counter() - t0:5.1f} s] regimi calcolati")

    # The filter on the momentum baseline, the ranking that needs no training.
    scores = momentum_scores(panel, cfg.baselines.momentum_lookback_days)
    dates = panel.dates[(panel.dates >= start) & (panel.dates <= end)]
    tables, curves, annual = [], [], []
    for h in cfg.target.horizons_days:
        base = f"momentum_h{h}"
        comp = compare_filters(
            panel,
            cfg.backtest,
            scores,
            rebalance_dates(dates, h),
            start,
            end,
            stresses,
            rf,
            base,
            args.actions,
        )
        tables.append(comp.trading)
        curves.append(comp.equity)
        annual.append(comp.annual)
        labels = {}
        for row in comp.trading.itertuples():
            if row.trigger == "none":
                labels[row.strategy] = "Senza filtro"
            else:
                extra = f", {ACTION_LABELS[row.action]}" if args.actions else ""
                labels[row.strategy] = f"Filtro: {TRIGGER_LABELS[row.trigger]}{extra}"
        plot_equity(
            comp.equity,
            labels,
            OUT_DIR / f"equity_{base}.png",
            f"Momentum ogni {h} giorni, con e senza filtro BOCPD",
        )
        print(f"[{time.perf_counter() - t0:5.1f} s] {base} fatto")

    trading = pd.concat(tables, ignore_index=True)
    trading.to_csv(OUT_DIR / "trading_metrics.csv", index=False)
    pd.concat(curves, axis=1).to_csv(OUT_DIR / "equity.csv", index_label="date")
    pd.concat(annual, axis=1).to_csv(OUT_DIR / "annual_returns.csv")

    cols = ["strategy", "stress_share", "exits", "final_value", "cagr", "sharpe", "max_drawdown"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(pd.DataFrame(stats).to_string(index=False))
        print(trading[cols].to_string(index=False))
    print(f"Risultati in {OUT_DIR}")


if __name__ == "__main__":
    main()
