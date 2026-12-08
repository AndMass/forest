"""Combine the saved forecasts of the models and backtest everything, with and without the
BOCPD regime filter, next to the reference strategies (increment 11).

Nothing is trained: the script reads the predictions that scripts/run_model.py saved in
artifacts/models/ and runs on the CPU in a few minutes.

Usage:
    python scripts/run_combinations.py                        # models in combinations.models
    python scripts/run_combinations.py --models lstm gru      # only some models
    python scripts/run_combinations.py --settings lstm=artifacts/models/lstm/<cartella>
    python scripts/run_combinations.py --no-regime-filter

Results go to artifacts/backtests/combinations/.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from forest.backtest.baselines import run_baselines, write_baseline_report
from forest.backtest.compare import Candidate, RegimeFilter, compare_predictions
from forest.backtest.evaluate import strategy_name
from forest.backtest.folds import make_folds
from forest.backtest.panel import Panel, build_panel
from forest.backtest.predictions import load_model_predictions, models_folder
from forest.config import load_config
from forest.data.prepare import load_development, load_development_benchmark
from forest.models.combinations import COMBINERS, walk_forward_combination
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR
from forest.reports.backtest import plot_equity

LABELS = {
    "ftse_mib": "FTSE MIB",
    "equal_weight": "Equipesato",
    "momentum_h1": "Momentum, ogni giorno",
    "momentum_h5": "Momentum, ogni 5 giorni",
}
METHOD_LABELS = {"mean": "Media", "stacking": "Stacking"}
MODEL_LABELS = {
    "lstm": "LSTM",
    "gru": "GRU",
    "tft": "TFT",
    "deepar": "DeepAR",
    "neuralprophet": "NeuralProphet",
}


def bocpd_filter(config_path: Path | None, benchmark: pd.DataFrame, panel: Panel):
    """The BOCPD filter of increment 10, or None if its module is not installed yet."""
    try:
        from forest.regime.config import load_regime_filter
        from forest.regime.filter import apply_regime_filter, regime_stress
    except ImportError:
        return None
    rf = load_regime_filter(config_path)
    stress = regime_stress(benchmark, panel, rf)

    def apply(scores: pd.DataFrame, rebalance: pd.DatetimeIndex):
        return apply_regime_filter(scores, rebalance, stress, rf, tradable=panel.tradable)

    return apply, stress


def parse_settings(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        model, _, folder = item.partition("=")
        if not folder:
            raise SystemExit(f"--settings vuole modello=cartella, non {item!r}")
        out[model] = Path(folder)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--windows", nargs="+", default=None)
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    parser.add_argument("--settings", nargs="+", default=[], metavar="MODELLO=CARTELLA")
    parser.add_argument("--no-regime-filter", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:5.1f} min] {msg}", flush=True)

    cfg = load_config(args.config)
    cb, bt = cfg.combinations, cfg.backtest
    models = list(args.models or cb.models)
    if len(models) < 2:
        raise SystemExit("servono almeno 2 modelli da combinare")
    windows = [w for w in bt.windows if args.windows is None or w.kind in args.windows]
    horizons = list(args.horizons or cfg.target.horizons_days)

    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    benchmark = load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR)
    folds = {w.kind: make_folds(panel.dates, bt, w) for w in windows}
    root = ARTIFACTS_DIR / models_folder(cfg.target.kind)
    preds, used = load_model_predictions(
        root, models, folds, horizons, panel, parse_settings(args.settings)
    )
    for model, folder in used.items():
        progress(f"{model}: previsioni da {folder}")

    candidates, weights = [], []
    for window in folds:
        for h in horizons:
            base = {m: preds[(m, window, h)] for m in models}
            for m in models:
                candidates.append(Candidate(m, window, h, base[m]))
            for method in [x for x in COMBINERS if x in cb.methods]:
                pred, logs = walk_forward_combination(
                    method, base, panel, folds[window], h, cb.stacking, cfg.target.kind
                )
                candidates.append(Candidate(method, window, h, pred))
                weights.extend(logs)
            progress(f"combinazioni pronte per {window} h{h}")

    filters: dict[str, RegimeFilter] = {}
    stress = None
    if "bocpd_filter" in cb.methods and not args.no_regime_filter:
        found = bocpd_filter(args.config, benchmark, panel)
        if found is None:
            progress("filtro BOCPD non disponibile (manca forest.regime): solo senza filtro")
        else:
            filters["bocpd"], stress = found
            days = stress.loc[panel.dates[panel.dates >= folds[windows[0].kind][0].test_start]]
            progress(f"filtro BOCPD: fuori mercato {days.mean():.0%} dei giorni di test")

    report = compare_predictions(bt, cfg.target.kind, panel, candidates, filters, progress)
    base_report = run_baselines(cfg, panel, benchmark)
    write_baseline_report(base_report, ARTIFACTS_DIR / "backtests" / "baselines")

    out_dir = ARTIFACTS_DIR / "backtests" / "combinations"
    out_dir.mkdir(parents=True, exist_ok=True)
    trading = pd.concat([base_report.trading, report.trading], ignore_index=True)
    kinds = [w.kind for w in windows]
    rw = base_report.forecasts[base_report.forecasts["window"].isin(kinds)]
    forecasts = pd.concat([rw, report.forecasts], ignore_index=True)
    equity = pd.concat([base_report.equity, report.equity], axis=1)
    annual = pd.concat([base_report.annual, report.annual], axis=1)
    trading.to_csv(out_dir / "trading_metrics.csv", index=False)
    forecasts.to_csv(out_dir / "forecast_metrics.csv", index=False)
    equity.to_csv(out_dir / "equity.csv", index_label="date")
    annual.to_csv(out_dir / "annual_returns.csv")
    pd.DataFrame(weights).to_csv(out_dir / "combination_weights.csv", index=False)
    if stress is not None:
        stress.rename("stress").to_csv(out_dir / "bocpd_stress.csv", index_label="date")
    for name, res in report.engine_results.items():
        res.trades.to_csv(out_dir / f"trades_{name}.csv", index=False)
    sources = {m: str(p) for m, p in used.items()}
    (out_dir / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")

    for window in folds:
        for h in horizons:
            cols = ["ftse_mib", "equal_weight", f"momentum_h{h}"]
            labels = dict(LABELS)
            for method in [x for x in COMBINERS if x in cb.methods]:
                for suffix in ["", *[f"_{f}" for f in filters]]:
                    col = strategy_name(method, window, h) + suffix
                    cols.append(col)
                    labels[col] = METHOD_LABELS[method] + (" + BOCPD" if suffix else "")
            names = ", ".join(MODEL_LABELS.get(m, m) for m in models)
            title = f"Combinazioni di {names}: {window}, orizzonte {h} giorni"
            plot_equity(equity[cols], labels, out_dir / f"equity_{window}_h{h}.png", title)

    cols = ["strategy", "final_value", "cagr", "sharpe", "max_drawdown", "turnover"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(trading[cols].to_string(index=False))
        print(forecasts.to_string(index=False))
    progress(f"risultati in {out_dir}")


if __name__ == "__main__":
    main()
