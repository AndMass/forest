"""Capital spread across the stocks predicted to rise, with Markowitz weights (increment 30).

Nothing is trained: the script reads the forecasts that scripts/run_model.py saved in
artifacts/models/ and runs on the CPU. Models without complete forecasts are skipped.

Usage:
    python scripts/run_allocation.py                  # choice period (2012-2021): everything
    python scripts/run_allocation.py --models lstm gru
    python scripts/run_allocation.py --check          # check period (2022-2024): only the
                                                      # strategy in allocation.chosen

Results go to artifacts/backtests/allocation/choice/ and .../check/.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

# Before numpy: its OpenBLAS splits every product over all the cores, and on the Mac
# coordinating them costs far more than the small products of the optimizer (2 minutes
# per year of weights instead of a few seconds).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

from forest.allocation.config import load_allocation  # noqa: E402
from forest.allocation.run import run_allocation  # noqa: E402
from forest.backtest.folds import make_folds  # noqa: E402
from forest.backtest.panel import build_panel  # noqa: E402
from forest.backtest.predictions import (  # noqa: E402
    MissingPredictionsError,
    load_model_predictions,
    models_folder,
)
from forest.config import load_config  # noqa: E402
from forest.data.prepare import load_development, load_development_etfs  # noqa: E402
from forest.models.combinations import walk_forward_combination  # noqa: E402
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR  # noqa: E402
from forest.reports.backtest import plot_equity  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--windows", nargs="+", default=None)
    parser.add_argument("--check", action="store_true", help="periodo di verifica")
    args = parser.parse_args()

    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:5.1f} min] {msg}", flush=True)

    cfg = load_config(args.config)
    al = load_allocation(args.config)
    bt = cfg.backtest
    chosen = al.chosen if args.check else None
    if args.check and chosen is None:
        raise SystemExit(
            "Prima scegli la strategia sul periodo di scelta e scrivila in allocation.chosen "
            "(modello, finestra, avversione al rischio)."
        )
    years = al.check_years if args.check else al.choice_years

    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    etfs = load_development_etfs(PROCESSED_DIR, HOLDOUT_DIR)
    etf = etfs[etfs["ticker"] == al.benchmark_etf]
    if etf.empty:
        progress(
            f"manca {al.benchmark_etf}: niente ETF di riferimento. Per aggiungerlo: "
            "download_data.py --etfs-only e poi prepare_data.py"
        )
        etf = None

    windows = [w for w in bt.windows if args.windows is None or w.kind in args.windows]
    folds = {w.kind: make_folds(panel.dates, bt, w) for w in windows}
    horizons = [al.horizon_days, al.info_horizon_days]
    preds, used = {}, {}
    for model in args.models or cfg.models.enabled:
        try:
            found, folder = load_model_predictions(
                ARTIFACTS_DIR / models_folder(cfg.target.kind), [model], folds, horizons, panel
            )
        except MissingPredictionsError as exc:
            progress(f"{model}: salto, {exc}")
            continue
        preds.update(found)
        used.update(folder)
        progress(f"{model}: previsioni da {folder[model]}")
    if len(used) >= 2:  # the mean of the models found, as in increment 11
        kind = cfg.target.kind
        for window in folds:
            for h in horizons:
                base = {m: preds[(m, window, h)] for m in used}
                preds[("mean", window, h)], _ = walk_forward_combination(
                    "mean", base, panel, folds[window], h, cfg.combinations.stacking, kind
                )
    if not preds:
        raise SystemExit("nessuna previsione salvata: lancia prima scripts/run_model.py")
    if chosen is not None and (chosen.model, chosen.window, al.horizon_days) not in preds:
        raise SystemExit(f"mancano le previsioni di {chosen.model} {chosen.window}")

    report = run_allocation(cfg, al, panel, preds, etf, years, chosen, progress)

    out_dir = ARTIFACTS_DIR / "backtests" / "allocation" / ("check" if args.check else "choice")
    out_dir.mkdir(parents=True, exist_ok=True)
    report.trading.to_csv(out_dir / "trading_metrics.csv", index=False)
    report.equity.to_csv(out_dir / "equity.csv", index_label="date")
    report.annual.to_csv(out_dir / "annual_returns.csv")
    report.forecasts.to_csv(out_dir / "forecast_metrics.csv", index=False)
    report.calibration.to_csv(out_dir / "calibration.csv", index=False)
    report.signals.to_csv(out_dir / "signals.csv", index=False)
    sources = {"years": list(years), "models": {m: str(p) for m, p in used.items()}}
    (out_dir / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    if args.check:
        for name, res in report.engine_results.items():
            res.trades.to_csv(out_dir / f"trades_{name}.csv", index=False)
        for capital in al.capitals_eur:
            cols = report.trading.loc[report.trading["capital"] == capital, "strategy"].tolist()
            title = f"Verifica {years[0]}-{years[1]}, capitale {capital:,.0f} €"
            plot_equity(report.equity[cols], {}, out_dir / f"equity_{capital:g}.png", title)

    cols = ["strategy", "final_value", "cagr", "sharpe", "max_drawdown", "trading_days"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for capital in al.capitals_eur:
            part = report.trading[report.trading["capital"] == capital]
            print(
                part.sort_values("final_value", ascending=False)[cols]
                .head(20)
                .to_string(index=False)
            )
        print(report.forecasts.to_string(index=False))
    progress(f"risultati in {out_dir}")


if __name__ == "__main__":
    main()
