"""Compare a variant of a model with its current configuration (increments 20-21, LSTM and
GRU; any model since increment 33), on the Mac.

Usage:
    uv run python scripts/compare_variant.py --model lstm --set readout=attention
    uv run python scripts/compare_variant.py --model lstm --set joint_horizons=true --horizons 5 10
    uv run python scripts/compare_variant.py --model lstm --set "features=[volatility,momentum]"
    uv run python scripts/compare_variant.py --model neuralprophet --set "features=[gap]"

The current configuration is models.<model> of configs/default.yaml; the variant is the
same with the --set changes. Both are trained on the folds whose validation years are
tuning.years, with the seeds compute.seed and tuning.extra_seeds, and scored by their
information coefficient (IC) on those years, as in a tuning trial: on tuning.horizon_days,
or on the --horizons given.

Results go to artifacts/variants/<model>/, every file starting with the model name:
<model>_results.csv, one row per settings, horizon, seed and year, saved as it goes (an
interrupted run resumes, and the current configuration is trained only once for all the
variants), <model>_summary_<variant>.csv, the comparison table, and networks/, the networks
of joint_horizons shared by the horizons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import replace

import pandas as pd
import yaml

from forest.backtest.panel import build_panel
from forest.config import TUNABLE_MODELS, load_config, result_settings, validate
from forest.data.prepare import load_development, load_development_benchmark
from forest.device import select_device
from forest.models.factory import make_forecaster
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR, renamed
from forest.tuning import tuning_folds, validation_ic
from forest.variants import CURRENT, run, summary


def parse_changes(items: list[str]) -> dict:
    """["readout=attention"] -> {"readout": "attention"}; values are read as YAML."""
    return {key: yaml.safe_load(value) for key, _, value in (i.partition("=") for i in items)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=TUNABLE_MODELS, required=True)
    parser.add_argument("--set", dest="changes", nargs="+", required=True, metavar="CHIAVE=VALORE")
    parser.add_argument("--horizons", nargs="+", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    tu = cfg.tuning
    horizons = args.horizons or [tu.horizon_days]
    if not set(horizons) <= set(cfg.target.horizons_days):
        sys.exit(f"Orizzonti possibili: {list(cfg.target.horizons_days)}")
    base = getattr(cfg.models, args.model)
    variant = replace(base, **parse_changes(args.changes))
    # A variant may lie outside tuning.space (150 days of history, say): the search space
    # is checked against default.yaml only, the variant against the rules of its model.
    space = {model: values for model, values in tu.space.items() if model != args.model}
    models = replace(cfg.models, **{args.model: variant})
    validate(replace(cfg, models=models, tuning=replace(tu, space=space)))
    if result_settings(variant) == result_settings(base):
        sys.exit("La variante coincide con la configurazione attuale di default.yaml.")

    device = select_device(base.device or cfg.compute.device)
    dev = load_development(PROCESSED_DIR, HOLDOUT_DIR)
    panel = build_panel(dev, load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR))
    folds = tuning_folds(panel.dates, cfg)
    val_year = {f.test_year: f.val_start.year for f in folds}
    seeds = [cfg.compute.seed, *tu.extra_seeds]
    data_tag = f"{len(dev)}_{panel.dates[-1].date()}"
    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {msg}", flush=True)

    def on_epoch(row: dict) -> None:
        progress(
            f"  {val_year[row['test_year']]} epoch {row['epoch']}: "
            f"training loss {row['train_loss']:.4f}, "
            f"validation loss {row['val_loss']:.4f} ({row['seconds']:.0f} s)"
        )

    def key(params, horizon: int | None = None) -> str:
        """Results are reused only with the same settings, data, device, window, target and
        horizon. Without a horizon: the folder of the networks shared by the horizons."""
        same = {"data": data_tag, "device": device, "window": tu.window}
        if cfg.target.kind != "close_price":  # the keys of before increment 36 stay valid
            same["target"] = cfg.target.kind
        if horizon is not None:
            same["horizon"] = horizon
        raw = json.dumps({**result_settings(params, cfg.features), **same}, sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()[:10]

    out = ARTIFACTS_DIR / "variants" / args.model

    def evaluate(params, seed: int, fold, horizon: int) -> float:
        def make():
            networks = out / "networks" / key(params) / f"seed{seed}"  # joint_horizons only
            return make_forecaster(args.model, params, cfg, device, seed, on_epoch, networks)

        return validation_ic(make, panel, fold, horizon, cfg.target.kind)

    label = " ".join(args.changes)
    settings = {
        (name, h): (key(params, h), params)
        for name, params in ((CURRENT, base), (label, variant))
        for h in horizons
    }
    out.mkdir(parents=True, exist_ok=True)
    progress(f"{args.model} su {device}: {label} contro attuale, orizzonti {horizons}")
    results_path = renamed(out / "results.csv", out / f"{args.model}_results.csv")
    results = run(evaluate, settings, seeds, folds, results_path, progress)
    table = summary(results, {name: k for name, (k, _) in settings.items()})
    path = out / f"{args.model}_summary_{re.sub(r'[^A-Za-z0-9.]+', '-', label)}.csv"
    table.to_csv(path, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    progress(f"risultati in {out}")


if __name__ == "__main__":
    main()
