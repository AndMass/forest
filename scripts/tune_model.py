"""Hyperparameter search for one model with Optuna (increment 19), on the Mac.

Usage:
    uv run python scripts/tune_model.py --model lstm
    uv run python scripts/tune_model.py --model gru
    uv run python scripts/tune_model.py --model neuralprophet
    uv run python scripts/tune_model.py --model deepar
    uv run python scripts/tune_model.py --model tft

Each trial trains the model on the folds whose validation years are tuning.years
(configs/default.yaml) and scores its information coefficient on those years. The first
trial is the current configuration, so its time tells how long the search will take.
When tuning.trials trials are complete, the best tuning.top_rerun and the current
configuration are repeated with tuning.extra_seeds.

Everything is saved in artifacts/tuning/<model>/ as it goes, every file starting with the
model name, and an interrupted run resumes: <model>_study.db (Optuna), <model>_trials.csv
(every trial), <model>_seeds.csv (the repeats) and <model>_summary.csv (the candidates, IC
averaged over the seeds, best first).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import optuna
import pandas as pd

from forest.backtest.panel import build_panel
from forest.config import TUNABLE_MODELS, load_config, result_settings
from forest.data.prepare import load_development, load_development_benchmark
from forest.device import select_device
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR, renamed
from forest.tuning import rerun_seeds, search, summary, tuning_folds, validation_scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=TUNABLE_MODELS, required=True)
    args = parser.parse_args()

    cfg = load_config()
    tu = cfg.tuning
    if args.model not in tu.space:
        sys.exit(f"tuning.space non ha valori da provare per {args.model}")

    base = getattr(cfg.models, args.model)
    space = tu.space[args.model]
    device = select_device(base.device or cfg.compute.device)
    dev = load_development(PROCESSED_DIR, HOLDOUT_DIR)
    panel = build_panel(dev, load_development_benchmark(PROCESSED_DIR, HOLDOUT_DIR))
    folds = tuning_folds(panel.dates, cfg)
    val_year = {f.test_year: f.val_start.year for f in folds}
    out = ARTIFACTS_DIR / "tuning" / args.model
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    def progress(msg: str) -> None:
        print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {msg}", flush=True)

    def on_epoch(row: dict) -> None:
        progress(
            f"  {val_year[row['test_year']]} epoca {row['epoch']}: train {row['train_loss']:.4f}, "
            f"validazione {row['val_loss']:.4f} ({row['seconds']:.0f} s)"
        )

    def forecaster(params, seed: int):
        if args.model == "neuralprophet":
            from forest.models.neural_prophet import NeuralProphetForecaster

            return NeuralProphetForecaster(params, device, seed, on_epoch)
        if args.model == "deepar":  # one network for every horizon, as in run_model.py
            from forest.models.deepar import DeepARForecaster

            pred_len = cfg.target.max_horizon
            return DeepARForecaster(params, pred_len, device, seed, on_epoch=on_epoch)
        if args.model == "tft":  # the same
            from forest.models.tft import TFTForecaster

            pred_len = cfg.target.max_horizon
            return TFTForecaster(params, pred_len, device, seed, on_epoch=on_epoch)
        from forest.models.recurrent import RecurrentForecaster

        horizons = cfg.target.horizons_days
        return RecurrentForecaster(
            params, args.model, device, seed, on_epoch, horizons, features=cfg.features
        )

    def evaluate(params, seed: int) -> dict[int, float]:
        chosen = ", ".join(f"{k} {getattr(params, k)}" for k in space)
        progress(f"prova con seme {seed}: {chosen}")
        return validation_scores(
            lambda: forecaster(params, seed),
            panel,
            folds,
            tu.horizon_days,
            progress,
        )

    # A study only resumes with the same data, folds, device and fixed settings.
    setup = {
        "data": f"{len(dev)}_{panel.dates[-1].date()}",
        "device": device,
        "seed": cfg.compute.seed,
        "window": tu.window,
        "horizon": tu.horizon_days,
        "years": tu.years,
        "space": space,
        "fixed": {k: v for k, v in result_settings(base, cfg.features).items() if k not in space},
    }
    setup = json.loads(json.dumps(setup))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db = renamed(out / "study.db", out / f"{args.model}_study.db")
    study = optuna.create_study(
        storage=f"sqlite:///{db}",
        study_name=args.model,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=cfg.compute.seed),
    )
    # A new process would draw the random values of the first trials again (the user's
    # trial 2, out of memory, would come back as trial 4): the seed moves on with the trials.
    study.sampler = optuna.samplers.TPESampler(seed=cfg.compute.seed + len(study.trials))
    saved = study.user_attrs.get("setup")
    if saved is None:
        study.set_user_attr("setup", setup)
    elif saved != setup:
        sys.exit(
            f"{out} contiene una ricerca con altri dati, anni, device o parametri fissi. "
            "Spostala o cancellala per ricominciare."
        )

    def save_trials(study, _trial=None) -> None:
        study.trials_dataframe().to_csv(out / f"{args.model}_trials.csv", index=False)

    progress(f"{args.model} su {device}: {tu.trials} prove, validazione {list(tu.years)}")
    search(
        study,
        base,
        space,
        lambda params: evaluate(params, cfg.compute.seed),
        tu.trials,
        callbacks=[save_trials],
    )
    save_trials(study)
    seeds_path = renamed(out / "seeds.csv", out / f"{args.model}_seeds.csv")
    reruns = rerun_seeds(study, base, space, evaluate, tu.top_rerun, tu.extra_seeds, seeds_path)
    table = summary(study, base, space, reruns, tu.top_rerun)
    table.to_csv(out / f"{args.model}_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(table.to_string(index=False))
    progress(f"risultati in {out}")


if __name__ == "__main__":
    main()
