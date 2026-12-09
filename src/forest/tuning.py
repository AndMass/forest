"""Hyperparameter search (increment 19): one configuration per model, chosen by the
information coefficient (IC) on the validation years of a few walk-forward folds.

Each fold is trained as in the walk-forward (training period, early stopping on the
validation year), then the model ranks the stocks on every day of its validation year.
A trial reads nothing after the day before the fold's test year: the test years never
enter the choice, and the holdout is never loaded.

Optuna is imported only where it is used, so the rest runs without it (CI).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forest.backtest.folds import Fold, make_folds
from forest.backtest.forecasters import Forecaster
from forest.backtest.metrics import forecast_metrics
from forest.backtest.panel import Panel, future_price
from forest.config import Config

# (model settings, seed) -> IC of each validation year
Evaluate = Callable[[Any, int], dict[int, float]]


def tuning_folds(calendar: pd.DatetimeIndex, cfg: Config) -> list[Fold]:
    """The folds of tuning.window whose validation year is one of tuning.years."""
    tu = cfg.tuning
    window = next(w for w in cfg.backtest.windows if w.kind == tu.window)
    by_year = {f.val_start.year: f for f in make_folds(calendar, cfg.backtest, window)}
    return [by_year[y] for y in tu.years]


def validation_ic(
    make_forecaster: Callable[[], Forecaster], panel: Panel, fold: Fold, horizon: int, target: str
) -> float:
    """Train a new model on the fold and return the mean daily IC of its validation year
    against `target` (target.kind), on the tradable stocks. Only data up to the day before
    the test year is used."""
    history = panel.until(fold.fit_until)
    model = make_forecaster()
    model.fit(history, fold, horizon)
    days = history.dates[(history.dates >= fold.val_start) & (history.dates <= fold.val_end)]
    pred = model.predict(history, days, horizon)
    actual = future_price(history, horizon, target)
    metrics = forecast_metrics(pred, history.adj_close, actual, history.tradable)
    return metrics["information_coefficient"]


def validation_scores(
    make_forecaster: Callable[[], Forecaster],
    panel: Panel,
    folds: Sequence[Fold],
    horizon: int,
    target: str,
    progress: Callable[[str], None] | None = None,
) -> dict[int, float]:
    """IC of each validation year, keyed by year."""
    scores = {}
    for fold in folds:
        year = fold.val_start.year
        scores[year] = validation_ic(make_forecaster, panel, fold, horizon, target)
        if progress is not None:
            progress(f"  validazione {year}: IC {scores[year]:.4f}")
    return scores


def _label(value: Any) -> Any:
    """Optuna stores only numbers and text: a tuple of layer sizes is stored as its text."""
    return str(list(value)) if isinstance(value, tuple) else value


def current_params(base: Any, space: Mapping[str, Sequence]) -> dict[str, Any]:
    """The current configuration as Optuna stores it."""
    return {key: _label(getattr(base, key)) for key in space}


def chosen_settings(space: Mapping[str, Sequence], params: Mapping[str, Any]) -> dict[str, Any]:
    """The settings that a trial's params stand for."""
    return {key: next(v for v in space[key] if _label(v) == p) for key, p in params.items()}


def search(
    study,
    base: Any,
    space: Mapping[str, Sequence],
    evaluate: Callable[[Any], dict[int, float]],
    trials: int,
    callbacks: Sequence[Callable] = (),
) -> None:
    """Run Optuna until `trials` trials are complete. The current configuration is the
    first one: it is queued again if it never completed (for example, interrupted)."""
    from optuna.trial import TrialState

    current = current_params(base, space)
    queued = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.WAITING))
    if not any(t.system_attrs.get("fixed_params", t.params) == current for t in queued):
        study.enqueue_trial(current)

    def objective(trial) -> float:
        start = time.perf_counter()
        chosen = {
            key: trial.suggest_categorical(key, [_label(v) for v in vals])
            for key, vals in space.items()
        }
        scores = evaluate(replace(base, **chosen_settings(space, chosen)))
        for year, ic in scores.items():
            trial.set_user_attr(f"ic_{year}", ic)
        trial.set_user_attr("minutes", (time.perf_counter() - start) / 60)
        return float(np.mean(list(scores.values())))

    done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    if done < trials:
        study.optimize(objective, n_trials=trials - done, callbacks=list(callbacks))


def candidates(study, base: Any, space: Mapping[str, Sequence], top: int) -> list:
    """The `top` best complete trials, plus the one with the current configuration."""
    from optuna.trial import TrialState

    done = sorted(
        study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)),
        key=lambda t: t.value,
        reverse=True,
    )
    best = done[:top]
    current = current_params(base, space)
    return best + [t for t in done if t.params == current and t not in best][:1]


def rerun_seeds(
    study,
    base: Any,
    space: Mapping[str, Sequence],
    evaluate: Evaluate,
    top: int,
    seeds: Sequence[int],
    path: Path,
) -> pd.DataFrame:
    """Repeat the candidates with other seeds. Each result is saved in `path` as soon as
    it is ready, and the ones already there are not repeated."""
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(int(r["trial"]), int(r["seed"])) for r in rows}
    for trial in candidates(study, base, space, top):
        for seed in seeds:
            if (trial.number, seed) in done:
                continue
            scores = evaluate(replace(base, **chosen_settings(space, trial.params)), seed)
            ics = {f"ic_{year}": ic for year, ic in scores.items()}
            rows.append(
                {"trial": trial.number, "seed": seed, **ics, "ic": np.mean(list(scores.values()))}
            )
            pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def summary(
    study, base: Any, space: Mapping[str, Sequence], reruns: pd.DataFrame, top: int
) -> pd.DataFrame:
    """One row per candidate: its settings and the IC averaged over every seed, best first."""
    current = current_params(base, space)
    rows = []
    for trial in candidates(study, base, space, top):
        extra = reruns.loc[reruns["trial"] == trial.number, "ic"].tolist() if len(reruns) else []
        ics = [trial.value, *extra]
        rows.append(
            {
                "trial": trial.number,
                "attuale": trial.params == current,
                **trial.params,
                "ic_media": float(np.mean(ics)),
                "ic_dev_std": float(np.std(ics)),
                "semi": len(ics),
            }
        )
    return pd.DataFrame(rows).sort_values("ic_media", ascending=False, ignore_index=True)
