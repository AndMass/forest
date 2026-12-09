"""Predictions saved by `scripts/run_model.py`, read back without training anything.

Layout written by `walk_forward_predict` with a cache:

    artifacts/<models folder>/<model>/<settings>/h<horizon>/<fold key>.parquet

one file per fold, with the test days as rows and the tickers as columns: the adjusted
close predicted `horizon` trading days ahead (with the from_open target, today's adjusted
close moved by the predicted return from tomorrow's open, see `future_price`). The models
folder depends on target.kind (`models_folder`). Every row is out of sample: it comes from
the model trained for that test year, which never saw the test year.

A model can have several <settings> folders (other hyperparameters, data or device). The
newest one that holds every requested fold is used, unless a folder is given explicitly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from forest.backtest.folds import Fold
from forest.backtest.forecasters import fold_key
from forest.backtest.panel import Panel


def models_folder(target: str) -> str:
    """The folder of artifacts/ with the predictions of target.kind: models for close_price,
    as before increment 36, models_<target> for the others, so that the newest predictions
    of one target are never read as those of another."""
    return "models" if target == "close_price" else f"models_{target}"


class MissingPredictionsError(FileNotFoundError):
    """A model has not saved the predictions of every requested fold."""


def fold_path(settings_dir: Path, fold: Fold, horizon: int) -> Path:
    return settings_dir / f"h{horizon}" / f"{fold_key(fold)}.parquet"


def missing_folds(
    settings_dir: Path, folds: Mapping[str, Sequence[Fold]], horizons: Sequence[int]
) -> list[str]:
    """Folds without a saved file, as '<window> h<horizon> <test year>'."""
    return [
        f"{window} h{h} {fold.test_year}"
        for window, window_folds in folds.items()
        for h in horizons
        for fold in window_folds
        if not fold_path(settings_dir, fold, h).exists()
    ]


def find_settings_dir(
    model_dir: Path, folds: Mapping[str, Sequence[Fold]], horizons: Sequence[int]
) -> Path:
    """The newest settings folder of a model that holds every requested fold."""
    candidates = sorted(
        (d for d in model_dir.glob("*") if d.is_dir()),
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    for settings_dir in candidates:
        if not missing_folds(settings_dir, folds, horizons):
            return settings_dir
    model = model_dir.name
    if not candidates:
        raise MissingPredictionsError(
            f"{model}: nessuna previsione salvata in {model_dir}. "
            f"Lancia prima: python scripts/run_model.py --model {model}"
        )
    missing = missing_folds(candidates[0], folds, horizons)
    shown = ", ".join(missing[:8]) + (f" e altre {len(missing) - 8}" if len(missing) > 8 else "")
    raise MissingPredictionsError(
        f"{model}: la cartella più recente {candidates[0]} non ha tutte le previsioni "
        f"(mancano {shown}). Completa con: python scripts/run_model.py --model {model}"
    )


def load_predictions(
    settings_dir: Path, folds: Sequence[Fold], horizon: int, panel: Panel
) -> pd.DataFrame:
    """Saved predictions of one window and horizon, stitched over its test years."""
    parts = []
    for fold in folds:
        path = fold_path(settings_dir, fold, horizon)
        if not path.exists():
            raise MissingPredictionsError(f"manca {path}")
        pred = pd.read_parquet(path)
        test_dates = panel.dates[(panel.dates >= fold.test_start) & (panel.dates <= fold.test_end)]
        if not pd.DatetimeIndex(pred.index).equals(test_dates):
            raise ValueError(
                f"{path}: le date non coincidono con i dati di sviluppo attuali. "
                "I dati sono cambiati: rilancia il modello."
            )
        pred.index = test_dates
        parts.append(pred.reindex(columns=panel.tickers).astype(float))
    return pd.concat(parts)


def load_model_predictions(
    models_root: Path,
    models: Sequence[str],
    folds: Mapping[str, Sequence[Fold]],
    horizons: Sequence[int],
    panel: Panel,
    settings: Mapping[str, Path] | None = None,
) -> tuple[dict[tuple[str, str, int], pd.DataFrame], dict[str, Path]]:
    """Predictions of each model for every window and horizon.

    Returns {(model, window, horizon): predictions} and the settings folder used for each
    model. `settings` forces a folder for some models; the others use the newest complete.
    """
    settings = dict(settings or {})
    used: dict[str, Path] = {}
    out: dict[tuple[str, str, int], pd.DataFrame] = {}
    for model in models:
        if model in settings:
            settings_dir = Path(settings[model])
            missing = missing_folds(settings_dir, folds, horizons)
            if missing:
                raise MissingPredictionsError(
                    f"{model}: in {settings_dir} mancano {', '.join(missing[:8])}"
                )
        else:
            settings_dir = find_settings_dir(models_root / model, folds, horizons)
        used[model] = settings_dir
        for window, window_folds in folds.items():
            for h in horizons:
                out[(model, window, h)] = load_predictions(settings_dir, window_folds, h, panel)
    return out, used
