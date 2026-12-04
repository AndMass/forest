"""Architecture variants of LSTM and GRU (increment 20), each against the current
configuration.

Both are scored like a tuning trial: the information coefficient on the validation years of
tuning.years, window tuning.window, horizon tuning.horizon_days, with the seeds compute.seed
and tuning.extra_seeds. A variant wins if its mean IC beats the current one by more than the
spread between seeds.

Every (settings, seed, validation year) is saved as soon as it is ready, under a key of its
settings: an interrupted run resumes, and the current configuration is trained only once for
all the variants.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forest.backtest.folds import Fold

CURRENT = "attuale"


def run(
    evaluate: Callable[[Any, int, Fold], float],
    settings: Mapping[str, tuple[str, Any]],
    seeds: Sequence[int],
    folds: Sequence[Fold],
    path: Path,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """IC of every label x seed x fold. `settings` maps a label to (key, model settings);
    `evaluate(settings, seed, fold)` trains one network and returns its validation IC."""
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["key"], int(r["seed"]), int(r["year"])) for r in rows}
    for label, (key, params) in settings.items():
        for seed in seeds:
            for fold in folds:
                year = fold.val_start.year
                if (key, seed, year) in done:
                    continue
                progress(f"{label}, seme {seed}, validazione {year}")
                start = time.perf_counter()
                ic = evaluate(params, seed, fold)
                minutes = (time.perf_counter() - start) / 60
                progress(f"  {label}, seme {seed}, validazione {year}: IC {ic:.4f}")
                row = {"key": key, "label": label, "seed": seed, "year": year, "ic": ic}
                rows.append({**row, "minutes": minutes})
                pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame, keys: Mapping[str, str]) -> pd.DataFrame:
    """One row per label (keys: label -> settings key): the IC of each seed is the mean of
    its years; then their mean and standard deviation. The variants also get their gain
    over the current configuration and whether it beats the larger of the two deviations."""
    rows = []
    for label, key in keys.items():
        per_seed = results[results["key"] == key].groupby("seed")["ic"].mean()
        rows.append(
            {
                "variante": label,
                "ic_media": float(per_seed.mean()),
                "ic_dev_std": float(np.std(per_seed)),
                "semi": len(per_seed),
            }
        )
    table = pd.DataFrame(rows)
    current = table[table["variante"] == CURRENT].iloc[0]
    table["guadagno"] = table["ic_media"] - current["ic_media"]
    noise = np.maximum(table["ic_dev_std"], current["ic_dev_std"])
    table["vince"] = (table["guadagno"] > noise) & (table["variante"] != CURRENT)
    return table
