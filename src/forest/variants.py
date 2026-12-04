"""Architecture variants of LSTM and GRU (increments 20-21), each against the current
configuration.

Both are scored like a tuning trial: the information coefficient on the validation years of
tuning.years, window tuning.window, with the seeds compute.seed and tuning.extra_seeds, on
horizon tuning.horizon_days or on several horizons. On each horizon a variant wins if its
mean IC beats the current one by more than the larger of the two spreads between seeds, and
does not lose if it falls short by no more than that.

Every (settings, horizon, seed, validation year) is saved as soon as it is ready, under a key
of its settings and horizon: an interrupted run resumes, and the current configuration is
trained only once for all the variants.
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
    evaluate: Callable[[Any, int, Fold, int], float],
    settings: Mapping[tuple[str, int], tuple[str, Any]],
    seeds: Sequence[int],
    folds: Sequence[Fold],
    path: Path,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """IC of every (label, horizon) x seed x fold. `settings` maps (label, horizon) to (key,
    model settings); `evaluate(settings, seed, fold, horizon)` returns the validation IC of a
    network trained on the fold."""
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["key"], int(r["seed"]), int(r["year"])) for r in rows}
    for (label, horizon), (key, params) in settings.items():
        for seed in seeds:
            for fold in folds:
                year = fold.val_start.year
                if (key, seed, year) in done:
                    continue
                name = f"{label} h{horizon}, seme {seed}, validazione {year}"
                progress(name)
                start = time.perf_counter()
                ic = evaluate(params, seed, fold, horizon)
                minutes = (time.perf_counter() - start) / 60
                progress(f"  {name}: IC {ic:.4f}")
                row = {"key": key, "label": label, "horizon": horizon, "seed": seed, "year": year}
                rows.append({**row, "ic": ic, "minutes": minutes})
                pd.DataFrame(rows).to_csv(path, index=False)
    return pd.DataFrame(rows)


def summary(results: pd.DataFrame, keys: Mapping[tuple[str, int], str]) -> pd.DataFrame:
    """One row per (label, horizon) of `keys`: the IC of each seed is the mean of its years;
    then their mean and standard deviation. Each variant is compared with the current
    configuration on the same horizon: gain, whether it wins and whether it does not lose."""
    rows = []
    for (label, horizon), key in keys.items():
        per_seed = results[results["key"] == key].groupby("seed")["ic"].mean()
        rows.append(
            {
                "variante": label,
                "orizzonte": horizon,
                "ic_media": float(per_seed.mean()),
                "ic_dev_std": float(np.std(per_seed)),
                "semi": len(per_seed),
            }
        )
    table = pd.DataFrame(rows)
    current = table[table["variante"] == CURRENT].set_index("orizzonte").loc[table["orizzonte"]]
    table["guadagno"] = table["ic_media"] - current["ic_media"].to_numpy()
    noise = np.maximum(table["ic_dev_std"], current["ic_dev_std"].to_numpy())
    variant = table["variante"] != CURRENT
    table["vince"] = variant & (table["guadagno"] > noise)
    table["non_perde"] = variant & (table["guadagno"] >= -noise)
    return table
