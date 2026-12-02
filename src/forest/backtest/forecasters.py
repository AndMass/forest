"""The interface every model implements, the "price unchanged" forecast and the
walk-forward runner that trains one model per fold and predicts its test year.

A forecaster predicts, for each date t and ticker, the adjusted close `horizon`
trading days later, using only data up to the close of t.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from forest.backtest.folds import Fold
from forest.backtest.panel import Panel


class LookaheadError(AssertionError):
    """A forecast for date t changed when data after t was removed."""


class Forecaster(Protocol):
    name: str

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        """Train on `history`, which ends the day before the test year.

        Training samples are dated from fold.train_start to fold.train_end,
        validation samples from fold.val_start to fold.val_end.
        """

    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        """Predicted adjusted close at t + horizon for each t in `dates` (rows) and
        ticker (columns), using only data up to t."""


class RandomWalk:
    """Reference forecast: the price `horizon` days ahead equals today's price."""

    name = "random_walk"

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        return None

    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        return history.adj_close.reindex(dates)


def fold_key(fold: Fold) -> str:
    """Name of a fold in the cache: its test year and the start of its training."""
    return f"{fold.test_year}_{fold.train_start:%Y%m%d}"


def walk_forward_predict(
    make_forecaster: Callable[[], Forecaster],
    panel: Panel,
    folds: Sequence[Fold],
    horizon: int,
    cache_dir: Path | None = None,
    on_fold: Callable[[Fold, Forecaster], None] | None = None,
) -> pd.DataFrame:
    """Train a new forecaster on each fold and stitch together the test-year predictions.

    With `cache_dir`, each fold's predictions are saved and a fold already there is not
    trained again, so an interrupted run can resume. Folds with the same dates (expanding
    and rolling coincide in the first test year) share the same file.
    """
    parts = []
    for fold in folds:
        test_dates = panel.dates[(panel.dates >= fold.test_start) & (panel.dates <= fold.test_end)]
        cached = cache_dir / f"{fold_key(fold)}.parquet" if cache_dir is not None else None
        if cached is not None and cached.exists():
            pred = pd.read_parquet(cached)
        else:
            model = make_forecaster()
            model.fit(panel.until(fold.fit_until), fold, horizon)
            pred = model.predict(panel.until(fold.test_end), test_dates, horizon)
            if not pred.index.equals(test_dates):
                raise ValueError(f"{model.name}: predictions must cover exactly the test days")
            if on_fold is not None:
                on_fold(fold, model)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                pred.to_parquet(cached)
        parts.append(pred.reindex(columns=panel.tickers))
    return pd.concat(parts)


def expected_returns(predicted: pd.DataFrame, panel: Panel) -> pd.DataFrame:
    """Score used to rank stocks: predicted adjusted close over today's adjusted close."""
    current = panel.adj_close.reindex(index=predicted.index, columns=predicted.columns)
    return predicted / current - 1


def check_no_lookahead(
    model: Forecaster,
    panel: Panel,
    dates: Sequence[pd.Timestamp],
    horizon: int,
    rtol: float = 1e-6,
) -> None:
    """Raise LookaheadError if a forecast for t changes once the data after t is removed."""
    full = model.predict(panel, pd.DatetimeIndex(dates), horizon)
    for day in dates:
        cut = model.predict(panel.until(day), pd.DatetimeIndex([day]), horizon)
        a = full.loc[[day]].to_numpy(float)
        b = cut.reindex(columns=full.columns).to_numpy(float)
        if not np.allclose(a, b, rtol=rtol, equal_nan=True):
            raise LookaheadError(f"{model.name}: forecast for {day.date()} uses later data")
