"""Input windows and targets for the sequence models (numpy only, no torch).

A sample is a (date t, ticker) pair:
- input: the last `lookback` daily log returns of the adjusted close, up to t, and of
  each input feature (increment 29), one channel each;
- target: the log return to the close of t + horizon, from the close of t or, with the
  from_open target (increment 36), from the open of t + 1 (target.kind).

A sample is usable only if all its inputs are known; for training, the target
must be known too. Inputs and targets are standardized with statistics of the
training samples only, each input channel by its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from forest.backtest.panel import Panel, future_price


def log_returns(adj_close: pd.DataFrame) -> np.ndarray:
    """Daily log returns, dates x tickers; the first row and any gap are NaN."""
    values = adj_close.to_numpy(float)
    out = np.full_like(values, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.log(values[1:] / values[:-1])
    return out


def log_targets(history: Panel, horizon: int, target: str) -> np.ndarray:
    """The log return each sample learns, dates x tickers (target.kind, see future_price)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(future_price(history, horizon, target) / history.adj_close).to_numpy(float)


def summed_returns(daily: np.ndarray, horizon: int, target: str) -> np.ndarray:
    """Log return over `horizon` days from forecast daily log returns, (samples, days), for
    the models that forecast one close after the other (TFT, DeepAR, NeuralProphet): the
    sum of the first `horizon` days or, with the from_open target (increment 36), of days 2
    to `horizon`. They do not see tomorrow's open, so they leave out the first day."""
    first = 1 if target == "from_open" else 0
    return daily[:, first:horizon].sum(axis=1)


def complete_inputs(returns: np.ndarray, lookback: int) -> np.ndarray:
    """True where the `lookback` returns ending at each date are all known."""
    known = np.isfinite(returns).astype(np.int64)
    cum = np.vstack([np.zeros((1, returns.shape[1]), np.int64), np.cumsum(known, axis=0)])
    out = np.zeros(returns.shape, dtype=bool)
    if len(returns) >= lookback:
        out[lookback - 1 :] = (cum[lookback:] - cum[:-lookback]) == lookback
    return out


def sample_positions(
    returns: np.ndarray, targets: np.ndarray | None, date_mask: np.ndarray, lookback: int
) -> tuple[np.ndarray, np.ndarray]:
    """Row and column of the usable samples dated where `date_mask` is True."""
    ok = complete_inputs(returns, lookback) & date_mask[:, None]
    if targets is not None:
        ok &= np.isfinite(targets)
    rows, cols = np.nonzero(ok)
    return rows, cols


def gather_windows(
    returns: np.ndarray, rows: np.ndarray, cols: np.ndarray, lookback: int
) -> np.ndarray:
    """Input windows for the given samples, shape (samples, lookback), oldest first."""
    if len(rows) == 0:
        return np.empty((0, lookback), dtype=np.float32)
    windows = sliding_window_view(returns, lookback, axis=0)  # (dates - lookback + 1, tickers, L)
    return windows[rows - lookback + 1, cols].astype(np.float32)


@dataclass(frozen=True)
class Scaler:
    x_mean: tuple[float, ...]  # one per input channel
    x_std: tuple[float, ...]
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Scaler:
        """x: (samples, lookback, channels)."""
        channels = [x[..., c] for c in range(x.shape[-1])]
        x_mean = tuple(float(np.mean(v)) for v in channels)
        x_std = tuple(float(np.std(v)) or 1.0 for v in channels)
        y_std = float(np.std(y))
        return cls(x_mean, x_std, float(np.mean(y)), y_std or 1.0)

    def inputs(self, x: np.ndarray) -> np.ndarray:
        # The statistics in the dtype of x: float32 arithmetic, as with one scalar per scale.
        mean, std = np.asarray(self.x_mean, x.dtype), np.asarray(self.x_std, x.dtype)
        return ((x - mean) / std).astype(np.float32)

    def targets(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_std).astype(np.float32)

    def to_log_return(self, z: np.ndarray) -> np.ndarray:
        return z * self.y_std + self.y_mean
