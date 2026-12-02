"""Input windows and targets for the sequence models (numpy only, no torch).

A sample is a (date t, ticker) pair:
- input: the last `lookback` daily log returns of the adjusted close, up to t;
- target: the log return from the close of t to the close of t + horizon.

A sample is usable only if all its inputs are known; for training, the target
must be known too. Inputs and targets are standardized with statistics of the
training samples only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def log_returns(adj_close: pd.DataFrame) -> np.ndarray:
    """Daily log returns, dates x tickers; the first row and any gap are NaN."""
    values = adj_close.to_numpy(float)
    out = np.full_like(values, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[1:] = np.log(values[1:] / values[:-1])
    return out


def log_targets(adj_close: pd.DataFrame, horizon: int) -> np.ndarray:
    values = adj_close.to_numpy(float)
    out = np.full_like(values, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[:-horizon] = np.log(values[horizon:] / values[:-horizon])
    return out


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
    x_mean: float
    x_std: float
    y_mean: float
    y_std: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> Scaler:
        x_std, y_std = float(np.std(x)), float(np.std(y))
        return cls(float(np.mean(x)), x_std or 1.0, float(np.mean(y)), y_std or 1.0)

    def inputs(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.x_mean) / self.x_std).astype(np.float32)

    def targets(self, y: np.ndarray) -> np.ndarray:
        return ((y - self.y_mean) / self.y_std).astype(np.float32)

    def to_log_return(self, z: np.ndarray) -> np.ndarray:
        return z * self.y_std + self.y_mean
