"""Long tables for NeuralProphet (numpy and pandas only, no torch).

NeuralProphet reads a long table with columns ds (date), y (value) and ID (series):
- y is the daily log return of the adjusted close of one stock, as in the LSTM;
- ds counts trading sessions from ORIGIN, one calendar day per session. Weekends and
  holidays do not exist on this calendar, so forecast step k is exactly the k-th next
  session, and the horizon of 5 days is 5 sessions as for the other models;
- ID is a stretch of one stock without missing returns. NeuralProphet 0.9 cannot skip
  samples with gaps (its `drop_missing` option drops them from the arrays but not from
  the samples it trains on), so a stock with a suspension becomes two series and a
  sample still needs `lookback` known returns up to its date, as in the LSTM.

Positions are row numbers of the panel calendar: position p is the session
`history.dates[p]`, and the return at p is the one from p - 1 to p.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ORIGIN = pd.Timestamp("2000-01-01")
COLUMNS = {"ds": "datetime64[ns]", "y": float, "ID": str}


def session_stamps(positions: np.ndarray) -> pd.DatetimeIndex:
    """Synthetic NeuralProphet dates: one calendar day per trading session."""
    return pd.DatetimeIndex(ORIGIN + pd.to_timedelta(np.asarray(positions), unit="D"))


def stamp_positions(ds: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Inverse of `session_stamps`."""
    return ((pd.DatetimeIndex(ds) - ORIGIN) // pd.Timedelta(days=1)).to_numpy(np.int64)


def known_runs(values: np.ndarray, min_length: int) -> list[tuple[int, int]]:
    """Start and stop (excluded) of the stretches of finite values at least `min_length` long."""
    finite = np.concatenate([[False], np.isfinite(values), [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(finite))
    starts, stops = edges[::2], edges[1::2]
    keep = stops - starts >= min_length
    return list(zip(starts[keep].tolist(), stops[keep].tolist(), strict=True))


def training_frame(
    returns: np.ndarray,
    tickers: pd.Index,
    first: int,
    last: int,
    lookback: int,
    horizon: int,
    features: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Long table whose samples are the sessions `first`..`last` (positions) that have
    `lookback` known returns up to the session and `horizon` known returns after it.

    NeuralProphet makes a sample from `lookback` rows (the inputs) followed by `horizon`
    rows (the targets), so a sample dated t needs the rows from t - lookback + 1 to
    t + horizon. The caller makes sure that t + horizon is still before the next period
    (the gap between training, validation and test is as long as the longest horizon).
    Each of `features` (name -> dates x tickers, like `returns`) is one more column; the
    caller leaves a return unknown where a feature is, so every row has all of them.
    """
    lo = max(first - lookback + 1, 0)
    hi = min(last + horizon, len(returns) - 1)
    block = returns[lo : hi + 1]
    extra = {name: values[lo : hi + 1] for name, values in (features or {}).items()}
    parts = []
    for j, ticker in enumerate(tickers):
        for k, (a, b) in enumerate(known_runs(block[:, j], lookback + horizon)):
            parts.append(
                pd.DataFrame(
                    {
                        "ds": session_stamps(np.arange(lo + a, lo + b)),
                        "y": block[a:b, j],
                        **{name: values[a:b, j] for name, values in extra.items()},
                        "ID": f"{ticker}#{k}",
                    }
                )
            )
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in COLUMNS.items()})
    return pd.concat(parts, ignore_index=True)


def sample_count(frame: pd.DataFrame, lookback: int, horizon: int) -> int:
    """How many samples NeuralProphet makes from a `training_frame`."""
    if frame.empty:
        return 0
    sizes = frame.groupby("ID").size().to_numpy()
    return int(np.clip(sizes - lookback - horizon + 1, 0, None).sum())


def prediction_runs(
    returns: np.ndarray, positions: np.ndarray, lookback: int
) -> list[tuple[int, int, np.ndarray]]:
    """Stretches of known returns that give a forecast for some of the `positions`.

    Each item is (ticker column, position of the first return, returns). A forecast
    for session t needs the `lookback` returns up to t, all known; the stretch is cut
    to the first and last session it is needed for.
    """
    positions = np.unique(np.asarray(positions, dtype=np.int64))
    if len(positions) == 0:
        return []
    lo = max(int(positions[0]) - lookback + 1, 0)
    block = returns[lo : int(positions[-1]) + 1]
    wanted = np.zeros(len(block), dtype=bool)
    wanted[positions - lo] = True
    out = []
    for j in range(block.shape[1]):
        for a, b in known_runs(block[:, j], lookback):
            origins = np.flatnonzero(wanted[a + lookback - 1 : b]) + a + lookback - 1
            if len(origins):
                start, stop = int(origins[0]) - lookback + 1, int(origins[-1]) + 1
                out.append((j, lo + start, block[start:stop, j]))
    return out
