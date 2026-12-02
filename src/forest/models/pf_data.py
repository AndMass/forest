"""Panel -> long tables for the pytorch-forecasting models (numpy and pandas only).

PROVISIONAL copy written by the TFT thread: the shared version comes from the DeepAR
thread and replaces this file.

- `long_frame`: one row per (ticker, trading day) with the daily log return of the
  adjusted close. A gap (suspension, missing data) splits a ticker into segments, and
  each segment is its own series (`group`), so no window spans a gap.
- `fit_frame`: the rows needed by the samples whose last encoder day falls between two
  dates, plus the `min_prediction_idx` that selects them.
- `prediction_frame`: one series per (ticker, day t) with the last `encoder_len` returns
  up to t and `pred_len` placeholder rows after it, so a forecast for t cannot see
  anything after t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forest.models.sequences import complete_inputs, log_returns

COLUMNS = ["group", "ticker", "time_idx", "date", "log_ret"]


def long_frame(adj_close: pd.DataFrame, encoder_len: int) -> pd.DataFrame:
    """Daily log returns in long format; `time_idx` is the position in the calendar.

    Segments shorter than `encoder_len` returns are dropped: they cannot fill a window.
    """
    returns = log_returns(adj_close)
    known = np.isfinite(returns)
    parts = []
    for j, ticker in enumerate(adj_close.columns):
        rows = np.flatnonzero(known[:, j])
        if len(rows) == 0:
            continue
        segment = np.concatenate([[0], np.cumsum(np.diff(rows) > 1)])
        part = pd.DataFrame(
            {
                "group": [f"{ticker}#{s}" for s in segment],
                "ticker": ticker,
                "time_idx": rows,
                "date": adj_close.index[rows],
                "log_ret": returns[rows, j].astype(np.float32),
            }
        )
        sizes = part.groupby("group")["time_idx"].transform("size")
        parts.append(part[sizes >= encoder_len])
    if not parts:
        return pd.DataFrame({c: [] for c in COLUMNS})
    return pd.concat(parts, ignore_index=True)


def fit_frame(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    first: pd.Timestamp,
    last: pd.Timestamp,
    encoder_len: int,
    pred_len: int,
) -> tuple[pd.DataFrame, int]:
    """Rows for the samples whose last encoder day t is in [first, last]: returns from
    t - encoder_len + 1 to t feed the encoder, those from t + 1 to t + pred_len are the
    target. Returns the rows and the `min_prediction_idx` (first decoder position)."""
    i_first = int(calendar.searchsorted(first, side="left"))
    i_last = int(calendar.searchsorted(last, side="right")) - 1
    keep = (frame["time_idx"] >= i_first - encoder_len + 1) & (
        frame["time_idx"] <= i_last + pred_len
    )
    return frame[keep].reset_index(drop=True), i_first + 1


def prediction_frame(
    adj_close: pd.DataFrame, dates: pd.DatetimeIndex, encoder_len: int, pred_len: int
) -> pd.DataFrame:
    """One series per (ticker, t) with a complete window ending at t, for t in `dates`.

    The `pred_len` rows after t have log_ret 0: models must not read them (the decoder of
    the TFT and DeepAR only sees the encoder and known inputs). Columns: COLUMNS plus
    `origin`, the date t of the forecast.
    """
    returns = log_returns(adj_close)
    ok = complete_inputs(returns, encoder_len) & np.asarray(adj_close.index.isin(dates))[:, None]
    rows, cols = np.nonzero(ok)
    n = len(rows)
    if n == 0:
        return pd.DataFrame({c: [] for c in [*COLUMNS, "origin"]})
    steps = np.arange(-encoder_len + 1, pred_len + 1)
    t_idx = rows[:, None] + steps[None, :]  # (samples, encoder + decoder)
    values = np.zeros(t_idx.shape, dtype=np.float32)
    enc = steps <= 0
    values[:, enc] = returns[t_idx[:, enc], cols[:, None]]
    tickers = np.asarray(adj_close.columns)[cols]
    origin = adj_close.index[rows]
    group = [f"{t}@{d.date().isoformat()}" for t, d in zip(tickers, origin, strict=True)]
    width = len(steps)
    calendar_dates = adj_close.index
    past = np.clip(t_idx, 0, len(calendar_dates) - 1)
    return pd.DataFrame(
        {
            "group": np.repeat(group, width),
            "ticker": np.repeat(tickers, width),
            "time_idx": t_idx.ravel(),
            "date": calendar_dates[past.ravel()],  # placeholder rows repeat the last date
            "log_ret": values.ravel(),
            "origin": np.repeat(origin, width),
        }
    )
