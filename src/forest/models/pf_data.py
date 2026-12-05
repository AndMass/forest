"""Panel -> long tables for the pytorch-forecasting models (TFT, DeepAR).

numpy and pandas only, so the CI can test it without torch.

- `long_frame`: one row per (ticker, trading day) with the daily log return of the
  adjusted close and, optionally, the input features (forest.features), one column
  each. A gap (suspension, missing data, a missing feature) splits a ticker into
  segments and each segment is its own series (`group`), so no window spans a gap.
- `fit_frame`: the rows needed by the samples whose last encoder day falls between two
  dates, plus the `min_prediction_idx` that selects them.
- `prediction_frame`: one series per (ticker, day t) with the last `encoder_len` returns
  up to t and `pred_len` placeholder rows after it, so a forecast for t cannot see
  anything after t.

`time_idx` is always the position of the day in the panel calendar.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from forest.models.sequences import complete_inputs, log_returns

COLUMNS = ["group", "ticker", "time_idx", "date", "log_ret"]


def _empty(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: [] for c in columns})


def _values(features: Mapping[str, pd.DataFrame] | None) -> dict[str, np.ndarray]:
    return {name: f.to_numpy(float) for name, f in (features or {}).items()}


def long_frame(
    adj_close: pd.DataFrame,
    encoder_len: int,
    features: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Daily log returns in long format, one series per gap-free segment of a ticker.

    `features` maps a name to a table dates x tickers like `adj_close`; each becomes a
    column. A day is kept only if its return and every feature are known, so a missing
    feature splits a segment like a missing price. Segments shorter than `encoder_len`
    days are dropped: they cannot fill a window.
    """
    returns = log_returns(adj_close)
    values = _values(features)
    known = np.isfinite(returns)
    for v in values.values():
        known &= np.isfinite(v)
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
                **{name: v[rows, j].astype(np.float32) for name, v in values.items()},
            }
        )
        sizes = part.groupby("group")["time_idx"].transform("size")
        parts.append(part[sizes >= encoder_len])
    if not parts:
        return _empty([*COLUMNS, *values])
    return pd.concat(parts, ignore_index=True)


def fit_frame(
    frame: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    first: pd.Timestamp,
    last: pd.Timestamp,
    encoder_len: int,
    pred_len: int,
) -> tuple[pd.DataFrame, int]:
    """Rows for the samples whose last encoder day t is in [first, last].

    Returns from t - encoder_len + 1 to t feed the encoder, those from t + 1 to
    t + pred_len are the target. Returns the rows and the `min_prediction_idx` (first
    decoder position) to pass to the TimeSeriesDataSet, which together with a fixed
    prediction length keeps exactly those samples.
    """
    i_first = int(calendar.searchsorted(first, side="left"))
    i_last = int(calendar.searchsorted(last, side="right")) - 1
    keep = (frame["time_idx"] >= i_first - encoder_len + 1) & (
        frame["time_idx"] <= i_last + pred_len
    )
    return frame[keep].reset_index(drop=True), i_first + 1


def prediction_frame(
    adj_close: pd.DataFrame,
    dates: pd.DatetimeIndex,
    encoder_len: int,
    pred_len: int,
    features: Mapping[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """One series per (ticker, t) with a complete window ending at t, for t in `dates`:
    the return and every feature known on each day of the window.

    The `pred_len` rows after t have log_ret and features 0 and repeat the date of t:
    models must not read them (the TFT and DeepAR decoders only see the encoder and known
    inputs; DeepAR zeroes the features of its decoder). Columns: COLUMNS, one per
    feature, then `origin`, the date t of the forecast.
    """
    returns = log_returns(adj_close)
    values = _values(features)
    wanted = np.asarray(adj_close.index.isin(dates))
    ok = complete_inputs(sum(values.values(), returns), encoder_len) & wanted[:, None]
    rows, cols = np.nonzero(ok)
    if len(rows) == 0:
        return _empty([*COLUMNS, *values, "origin"])
    steps = np.arange(-encoder_len + 1, pred_len + 1)
    t_idx = rows[:, None] + steps[None, :]  # (samples, encoder + decoder)
    enc = steps <= 0

    def window(table: np.ndarray) -> np.ndarray:
        out = np.zeros(t_idx.shape, dtype=np.float32)
        out[:, enc] = table[t_idx[:, enc], cols[:, None]]
        return out.ravel()

    tickers = np.asarray(adj_close.columns)[cols]
    origin = adj_close.index[rows]
    group = [f"{t}@{d:%Y-%m-%d}" for t, d in zip(tickers, origin, strict=True)]
    width = len(steps)
    shown = np.minimum(t_idx, rows[:, None])  # placeholder rows repeat the date of t
    return pd.DataFrame(
        {
            "group": np.repeat(group, width),
            "ticker": np.repeat(tickers, width),
            "time_idx": t_idx.ravel(),
            "date": adj_close.index[shown.ravel()],
            "log_ret": window(returns),
            **{name: window(v) for name, v in values.items()},
            "origin": np.repeat(origin, width),
        }
    )
