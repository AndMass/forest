"""Markowitz weights: long only, fully invested, at most `cap` on each stock.

Each evening the weights w maximise  mu . w - risk_aversion / 2 * w' S w  where mu is the
predicted return of tomorrow and S the covariance of daily returns over the last year,
shrunk towards its diagonal (the variances alone): S = (1 - s) * sample + s * diag(sample).
S is never built: S w comes from the window of returns, so the cost stays O(days x stocks).
The problem is concave and is solved with accelerated projected gradient ascent (FISTA). The
momentum restarts whenever it points against the gradient step (O'Donoghue and Candès, 2015):
stocks move together, and without the restart the method oscillates for hundreds of steps.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """The closest w to v with 0 <= w <= cap and sum(w) = 1. With too few stocks to reach
    1 (n * cap <= 1) every stock gets the cap and the rest stays in cash."""
    n = len(v)
    if n * cap <= 1:
        return np.full(n, cap)
    # w = clip(v - tau, 0, cap); the sum decreases with tau and bends only at these points.
    # At each point: `cap` for the v above it by at least cap, v - tau for those just above
    # it, nothing for the rest. Counts and partial sums come from v sorted once.
    b = np.sort(v)
    points = np.sort(np.concatenate([b - cap, b]))
    above = np.searchsorted(b, points, "right")  # v from this index on are > tau
    full = np.searchsorted(b - cap, points, "left")  # v from this index on are >= tau + cap
    partial = np.concatenate([[0.0], np.cumsum(b)])
    sums = cap * (n - full) + partial[full] - partial[above] - points * (full - above)
    k = int(np.flatnonzero(sums >= 1.0)[-1])
    lo, hi = points[k], points[min(k + 1, len(points) - 1)]
    drop = sums[k] - sums[min(k + 1, len(points) - 1)]
    tau = lo if drop <= 0 else lo + (sums[k] - 1.0) * (hi - lo) / drop
    return np.clip(v - tau, 0.0, cap)


class RiskModel:
    """Covariance of one day's window of returns (days x stocks), applied without
    building the matrix. Missing returns count as zero after the window mean."""

    def __init__(self, returns: np.ndarray, shrinkage: float):
        x = np.nan_to_num(returns - np.nanmean(returns, axis=0), nan=0.0)
        self.x = x / np.sqrt(max(len(x) - 1, 1))
        self.var = (self.x**2).sum(axis=0)
        self.s = shrinkage

    def times(self, w: np.ndarray) -> np.ndarray:
        """S w."""
        return (1 - self.s) * (self.x.T @ (self.x @ w)) + self.s * self.var * w

    def variance(self, w: np.ndarray) -> float:
        """w' S w."""
        return float((1 - self.s) * np.sum((self.x @ w) ** 2) + self.s * np.sum(self.var * w**2))

    def largest_eigenvalue(self) -> float:
        """An upper bound on the largest eigenvalue of S, for the gradient step."""
        top = np.linalg.norm(self.x, 2) ** 2 if self.x.size else 0.0
        return float((1 - self.s) * top + self.s * (self.var.max() if self.var.size else 0.0))


def utility(mu: np.ndarray, risk: RiskModel, w: np.ndarray, risk_aversion: float) -> float:
    """Predicted return minus the risk penalty: what the optimizer maximises."""
    return float(mu @ w - risk_aversion / 2 * risk.variance(w))


def markowitz(
    mu: np.ndarray,
    risk: RiskModel,
    risk_aversion: float,
    cap: float,
    start: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-9,
) -> np.ndarray:
    n = len(mu)
    if n * cap <= 1:
        return np.full(n, cap)
    lipschitz = risk_aversion * risk.largest_eigenvalue()
    step = 1.0 / lipschitz if lipschitz > 0 else 1.0
    w = project_capped_simplex(np.full(n, 1.0 / n) if start is None else start, cap)
    y, t = w, 1.0
    for _ in range(max_iter):
        grad = mu - risk_aversion * risk.times(y)
        w_next = project_capped_simplex(y + step * grad, cap)
        if np.max(np.abs(w_next - w)) < tol:
            return w_next
        if np.dot(y - w_next, w_next - w) > 0:  # the momentum works against the step
            y, t = w_next, 1.0
        else:
            t_next = (1 + np.sqrt(1 + 4 * t * t)) / 2
            y = w_next + (t - 1) / t_next * (w_next - w)
            t = t_next
        w = w_next
    return w


def eligible(
    mu: pd.Series, tradable: pd.Series, valid_returns: pd.Series, min_history: int
) -> pd.Index:
    """Stocks the optimizer may buy today: tradable, with a forecast and enough returns."""
    ok = tradable.astype(bool) & mu.notna() & (valid_returns >= min_history)
    return mu.index[ok.to_numpy()]


def markowitz_targets(
    mu: pd.DataFrame,
    log_returns: pd.DataFrame,
    tradable: pd.DataFrame,
    dates: pd.DatetimeIndex,
    risk_aversion: float,
    cap: float,
    window: int,
    min_history: int,
    shrinkage: float,
    progress: Callable[[int], None] = lambda _: None,
) -> pd.DataFrame:
    """Optimal weights at the close of each date (rows sum to 1, or less with too few
    stocks). Only returns up to that close enter the covariance. `progress` gets each year
    once its weights are done."""
    tickers = mu.columns
    rets = log_returns.reindex(columns=tickers)
    tradable = tradable.reindex(index=rets.index, columns=tickers).fillna(False)
    valid = rets.notna().astype(int).rolling(window, min_periods=1).sum()
    values = rets.to_numpy(float)
    out = np.zeros((len(dates), len(tickers)))
    last = pd.Series(dtype=float)
    for k, day in enumerate(dates):
        i = rets.index.get_loc(day)
        cols = eligible(mu.loc[day], tradable.loc[day], valid.loc[day], min_history)
        if len(cols) == 0:
            continue
        j = tickers.get_indexer(cols)
        risk = RiskModel(values[max(0, i - window + 1) : i + 1, j], shrinkage)
        start = last.reindex(cols).fillna(0.0).to_numpy() if len(last) else None
        w = markowitz(mu.loc[day, cols].to_numpy(float), risk, risk_aversion, cap, start)
        out[k, j] = w
        last = pd.Series(w, index=cols)
        if k == len(dates) - 1 or dates[k + 1].year != day.year:
            progress(day.year)
    return pd.DataFrame(out, index=dates, columns=tickers)
