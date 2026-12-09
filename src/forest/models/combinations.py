"""Combinations of the models' saved forecasts (increment 11): mean and stacking.

Both are forecasters (`fit` and `predict`, like the models) built on the out-of-sample
predictions that each model made walk-forward for one window and one horizon (see
forest.backtest.predictions). They work on predicted log returns, log(predicted price /
today's adjusted close), combine them with one weight per model and turn the result
back into a price. A stock gets a combined forecast only when every model has one.

- Mean: equal weights.
- Stacking: for the test year Y, a meta-model learns one non-negative weight per model,
  without intercept, from the predictions dated from the first test year to the end of
  the validation of Y, i.e. `gap_days` trading days before the test. Their targets are
  known on the day before the test, and each of those predictions was made by a model
  trained before its date, so nothing from the test year (or after) reaches the
  weights. With `target: cross_sectional` the weights are fitted on returns minus the
  day's average over the tradable stocks, because the strategy only uses the ranking.
  When there is nothing to learn from (the first test year) the weights are equal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from forest.backtest.folds import Fold
from forest.backtest.forecasters import walk_forward_predict
from forest.backtest.panel import Panel, future_price
from forest.config import StackingConfig

MAX_NNLS_MODELS = 12  # the exact solver tries every subset of models
COMBINERS = ("mean", "stacking")


def log_returns(predicted: pd.DataFrame, adj_close: pd.DataFrame) -> pd.DataFrame:
    """Predicted log return from today's adjusted close to the predicted price."""
    current = adj_close.reindex(index=predicted.index, columns=predicted.columns)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(predicted / current)
    return out.where(np.isfinite(out))


def stacked_returns(
    base: Mapping[str, pd.DataFrame], adj_close: pd.DataFrame, dates: pd.DatetimeIndex
) -> np.ndarray:
    """Array (models, dates, tickers) of predicted log returns, NaN where unknown."""
    current = adj_close.reindex(dates)
    layers = []
    for pred in base.values():
        aligned = pred.reindex(index=dates, columns=adj_close.columns)
        layers.append(log_returns(aligned, current).to_numpy(float))
    return np.stack(layers)


def weighted_price(
    returns: np.ndarray, weights: np.ndarray, adj_close: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Today's adjusted close times exp(weighted predicted log return). Any missing model
    leaves the stock without a forecast, whatever its weight."""
    complete = np.isfinite(returns).all(axis=0)
    combined = np.tensordot(weights, np.where(complete, returns, 0.0), axes=1)
    current = adj_close.reindex(dates)
    price = current.to_numpy(float) * np.exp(combined)
    return pd.DataFrame(np.where(complete, price, np.nan), index=dates, columns=current.columns)


def nnls_from_moments(xtx: np.ndarray, xty: np.ndarray) -> np.ndarray:
    """Least squares with non-negative coefficients, from X'X and X'y.

    Exact: the optimum is the unconstrained least-squares solution on some subset of the
    variables with all its coefficients >= 0, so every subset is tried and the best
    feasible one kept. Fine for the handful of models combined here.
    """
    k = len(xty)
    if k > MAX_NNLS_MODELS:
        raise ValueError(f"at most {MAX_NNLS_MODELS} models, got {k}")
    best, best_loss = np.zeros(k), 0.0  # no variable at all: loss 0 (relative to y'y)
    scale = max(float(np.abs(xty).max(initial=0.0)), 1e-300)
    for mask in range(1, 2**k):
        idx = [i for i in range(k) if mask >> i & 1]
        a, b = xtx[np.ix_(idx, idx)], xty[idx]
        w = np.linalg.lstsq(a, b, rcond=None)[0]
        if (w < 0).any():
            continue
        loss = float(w @ a @ w - 2 * w @ b)  # ||y - Xw||^2 - y'y
        if loss < best_loss - 1e-12 * scale:
            best, best_loss = np.zeros(k), loss
            best[idx] = w
    return best


def fit_weights(
    returns: np.ndarray, target: np.ndarray, universe: np.ndarray, cross_sectional: bool
) -> tuple[np.ndarray, int]:
    """Non-negative weights of the models (returns: models x dates x tickers) that best
    explain the realized log returns `target` (dates x tickers) on `universe`.

    Returns the weights and the number of (date, stock) rows used.
    """
    ok = universe & np.isfinite(target) & np.isfinite(returns).all(axis=0)
    x = np.where(ok, returns, 0.0)
    y = np.where(ok, target, 0.0)
    if cross_sectional:
        count = ok.sum(axis=1, keepdims=True)
        ok &= count >= 2  # a lone stock has nothing to be ranked against
        denom = np.maximum(count, 1)
        x = np.where(ok, x - x.sum(axis=2, keepdims=True) / denom, 0.0)
        y = np.where(ok, y - y.sum(axis=1, keepdims=True) / denom, 0.0)
    rows = int(ok.sum())
    k = returns.shape[0]
    if rows == 0:
        return np.zeros(k), 0
    flat_x = x.reshape(k, -1)
    flat_y = y.reshape(-1)
    return nnls_from_moments(flat_x @ flat_x.T, flat_x @ flat_y), rows


class _Combination:
    """Weighted combination of saved forecasts for one window and one horizon."""

    name = "combination"

    def __init__(self, base: Mapping[str, pd.DataFrame]):
        if len(base) < 2:
            raise ValueError("a combination needs at least 2 models")
        self.base = dict(base)
        self.models = list(self.base)
        self.weights = np.full(len(self.models), 1.0 / len(self.models))
        self.training_log: dict = {}

    def weights_log(self) -> dict[str, float]:
        return {f"w_{m}": float(w) for m, w in zip(self.models, self.weights, strict=True)}

    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        returns = stacked_returns(self.base, history.adj_close, dates)
        return weighted_price(returns, self.weights, history.adj_close, dates)


class MeanCombination(_Combination):
    """Equal weights on the predicted log returns (the geometric mean of the prices)."""

    name = "mean"

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        self.training_log = self.weights_log()


class StackingCombination(_Combination):
    """Non-negative weights learned on the earlier out-of-sample predictions."""

    name = "stacking"

    def __init__(self, base: Mapping[str, pd.DataFrame], params: StackingConfig, target: str):
        super().__init__(base)
        self.params = params
        self.target = target  # target.kind: what the weights are fitted to

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        adj = history.adj_close
        if adj.index[-1] >= fold.test_start:
            raise ValueError("stacking must be fitted on data before the test year")
        known = pd.DatetimeIndex(
            sorted(set().union(*(p.index for p in self.base.values())) & set(adj.index))
        )
        dates = known[known <= fold.val_end]  # gap_days trading days before the test
        k = len(self.models)
        weights, rows = np.zeros(k), 0
        if len(dates):
            returns = stacked_returns(self.base, adj, dates)
            with np.errstate(divide="ignore", invalid="ignore"):
                actual = future_price(history, horizon, self.target)
                target = np.log(actual / adj).reindex(dates)
            universe = history.tradable.reindex(index=dates, columns=adj.columns)
            weights, rows = fit_weights(
                returns,
                target.to_numpy(float),
                universe.fillna(False).to_numpy(bool),
                cross_sectional=self.params.target == "cross_sectional",
            )
        fallback = rows == 0 or not weights.any()
        self.weights = np.full(k, 1.0 / k) if fallback else weights
        self.training_log = {
            "rows": rows,
            "first_date": str(dates[0].date()) if len(dates) else None,
            "last_date": str(dates[-1].date()) if len(dates) else None,
            "fallback": fallback,
            **self.weights_log(),
        }


def walk_forward_combination(
    method: str,
    base: Mapping[str, pd.DataFrame],
    panel: Panel,
    folds: Sequence[Fold],
    horizon: int,
    params: StackingConfig,
    target: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Stitched test-year forecasts of a combination, refitted on each fold like a model,
    with the weights used in each test year."""
    if method not in COMBINERS:
        raise ValueError(f"unknown combination method: {method}")
    logs: list[dict] = []

    def make() -> _Combination:
        if method == "mean":
            return MeanCombination(base)
        return StackingCombination(base, params, target)

    def on_fold(fold: Fold, model: _Combination) -> None:
        logs.append(
            {
                "method": method,
                "window": fold.window,
                "horizon": horizon,
                "test_year": fold.test_year,
                **model.training_log,
            }
        )

    pred = walk_forward_predict(make, panel, folds, horizon, on_fold=on_fold)
    return pred, logs
