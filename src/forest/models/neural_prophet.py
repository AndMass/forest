"""Global NeuralProphet forecaster (increment 9), trained on all stocks together.

One model per fold and horizon. NeuralProphet here is its autoregressive part only
(AR-Net): it reads the last `lookback_days` daily log returns of a stock and predicts
the next `horizon` daily returns; their sum is the log return to the close `horizon`
sessions later (from tomorrow's close with the from_open target of increment 36: the first
day is left out), and the predicted price is today's adjusted close times its exp.
Trend and seasonality are off: the calendar is made of trading sessions (see
`forest.models.segments`), so calendar dates have no meaning for the model.

The returns are standardized with one mean and one deviation computed on the training
samples (global normalization), so a stock listed after training still gets forecasts.
The validation year decides when to stop (early stopping) and which epoch to keep.

With `features` (increment 33) the model also reads input features (forest.features) as
lagged regressors: the same `lookback_days` days of each, standardized one by one on the
training samples. NeuralProphet feeds them to a network of their own, with the layers of
the AR-Net, and adds its output to the AR-Net's. A day counts only if the return and every
feature are known, so a stretch of a stock is cut where a feature is missing too.
"""

from __future__ import annotations

import logging
import math
import tempfile
import time
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from neuralprophet import NeuralProphet, set_log_level, set_random_seed
from neuralprophet.logger import MetricsLogger

from forest.backtest.folds import Fold
from forest.backtest.panel import Panel
from forest.config import FeaturesConfig, NeuralProphetConfig
from forest.features import feature
from forest.models.segments import (
    prediction_runs,
    sample_count,
    session_stamps,
    stamp_positions,
    training_frame,
)
from forest.models.sequences import log_returns, summed_returns

LOSSES = {"huber": torch.nn.HuberLoss, "mse": torch.nn.MSELoss}  # Huber with delta 1, as the LSTM
ACCELERATORS = {"cpu": "cpu", "mps": "mps", "cuda": "gpu"}
QUIET = ("NP", "pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric")

# NeuralProphet 0.9 looks for ProgressBarBase when it gets its own callbacks (we pass early
# stopping and the epoch log). Lightning 2.0 renamed it ProgressBar and 2.1 dropped the alias.
if not hasattr(pl.callbacks, "ProgressBarBase"):
    pl.callbacks.ProgressBarBase = pl.callbacks.ProgressBar


def _quiet() -> None:
    """NeuralProphet and Lightning log every step: keep only errors."""
    set_log_level("ERROR")
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.ERROR)
    warnings.filterwarnings("ignore", module=r"(neuralprophet|pytorch_lightning|lightning)")


class _EpochLog(pl.Callback):
    """Records train and validation loss after each epoch (validation runs first)."""

    def __init__(self, test_year: int, on_epoch: Callable[[dict], None] | None):
        self.test_year = test_year
        self.on_epoch = on_epoch
        self.rows: list[dict] = []
        self.start = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        row = {
            "epoch": int(trainer.current_epoch) + 1,
            "train_loss": float(metrics.get("Loss", math.nan)),
            "val_loss": float(metrics.get("Loss_val", math.nan)),
            "seconds": time.perf_counter() - self.start,
        }
        self.rows.append(row)
        if self.on_epoch is not None:
            self.on_epoch({"test_year": self.test_year, **row})


class NeuralProphetForecaster:
    name = "neuralprophet"

    def __init__(
        self,
        params: NeuralProphetConfig,
        device: str = "cpu",
        seed: int = 42,
        on_epoch: Callable[[dict], None] | None = None,
        features: FeaturesConfig | None = None,
        target: str = "close_price",
    ):
        if device not in ACCELERATORS:
            raise ValueError(f"neuralprophet: unknown device {device!r}")
        if params.features and features is None:
            raise ValueError("neuralprophet: input features need the features settings")
        self.params = params
        self.features = features
        self.device = device
        self.seed = seed
        self.on_epoch = on_epoch
        self.target = target  # target.kind: which forecast days are summed
        self.model: NeuralProphet | None = None
        self.horizon: int | None = None
        self.training_log: dict = {}
        # Lightning writes logs and checkpoints: keep them out of the repository.
        self._workdir = tempfile.TemporaryDirectory(prefix="forest-neuralprophet-")

    def _new_model(self, horizon: int, callbacks: list[pl.Callback]) -> NeuralProphet:
        p = self.params
        model = NeuralProphet(
            growth="off",
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            n_lags=p.lookback_days,
            n_forecasts=horizon,
            ar_layers=list(p.ar_layers),
            lagged_reg_layers=list(p.ar_layers),  # the network of the features, if any
            learning_rate=p.learning_rate,
            epochs=p.max_epochs,
            batch_size=p.batch_size,
            loss_func=LOSSES[p.loss],
            newer_samples_weight=p.newer_samples_weight,
            impute_missing=False,
            drop_missing=False,
            normalize="standardize",
            global_normalization=True,
            collect_metrics={"MAE": "MeanAbsoluteError"},  # early stopping needs metrics on
            accelerator=ACCELERATORS[self.device],
            trainer_config={"default_root_dir": self._workdir.name, "callbacks": callbacks},
        )
        model.metrics_logger = MetricsLogger(save_dir=self._workdir.name)
        if p.features:  # n_lags "auto": the lookback of the returns
            model.add_lagged_regressor(list(p.features), normalize="standardize")
        return model

    def _inputs(self, history: Panel) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Daily log returns and input features, dates x tickers. A return is left unknown
        where a feature is, so that a stretch of known returns has every feature too."""
        returns = log_returns(history.adj_close)
        features = {
            name: feature(history, name, self.features).to_numpy(float)
            for name in self.params.features
        }
        for values in features.values():
            returns = np.where(np.isfinite(values), returns, np.nan)
        return returns, features

    # -- training -------------------------------------------------------------------------
    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        p = self.params
        _quiet()
        returns, features = self._inputs(history)
        tickers = history.tickers
        loc = history.dates.get_loc
        args = (p.lookback_days, horizon, features)
        train = training_frame(returns, tickers, loc(fold.train_start), loc(fold.train_end), *args)
        val = training_frame(returns, tickers, loc(fold.val_start), loc(fold.val_end), *args)
        n_train, n_val = (sample_count(f, p.lookback_days, horizon) for f in (train, val))
        if n_train == 0:
            raise ValueError(f"{self.name}: no training samples for {fold.test_year}")

        log = _EpochLog(fold.test_year, self.on_epoch)
        monitor = "Loss_val" if n_val else "Loss"
        stop = pl.callbacks.EarlyStopping(monitor=monitor, mode="min", patience=p.patience)
        set_random_seed(self.seed)
        model = self._new_model(horizon, [stop, log])
        start = time.perf_counter()
        model.fit(
            train,
            freq="D",
            validation_df=val if n_val else None,
            early_stopping=True,
            checkpointing=True,  # saves the epoch with the lowest validation loss
            progress=None,
        )
        # NeuralProphet 0.9 means to reload the best epoch but its check never succeeds
        # (Lightning's current_score is the best saved score): reload it here.
        best_path = model.trainer.checkpoint_callback.best_model_path
        state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
        model.model.load_state_dict(state)
        model.model.train_loader = None  # the training samples are no longer needed
        # Predictions run one Lightning call per stock: a bare trainer skips the TensorBoard
        # logger, which would otherwise rewrite the hyperparameters at every call.
        model.trainer = pl.Trainer(
            accelerator=ACCELERATORS[self.device],
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            default_root_dir=self._workdir.name,
        )
        self.model, self.horizon = model, horizon

        key = "val_loss" if n_val else "train_loss"
        best = min(log.rows, key=lambda r: r[key])
        self.training_log = {
            "train_samples": n_train,
            "val_samples": n_val,
            "epochs": len(log.rows),
            "best_epoch": best["epoch"],
            "best_val_loss": best[key],
            "seconds": time.perf_counter() - start,
            "curve": log.rows,
        }

    # -- prediction -----------------------------------------------------------------------
    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError(f"{self.name}: call fit before predict")
        if horizon != self.horizon:
            raise ValueError(f"{self.name}: trained for horizon {self.horizon}, not {horizon}")
        _quiet()
        adj = history.adj_close
        returns, features = self._inputs(history)
        rows = adj.index.get_indexer(dates)
        if (rows < 0).any():
            raise ValueError(f"{self.name}: some dates are not in the history")
        steps = [f"step{k}" for k in range(horizon)]
        log_ret = np.full(adj.shape, np.nan)
        for col, first, values in prediction_runs(returns, rows, self.params.lookback_days):
            # `horizon` unknown sessions after the last return, so that the last session in the
            # stretch gets its forecast too (NeuralProphet's own extension drops it)
            tail = np.full(horizon, np.nan)
            y = np.concatenate([values, tail])
            df = pd.DataFrame({"ds": session_stamps(first + np.arange(len(y))), "y": y})
            for name, v in features.items():  # unknown after the last return, like y
                df[name] = np.concatenate([v[first : first + len(values), col], tail])
            raw = self.model.predict(df, decompose=False, raw=True, auto_extend=False)
            # a raw row is dated with the first forecast session: the forecast is made at the
            # session before, with the returns up to it
            origin = stamp_positions(raw["ds"]) - 1
            log_ret[origin, col] = summed_returns(raw[steps].to_numpy(float), horizon, self.target)
        out = adj.to_numpy(float) * np.exp(log_ret)
        pred = pd.DataFrame(out, index=adj.index, columns=adj.columns)
        return pred.iloc[rows].set_axis(dates)
