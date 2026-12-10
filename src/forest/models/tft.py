"""Temporal Fusion Transformer (pytorch-forecasting), one global model for all stocks.

One network per fold serves both horizons. From the last `lookback_days` daily log
returns of a stock it predicts quantiles of the daily log returns of the next
`pred_len` days (the longest horizon). The forecast for horizon h is the sum of the
first h medians (of days 2 to h with the from_open target, increment 36), and the
predicted price is today's adjusted close times exp(sum).
No ticker id and no calendar inputs, as for the LSTM. Inputs and target are
standardized with statistics of the training rows only; the validation year only
decides when to stop training.

With `features` (increment 35) the encoder also reads the input features of
forest.features, one variable each next to the returns, known only up to the forecast
day: the TFT's own variable selection weighs them. Like every input they are standardized
with the training rows. With `input_scale: window` the returns and the target of each
window are divided by the standard deviation of the window's returns instead, and the
log of that volatility is an input, as in DeepAR.

With `network_dir`, the network of each fold is saved there and reused by the other
horizon and by a run that was interrupted: 25 trainings instead of 52 (expanding and
rolling also share the 2012 fold).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import EncoderNormalizer, TorchNormalizer
from pytorch_forecasting.metrics import QuantileLoss
from sklearn.preprocessing import FunctionTransformer

from forest.backtest.folds import Fold
from forest.backtest.forecasters import fold_key
from forest.backtest.panel import Panel
from forest.config import FeaturesConfig, TFTConfig, result_settings
from forest.features import feature
from forest.models import pf_data, pf_train
from forest.models.deepar import exp_vol, log_vol
from forest.models.sequences import summed_returns

COLUMNS = ["group", "time_idx", "log_ret"]


class TFTForecaster:
    name = "tft"

    def __init__(
        self,
        params: TFTConfig,
        pred_len: int,
        device: str = "cpu",
        seed: int = 42,
        network_dir: Path | None = None,
        on_epoch: Callable[[dict], None] | None = None,
        features: FeaturesConfig | None = None,
        target: str = "close_price",
    ):
        if params.features and features is None:
            raise ValueError("tft: input features need the features settings")
        self.params = params
        self.pred_len = pred_len
        self.device = device
        self.seed = seed
        self.network_dir = network_dir
        self.on_epoch = on_epoch
        self.features = features
        self.target = target  # target.kind: which forecast days are summed
        self.columns = [*COLUMNS, *params.features]
        self.net: TemporalFusionTransformer | None = None
        self.training_log: dict = {}
        self.settings = pf_train.TrainSettings(
            batch_size=params.batch_size,
            max_epochs=params.max_epochs,
            patience=params.patience,
            batches_per_epoch=params.batches_per_epoch,
            gradient_clip=params.gradient_clip,
            num_workers=params.num_workers,
        )

    def feature_tables(self, history: Panel) -> dict[str, pd.DataFrame]:
        return {name: feature(history, name, self.features) for name in self.params.features}

    # -- training -------------------------------------------------------------------------
    def dataset(self, frame: pd.DataFrame, min_prediction_idx: int) -> TimeSeriesDataSet:
        """Training samples: `lookback_days` returns and input features in, the next
        `pred_len` returns out. The features are standardized with the training rows (the
        library's default scaler)."""
        L, P = self.params.lookback_days, self.pred_len
        window = self.params.input_scale == "window"
        return TimeSeriesDataSet(
            frame[self.columns],
            time_idx="time_idx",
            target="log_ret",
            group_ids=["group"],
            min_prediction_idx=min_prediction_idx,
            min_encoder_length=L,
            max_encoder_length=L,
            min_prediction_length=P,
            max_prediction_length=P,
            time_varying_unknown_reals=["log_ret", *self.params.features],
            add_relative_time_idx=True,  # position in the window, not a calendar input
            add_target_scales=window,  # the window's volatility as an input
            add_encoder_length=False,
            target_normalizer=(
                EncoderNormalizer(method="standard", center=False)
                if window
                else TorchNormalizer(method="standard")
            ),
            # as in DeepAR: log_ret_center is always 0 and the volatility enters as
            # log(std / 2%), not with a scaler fitted on the whole training set
            scalers=(
                {"log_ret_scale": FunctionTransformer(log_vol, exp_vol, check_inverse=False)}
                if window
                else {}
            ),
        )

    def network(self, train: TimeSeriesDataSet) -> TemporalFusionTransformer:
        p = self.params
        return TemporalFusionTransformer.from_dataset(
            train,
            hidden_size=p.hidden_size,
            attention_head_size=p.attention_heads,
            lstm_layers=p.lstm_layers,
            hidden_continuous_size=p.hidden_continuous_size,
            dropout=p.dropout,
            learning_rate=p.learning_rate,
            loss=QuantileLoss(list(p.quantiles)),
            optimizer="adam",
            logging_metrics=torch.nn.ModuleList([]),  # only the loss: faster epochs
        )

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        self._check(horizon)
        saved = self.network_dir / f"{fold_key(fold)}.pt" if self.network_dir else None
        if saved is not None and saved.exists() and self._load(saved):
            return
        L, P = self.params.lookback_days, self.pred_len
        frame = pf_data.long_frame(history.adj_close, L, self.feature_tables(history))
        cal = history.dates
        train_rows, train_min = pf_data.fit_frame(
            frame, cal, fold.train_start, fold.train_end, L, P
        )
        val_rows, val_min = pf_data.fit_frame(frame, cal, fold.val_start, fold.val_end, L, P)
        if train_rows.empty:
            raise ValueError(f"tft: no training samples for {fold.test_year}")
        train = self.dataset(train_rows, train_min)
        val = TimeSeriesDataSet.from_dataset(
            train, val_rows[self.columns], min_prediction_idx=val_min, stop_randomization=True
        )
        del frame, train_rows, val_rows
        pf_train.seed_all(self.seed)  # before building the network: same initial weights
        net = self.network(train)
        on_epoch = None
        if self.on_epoch is not None:
            year = fold.test_year
            on_epoch = lambda row: self.on_epoch({"test_year": year, **row})  # noqa: E731
        self.training_log = pf_train.fit(
            net, train, val, self.settings, self.device, self.seed, on_epoch
        )
        self.net = net
        if saved is not None:
            self._save(saved)

    def _check(self, horizon: int) -> None:
        if not 1 <= horizon <= self.pred_len:
            raise ValueError(f"tft: horizon {horizon} outside 1..{self.pred_len}")

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"hparams": dict(self.net.hparams), "state": self.net.state_dict()}, tmp)
        log = {**self.training_log, "params": self._saved_params(), "pred_len": self.pred_len}
        path.with_suffix(".json").write_text(json.dumps(log))
        tmp.replace(path)  # last: a network file on disk is always complete

    def _saved_params(self) -> dict:
        """The settings saved with a network, as written (tuples become lists). lstm_layers,
        features and input_scale only when they are not 1, none and global: the networks
        saved before they existed stay valid."""
        params = {**result_settings(self.params, self.features), "device": self.params.device}
        return json.loads(json.dumps(params))

    def _load(self, path: Path) -> bool:
        """Load a saved network; False if it was trained with other settings."""
        log = json.loads(path.with_suffix(".json").read_text())
        if log.get("pred_len") != self.pred_len or log.get("params") != self._saved_params():
            return False
        blob = torch.load(path, map_location="cpu", weights_only=False)
        net = TemporalFusionTransformer(**blob["hparams"])
        net.load_state_dict(blob["state"])
        net.eval()
        self.net = net
        self.training_log = {
            **{k: v for k, v in log.items() if k not in ("params", "pred_len")},
            "seconds": 0.0,
            "reused_network": True,
        }
        return True

    # -- prediction -----------------------------------------------------------------------
    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("tft: call fit before predict")
        self._check(horizon)
        adj = history.adj_close
        out = pd.DataFrame(np.nan, index=pd.DatetimeIndex(dates), columns=adj.columns)
        L, P = self.params.lookback_days, self.pred_len
        rows = pf_data.prediction_frame(adj, dates, L, P, self.feature_tables(history))
        if rows.empty:
            return out
        ds = TimeSeriesDataSet.from_parameters(
            self.net.dataset_parameters,
            rows[self.columns],
            predict=True,  # one sample per series: the window ending at its forecast date
            stop_randomization=True,
            min_prediction_idx=None,
        )
        quantiles, index = pf_train.predict(self.net, ds, self.settings, self.device)
        median = list(self.params.quantiles).index(0.5)
        log_ret = summed_returns(quantiles[:, :, median], horizon, self.target)
        where = rows.groupby("group", sort=False)[["ticker", "origin"]].first()
        where = where.loc[index["group"].to_numpy()]
        r = adj.index.get_indexer(where["origin"])
        c = adj.columns.get_indexer(where["ticker"])
        values = np.full(adj.shape, np.nan)
        values[r, c] = adj.to_numpy(float)[r, c] * np.exp(log_ret)
        return pd.DataFrame(values, index=adj.index, columns=adj.columns).reindex(out.index)


@dataclass
class TFTFactory:
    """Builds a new TFTForecaster for each fold. Set `network_dir` to share the trained
    networks between the horizons and across interrupted runs."""

    params: TFTConfig
    pred_len: int
    device: str = "cpu"
    seed: int = 42
    on_epoch: Callable[[dict], None] | None = None
    network_dir: Path | None = None
    features: FeaturesConfig | None = None
    target: str = "close_price"

    def __call__(self) -> TFTForecaster:
        return TFTForecaster(
            self.params,
            self.pred_len,
            self.device,
            self.seed,
            self.network_dir,
            self.on_epoch,
            self.features,
            self.target,
        )
