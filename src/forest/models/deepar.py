"""DeepAR (pytorch-forecasting), one global model for all stocks.

DeepAR reads the last `lookback_days` daily log returns of a stock and gives the
distribution (normal or Student's t) of the next day's return; for longer horizons it
feeds its own forecast back in, one day at a time. One network per fold serves both
horizons: it is trained on windows followed by `pred_len` days (the longest horizon) and
the forecast for horizon h is the sum of the first h daily means (of days 2 to h with the
from_open target, increment 36). The predicted price is today's adjusted close times
exp(sum). No ticker id and no calendar inputs, as for the LSTM.

Scale: each window is divided by the standard deviation of its own returns (not
centred), and the network gets the log of that volatility as an input, as in the
DeepAR paper. No statistic comes from outside the window.

Input features (increment 34, forest.features): one input each, read only on the days of
the window, day t included. The library wants every input of the window also on the
forecast days, but tomorrow's features are not known on the evening of t: they are
declared as known inputs and the network sets them to zero, the training mean, on every
forecast day, in training as in prediction.

Point forecast: the "mean path". At each step the predicted mean is fed back as the
next input, instead of averaging random sample paths: with 100 samples the sampling
noise (about 0.2% at 1 day) would be larger than the differences between stocks and
would scramble the ranking. At 1 day the mean path is the exact mean.

With `network_dir`, the network of each fold is saved there and reused by the other
horizon and by a run that was interrupted.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from pytorch_forecasting import DeepAR, TimeSeriesDataSet
from pytorch_forecasting.data.encoders import EncoderNormalizer
from pytorch_forecasting.metrics import DistributionLoss, NormalDistributionLoss
from sklearn.preprocessing import FunctionTransformer
from torch import distributions

from forest.backtest.folds import Fold
from forest.backtest.forecasters import fold_key
from forest.backtest.panel import Panel
from forest.config import DeepARConfig, FeaturesConfig, result_settings
from forest.features import feature
from forest.models import pf_data, pf_train
from forest.models.sequences import summed_returns

# For every sample pytorch-forecasting rescales the window's centre (log_ret_center, always
# 0) with a StandardScaler fitted on a DataFrame but called with an array: sklearn warns
# each time. Harmless. Set at import, so DataLoader workers get it when they load the dataset.
warnings.filterwarnings(
    "ignore",
    message=(
        "X does not have valid feature names, but StandardScaler was fitted with feature names"
    ),
    category=UserWarning,
)
# The warning "scale is below 1e-7" stays visible (user, 5 December 2026), though harmless:
# with an EncoderNormalizer, TimeSeriesDataSet also fits a GroupNormalizer on each whole
# series; with center=False its "scale" is the mean return of the series, below 1e-7 for
# any stock that fell. Every sample then replaces it with the std of its own window
# (test_windows_scaled_by_their_own_volatility).

COLUMNS = ["group", "time_idx", "log_ret"]
TYPICAL_DAILY_VOL = 0.02  # only centres the log-volatility input near zero


def log_vol(x: np.ndarray) -> np.ndarray:
    """Network input for the volatility of a window: log(std / 2%)."""
    return np.log(np.maximum(np.asarray(x, dtype=float), 1e-6) / TYPICAL_DAILY_VOL)


def exp_vol(x: np.ndarray) -> np.ndarray:
    return np.exp(np.asarray(x, dtype=float)) * TYPICAL_DAILY_VOL


def _full_length(lengths: torch.Tensor, steps: int) -> bool:
    return bool((lengths == steps).all())


class StudentTDistributionLoss(DistributionLoss):
    """Student's t, which pytorch-forecasting lacks: with heavier tails than the normal, an
    extreme return weighs less in the loss. Written like the library's normal, for a target
    without transformation. The parameters are (loc, scale, df): the first is the mean, as
    for the normal, and df > 2 keeps mean and variance finite."""

    distribution_class = distributions.StudentT
    distribution_arguments = ["loc", "scale", "df"]

    def map_x_to_distribution(self, x: torch.Tensor) -> distributions.Distribution:
        distr = self.distribution_class(df=x[..., 4], loc=x[..., 2], scale=x[..., 3])
        scaler = distributions.AffineTransform(loc=x[..., 0], scale=x[..., 1])
        return distributions.TransformedDistribution(distr, [scaler])

    def rescale_parameters(self, parameters, target_scale, encoder) -> torch.Tensor:
        loc = parameters[..., 0]
        scale = F.softplus(parameters[..., 1])
        df = 2 + F.softplus(parameters[..., 2])
        return torch.concat(
            [
                target_scale.unsqueeze(1).expand(-1, loc.size(1), -1),
                loc.unsqueeze(-1),
                scale.unsqueeze(-1),
                df.unsqueeze(-1),
            ],
            dim=-1,
        )


DISTRIBUTIONS = {"normal": NormalDistributionLoss, "student_t": StudentTDistributionLoss}


class FastDeepAR(DeepAR):
    """pytorch-forecasting's DeepAR with three changes that do not alter the model, and the
    input features set to zero on the forecast days.

    - All windows have the same length, so the recurrent layers skip packing the
      sequences: packing copies the lengths to the CPU at every batch and is slow on MPS.
    - No point forecasts for logging metrics during training: for a distribution loss
      the library samples 20 paths per window at every step only to log them.
    - `mean_path`, the deterministic forecast described in the module docstring.
    """

    def without_future_features(self, x: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """`x` with the input features of the forecast days at zero. They are the only
        inputs declared as known on those days (DeepARForecaster.dataset)."""
        names = self.hparams.time_varying_reals_decoder
        if not names:
            return x
        cont = x["decoder_cont"].clone()
        cont[..., [self.hparams.x_reals.index(n) for n in names]] = 0.0
        return {**x, "decoder_cont": cont}

    def forward(self, x: dict[str, torch.Tensor], n_samples: int | None = None):
        return super().forward(self.without_future_features(x), n_samples)

    def encode(self, x: dict[str, torch.Tensor]):
        lengths = x["encoder_lengths"] - 1
        input_vector = self.construct_input_vector(x["encoder_cat"], x["encoder_cont"])
        if _full_length(lengths, input_vector.size(1)):
            lengths = None
        _, hidden_state = self.rnn(input_vector, lengths=lengths, enforce_sorted=False)
        return hidden_state

    def decode_all(self, x: torch.Tensor, hidden_state, lengths: torch.Tensor | None = None):
        if lengths is not None and _full_length(lengths, x.size(1)):
            lengths = None
        return super().decode_all(x, hidden_state, lengths=lengths)

    def log_metrics(self, x, y, out, prediction_kwargs=None) -> None:
        if len(self.logging_metrics) > 0:
            super().log_metrics(x, y, out, prediction_kwargs=prediction_kwargs)

    @torch.no_grad()
    def mean_path(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Mean daily log return of each decoder step, shape (windows, steps), with the
        mean of every step fed back as the input of the next one."""
        x = self.without_future_features(x)
        hidden_state = self.encode(x)
        rows = torch.arange(x["encoder_cont"].size(0), device=x["encoder_cont"].device)
        last_target = x["encoder_cont"][
            rows, x["encoder_lengths"] - 1, self.target_positions.unsqueeze(-1)
        ].T.contiguous()
        inputs = self.construct_input_vector(x["decoder_cat"], x["decoder_cont"], last_target)
        means = []
        for step in range(inputs.size(1)):
            current = inputs[:, [step]].clone()
            if step > 0:  # never the placeholder rows: always the previous forecast
                current[:, 0, self.target_positions] = means[-1].unsqueeze(-1)
            out, hidden_state = self.decode_all(current, hidden_state)
            means.append(out[:, 0, 0])  # loc, the mean in window units (normal and t)
        center, scale = x["target_scale"][:, :1], x["target_scale"][:, 1:2]
        return center + scale * torch.stack(means, dim=1)


class DeepARForecaster:
    name = "deepar"

    def __init__(
        self,
        params: DeepARConfig,
        pred_len: int,
        device: str = "cpu",
        seed: int = 42,
        network_dir: Path | None = None,
        on_epoch: Callable[[dict], None] | None = None,
        features: FeaturesConfig | None = None,
        target: str = "close_price",
    ):
        if params.features and features is None:
            raise ValueError("deepar: input features need the features settings")
        self.params = params
        self.pred_len = pred_len
        self.device = device
        self.seed = seed
        self.network_dir = network_dir
        self.on_epoch = on_epoch
        self.features = features
        self.target = target  # target.kind: which forecast days are summed
        self.columns = [*COLUMNS, *params.features]
        self.net: FastDeepAR | None = None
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
        """Training samples: `lookback_days` returns in, the next `pred_len` returns out. The
        input features are standardized with the training rows; declared as known, they
        are zeroed by the network on the forecast days."""
        L, P = self.params.lookback_days, self.pred_len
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
            time_varying_known_reals=list(self.params.features),
            time_varying_unknown_reals=["log_ret"],
            target_normalizer=EncoderNormalizer(method="standard", center=False),
            add_target_scales=True,  # the window's volatility as an input
            # log_ret_center is always 0 (windows are not centred); the volatility enters
            # as log(std / 2%), not with a scaler fitted on the whole training set
            scalers={"log_ret_scale": FunctionTransformer(log_vol, exp_vol, check_inverse=False)},
            add_relative_time_idx=False,
            add_encoder_length=False,
        )

    def network(self, train: TimeSeriesDataSet) -> FastDeepAR:
        p = self.params
        return FastDeepAR.from_dataset(
            train,
            cell_type=p.cell.upper(),
            hidden_size=p.hidden_size,
            rnn_layers=p.num_layers,
            dropout=p.dropout,
            learning_rate=p.learning_rate,
            loss=DISTRIBUTIONS[p.distribution](),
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
            raise ValueError(f"deepar: no training samples for {fold.test_year}")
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
            raise ValueError(f"deepar: horizon {horizon} outside 1..{self.pred_len}")

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"hparams": dict(self.net.hparams), "state": self.net.state_dict()}, tmp)
        log = {**self.training_log, "params": self._saved_params(), "pred_len": self.pred_len}
        path.with_suffix(".json").write_text(json.dumps(log))
        tmp.replace(path)  # last: a network file on disk is always complete

    def _saved_params(self) -> dict:
        """The settings saved with a network. cell, distribution and features only when they
        are not lstm, normal and none: the networks saved before they existed stay valid. As
        read back from JSON (a list of features, not a tuple)."""
        params = {**result_settings(self.params, self.features), "device": self.params.device}
        return json.loads(json.dumps(params))

    def _load(self, path: Path) -> bool:
        """Load a saved network; False if it was trained with other settings."""
        log = json.loads(path.with_suffix(".json").read_text())
        if log.get("pred_len") != self.pred_len or log.get("params") != self._saved_params():
            return False
        blob = torch.load(path, map_location="cpu", weights_only=False)
        # the library leaves the loss out of the hyperparameters: the normal would come back
        net = FastDeepAR(**{**blob["hparams"], "loss": DISTRIBUTIONS[self.params.distribution]()})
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
    def mean_paths(self, ds: TimeSeriesDataSet) -> tuple[np.ndarray, pd.Series]:
        """Mean daily log returns (windows, pred_len) and the group of each window."""
        device = torch.device(self.device)
        net = self.net.to(device).eval()
        parts = []
        loader = pf_train.dataloader(ds, False, self.settings.batch_size, 0)
        for x, _ in loader:
            x = net.transfer_batch_to_device(x, device, 0)
            parts.append(net.mean_path(x).cpu())
        values = torch.cat(parts).numpy().astype(np.float64)
        return values, ds.decoded_index["group"].reset_index(drop=True)

    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError("deepar: call fit before predict")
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
        means, groups = self.mean_paths(ds)
        log_ret = summed_returns(means, horizon, self.target)
        where = rows.groupby("group", sort=False)[["ticker", "origin"]].first()
        where = where.loc[groups.to_numpy()]
        r = adj.index.get_indexer(where["origin"])
        c = adj.columns.get_indexer(where["ticker"])
        values = np.full(adj.shape, np.nan)
        values[r, c] = adj.to_numpy(float)[r, c] * np.exp(log_ret)
        return pd.DataFrame(values, index=adj.index, columns=adj.columns).reindex(out.index)


@dataclass
class DeepARFactory:
    """Builds a new DeepARForecaster for each fold. Set `network_dir` to share the trained
    networks between the horizons and across interrupted runs."""

    params: DeepARConfig
    pred_len: int
    device: str = "cpu"
    seed: int = 42
    on_epoch: Callable[[dict], None] | None = None
    network_dir: Path | None = None
    features: FeaturesConfig | None = None
    target: str = "close_price"

    def __call__(self) -> DeepARForecaster:
        return DeepARForecaster(
            self.params,
            self.pred_len,
            self.device,
            self.seed,
            self.network_dir,
            self.on_epoch,
            self.features,
            self.target,
        )
