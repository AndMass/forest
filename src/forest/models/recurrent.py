"""Global recurrent forecaster (LSTM in increment 5), trained on all stocks together.

One network per fold and horizon. It reads the last `lookback_days` log returns
of a stock and predicts the log return to the close `horizon` days later, from today's
close or, with the from_open target (increment 36), from tomorrow's open; the
predicted price is today's adjusted close times exp(predicted return), like the target in
forest.backtest.panel.future_price. The validation year only decides when to stop
training (early stopping).

With `joint_horizons` (increment 21) one network per fold has an output for each of the
horizons, trained together; with `network_dir` it is saved there and reused by the other
horizons, like the TFT and DeepAR networks.

With `features` (increment 29) every day of the window also carries the input features
(forest.features), one channel each, after the returns. With `input_scale: window` the
returns of each window and its target are divided by the deviation of those returns, as in
DeepAR, and the log of that deviation is a last channel; the prediction is scaled back.

With `split_return` (increment 39) the daily return is replaced by its two parts, the
overnight gap (yesterday's close to today's open) and the intraday return (today's open to
close), as computed by forest.features: two channels whose sum is the daily return.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from forest.backtest.folds import Fold
from forest.backtest.forecasters import fold_key
from forest.backtest.panel import Panel
from forest.config import FeaturesConfig, RecurrentConfig
from forest.features import feature
from forest.models.sequences import (
    Scaler,
    gather_windows,
    log_returns,
    log_targets,
    sample_positions,
)

CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}
LOSSES = {"huber": nn.HuberLoss, "mse": nn.MSELoss}


class RecurrentNet(nn.Module):
    """Readout "last": the head reads the state of the last day. "attention" (increment 20):
    a linear layer scores the state of every day, the scores become weights summing to 1
    over the window, and the head reads the state of the last day next to the weighted mean
    of the states. The head is linear, or with `head_hidden` units (increment 22) a hidden
    ReLU layer followed by dropout and the output layer. With `residual` (increment 23) the
    layers after the first are separate: each adds its input to its output and normalizes
    the sum (LayerNorm); the first layer reads one number a day and stays as it is. With
    `bidirectional` (increment 24) every layer also reads the window backwards: the state of
    a day holds both directions, and the last state is the forward state of the last day next
    to the backward state of the first day, the two complete readings of the window. The
    first layer reads `input_size` numbers a day: the return (or its two parts, gap and
    intraday), then the input features."""

    def __init__(
        self,
        cell: str,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        readout: str = "last",
        outputs: int = 1,
        head_hidden: int = 0,
        residual: bool = False,
        bidirectional: bool = False,
        input_size: int = 1,
    ):
        super().__init__()
        layers = 1 if residual else num_layers
        self.rnn = CELLS[cell](
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        extra = num_layers - layers
        self.layers = nn.ModuleList(
            CELLS[cell](hidden_size, hidden_size, batch_first=True) for _ in range(extra)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(hidden_size) for _ in range(extra))
        self.dropout = nn.Dropout(dropout)
        attention = readout == "attention"
        states = hidden_size * (2 if bidirectional else 1)
        width = states * (2 if attention else 1)
        if head_hidden:
            self.head = nn.Sequential(
                nn.Linear(width, head_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(head_hidden, outputs),
            )
        else:
            self.head = nn.Linear(width, outputs)
        self.score = nn.Linear(states, 1) if attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, lookback, channels)
        out, _ = self.rnn(x)  # (batch, lookback, hidden), 2 x hidden if bidirectional
        for layer, norm in zip(self.layers, self.norms, strict=True):
            out = norm(out + layer(self.dropout(out))[0])
        last = out[:, -1]
        if self.rnn.bidirectional:  # the backward reading ends on the first day
            h = self.rnn.hidden_size
            last = torch.cat([out[:, -1, :h], out[:, 0, h:]], dim=-1)
        if self.score is None:
            state = last
        else:
            weights = torch.softmax(self.score(out), dim=1)  # (batch, lookback, 1)
            state = torch.cat([last, (weights * out).sum(dim=1)], dim=-1)
        return self.head(state).squeeze(-1)  # (batch,) with one output, else (batch, outputs)


class RecurrentForecaster:
    """Training is written for the Mac's GPU (MPS) as well as for the CPU: the samples of a
    fold are copied to the device once, batches are cut there, and the loss is read back
    only once per epoch. On MPS the loop still waits for the GPU after every batch: a batch
    gives its memory back only once the GPU has run it, and an epoch queued all at once
    takes about 0.25 GB per batch, more than the Mac's 16 GB."""

    def __init__(
        self,
        params: RecurrentConfig,
        cell: str = "lstm",
        device: str = "cpu",
        seed: int = 42,
        on_epoch: Callable[[dict], None] | None = None,
        horizons: Sequence[int] = (),
        network_dir: Path | None = None,
        features: FeaturesConfig | None = None,
        target: str = "close_price",
    ):
        if params.joint_horizons and not horizons:
            raise ValueError(f"{cell}: joint_horizons needs the horizons to predict")
        if params.features and features is None:
            raise ValueError(f"{cell}: input features need the features settings")
        self.name = cell
        self.params = params
        self.cell = cell
        self.device = torch.device(device)
        self.seed = seed
        self.on_epoch = on_epoch
        self.horizons = tuple(horizons)
        self.network_dir = network_dir
        self.features = features
        self.target = target  # target.kind: the return the network learns
        self.net: RecurrentNet | None = None
        self.outputs: tuple[int, ...] = ()  # the horizon of each output of the network
        self.scalers: list[Scaler] = []  # one per output: the targets are scaled separately
        self.training_log: dict = {}

    # -- inputs ---------------------------------------------------------------------------
    def _channels(self, history: Panel) -> list[np.ndarray]:
        """The daily returns, or with split_return the gap and the intraday return, then each
        input feature: dates x tickers."""
        if self.params.split_return:
            parts = ("gap", "intraday")  # their formulas do not read the feature settings
            returns = [feature(history, name, self.features).to_numpy(float) for name in parts]
        else:
            returns = [log_returns(history.adj_close)]
        values = [feature(history, name, self.features) for name in self.params.features]
        return [*returns, *(v.to_numpy(float) for v in values)]

    def _input_size(self) -> int:
        p = self.params
        return 1 + p.split_return + len(p.features) + (p.input_scale == "window")

    def _windows(self, channels: list[np.ndarray], mask: np.ndarray, targets=None):
        """Windows (samples, lookback, channels) of the samples dated where `mask` is True whose
        channels are all known (and targets, if given), with their rows, columns and scale.
        The scale is 1 with input_scale global. With window it is the deviation of the
        sample's own returns, which divides them, and its log is a last channel; windows whose
        returns never move have no scale and are left out."""
        lookback = self.params.lookback_days
        rows, cols = sample_positions(sum(channels), targets, mask, lookback)
        x = np.stack([gather_windows(c, rows, cols, lookback) for c in channels], axis=-1)
        if self.params.input_scale == "global":
            return x, rows, cols, np.ones(len(x), np.float32)
        scale = x[..., 0].std(axis=1)
        keep = scale > 0
        x, rows, cols, scale = x[keep], rows[keep], cols[keep], scale[keep]
        x[..., 0] /= scale[:, None]
        log_scale = np.repeat(np.log(scale)[:, None, None], lookback, axis=1)
        return np.concatenate([x, log_scale], axis=-1), rows, cols, scale

    # -- training -------------------------------------------------------------------------
    def _samples(
        self,
        history: Panel,
        channels: list[np.ndarray],
        first: pd.Timestamp,
        last: pd.Timestamp,
        horizons: Sequence[int],
    ):
        """Input windows and targets (samples, horizons) of the samples with every target;
        with input_scale window the targets are divided by the scale of their window."""
        targets = [log_targets(history, h, self.target) for h in horizons]
        dates = history.dates
        mask = np.asarray((dates >= first) & (dates <= last))
        known = sum(targets)  # finite only where every target is
        x, rows, cols, scale = self._windows(channels, mask, known)
        return x, np.stack([t[rows, cols] for t in targets], axis=1) / scale[:, None]

    def _to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    def _targets(self, y: np.ndarray) -> torch.Tensor:
        z = np.stack([s.targets(y[:, k]) for k, s in enumerate(self.scalers)], axis=1)
        return self._to_device(z).squeeze(-1)  # same shape as the network output

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        p = self.params
        self.outputs = self.horizons if p.joint_horizons else (horizon,)
        saved = None
        if p.joint_horizons and self.network_dir is not None:
            saved = self.network_dir / f"{fold_key(fold)}.pt"
            if saved.exists():
                self._load(saved)
                return
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        channels = self._channels(history)
        x_train, y_train = self._samples(
            history, channels, fold.train_start, fold.train_end, self.outputs
        )
        x_val, y_val = self._samples(history, channels, fold.val_start, fold.val_end, self.outputs)
        del channels
        if len(x_train) == 0:
            raise ValueError(f"{self.name}: no training samples for {fold.test_year}")
        self.scalers = [Scaler.fit(x_train, y_train[:, k]) for k in range(len(self.outputs))]
        xt = self._to_device(self.scalers[0].inputs(x_train))
        yt = self._targets(y_train)
        xv = self._to_device(self.scalers[0].inputs(x_val))
        yv = self._targets(y_val)
        del x_train, y_train, x_val, y_val

        net = RecurrentNet(
            self.cell,
            p.hidden_size,
            p.num_layers,
            p.dropout,
            p.readout,
            len(self.outputs),
            p.head_hidden,
            p.residual,
            p.bidirectional,
            self._input_size(),
        )
        net = net.to(self.device)
        optimizer = torch.optim.Adam(net.parameters(), lr=p.learning_rate)
        loss_fn = LOSSES[p.loss]()
        best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
        epochs = []
        start = time.perf_counter()
        for epoch in range(1, p.max_epochs + 1):
            net.train()
            order = self._to_device(rng.permutation(len(xt)))
            total = torch.zeros((), device=self.device)
            for i in range(0, len(order), p.batch_size):
                idx = order[i : i + p.batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(xt[idx]), yt[idx])
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)
                if self.device.type == "mps":
                    torch.mps.synchronize()  # see the class docstring: keeps memory flat
            train_loss = float(total) / len(xt)  # loss read back once per epoch
            val_loss = self._loss(net, xv, yv, loss_fn) if len(xv) else train_loss
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "seconds": time.perf_counter() - start,
            }
            epochs.append(row)
            if self.on_epoch is not None:
                self.on_epoch({"test_year": fold.test_year, **row})
            if val_loss < best_loss:
                best_loss, best_epoch, stale = val_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
                if stale >= p.patience:
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net = net
        self.training_log = {
            "device": self.device.type,
            "train_samples": int(len(xt)),
            "val_samples": int(len(xv)),
            "epochs": len(epochs),
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "seconds": time.perf_counter() - start,
            "curve": epochs,
        }
        del xt, yt, xv, yv
        if self.device.type == "mps":
            torch.mps.empty_cache()  # give the shared memory back before the next fold
        if saved is not None:
            self._save(saved)

    def _save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        state = {k: v.cpu() for k, v in self.net.state_dict().items()}
        scalers = [asdict(s) for s in self.scalers]
        torch.save({"state": state, "scalers": scalers, "log": self.training_log}, tmp)
        tmp.replace(path)  # last: a network file on disk is always complete

    def _load(self, path: Path) -> None:
        """The network of the fold, trained for another horizon with the same settings: the
        folder is under the cache of the settings (scripts/run_model.py)."""
        p = self.params
        blob = torch.load(path, map_location="cpu")
        net = RecurrentNet(
            self.cell,
            p.hidden_size,
            p.num_layers,
            p.dropout,
            p.readout,
            len(self.outputs),
            p.head_hidden,
            p.residual,
            p.bidirectional,
            self._input_size(),
        )
        net.load_state_dict(blob["state"])
        self.net = net.to(self.device).eval()
        self.scalers = [Scaler(**s) for s in blob["scalers"]]
        self.training_log = {**blob["log"], "seconds": 0.0, "reused_network": True}

    def _forward(self, net: RecurrentNet, x: torch.Tensor) -> torch.Tensor:
        """Outputs on the device without gradients, in batches of the training size: larger
        ones ran out of MPS memory with 120 days, 128 units and 3 layers."""
        out = []
        batch = self.params.batch_size
        with torch.inference_mode():
            for i in range(0, len(x), batch):
                out.append(net(x[i : i + batch]))
                if self.device.type == "mps":
                    torch.mps.synchronize()  # one block in flight at a time, as in training
        return torch.cat(out) if out else torch.empty(0, device=self.device)

    def _loss(self, net, x, y, loss_fn) -> float:
        net.eval()
        with torch.inference_mode():
            return float(loss_fn(self._forward(net, x), y))

    # -- prediction -----------------------------------------------------------------------
    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if self.net is None:
            raise RuntimeError(f"{self.name}: call fit before predict")
        k = self.outputs.index(horizon) if self.params.joint_horizons else 0
        adj = history.adj_close
        mask = np.asarray(adj.index.isin(dates))
        x, rows, cols, scale = self._windows(self._channels(history), mask)
        z = self._forward(self.net, self._to_device(self.scalers[0].inputs(x))).cpu().numpy()
        z = z.reshape(-1, len(self.outputs))[:, k]
        log_ret = self.scalers[k].to_log_return(z.astype(np.float64)) * scale
        out = np.full(adj.shape, np.nan)
        out[rows, cols] = adj.to_numpy(float)[rows, cols] * np.exp(log_ret)
        pred = pd.DataFrame(out, index=adj.index, columns=adj.columns)
        return pred.reindex(dates)


@dataclass
class RecurrentFactory:
    """Builds a new RecurrentForecaster for each fold. With joint_horizons, set `network_dir`
    to share the network of a fold between the horizons and across interrupted runs."""

    params: RecurrentConfig
    cell: str
    horizons: Sequence[int]
    device: str = "cpu"
    seed: int = 42
    on_epoch: Callable[[dict], None] | None = None
    network_dir: Path | None = None
    features: FeaturesConfig | None = None
    target: str = "close_price"

    def __call__(self) -> RecurrentForecaster:
        return RecurrentForecaster(
            self.params,
            self.cell,
            self.device,
            self.seed,
            self.on_epoch,
            self.horizons,
            self.network_dir,
            self.features,
            self.target,
        )
