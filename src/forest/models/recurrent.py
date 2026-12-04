"""Global recurrent forecaster (LSTM in increment 5), trained on all stocks together.

One network per fold and horizon. It reads the last `lookback_days` log returns
of a stock and predicts the log return to the close `horizon` days later; the
predicted price is today's adjusted close times exp(predicted return). The
validation year only decides when to stop training (early stopping).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from forest.backtest.folds import Fold
from forest.backtest.panel import Panel
from forest.config import RecurrentConfig
from forest.models.sequences import (
    Scaler,
    gather_windows,
    log_returns,
    log_targets,
    sample_positions,
)

CELLS = {"lstm": nn.LSTM, "gru": nn.GRU}
LOSSES = {"huber": nn.HuberLoss, "mse": nn.MSELoss}
PREDICT_BATCH = 8192


class RecurrentNet(nn.Module):
    """Readout "last": the head reads the state of the last day. "attention" (increment 20):
    a linear layer scores the state of every day, the scores become weights summing to 1
    over the window, and the head reads the state of the last day next to the weighted mean
    of the states."""

    def __init__(
        self, cell: str, hidden_size: int, num_layers: int, dropout: float, readout: str = "last"
    ):
        super().__init__()
        self.rnn = CELLS[cell](
            input_size=1,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        attention = readout == "attention"
        self.head = nn.Linear(hidden_size * (2 if attention else 1), 1)
        self.score = nn.Linear(hidden_size, 1) if attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (batch, lookback)
        out, _ = self.rnn(x.unsqueeze(-1))  # (batch, lookback, hidden)
        if self.score is None:
            state = out[:, -1]
        else:
            weights = torch.softmax(self.score(out), dim=1)  # (batch, lookback, 1)
            state = torch.cat([out[:, -1], (weights * out).sum(dim=1)], dim=-1)
        return self.head(state).squeeze(-1)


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
    ):
        self.name = cell
        self.params = params
        self.cell = cell
        self.device = torch.device(device)
        self.seed = seed
        self.on_epoch = on_epoch
        self.net: RecurrentNet | None = None
        self.scaler: Scaler | None = None
        self.training_log: dict = {}

    # -- training -------------------------------------------------------------------------
    def _samples(self, history: Panel, first: pd.Timestamp, last: pd.Timestamp, horizon: int):
        returns = log_returns(history.adj_close)
        targets = log_targets(history.adj_close, horizon)
        dates = history.dates
        mask = np.asarray((dates >= first) & (dates <= last))
        rows, cols = sample_positions(returns, targets, mask, self.params.lookback_days)
        x = gather_windows(returns, rows, cols, self.params.lookback_days)
        return x, targets[rows, cols]

    def _to_device(self, array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(array).to(self.device)

    def fit(self, history: Panel, fold: Fold, horizon: int) -> None:
        p = self.params
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        x_train, y_train = self._samples(history, fold.train_start, fold.train_end, horizon)
        x_val, y_val = self._samples(history, fold.val_start, fold.val_end, horizon)
        if len(x_train) == 0:
            raise ValueError(f"{self.name}: no training samples for {fold.test_year}")
        self.scaler = Scaler.fit(x_train, y_train)
        xt = self._to_device(self.scaler.inputs(x_train))
        yt = self._to_device(self.scaler.targets(y_train))
        xv = self._to_device(self.scaler.inputs(x_val))
        yv = self._to_device(self.scaler.targets(y_val))
        del x_train, y_train, x_val, y_val

        net = RecurrentNet(self.cell, p.hidden_size, p.num_layers, p.dropout, p.readout)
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

    def _forward(self, net: RecurrentNet, x: torch.Tensor) -> torch.Tensor:
        """Outputs on the device, in batches, without gradients."""
        out = []
        with torch.inference_mode():
            for i in range(0, len(x), PREDICT_BATCH):
                out.append(net(x[i : i + PREDICT_BATCH]))
                if self.device.type == "mps":
                    torch.mps.synchronize()  # one block in flight at a time, as in training
        return torch.cat(out) if out else torch.empty(0, device=self.device)

    def _loss(self, net, x, y, loss_fn) -> float:
        net.eval()
        with torch.inference_mode():
            return float(loss_fn(self._forward(net, x), y))

    # -- prediction -----------------------------------------------------------------------
    def predict(self, history: Panel, dates: pd.DatetimeIndex, horizon: int) -> pd.DataFrame:
        if self.net is None or self.scaler is None:
            raise RuntimeError(f"{self.name}: call fit before predict")
        adj = history.adj_close
        returns = log_returns(adj)
        mask = np.asarray(adj.index.isin(dates))
        rows, cols = sample_positions(returns, None, mask, self.params.lookback_days)
        x = gather_windows(returns, rows, cols, self.params.lookback_days)
        z = self._forward(self.net, self._to_device(self.scaler.inputs(x))).cpu().numpy()
        log_ret = self.scaler.to_log_return(z.astype(np.float64))
        out = np.full(adj.shape, np.nan)
        out[rows, cols] = adj.to_numpy(float)[rows, cols] * np.exp(log_ret)
        pred = pd.DataFrame(out, index=adj.index, columns=adj.columns)
        return pred.reindex(dates)
