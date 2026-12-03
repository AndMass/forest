"""Training and prediction shared by the pytorch-forecasting models (TFT, DeepAR).

Tuned for the Mac M2 Pro with 16 GB of unified memory (MPS):
- every batch is float32 (MPS has no float64) and the ops MPS lacks fall back to the CPU;
- DataLoader workers are persistent, because macOS starts them with `spawn` and
  restarting them every epoch costs seconds;
- each epoch draws a fixed number of random batches, so an epoch takes the same time
  with the expanding and the rolling window;
- training stops when the validation loss stops improving and the best weights are
  kept in memory (no checkpoint files, no logger).
"""

from __future__ import annotations

import copy
import logging
import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Must be set before torch is imported (also done by forest.device.select_device).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import lightning.pytorch as pl  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from lightning.pytorch.callbacks import Callback, EarlyStopping  # noqa: E402
from pytorch_forecasting import TimeSeriesDataSet  # noqa: E402

# Quiet runs: Lightning prints device banners and tips at every fit and predict.
for _name in ("lightning.pytorch", "lightning.fabric"):
    logging.getLogger(_name).setLevel(logging.WARNING)
warnings.filterwarnings("ignore", message=".*does not have many workers.*")
warnings.filterwarnings("ignore", message=r"Attribute '\w+' is an instance of `nn.Module`")
# Lightning 2.6.6 (the latest) still builds torch's LeafSpec, deprecated since torch 2.15.
# Harmless: drop this line once Lightning stops using it.
warnings.filterwarnings(
    "ignore", message=r"`isinstance\(treespec, LeafSpec\)` is deprecated", category=FutureWarning
)


@dataclass(frozen=True)
class TrainSettings:
    batch_size: int
    max_epochs: int
    patience: int
    batches_per_epoch: int | None  # None = the whole training set at every epoch
    gradient_clip: float
    num_workers: int
    predict_batch_size: int = 4096


def seed_all(seed: int) -> None:
    """Seed python, numpy and torch (also in DataLoader workers). Call before building
    the network, so that its initial weights are reproducible too."""
    pl.seed_everything(seed, workers=True, verbose=False)


def accelerator(device: str) -> str:
    return {"mps": "mps", "cuda": "gpu"}.get(device, "cpu")


def dataloader(ds: TimeSeriesDataSet, train: bool, batch_size: int, num_workers: int):
    """Shuffled batches for training, the dataset order otherwise."""
    extra: dict[str, Any] = {"num_workers": num_workers}
    if num_workers > 0:
        extra["persistent_workers"] = True
    return ds.to_dataloader(train=train, batch_size=batch_size, **extra)


class _EpochLog(Callback):
    """Per-epoch losses and the weights of the best validation epoch, kept in memory."""

    def __init__(self, on_epoch: Callable[[dict], None] | None = None) -> None:
        self.on_epoch = on_epoch
        self.curve: list[dict] = []
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_state: dict | None = None
        self.start = time.perf_counter()

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch + 1
        val_loss = float(metrics["val_loss"]) if "val_loss" in metrics else float("nan")
        train = metrics.get("train_loss_epoch", metrics.get("train_loss"))
        row = {
            "epoch": epoch,
            "train_loss": float(train) if train is not None else float("nan"),
            "val_loss": val_loss,
            "seconds": time.perf_counter() - self.start,
        }
        self.curve.append(row)
        if self.on_epoch is not None:
            self.on_epoch(row)
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch = val_loss, epoch
            self.best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in pl_module.state_dict().items()}
            )


def fit(
    model: pl.LightningModule,
    train_ds: TimeSeriesDataSet,
    val_ds: TimeSeriesDataSet,
    settings: TrainSettings,
    device: str,
    seed: int,
    on_epoch: Callable[[dict], None] | None = None,
) -> dict:
    """Train `model` in place with early stopping on `val_ds` and restore the weights of
    the best validation epoch. Returns the training log (same keys as the LSTM's).
    `on_epoch` receives epoch, train_loss, val_loss and seconds after every epoch."""
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("training and validation need at least one sample each")
    seed_all(seed)
    log = _EpochLog(on_epoch)
    trainer = pl.Trainer(
        accelerator=accelerator(device),
        devices=1,
        max_epochs=settings.max_epochs,
        limit_train_batches=settings.batches_per_epoch or 1.0,
        gradient_clip_val=settings.gradient_clip or None,
        callbacks=[
            EarlyStopping(monitor="val_loss", mode="min", patience=settings.patience),
            log,
        ],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    start = time.perf_counter()
    trainer.fit(
        model,
        dataloader(train_ds, True, settings.batch_size, settings.num_workers),
        dataloader(val_ds, False, settings.predict_batch_size, settings.num_workers),
    )
    if log.best_state is None:
        raise RuntimeError("validation loss was never finite: training diverged")
    model.load_state_dict(log.best_state)
    model.eval()
    if device == "mps":
        torch.mps.empty_cache()  # give the shared memory back before the next fold
    return {
        "device": device,
        "train_samples": int(len(train_ds)),
        "val_samples": int(len(val_ds)),
        "epochs": len(log.curve),
        "best_epoch": log.best_epoch,
        "best_val_loss": log.best_loss,
        "seconds": time.perf_counter() - start,
        "curve": log.curve,
    }


def predict(
    model: pl.LightningModule,
    ds: TimeSeriesDataSet,
    settings: TrainSettings,
    device: str,
    mode: str = "quantiles",
    **kwargs,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Network output for every sample of `ds`, in the original target units.

    Returns (values, index): values has one row per sample, shape (samples, prediction
    length[, outputs]); index has the group id and `time_idx_first_prediction` of each row.
    """
    out = model.predict(
        dataloader(ds, False, settings.predict_batch_size, 0),
        mode=mode,
        return_index=True,
        trainer_kwargs={
            "accelerator": accelerator(device),
            "devices": 1,
            "logger": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
        },
        **kwargs,
    )
    values = out.output
    values = values.cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    return values.astype(np.float64), out.index.reset_index(drop=True)
