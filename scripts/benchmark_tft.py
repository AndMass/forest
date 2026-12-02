"""Measure how fast the TFT trains on this machine, in under a minute, on fake data.

Usage:  python scripts/benchmark_tft.py [--batches 20]

With the window, network and batch size of configs/default.yaml it times:
- batch preparation (pytorch-forecasting builds each sample in Python), with 0 workers
  and with `models.tft.num_workers` workers;
- training steps on a ready batch, on the CPU and, when present, on the Mac's GPU (MPS).
An epoch goes at the pace of the slower of the two. Pick the faster device with
`models.tft.device` (or `--device` in run_model.py), and raise `num_workers` if batch
preparation is the slower part.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from forest.config import load_config  # noqa: E402
from forest.models import pf_data, pf_train  # noqa: E402
from forest.models.tft import TFTForecaster  # noqa: E402


def devices() -> list[str]:
    out = ["cpu"]
    if torch.backends.mps.is_available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


def sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def fake_dataset(model: TFTForecaster, tickers: int = 100, days: int = 1500):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2010-01-01", periods=days)
    steps = rng.normal(0, 0.015, (days, tickers))
    adj = pd.DataFrame(20 * np.exp(steps.cumsum(0)), index=dates, columns=range(tickers))
    L, P = model.params.lookback_days, model.pred_len
    frame = pf_data.long_frame(adj, L)
    rows, first = pf_data.fit_frame(frame, dates, dates[L], dates[-P - 1], L, P)
    return model.dataset(rows, first)


def loader_rate(ds, batch_size: int, workers: int, batches: int) -> float:
    it = iter(pf_train.dataloader(ds, True, batch_size, workers))
    next(it)  # start-up: workers are spawned and import torch
    start = time.perf_counter()
    for _ in range(batches):
        next(it)
    return batches * batch_size / (time.perf_counter() - start)


def train_rate(model: TFTForecaster, ds, device: str, steps: int) -> float:
    pf_train.seed_all(0)
    net = model.network(ds).to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=model.params.learning_rate)
    x, y = next(iter(pf_train.dataloader(ds, True, model.params.batch_size, 0)))
    x = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in x.items()}
    y = tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in y)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = net.loss(net(x)["prediction"], y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), model.params.gradient_clip or 1e9)
        optimizer.step()

    for _ in range(3):  # warm-up: the first steps compile kernels
        step()
    sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        step()
    sync(device)
    return steps * model.params.batch_size / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config()
    params = cfg.models.tft
    model = TFTForecaster(params, cfg.target.max_horizon)
    ds = fake_dataset(model)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} thread CPU, {os.cpu_count()} core")
    print(
        f"TFT: finestra {params.lookback_days}, dimensione {params.hidden_size}, "
        f"batch {params.batch_size}, {params.batches_per_epoch} batch per epoca"
    )

    loads = {}
    for workers in sorted({0, params.num_workers}):
        loads[workers] = loader_rate(ds, params.batch_size, workers, args.batches)
        print(f"preparazione batch, {workers} worker: {loads[workers]:10,.0f} campioni/s")
    trains = {}
    for device in devices():
        trains[device] = train_rate(model, ds, device, args.batches)
        print(f"addestramento su {device:4s}:          {trains[device]:10,.0f} campioni/s")

    best = max(trains, key=trains.get)
    pace = min(trains[best], loads[params.num_workers])
    per_epoch = (params.batches_per_epoch or 1) * params.batch_size / pace
    print(
        f"più veloce su {best}; con {params.num_workers} worker un'epoca di training "
        f"richiede circa {per_epoch:.0f} s, più la validazione"
    )


if __name__ == "__main__":
    main()
