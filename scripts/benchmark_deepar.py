"""Measure how fast DeepAR trains on this machine, in under a minute, on fake data.

Usage:  python scripts/benchmark_deepar.py [--batches 20]

With the window, network and batch size of configs/default.yaml it times:
- batch preparation (pytorch-forecasting builds each sample in Python), with 0 workers
  and with `models.deepar.num_workers` workers;
- training steps on a ready batch, on the CPU and, when present, on the Mac's GPU (MPS),
  with forest's DeepAR (no sequence packing) and with the library's original one.
An epoch goes at the pace of the slower of the two. Pick the faster device with
`models.deepar.device` (or `--device` in run_model.py), and raise `num_workers` if batch
preparation is the slower part. Nothing is trained: a few steps on random data.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from pytorch_forecasting import DeepAR  # noqa: E402

from forest.config import load_config  # noqa: E402
from forest.models import pf_data, pf_train  # noqa: E402
from forest.models.deepar import DeepARForecaster  # noqa: E402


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


def fake_dataset(model: DeepARForecaster, tickers: int = 100, days: int = 1500):
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2010-01-01", periods=days)
    steps = rng.normal(0, 0.015, (days, tickers))
    adj = pd.DataFrame(20 * np.exp(steps.cumsum(0)), index=dates, columns=range(tickers))
    L, P = model.params.lookback_days, model.pred_len
    features = {  # random values with the shape of the input features of default.yaml
        name: pd.DataFrame(rng.normal(0, 1, adj.shape), index=dates, columns=adj.columns)
        for name in model.params.features
    }
    frame = pf_data.long_frame(adj, L, features)
    rows, first = pf_data.fit_frame(frame, dates, dates[L], dates[-P - 1], L, P)
    return model.dataset(rows, first)


def loader_rate(ds, batch_size: int, workers: int, batches: int) -> float:
    it = iter(pf_train.dataloader(ds, True, batch_size, workers))
    next(it)  # start-up: workers are spawned and import torch
    start = time.perf_counter()
    for _ in range(batches):
        next(it)
    return batches * batch_size / (time.perf_counter() - start)


def train_rate(model: DeepARForecaster, ds, device: str, steps: int, packed: bool) -> float:
    pf_train.seed_all(0)
    net = model.network(ds)
    if packed:  # the library's own DeepAR, same weights
        original = DeepAR(**dict(net.hparams))
        original.load_state_dict(net.state_dict())
        net = original
    net = net.to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=model.params.learning_rate)
    x, y = next(iter(pf_train.dataloader(ds, True, model.params.batch_size, 0)))
    x = net.transfer_batch_to_device(x, torch.device(device), 0)
    y = net.transfer_batch_to_device(y, torch.device(device), 0)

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
    params = cfg.models.deepar
    model = DeepARForecaster(params, cfg.target.max_horizon, features=cfg.features)
    ds = fake_dataset(model)
    print(f"torch {torch.__version__}, {torch.get_num_threads()} thread CPU, {os.cpu_count()} core")
    print(
        f"DeepAR: finestra {params.lookback_days}, {params.num_layers} strati da "
        f"{params.hidden_size}, batch {params.batch_size}"
    )

    loads = {}
    for workers in sorted({0, params.num_workers}):
        loads[workers] = loader_rate(ds, params.batch_size, workers, args.batches)
        print(f"preparazione batch, {workers} worker:      {loads[workers]:10,.0f} campioni/s")
    trains = {}
    for device in devices():
        trains[device] = train_rate(model, ds, device, args.batches, packed=False)
        packed = train_rate(model, ds, device, args.batches, packed=True)
        print(
            f"addestramento su {device:4s}:               {trains[device]:10,.0f} campioni/s "
            f"(DeepAR originale: {packed:,.0f})"
        )

    best = max(trains, key=trains.get)
    pace = min(trains[best], loads[params.num_workers])
    print(
        f"più veloce su {best}; con {params.num_workers} worker servono circa "
        f"{100_000 / pace:.0f} s ogni 100.000 finestre di training, più la validazione"
    )


if __name__ == "__main__":
    main()
