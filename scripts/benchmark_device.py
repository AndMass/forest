"""Measure how fast the recurrent networks train on each device of this machine.

Usage:  python scripts/benchmark_device.py [--cells lstm gru] [--steps 30]
Times a few training steps on fake data, with the batch size, window and network size
of configs/default.yaml, on the CPU and, when present, on the Mac's GPU (MPS) or CUDA.
Small recurrent networks are not always faster on the GPU: use the faster device in
`models.<cell>.device` (or `compute.device`). Takes a few seconds per device.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch  # noqa: E402

from forest.config import load_config  # noqa: E402
from forest.models.recurrent import LOSSES, RecurrentNet  # noqa: E402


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


def samples_per_second(cell: str, params, device: str, steps: int) -> float:
    torch.manual_seed(0)
    net = RecurrentNet(cell, params.hidden_size, params.num_layers, params.dropout).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=params.learning_rate)
    loss_fn = LOSSES[params.loss]()
    x = torch.randn(params.batch_size, params.lookback_days, device=device)
    y = torch.randn(params.batch_size, device=device)

    def step() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss_fn(net(x), y).backward()
        optimizer.step()

    for _ in range(3):  # warm-up: the first steps compile kernels
        step()
    sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        step()
    sync(device)
    return steps * params.batch_size / (time.perf_counter() - start)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=["lstm"])
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    cfg = load_config()
    print(f"torch {torch.__version__}, {torch.get_num_threads()} thread CPU")
    for cell in args.cells:
        params = getattr(cfg.models, cell)
        speeds = {d: samples_per_second(cell, params, d, args.steps) for d in devices()}
        for d, v in speeds.items():
            print(f"{cell:5s} {d:5s} {v:10,.0f} campioni/s")
        best = max(speeds, key=speeds.get)
        print(f"{cell}: più veloce su {best}")


if __name__ == "__main__":
    main()
