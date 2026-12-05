"""Measure how fast the recurrent networks train on each device of this machine.

Usage:  python scripts/benchmark_device.py [--cells lstm gru] [--steps 30]
Times a few training steps on fake data, with the batch size, window and network size
of configs/default.yaml, on the CPU and, when present, on the Mac's GPU (MPS) or CUDA.
Small recurrent networks are not always faster on the GPU: use the faster device in
`models.<cell>.device` (or `compute.device`). Takes a few seconds per device.

It also checks that each device computes the same outputs and gradients as the CPU:
PyTorch has a dedicated MPS kernel for the LSTM but not for the GRU, which runs on MPS
as many small step-by-step operations. A device that disagrees is never suggested.
"""

from __future__ import annotations

import argparse
import copy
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
    x = torch.randn(params.batch_size, params.lookback_days, 1, device=device)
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


TOLERANCE = 1e-3  # largest accepted relative gap from the CPU


def _relative_gap(reference: torch.Tensor, other: torch.Tensor) -> float:
    scale = reference.abs().max().clamp_min(1e-12)
    return float((reference - other.cpu()).abs().max() / scale)


def gap_from_cpu(cell: str, params, device: str) -> float:
    """Largest relative gap between `device` and the CPU on the outputs and gradients of
    the same network (without dropout, so both are deterministic) on the same batch."""
    torch.manual_seed(0)
    ref = RecurrentNet(cell, params.hidden_size, params.num_layers, 0.0)
    other = copy.deepcopy(ref).to(device)
    x = torch.randn(256, params.lookback_days, 1)
    y = torch.randn(256)
    loss_fn = LOSSES[params.loss]()
    outputs = []
    for net, dev in ((ref, "cpu"), (other, device)):
        out = net(x.to(dev))
        loss_fn(out, y.to(dev)).backward()
        outputs.append(out.detach())
    gaps = [_relative_gap(outputs[0], outputs[1])]
    pairs = zip(ref.parameters(), other.parameters(), strict=True)
    gaps += [_relative_gap(a.grad, b.grad) for a, b in pairs]
    return max(gaps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", nargs="+", default=["lstm", "gru"])
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    cfg = load_config()
    print(f"torch {torch.__version__}, {torch.get_num_threads()} thread CPU")
    for cell in args.cells:
        params = getattr(cfg.models, cell)
        speeds, gaps = {}, {}
        for d in devices():
            speeds[d] = samples_per_second(cell, params, d, args.steps)
            gaps[d] = 0.0 if d == "cpu" else gap_from_cpu(cell, params, d)
            warn = "" if gaps[d] <= TOLERANCE else "  ATTENZIONE: risultati diversi dalla CPU"
            print(
                f"{cell:5s} {d:5s} {speeds[d]:10,.0f} campioni/s, "
                f"{100_000 / speeds[d]:5.1f} s per epoca da 100.000 campioni, "
                f"scarto dalla CPU {gaps[d]:.0e}{warn}"
            )
        best = max((d for d in speeds if gaps[d] <= TOLERANCE), key=speeds.get)
        print(f"{cell}: più veloce su {best} -> configs/default.yaml, models.{cell}.device: {best}")


if __name__ == "__main__":
    main()
