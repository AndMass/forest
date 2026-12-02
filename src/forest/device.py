"""Pick the torch device: Apple Silicon (MPS) first, then CUDA, then CPU."""

from __future__ import annotations

import os

VALID = {"auto", "mps", "cuda", "cpu"}


def select_device(preference: str = "auto") -> str:
    """Return the device name to use. torch is imported lazily (`models` dependency group)."""
    if preference not in VALID:
        raise ValueError(f"device must be one of {sorted(VALID)}, got {preference!r}")
    if preference == "cpu":
        return "cpu"

    # Some ops used by pytorch-forecasting are not implemented on MPS yet: fall back to CPU
    # for those ops instead of crashing. Must be set before torch is imported.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import torch
    except ImportError:
        if preference != "auto":
            raise
        return "cpu"

    mps_ok = torch.backends.mps.is_available()
    cuda_ok = torch.cuda.is_available()
    if preference == "mps":
        if not mps_ok:
            raise RuntimeError("MPS requested but not available on this machine")
        return "mps"
    if preference == "cuda":
        if not cuda_ok:
            raise RuntimeError("CUDA requested but not available on this machine")
        return "cuda"
    if mps_ok:
        return "mps"
    if cuda_ok:
        return "cuda"
    return "cpu"
