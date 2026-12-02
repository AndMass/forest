"""Check that the environment is ready: config valid, libraries importable, device found.

Usage:  python scripts/check_env.py
"""

from __future__ import annotations

import importlib
import platform
import sys

from forest.config import load_config
from forest.device import select_device

LIBRARIES = [
    "numpy",
    "pandas",
    "pyarrow",
    "yfinance",
    "torch",
    "lightning",
    "pytorch_forecasting",
    "neuralprophet",
    "sklearn",
]


def main() -> int:
    print(f"Python {platform.python_version()} su {platform.platform()}")
    cfg = load_config()
    print(
        f"Configurazione valida: holdout dal {cfg.holdout.start}, "
        f"orizzonti {list(cfg.target.horizons_days)} giorni"
    )

    missing = []
    for name in LIBRARIES:
        try:
            mod = importlib.import_module(name)
            print(f"  ok  {name} {getattr(mod, '__version__', '?')}")
        except Exception as exc:  # noqa: BLE001 - report every failure, not only ImportError
            missing.append(name)
            print(f"  --  {name}: {type(exc).__name__}: {exc}")

    print(f"Device: {select_device(cfg.compute.device)}")
    if missing:
        print(f"Mancano {len(missing)} librerie: installa con  pip install -e '.[models,dev]'")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
