"""Filesystem layout of the project.

Data and results live outside version control (see .gitignore). The holdout gets
its own directory so that training code can be checked to never read it.
"""

from __future__ import annotations

import os
from pathlib import Path


def _find_root() -> Path:
    env = os.environ.get("FOREST_ROOT")
    if env:
        return Path(env).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()


ROOT = _find_root()
CONFIG_DIR = ROOT / "configs"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"  # OHLCV as downloaded
PROCESSED_DIR = DATA_DIR / "processed"  # cleaned data available for development
HOLDOUT_DIR = DATA_DIR / "holdout"  # sealed: read only in the final validation
ARTIFACTS_DIR = ROOT / "artifacts"  # trained models, backtest results, reports


def renamed(old: Path, new: Path) -> Path:
    """`new`, after moving `old` there if only `old` exists: a file saved before results
    carried the model name keeps being used, and nothing is computed again."""
    if old.exists() and not new.exists():
        old.rename(new)
    return new
