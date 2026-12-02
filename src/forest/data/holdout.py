"""Separate and seal the holdout.

After a download, the complete files are moved into `data/holdout/` (sealed) and
`data/raw/` is rewritten with development dates only. The last `gap_days` trading
days before `holdout.start` belong to neither part: they are dropped from the
development data so that no forecast target made in development falls inside the
holdout. Reading the holdout requires the environment variable named by
`holdout.unseal_env` to be "1", which only the final validation (increment 13) sets.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from forest.config import Config
from forest.data.quality import quality_report

SEAL_FILE = "SEALED.json"

# Raw file -> name of its complete copy inside the holdout directory.
FULL_COPIES = {
    "ohlcv.parquet": "ohlcv_full.parquet",
    "benchmark.parquet": "benchmark_full.parquet",
    "universe.csv": "universe.csv",
    "quality.csv": "quality_full.csv",
    "download_report.json": "download_report_full.json",
}


class HoldoutSealedError(PermissionError):
    """Raised when code tries to read holdout data without the explicit unlock."""


class HoldoutLeakError(ValueError):
    """Raised when development data contains dates after the development cutoff."""


@dataclass(frozen=True)
class Split:
    last_dev_date: pd.Timestamp
    gap_dates: tuple[pd.Timestamp, ...]
    first_holdout_date: pd.Timestamp | None


def compute_split(calendar: pd.DatetimeIndex, holdout_start: date, gap_days: int) -> Split:
    """Find the last development date given the exchange calendar."""
    cal = pd.DatetimeIndex(calendar).normalize().unique().sort_values()
    start = pd.Timestamp(holdout_start)
    before = cal[cal < start]
    if len(before) <= gap_days:
        raise ValueError("not enough trading days before the holdout start")
    gap = tuple(before[len(before) - gap_days :]) if gap_days else ()
    last_dev = before[len(before) - gap_days - 1]
    after = cal[cal >= start]
    return Split(
        last_dev_date=last_dev,
        gap_dates=gap,
        first_holdout_date=after[0] if len(after) else None,
    )


def read_seal(holdout_dir: Path) -> dict | None:
    path = holdout_dir / SEAL_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def last_dev_date(holdout_dir: Path) -> pd.Timestamp:
    seal = read_seal(holdout_dir)
    if seal is None:
        raise FileNotFoundError(f"no {SEAL_FILE} in {holdout_dir}: run the sealing step first")
    return pd.Timestamp(seal["last_dev_date"])


def assert_development_only(df: pd.DataFrame, cutoff: pd.Timestamp) -> None:
    """Fail loudly if a development table reaches past the cutoff."""
    if len(df) and pd.Timestamp(df["date"].max()) > cutoff:
        raise HoldoutLeakError(
            f"development data reaches {pd.Timestamp(df['date'].max()).date()}, "
            f"after the cutoff {cutoff.date()}"
        )


def seal_holdout(cfg: Config, raw_dir: Path, holdout_dir: Path) -> dict:
    """Move the complete download into `holdout_dir` and keep development dates in `raw_dir`.

    Idempotent: if `raw_dir` already holds development dates only and a seal exists,
    nothing changes. Only a fresh download (raw data reaching the holdout start)
    replaces the sealed copy.
    """
    ohlcv = pd.read_parquet(raw_dir / "ohlcv.parquet")
    benchmark = pd.read_parquet(raw_dir / "benchmark.parquet")
    newest = max(pd.Timestamp(ohlcv["date"].max()), pd.Timestamp(benchmark["date"].max()))
    existing = read_seal(holdout_dir)

    # Only a fresh download reaches into the holdout. Anything else must already be
    # sealed: its cutoff comes from the seal, never from the (trimmed) raw calendar,
    # and the sealed copy is never overwritten with development-only files.
    if newest < pd.Timestamp(cfg.holdout.start):
        if existing is None:
            raise ValueError(
                "raw data ends before the holdout start and no sealed copy exists: "
                "download the data again before sealing"
            )
        cutoff = pd.Timestamp(existing["last_dev_date"])
        if newest > cutoff:
            raise HoldoutLeakError(
                f"raw data reaches {newest.date()}, after the sealed cutoff {cutoff.date()}: "
                "download the data again"
            )
        return existing

    calendar = pd.DatetimeIndex(benchmark["date"] if len(benchmark) else ohlcv["date"])
    split = compute_split(calendar, cfg.holdout.start, cfg.holdout.gap_days)
    cutoff = split.last_dev_date

    holdout_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for raw_name, full_name in FULL_COPIES.items():
        src = raw_dir / raw_name
        if src.exists():
            shutil.copy2(src, holdout_dir / full_name)
            copied.append(full_name)

    dev_ohlcv = ohlcv[ohlcv["date"] <= cutoff].reset_index(drop=True)
    dev_bench = benchmark[benchmark["date"] <= cutoff].reset_index(drop=True)
    dev_ohlcv.to_parquet(raw_dir / "ohlcv.parquet", index=False)
    dev_bench.to_parquet(raw_dir / "benchmark.parquet", index=False)
    dev_quality = quality_report(dev_ohlcv, pd.DatetimeIndex(dev_bench["date"]))
    dev_quality.to_csv(raw_dir / "quality.csv", index=False)

    report_path = raw_dir / "download_report.json"
    full_report = {}
    if report_path.exists():
        full_report = json.loads(report_path.read_text(encoding="utf-8"))
    dev_report = {
        k: full_report[k]
        for k in ("downloaded_at", "market", "start", "universe_size", "with_data", "missing")
        if k in full_report
    }
    dev_report.update(
        {
            "scope": "development only; the complete download is sealed in data/holdout/",
            "last_dev_date": str(cutoff.date()),
            "rows": int(len(dev_ohlcv)),
            "tickers": int(dev_ohlcv["ticker"].nunique()),
            "first_date": (
                str(pd.Timestamp(dev_ohlcv["date"].min()).date()) if len(dev_ohlcv) else None
            ),
        }
    )
    report_path.write_text(json.dumps(dev_report, indent=2, ensure_ascii=False), encoding="utf-8")

    seal = {
        "sealed_at": datetime.now().isoformat(timespec="seconds"),
        "holdout_start": cfg.holdout.start.isoformat(),
        "gap_days": cfg.holdout.gap_days,
        "last_dev_date": str(cutoff.date()),
        "gap_dates": [str(d.date()) for d in split.gap_dates],
        "first_holdout_date": (
            str(split.first_holdout_date.date()) if split.first_holdout_date is not None else None
        ),
        "files": copied,
        "unseal_env": cfg.holdout.unseal_env,
    }
    (holdout_dir / SEAL_FILE).write_text(json.dumps(seal, indent=2), encoding="utf-8")
    return seal


def load_holdout(cfg: Config, holdout_dir: Path, name: str = "ohlcv_full.parquet") -> pd.DataFrame:
    """Read a sealed file. Only the final validation may call this, with the unlock set."""
    if os.environ.get(cfg.holdout.unseal_env) != "1":
        raise HoldoutSealedError(
            f"the holdout is sealed: set {cfg.holdout.unseal_env}=1 only for the final "
            "validation approved by the user"
        )
    return pd.read_parquet(holdout_dir / name)
