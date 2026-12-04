"""Seal the holdout, then clean development data and write the cleaning reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from forest.config import Config
from forest.data.cleaning import CleaningReport, clean_development
from forest.data.holdout import assert_development_only, last_dev_date, seal_holdout

DEV_FILE = "dev.parquet"
DEV_BENCHMARK_FILE = "benchmark.parquet"
DEV_ETF_FILE = "etf.parquet"


def run_prepare(
    cfg: Config, raw_dir: Path, holdout_dir: Path, processed_dir: Path, reports_dir: Path
) -> dict:
    seal = seal_holdout(cfg, raw_dir, holdout_dir)
    cutoff = pd.Timestamp(seal["last_dev_date"])

    ohlcv = pd.read_parquet(raw_dir / "ohlcv.parquet")
    benchmark = pd.read_parquet(raw_dir / "benchmark.parquet")
    assert_development_only(ohlcv, cutoff)
    assert_development_only(benchmark, cutoff)

    clean, report = clean_development(ohlcv, cfg)
    assert_development_only(clean, cutoff)

    processed_dir.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(processed_dir / DEV_FILE, index=False)
    benchmark.to_parquet(processed_dir / DEV_BENCHMARK_FILE, index=False)
    if (raw_dir / DEV_ETF_FILE).exists():  # ETFs need no cleaning: no splits or bad ticks
        etf = pd.read_parquet(raw_dir / DEV_ETF_FILE)
        assert_development_only(etf, cutoff)
        etf.to_parquet(processed_dir / DEV_ETF_FILE, index=False)

    summary = {"last_dev_date": seal["last_dev_date"], **report.summary(clean)}
    write_reports(report, summary, reports_dir)
    return summary


def write_reports(report: CleaningReport, summary: dict, reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    report.suspensions.to_csv(reports_dir / "suspensions.csv", index=False)
    report.spikes.to_csv(reports_dir / "spikes.csv", index=False)
    report.truncations.to_csv(reports_dir / "truncations.csv", index=False)
    report.jumps_to_review.to_csv(reports_dir / "jumps_to_review.csv", index=False)
    report.rescale_factors.to_csv(reports_dir / "rescale_factors.csv", index=False)
    (reports_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_development(processed_dir: Path, holdout_dir: Path) -> pd.DataFrame:
    """The cleaned development table, checked against the sealed cutoff."""
    df = pd.read_parquet(processed_dir / DEV_FILE)
    assert_development_only(df, last_dev_date(holdout_dir))
    return df


def load_development_benchmark(processed_dir: Path, holdout_dir: Path) -> pd.DataFrame:
    """The benchmark index over the development period, checked against the sealed cutoff."""
    df = pd.read_parquet(processed_dir / DEV_BENCHMARK_FILE)
    assert_development_only(df, last_dev_date(holdout_dir))
    return df


def load_development_etfs(processed_dir: Path, holdout_dir: Path) -> pd.DataFrame:
    """The ETFs over the development period, checked against the sealed cutoff; an empty
    table if they were never downloaded."""
    path = processed_dir / DEV_ETF_FILE
    if not path.exists():
        return pd.DataFrame(columns=["date", "ticker"])
    df = pd.read_parquet(path)
    assert_development_only(df, last_dev_date(holdout_dir))
    return df
