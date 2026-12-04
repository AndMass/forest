"""End-to-end raw data acquisition: universe -> Yahoo tickers -> OHLCV -> quality report."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from forest.config import Config
from forest.data.holdout import last_dev_date
from forest.data.quality import quality_report
from forest.data.universe import fetch_universe
from forest.data.yahoo import default_yahoo_ticker, download_ohlcv, resolve_tickers

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawPaths:
    root: Path

    @property
    def universe(self) -> Path:
        return self.root / "universe.csv"

    @property
    def ohlcv(self) -> Path:
        return self.root / "ohlcv.parquet"

    @property
    def benchmark(self) -> Path:
        return self.root / "benchmark.parquet"

    @property
    def etf(self) -> Path:
        return self.root / "etf.parquet"

    @property
    def quality(self) -> Path:
        return self.root / "quality.csv"

    @property
    def report(self) -> Path:
        return self.root / "download_report.json"


def run_download(cfg: Config, out_dir: Path, end: date | None = None) -> dict:
    """Download everything into `out_dir` and return a summary."""
    paths = RawPaths(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = cfg.data.start
    end = end or cfg.data.end or date.today()

    log.info("Fetching universe for %s", cfg.data.market)
    universe = fetch_universe(cfg.data.market)

    log.info("Downloading %d stocks from Yahoo", len(universe))
    first_try = universe["symbol"].map(default_yahoo_ticker)
    ohlcv = download_ohlcv(first_try, start, end)
    have = set(ohlcv["ticker"].unique())

    universe = resolve_tickers(universe, have)
    retry = sorted(set(universe.loc[universe["yahoo"] != "", "yahoo"]) - have)
    if retry:
        log.info("Retrying %d stocks with tickers found by ISIN", len(retry))
        extra = download_ohlcv(retry, start, end)
        ohlcv = pd.concat([ohlcv, extra], ignore_index=True)
        have |= set(extra["ticker"].unique())
    universe["has_data"] = universe["yahoo"].isin(have)
    universe.loc[(universe["yahoo"] != "") & ~universe["has_data"], "yahoo_source"] = "no_data"

    # Keep only tickers that belong to the universe (an ISIN search could return extras).
    ohlcv = ohlcv[ohlcv["ticker"].isin(set(universe["yahoo"]))].reset_index(drop=True)

    log.info("Downloading benchmark %s", cfg.data.benchmark)
    benchmark = download_ohlcv([cfg.data.benchmark], start, end)
    calendar = pd.DatetimeIndex(benchmark["date"]) if not benchmark.empty else None
    if calendar is None or len(calendar) == 0:
        # Fall back to days on which at least half of the stocks traded.
        counts = ohlcv.groupby("date")["ticker"].nunique()
        calendar = pd.DatetimeIndex(counts[counts >= counts.max() / 2].index)
    quality = quality_report(ohlcv, calendar)

    universe.to_csv(paths.universe, index=False)
    ohlcv.to_parquet(paths.ohlcv, index=False)
    benchmark.to_parquet(paths.benchmark, index=False)
    quality.to_csv(paths.quality, index=False)

    summary = {
        "downloaded_at": datetime.now().isoformat(timespec="seconds"),
        "market": cfg.data.market,
        "start": start.isoformat(),
        "end_exclusive": end.isoformat(),
        "universe_size": int(len(universe)),
        "with_data": int(universe["has_data"].sum()),
        "resolved_by_isin": int((universe["yahoo_source"] == "isin_search").sum()),
        "missing": sorted(universe.loc[~universe["has_data"], "symbol"].tolist()),
        "rows": int(len(ohlcv)),
        "first_date": str(ohlcv["date"].min().date()) if len(ohlcv) else None,
        "last_date": str(ohlcv["date"].max().date()) if len(ohlcv) else None,
        "issue_counts": _issue_counts(quality),
    }
    paths.report.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def download_etfs(cfg: Config, raw_dir: Path, holdout_dir: Path, end: date | None = None) -> dict:
    """Prices of the ETFs in `data.etfs`, sealed like the stocks: the complete download goes
    to `holdout_dir`, `raw_dir` keeps development dates only. Needs the stocks' seal."""
    cutoff = last_dev_date(holdout_dir)
    full = download_ohlcv(cfg.data.etfs, cfg.data.start, end or cfg.data.end or date.today())
    full.to_parquet(holdout_dir / "etf_full.parquet", index=False)
    dev = full[full["date"] <= cutoff].reset_index(drop=True)
    dev.to_parquet(RawPaths(raw_dir).etf, index=False)
    first = dev.groupby("ticker")["date"].min()
    return {t: str(first[t].date()) if t in first.index else None for t in cfg.data.etfs}


def _issue_counts(quality: pd.DataFrame) -> dict[str, int]:
    if quality.empty:
        return {}
    issues = quality["issues"].str.split(",").explode()
    issues = issues[issues.notna() & (issues != "")]
    return {k: int(v) for k, v in issues.value_counts().sort_index().items()}
