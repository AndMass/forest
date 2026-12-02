import json
from datetime import date

import pandas as pd
import pytest

from forest.config import load_config
from forest.data import pipeline
from forest.data.yahoo import OHLCV_COLUMNS, resolve_tickers

CALENDAR = pd.bdate_range("2020-01-01", periods=300)


def clean_prices(ticker: str) -> pd.DataFrame:
    close = [10.0 + i * 0.01 for i in range(len(CALENDAR))]
    df = pd.DataFrame({"date": CALENDAR, "ticker": ticker, "volume": 1000.0})
    for col in ["open", "high", "low", "close", "adj_close"]:
        df[col] = close
    df["dividends"] = 0.0
    df["splits"] = 0.0
    return df[OHLCV_COLUMNS]


@pytest.fixture
def fake_sources(monkeypatch):
    """Replace every network call of the pipeline with synthetic data."""
    universe = pd.DataFrame(
        {
            "name": ["AAA", "BBB", "CCC"],
            "isin": ["IT01", "IT02", "IT03"],
            "symbol": ["AAA", "BBB", "CCC"],
            "market": "Euronext Milan",
            "currency": "EUR",
        }
    )
    # AAA is on Yahoo under its default ticker, BBB only under another one found by ISIN,
    # CCC nowhere. The ISIN search also returns a ticker outside the universe for BBB.
    available = {"AAA.MI", "BBB-X.MI", "OTHER.MI", "FTSEMIB.MI"}
    downloads = []

    def fake_download(tickers, start, end):
        tickers = list(tickers)
        downloads.append((tickers, start, end))
        frames = [clean_prices(t) for t in tickers if t in available]
        return (
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=OHLCV_COLUMNS)
        )

    def fake_resolve(universe, downloaded):
        return resolve_tickers(
            universe, downloaded, search=lambda isin: {"IT02": ["BBB-X.MI"]}.get(isin, [])
        )

    monkeypatch.setattr(pipeline, "fetch_universe", lambda market: universe)
    monkeypatch.setattr(pipeline, "download_ohlcv", fake_download)
    monkeypatch.setattr(pipeline, "resolve_tickers", fake_resolve)
    return downloads


def test_run_download_writes_all_outputs(tmp_path, fake_sources):
    end = date(2021, 3, 1)
    summary = pipeline.run_download(load_config(), tmp_path, end=end)
    paths = pipeline.RawPaths(tmp_path)

    for p in [paths.universe, paths.ohlcv, paths.benchmark, paths.quality, paths.report]:
        assert p.exists(), p.name

    assert summary["universe_size"] == 3
    assert summary["with_data"] == 2
    assert summary["resolved_by_isin"] == 1
    assert summary["missing"] == ["CCC"]
    assert summary["end_exclusive"] == "2021-03-01"
    assert json.loads(paths.report.read_text(encoding="utf-8")) == summary

    ohlcv = pd.read_parquet(paths.ohlcv)
    assert set(ohlcv["ticker"]) == {"AAA.MI", "BBB-X.MI"}

    universe = pd.read_csv(paths.universe, keep_default_na=False)
    assert universe.set_index("symbol")["yahoo_source"].to_dict() == {
        "AAA": "default",
        "BBB": "isin_search",
        "CCC": "not_found",
    }

    quality = pd.read_csv(paths.quality)
    assert set(quality["ticker"]) == {"AAA.MI", "BBB-X.MI"}


def test_run_download_retries_only_tickers_found_by_isin(tmp_path, fake_sources):
    pipeline.run_download(load_config(), tmp_path, end=date(2021, 3, 1))
    requested = [tickers for tickers, _, _ in fake_sources]
    assert requested == [["AAA.MI", "BBB.MI", "CCC.MI"], ["BBB-X.MI"], ["FTSEMIB.MI"]]
    assert all(start == load_config().data.start for _, start, _ in fake_sources)


def test_issue_counts():
    quality = pd.DataFrame({"issues": ["", "jumps", "gaps,jumps", "suspended"]})
    assert pipeline._issue_counts(quality) == {"gaps": 1, "jumps": 2, "suspended": 1}
    assert pipeline._issue_counts(pd.DataFrame()) == {}


def test_calendar_falls_back_to_stock_dates_without_benchmark(tmp_path, fake_sources, monkeypatch):
    original = pipeline.download_ohlcv

    def no_benchmark(tickers, start, end):
        tickers = [t for t in tickers if t != "FTSEMIB.MI"]
        return original(tickers, start, end)

    monkeypatch.setattr(pipeline, "download_ohlcv", no_benchmark)
    pipeline.run_download(load_config(), tmp_path, end=date(2021, 3, 1))
    quality = pd.read_csv(pipeline.RawPaths(tmp_path).quality)
    assert (quality["missing_days"] == 0).all()
    assert len(CALENDAR) == quality["rows"].iloc[0]
