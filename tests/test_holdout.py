import json
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from forest.config import load_config
from forest.data.holdout import (
    SEAL_FILE,
    HoldoutLeakError,
    HoldoutSealedError,
    assert_development_only,
    compute_split,
    last_dev_date,
    load_holdout,
    read_seal,
    seal_holdout,
)

# Business days across the holdout start, as the exchange calendar of a fake download.
CALENDAR = pd.bdate_range("2024-10-01", "2025-02-28")


def prices(ticker: str, dates=CALENDAR) -> pd.DataFrame:
    close = 10.0 * 1.001 ** np.arange(len(dates))
    df = pd.DataFrame({"date": dates, "ticker": ticker, "volume": 1000.0})
    for col in ["open", "high", "low", "close", "adj_close"]:
        df[col] = close
    df["dividends"] = 0.0
    df["splits"] = 0.0
    return df


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def raw_dir(tmp_path):
    """A fresh download that runs past the holdout start."""
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.concat([prices("A.MI"), prices("B.MI")]).to_parquet(raw / "ohlcv.parquet", index=False)
    prices("FTSEMIB.MI").to_parquet(raw / "benchmark.parquet", index=False)
    pd.DataFrame({"symbol": ["A", "B"]}).to_csv(raw / "universe.csv", index=False)
    pd.DataFrame({"ticker": ["A.MI"], "issues": [""]}).to_csv(raw / "quality.csv", index=False)
    report = {"market": "euronext_milan", "universe_size": 2, "last_date": "2025-02-28"}
    (raw / "download_report.json").write_text(json.dumps(report))
    return raw


def test_split_drops_gap_days_before_holdout_start():
    split = compute_split(CALENDAR, date(2025, 1, 1), gap_days=5)
    # Business days before 2025-01-01: ..., Dec 24, 25, 26, 27, 30, 31.
    assert [d.date() for d in split.gap_dates] == [
        date(2024, 12, 25),
        date(2024, 12, 26),
        date(2024, 12, 27),
        date(2024, 12, 30),
        date(2024, 12, 31),
    ]
    assert split.last_dev_date == pd.Timestamp("2024-12-24")
    assert split.first_holdout_date == pd.Timestamp("2025-01-01")


def test_split_without_gap_ends_right_before_holdout():
    split = compute_split(CALENDAR, date(2025, 1, 1), gap_days=0)
    assert split.gap_dates == ()
    assert split.last_dev_date == pd.Timestamp("2024-12-31")


def test_split_needs_enough_history():
    with pytest.raises(ValueError):
        compute_split(pd.bdate_range("2024-12-30", periods=5), date(2025, 1, 1), gap_days=5)


def test_seal_moves_full_download_and_keeps_only_development(cfg, raw_dir, tmp_path):
    holdout = tmp_path / "holdout"
    seal = seal_holdout(cfg, raw_dir, holdout)
    cutoff = pd.Timestamp(seal["last_dev_date"])
    assert cutoff == pd.Timestamp("2024-12-24")

    # Complete copies are in the holdout directory.
    full = pd.read_parquet(holdout / "ohlcv_full.parquet")
    assert full["date"].max() == CALENDAR.max()
    assert full["date"].min() == CALENDAR.min()
    for name in ["benchmark_full.parquet", "universe.csv", "quality_full.csv"]:
        assert (holdout / name).exists()
    assert json.loads((holdout / "download_report_full.json").read_text())["last_date"] == (
        "2025-02-28"
    )

    # No file outside the holdout contains a date after the cutoff.
    for name in ["ohlcv.parquet", "benchmark.parquet"]:
        assert pd.read_parquet(raw_dir / name)["date"].max() == cutoff
    report = json.loads((raw_dir / "download_report.json").read_text())
    assert report["last_dev_date"] == "2024-12-24"
    assert "last_date" not in report
    quality = pd.read_csv(raw_dir / "quality.csv")
    assert pd.to_datetime(quality["last_date"]).max() == cutoff

    assert read_seal(holdout) == seal
    assert last_dev_date(holdout) == cutoff


def test_sealing_twice_keeps_the_full_copy(cfg, raw_dir, tmp_path):
    holdout = tmp_path / "holdout"
    first = seal_holdout(cfg, raw_dir, holdout)
    second = seal_holdout(cfg, raw_dir, holdout)
    assert second == first
    # The second run must not overwrite the full copy with development-only data.
    assert pd.read_parquet(holdout / "ohlcv_full.parquet")["date"].max() == CALENDAR.max()
    assert pd.read_parquet(raw_dir / "ohlcv.parquet")["date"].max() == pd.Timestamp("2024-12-24")


def test_fresh_download_replaces_the_seal(cfg, raw_dir, tmp_path):
    holdout = tmp_path / "holdout"
    seal_holdout(cfg, raw_dir, holdout)
    longer = pd.bdate_range("2024-10-01", "2025-03-31")
    pd.concat([prices("A.MI", longer), prices("B.MI", longer)]).to_parquet(
        raw_dir / "ohlcv.parquet", index=False
    )
    prices("FTSEMIB.MI", longer).to_parquet(raw_dir / "benchmark.parquet", index=False)
    seal_holdout(cfg, raw_dir, holdout)
    assert pd.read_parquet(holdout / "ohlcv_full.parquet")["date"].max() == longer.max()


def test_seal_refuses_without_holdout_data_or_seal(cfg, raw_dir, tmp_path):
    for name in ["ohlcv.parquet", "benchmark.parquet"]:
        df = pd.read_parquet(raw_dir / name)
        df[df["date"] < "2024-12-01"].to_parquet(raw_dir / name, index=False)
    with pytest.raises(ValueError, match="no sealed copy"):
        seal_holdout(cfg, raw_dir, tmp_path / "holdout")


def test_seal_detects_raw_data_inside_the_gap(cfg, raw_dir, tmp_path):
    holdout = tmp_path / "holdout"
    seal_holdout(cfg, raw_dir, holdout)
    gap_day = prices("A.MI", pd.DatetimeIndex(["2024-12-27"]))
    dev = pd.read_parquet(raw_dir / "ohlcv.parquet")
    pd.concat([dev, gap_day]).to_parquet(raw_dir / "ohlcv.parquet", index=False)
    with pytest.raises(HoldoutLeakError):
        seal_holdout(cfg, raw_dir, holdout)


def test_holdout_is_unreadable_without_the_unlock(cfg, raw_dir, tmp_path, monkeypatch):
    holdout = tmp_path / "holdout"
    seal_holdout(cfg, raw_dir, holdout)
    monkeypatch.delenv(cfg.holdout.unseal_env, raising=False)
    with pytest.raises(HoldoutSealedError):
        load_holdout(cfg, holdout)
    monkeypatch.setenv(cfg.holdout.unseal_env, "yes")
    with pytest.raises(HoldoutSealedError):
        load_holdout(cfg, holdout)
    monkeypatch.setenv(cfg.holdout.unseal_env, "1")
    assert load_holdout(cfg, holdout)["date"].max() == CALENDAR.max()


def test_assert_development_only():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-12-20", "2024-12-24"])})
    assert_development_only(df, pd.Timestamp("2024-12-24"))
    with pytest.raises(HoldoutLeakError):
        assert_development_only(df, pd.Timestamp("2024-12-23"))
    assert_development_only(df.iloc[:0], pd.Timestamp("2000-01-01"))


def test_last_dev_date_requires_a_seal(tmp_path):
    with pytest.raises(FileNotFoundError, match=SEAL_FILE):
        last_dev_date(tmp_path)


def test_unseal_env_comes_from_config(cfg, raw_dir, tmp_path, monkeypatch):
    custom = replace(cfg, holdout=replace(cfg.holdout, unseal_env="MY_UNLOCK"))
    holdout = tmp_path / "holdout"
    seal_holdout(custom, raw_dir, holdout)
    monkeypatch.setenv("FOREST_UNSEAL_HOLDOUT", "1")
    monkeypatch.delenv("MY_UNLOCK", raising=False)
    with pytest.raises(HoldoutSealedError, match="MY_UNLOCK"):
        load_holdout(custom, holdout)
