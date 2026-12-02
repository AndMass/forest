import json

import numpy as np
import pandas as pd
import pytest

from forest.config import load_config
from forest.data.holdout import HoldoutLeakError
from forest.data.prepare import load_development, run_prepare

CALENDAR = pd.bdate_range("2021-06-01", "2025-03-31")


def prices(ticker: str) -> pd.DataFrame:
    close = 10.0 * 1.0005 ** np.arange(len(CALENDAR))
    df = pd.DataFrame({"date": CALENDAR, "ticker": ticker, "volume": 50_000.0})
    for col in ["open", "high", "low", "close", "adj_close"]:
        df[col] = close
    df["adj_close"] = df["close"] * 0.9  # Yahoo-style: later dividends baked in
    df["dividends"] = 0.0
    df["splits"] = 0.0
    return df


@pytest.fixture
def dirs(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.concat([prices("A.MI"), prices("B.MI")]).to_parquet(raw / "ohlcv.parquet", index=False)
    prices("FTSEMIB.MI").to_parquet(raw / "benchmark.parquet", index=False)
    return {
        "raw_dir": raw,
        "holdout_dir": tmp_path / "holdout",
        "processed_dir": tmp_path / "processed",
        "reports_dir": tmp_path / "reports",
    }


def test_prepare_seals_cleans_and_reports(dirs):
    summary = run_prepare(load_config(), **dirs)
    assert summary["last_dev_date"] == "2024-12-24"
    assert summary["last_date"] == "2024-12-24"
    assert summary["tickers"] == 2

    dev = load_development(dirs["processed_dir"], dirs["holdout_dir"])
    assert dev["date"].max() == pd.Timestamp("2024-12-24")
    last = dev[dev["date"] == dev["date"].max()]
    np.testing.assert_allclose(last["adj_close"], last["close"])  # no future dividends
    assert last["tradable"].all()  # more than 2 years of liquid history

    bench = pd.read_parquet(dirs["processed_dir"] / "benchmark.parquet")
    assert bench["date"].max() == pd.Timestamp("2024-12-24")

    for name in [
        "summary.json",
        "suspensions.csv",
        "spikes.csv",
        "truncations.csv",
        "jumps_to_review.csv",
        "rescale_factors.csv",
    ]:
        assert (dirs["reports_dir"] / name).exists(), name
    assert json.loads((dirs["reports_dir"] / "summary.json").read_text()) == summary


def test_prepare_twice_gives_the_same_result(dirs):
    first = run_prepare(load_config(), **dirs)
    second = run_prepare(load_config(), **dirs)
    assert first == second


def test_development_loader_refuses_leaked_dates(dirs):
    run_prepare(load_config(), **dirs)
    path = dirs["processed_dir"] / "dev.parquet"
    dev = pd.read_parquet(path)
    leaked = dev.tail(1).assign(date=pd.Timestamp("2025-01-02"))
    pd.concat([dev, leaked]).to_parquet(path, index=False)
    with pytest.raises(HoldoutLeakError):
        load_development(dirs["processed_dir"], dirs["holdout_dir"])
