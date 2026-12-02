from datetime import date

import numpy as np
import pandas as pd
import pytest
import yfinance

from forest.data.yahoo import (
    OHLCV_COLUMNS,
    default_yahoo_ticker,
    download_ohlcv,
    resolve_tickers,
    wide_to_long,
)

FIELDS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]


def make_wide(tickers, dates, fields=FIELDS, tz="Europe/Rome") -> pd.DataFrame:
    """Build a frame shaped like yf.download(..., group_by='ticker')."""
    index = pd.DatetimeIndex(pd.to_datetime(dates), name="Date").tz_localize(tz)
    columns = pd.MultiIndex.from_product([tickers, fields], names=["Ticker", "Price"])
    values = np.arange(len(index) * len(columns), dtype=float).reshape(len(index), -1) + 1
    wide = pd.DataFrame(values, index=index, columns=columns)
    for t in tickers:
        if "Dividends" in fields:
            wide[(t, "Dividends")] = 0.0
        if "Stock Splits" in fields:
            wide[(t, "Stock Splits")] = 0.0
    return wide


def test_default_ticker_uses_borsa_italiana_suffix():
    assert default_yahoo_ticker("ENI") == "ENI.MI"


def test_wide_to_long_one_row_per_date_and_ticker():
    wide = make_wide(["B.MI", "A.MI"], ["2024-01-02", "2024-01-03"])
    long = wide_to_long(wide)
    assert list(long.columns) == OHLCV_COLUMNS
    assert len(long) == 4
    assert long[["ticker", "date"]].values.tolist() == [
        ["A.MI", pd.Timestamp("2024-01-02")],
        ["A.MI", pd.Timestamp("2024-01-03")],
        ["B.MI", pd.Timestamp("2024-01-02")],
        ["B.MI", pd.Timestamp("2024-01-03")],
    ]


def test_wide_to_long_maps_fields_to_columns():
    wide = make_wide(["A.MI"], ["2024-01-02"])
    row = wide_to_long(wide).iloc[0]
    for field, col in [("Open", "open"), ("Adj Close", "adj_close"), ("Volume", "volume")]:
        assert row[col] == wide[("A.MI", field)].iloc[0]


def test_wide_to_long_dates_are_naive_and_normalized():
    wide = make_wide(["A.MI"], ["2024-01-02 09:00"], tz="Europe/Rome")
    dates = wide_to_long(wide)["date"]
    assert dates.dt.tz is None
    assert dates.iloc[0] == pd.Timestamp("2024-01-02")


def test_wide_to_long_drops_days_without_prices():
    wide = make_wide(["A.MI", "B.MI"], ["2024-01-02", "2024-01-03"])
    # B did not trade on the first day (e.g. not listed yet): yfinance gives NaN prices.
    for field in ["Open", "High", "Low", "Close", "Adj Close", "Volume"]:
        wide.loc[wide.index[0], ("B.MI", field)] = np.nan
    long = wide_to_long(wide)
    assert len(long) == 3
    assert long.loc[long["ticker"] == "B.MI", "date"].tolist() == [pd.Timestamp("2024-01-03")]


def test_wide_to_long_fills_missing_actions_with_zero():
    fields = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    long = wide_to_long(make_wide(["A.MI"], ["2024-01-02"], fields=fields))
    assert long["dividends"].tolist() == [0.0]
    assert long["splits"].tolist() == [0.0]


def test_wide_to_long_empty_input():
    long = wide_to_long(pd.DataFrame())
    assert long.empty
    assert list(long.columns) == OHLCV_COLUMNS


def test_wide_to_long_rejects_flat_columns():
    flat = pd.DataFrame({"Open": [1.0]}, index=pd.DatetimeIndex(["2024-01-02"]))
    with pytest.raises(ValueError, match="ticker, field"):
        wide_to_long(flat)


def test_download_batches_and_passes_unadjusted_options(monkeypatch):
    calls = []

    def fake_download(tickers, **kwargs):
        calls.append((list(tickers), kwargs))
        return make_wide(tickers, ["2024-01-02"])

    monkeypatch.setattr(yfinance, "download", fake_download)
    out = download_ohlcv(
        ["C.MI", "A.MI", "B.MI", "A.MI"],
        start=date(2024, 1, 1),
        end=date(2024, 2, 1),
        batch_size=2,
        pause_s=0,
    )
    assert [c[0] for c in calls] == [["A.MI", "B.MI"], ["C.MI"]]
    kwargs = calls[0][1]
    assert kwargs["auto_adjust"] is False
    assert kwargs["actions"] is True
    assert (kwargs["start"], kwargs["end"]) == ("2024-01-01", "2024-02-01")
    assert sorted(out["ticker"]) == ["A.MI", "B.MI", "C.MI"]


def test_download_retries_then_succeeds(monkeypatch):
    attempts = []

    def flaky_download(tickers, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("rate limited")
        return make_wide(tickers, ["2024-01-02"])

    monkeypatch.setattr(yfinance, "download", flaky_download)
    out = download_ohlcv(["A.MI"], start=date(2024, 1, 1), end=date(2024, 2, 1), pause_s=0)
    assert len(attempts) == 3
    assert len(out) == 1


def test_download_gives_up_after_retries(monkeypatch):
    def broken_download(tickers, **kwargs):
        raise ConnectionError("down")

    monkeypatch.setattr(yfinance, "download", broken_download)
    with pytest.raises(ConnectionError):
        download_ohlcv(["A.MI"], start=date(2024, 1, 1), retries=2, pause_s=0)


def test_download_no_tickers_returns_empty_frame():
    out = download_ohlcv([], start=date(2024, 1, 1), pause_s=0)
    assert out.empty
    assert list(out.columns) == OHLCV_COLUMNS


def test_resolve_tickers_uses_isin_search_only_when_needed():
    universe = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC", "DDD"],
            "isin": ["IT01", "IT02", "IT03", "IT04"],
        }
    )
    searched = []

    def fake_search(isin):
        searched.append(isin)
        if isin == "IT04":
            raise ConnectionError("lookup failed")
        return {"IT02": ["BBB-X.MI", "BBB-Y.MI"], "IT03": []}[isin]

    out = resolve_tickers(universe, downloaded={"AAA.MI"}, search=fake_search)
    assert searched == ["IT02", "IT03", "IT04"]
    assert out["yahoo"].tolist() == ["AAA.MI", "BBB-X.MI", "", ""]
    assert out["yahoo_source"].tolist() == ["default", "isin_search", "not_found", "not_found"]
    assert "yahoo" not in universe.columns  # input left untouched
