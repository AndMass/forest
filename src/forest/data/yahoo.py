"""Daily OHLCV from Yahoo Finance and mapping of Euronext symbols to Yahoo tickers."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from datetime import date

import pandas as pd

log = logging.getLogger(__name__)

YAHOO_SUFFIX = ".MI"  # Borsa Italiana on Yahoo Finance

OHLCV_COLUMNS = [
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "splits",
]

_RENAME = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}


def default_yahoo_ticker(symbol: str) -> str:
    return f"{symbol}{YAHOO_SUFFIX}"


def search_yahoo_by_isin(isin: str) -> list[str]:
    """Return Yahoo tickers on Borsa Italiana matching an ISIN (network call)."""
    import yfinance as yf

    quotes = yf.Search(isin, max_results=10).quotes
    return [
        q["symbol"]
        for q in quotes
        if q.get("symbol", "").endswith(YAHOO_SUFFIX) and q.get("quoteType") == "EQUITY"
    ]


def wide_to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """Convert yfinance's (ticker, field) column layout into one row per (date, ticker)."""
    if wide.empty:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    if not isinstance(wide.columns, pd.MultiIndex):
        raise ValueError("expected columns indexed by (ticker, field)")
    long = wide.stack(level=0, future_stack=True)
    long.index = long.index.set_names(["date", "ticker"])
    long = long.rename(columns=_RENAME).reset_index()
    for col in OHLCV_COLUMNS:
        if col not in long.columns:
            long[col] = 0.0 if col in ("dividends", "splits") else float("nan")
    long = long[OHLCV_COLUMNS]
    # A row without any price is a day the stock did not trade (or did not exist yet).
    long = long.dropna(subset=["open", "high", "low", "close", "adj_close"], how="all")
    long["date"] = pd.to_datetime(long["date"]).dt.tz_localize(None).dt.normalize()
    long["dividends"] = long["dividends"].fillna(0.0)
    long["splits"] = long["splits"].fillna(0.0)
    return long.sort_values(["ticker", "date"]).reset_index(drop=True)


def download_ohlcv(
    tickers: Iterable[str],
    start: date,
    end: date | None = None,
    batch_size: int = 40,
    retries: int = 3,
    pause_s: float = 2.0,
) -> pd.DataFrame:
    """Download unadjusted OHLCV, adjusted close, dividends and splits for `tickers`.

    `end` is exclusive (yfinance convention); default is today, so the current
    session's incomplete bar is never included.
    """
    import yfinance as yf

    tickers = sorted(set(tickers))
    end = end or date.today()
    frames = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        for attempt in range(1, retries + 1):
            try:
                wide = yf.download(
                    batch,
                    start=start.isoformat(),
                    end=end.isoformat(),
                    auto_adjust=False,
                    actions=True,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                    multi_level_index=True,
                )
                break
            except Exception as exc:  # noqa: BLE001 - Yahoo raises many different errors
                if attempt == retries:
                    raise
                log.warning("batch %d failed (%s), retry %d", i // batch_size, exc, attempt)
                time.sleep(pause_s * 2**attempt)
        frames.append(wide_to_long(wide))
        time.sleep(pause_s)
    if not frames:
        return pd.DataFrame(columns=OHLCV_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def resolve_tickers(
    universe: pd.DataFrame,
    downloaded: set[str],
    search: Callable[[str], list[str]] = search_yahoo_by_isin,
) -> pd.DataFrame:
    """Add a `yahoo` column to the universe.

    The default ticker is SYMBOL.MI. For stocks whose default ticker returned no
    data, look the ISIN up on Yahoo; `yahoo` stays empty if nothing is found.
    """
    out = universe.copy()
    out["yahoo"] = out["symbol"].map(default_yahoo_ticker)
    out["yahoo_source"] = "default"
    for idx, row in out.iterrows():
        if row["yahoo"] in downloaded:
            continue
        try:
            candidates = search(row["isin"])
        except Exception as exc:  # noqa: BLE001 - a failed lookup must not stop the run
            log.warning("ISIN lookup failed for %s: %s", row["isin"], exc)
            candidates = []
        if candidates:
            out.at[idx, "yahoo"] = candidates[0]
            out.at[idx, "yahoo_source"] = "isin_search"
        else:
            out.at[idx, "yahoo"] = ""
            out.at[idx, "yahoo_source"] = "not_found"
    return out
