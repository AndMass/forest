"""List of stocks currently listed on the chosen Borsa Italiana market (source: Euronext)."""

from __future__ import annotations

import io

import pandas as pd
import requests

EURONEXT_DOWNLOAD_URL = "https://live.euronext.com/en/product_directory/data/stocks-milan/download"

# Euronext market identifier codes. MTAA is Euronext Milan, STAR segment included.
MARKET_MICS = {"euronext_milan": "MTAA"}
MARKET_NAMES = {"euronext_milan": "Euronext Milan"}

UNIVERSE_COLUMNS = ["name", "isin", "symbol", "market", "currency"]


def parse_euronext_csv(text: str, market: str = "euronext_milan") -> pd.DataFrame:
    """Parse Euronext's semicolon-separated stock list.

    The file has a header row followed by a few metadata rows with a single field
    (title, date, disclaimer); those are dropped. Only EUR shares of the requested
    market are kept: warrants are dropped, savings shares (RSP) are kept.
    """
    text = text.lstrip("\ufeff")
    raw = pd.read_csv(io.StringIO(text), sep=";", dtype=str, keep_default_na=False)
    raw = raw.rename(columns=str.strip)
    df = raw.rename(
        columns={
            "Name": "name",
            "ISIN": "isin",
            "Symbol": "symbol",
            "Market": "market",
            "Currency": "currency",
        }
    )
    missing = set(UNIVERSE_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Unexpected Euronext file format, missing columns: {sorted(missing)}")

    df = df[UNIVERSE_COLUMNS].apply(lambda col: col.str.strip())
    # Metadata rows only fill the first column.
    df = df[(df["isin"] != "") & (df["symbol"] != "")]
    df = df[(df["market"] == MARKET_NAMES[market]) & (df["currency"] == "EUR")]
    # Euronext's "stocks" list also carries warrants, named "W <issuer> <years>".
    df = df[~df["name"].str.match(r"^W\s")]
    df = df.drop_duplicates(subset="isin").sort_values("symbol").reset_index(drop=True)
    return df


def fetch_universe(market: str = "euronext_milan", timeout: float = 60) -> pd.DataFrame:
    """Download today's list of stocks listed on `market` from Euronext."""
    if market not in MARKET_MICS:
        raise ValueError(f"Unknown market {market!r}; known: {sorted(MARKET_MICS)}")
    resp = requests.post(
        EURONEXT_DOWNLOAD_URL,
        params={"mics": MARKET_MICS[market]},
        data={
            "args[fe_type]": "csv",
            "args[fe_decimal_separator]": ".",
            "args[fe_date_format]": "d/m/Y",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    resp.encoding = "utf-8"
    universe = parse_euronext_csv(resp.text, market)
    if universe.empty:
        raise RuntimeError("Euronext returned an empty stock list")
    return universe
