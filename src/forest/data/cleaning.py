"""Cleaning rules for development data (increment 3).

Every rule works per ticker on the adjusted close and is decided with the user
(see docs/decisioni.md). The steps run in this order:

1. suspensions: long runs of zero-volume days become missing;
2. spikes: a jump that reverts within a few days is a bad print and becomes missing;
3. unadjusted splits: a persistent jump of at least `split_ratio_min` times means
   Yahoo did not adjust a split, so only the history after the last such jump is kept;
4. other large persistent jumps are kept and listed for a visual check;
5. the adjusted close is rescaled to match the real close on the last development
   day, so it carries no information about later dividends;
6. eligibility: whether the backtest may buy the stock on each date, from past
   turnover and length of valid history only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from forest.config import Config

PRICE_COLS = ["open", "high", "low", "close", "adj_close"]


@dataclass
class CleaningReport:
    suspensions: pd.DataFrame = field(default_factory=pd.DataFrame)
    spikes: pd.DataFrame = field(default_factory=pd.DataFrame)
    truncations: pd.DataFrame = field(default_factory=pd.DataFrame)
    jumps_to_review: pd.DataFrame = field(default_factory=pd.DataFrame)
    rescale_factors: pd.DataFrame = field(default_factory=pd.DataFrame)

    def summary(self, clean: pd.DataFrame) -> dict:
        return {
            "tickers": int(clean["ticker"].nunique()),
            "rows": int(len(clean)),
            "valid_rows": int(clean["valid"].sum()),
            "first_date": str(pd.Timestamp(clean["date"].min()).date()),
            "last_date": str(pd.Timestamp(clean["date"].max()).date()),
            "suspension_runs": int(len(self.suspensions)),
            "suspended_tickers": int(self.suspensions["ticker"].nunique())
            if len(self.suspensions)
            else 0,
            "suspended_days": int(self.suspensions["days"].sum()) if len(self.suspensions) else 0,
            "spikes": int(len(self.spikes)),
            "spike_tickers": int(self.spikes["ticker"].nunique()) if len(self.spikes) else 0,
            "spike_days": int(self.spikes["days"].sum()) if len(self.spikes) else 0,
            "truncated_tickers": int(len(self.truncations)),
            "truncated_rows": int(self.truncations["rows_dropped"].sum())
            if len(self.truncations)
            else 0,
            "jumps_kept": int(len(self.jumps_to_review)),
            "jumps_kept_tickers": int(self.jumps_to_review["ticker"].nunique())
            if len(self.jumps_to_review)
            else 0,
            "tradable_tickers_last_day": int(
                clean.loc[clean["date"] == clean["date"].max(), "tradable"].sum()
            ),
        }


def _invalidate(df: pd.DataFrame, mask: pd.Series) -> None:
    df.loc[mask, PRICE_COLS] = np.nan
    df.loc[mask, "volume"] = np.nan


def mark_suspensions(df: pd.DataFrame, min_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs of at least `min_days` zero-volume days become missing (Yahoo fills them)."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    zero = df["volume"].fillna(0).eq(0)
    # A run is a maximal block of consecutive zero-volume rows of the same ticker.
    breaks = (~zero) | df["ticker"].ne(df["ticker"].shift())
    run_id = breaks.cumsum()
    run_len = zero.groupby(run_id).transform("sum")
    suspended = zero & (run_len >= min_days)
    events = (
        df[suspended]
        .groupby(run_id[suspended])
        .agg(
            ticker=("ticker", "first"),
            start=("date", "min"),
            end=("date", "max"),
            days=("date", "size"),
        )
        .reset_index(drop=True)
    )
    _invalidate(df, suspended)
    return df, events


def _spike_positions(prices: np.ndarray, threshold: float, revert_days: int, tol: float):
    """Indices of bad prints: jumps that come back near the previous price soon after."""
    n = len(prices)
    marked = np.zeros(n, dtype=bool)
    spikes = []
    last_good = 0
    i = 1
    while i < n:
        ref = prices[last_good]
        if abs(prices[i] / ref - 1) > threshold:
            end = None
            for j in range(i + 1, min(i + 1 + revert_days, n)):
                if abs(prices[j] / ref - 1) < tol:
                    end = j
                    break
            if end is not None:
                marked[i:end] = True
                spikes.append((i, end - i, prices[i] / ref))
                last_good = end
                i = end + 1
                continue
        last_good = i
        i += 1
    return marked, spikes


def remove_spikes(
    df: pd.DataFrame, threshold: float, revert_days: int, tol: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    to_invalidate = pd.Series(False, index=df.index)
    events = []
    for ticker, g in df.groupby("ticker", sort=False):
        valid = g["adj_close"].notna()
        idx = g.index[valid]
        if len(idx) < 2:
            continue
        marked, spikes = _spike_positions(
            g.loc[idx, "adj_close"].to_numpy(float), threshold, revert_days, tol
        )
        to_invalidate.loc[idx[marked]] = True
        for pos, days, ratio in spikes:
            events.append(
                {"ticker": ticker, "date": g.loc[idx[pos], "date"], "days": days, "ratio": ratio}
            )
    _invalidate(df, to_invalidate)
    return df, pd.DataFrame(events, columns=["ticker", "date", "days", "ratio"])


def _valid_jumps(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio between consecutive valid adjusted closes of each ticker."""
    v = df.loc[df["adj_close"].notna(), ["ticker", "date", "adj_close"]].copy()
    v["prev_date"] = v.groupby("ticker")["date"].shift()
    v["prev"] = v.groupby("ticker")["adj_close"].shift()
    v["ratio"] = v["adj_close"] / v["prev"]
    return v.dropna(subset=["ratio"])


def truncate_unadjusted_splits(
    df: pd.DataFrame, ratio_min: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only the history after the last persistent jump of at least `ratio_min` times."""
    jumps = _valid_jumps(df)
    big = jumps[(jumps["ratio"] >= ratio_min) | (jumps["ratio"] <= 1 / ratio_min)]
    if big.empty:
        return df, pd.DataFrame(columns=["ticker", "date", "ratio", "jumps", "rows_dropped"])
    last = (
        big.sort_values("date")
        .groupby("ticker")
        .agg(date=("date", "last"), ratio=("ratio", "last"), jumps=("date", "size"))
    )
    cut = df["ticker"].map(last["date"])
    drop = cut.notna() & (df["date"] < cut)
    events = last.assign(rows_dropped=drop.groupby(df["ticker"]).sum().reindex(last.index))
    return df[~drop].reset_index(drop=True), events.reset_index()


def jumps_to_review(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Remaining jumps above `threshold`, largest first: kept in the data, listed for a check."""
    jumps = _valid_jumps(df)
    jumps = jumps[(jumps["ratio"] - 1).abs() > threshold].copy()
    jumps["change_pct"] = (jumps["ratio"] - 1) * 100
    jumps["size"] = np.log(jumps["ratio"]).abs()
    cols = ["ticker", "prev_date", "date", "prev", "adj_close", "change_pct"]
    out = jumps.sort_values("size", ascending=False)[cols].reset_index(drop=True)
    return out.rename(columns={"prev": "price_before", "adj_close": "price_after"})


def rescale_adj_close(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make adj_close equal close on each ticker's last valid day.

    Yahoo adjusts past prices for dividends paid up to today, so the ratio between
    adjusted and real close in development would reveal later dividends. Rescaling
    by a constant per ticker removes that and leaves returns unchanged.
    """
    both = df[df["adj_close"].notna() & df["close"].notna()]
    last = both.sort_values("date").groupby("ticker").last()
    factors = (last["close"] / last["adj_close"]).rename("factor")
    df = df.copy()
    df["adj_close"] = df["adj_close"] * df["ticker"].map(factors)
    return df, factors.reset_index()


def add_eligibility(
    df: pd.DataFrame, min_turnover: float, window: int, min_history: int
) -> pd.DataFrame:
    """Columns telling whether the stock can be bought on each date, using past data only."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["valid"] = df["adj_close"].notna()
    df["turnover"] = df["close"] * df["volume"]
    g = df.groupby("ticker", sort=False)
    past_turnover = g["turnover"].shift(1)
    df["median_turnover_past"] = past_turnover.groupby(df["ticker"]).transform(
        lambda s: s.rolling(window, min_periods=window).median()
    )
    df["history_days"] = g["valid"].cumsum() - df["valid"].astype(int)
    df["tradable"] = (
        df["valid"]
        & (df["median_turnover_past"] >= min_turnover)
        & (df["history_days"] >= min_history)
    )
    return df


def clean_development(ohlcv: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply all cleaning rules to development data."""
    cl, el = cfg.cleaning, cfg.eligibility
    report = CleaningReport()
    df, report.suspensions = mark_suspensions(ohlcv, cl.suspension_min_days)
    df, report.spikes = remove_spikes(
        df, cl.jump_threshold, cl.spike_revert_days, cl.spike_revert_tolerance
    )
    df, report.truncations = truncate_unadjusted_splits(df, cl.split_ratio_min)
    report.jumps_to_review = jumps_to_review(df, cl.jump_threshold)
    df, report.rescale_factors = rescale_adj_close(df)
    df = add_eligibility(
        df, cfg.data.min_median_turnover_eur, el.liquidity_window_days, el.min_history_days
    )
    return df, report
