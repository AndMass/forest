"""Per-ticker data quality checks on downloaded OHLCV.

The checks only describe the data (coverage, gaps, anomalies); they never use
returns to judge anything, so running them on the full history leaks nothing to
the models.
"""

from __future__ import annotations

import pandas as pd

JUMP_THRESHOLD = 0.40  # |daily return| above 40% is suspicious (bad split, wrong data)
# Yahoo fills days without trades with the previous close and zero volume, so a long
# run of zero-volume days means the stock was suspended (or not trading at all).
SUSPENSION_RUN_DAYS = 20


def _longest_true_run(mask: pd.Series) -> int:
    """Length of the longest run of consecutive True values."""
    if not mask.any():
        return 0
    run_ids = (~mask).cumsum()
    return int(mask.groupby(run_ids).sum().max())


def ticker_quality(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> dict:
    """Quality metrics for one ticker. `calendar` is the set of exchange trading days."""
    prices = prices.sort_values("date")
    dates = pd.DatetimeIndex(prices["date"])
    first, last = dates.min(), dates.max()
    expected = calendar[(calendar >= first) & (calendar <= last)]
    missing_days = len(expected.difference(dates))
    price_cols = ["open", "high", "low", "close", "adj_close"]
    returns = prices["adj_close"].pct_change().dropna()
    return {
        "first_date": first.date(),
        "last_date": last.date(),
        "rows": len(prices),
        "years": round((last - first).days / 365.25, 1),
        "missing_days": missing_days,
        "missing_pct": round(100 * missing_days / max(len(expected), 1), 2),
        "duplicate_dates": int(dates.duplicated().sum()),
        "nonpositive_prices": int((prices[price_cols] <= 0).any(axis=1).sum()),
        "nan_prices": int(prices[price_cols].isna().any(axis=1).sum()),
        "zero_volume_days": int((prices["volume"].fillna(0) == 0).sum()),
        "longest_zero_volume_run": _longest_true_run(prices["volume"].fillna(0) == 0),
        "high_below_low": int((prices["high"] < prices["low"]).sum()),
        "max_abs_return": round(float(returns.abs().max()), 4) if len(returns) else 0.0,
        "jumps_over_threshold": int((returns.abs() > JUMP_THRESHOLD).sum()),
        "splits": int((prices["splits"] > 0).sum()),
        "dividends": int((prices["dividends"] > 0).sum()),
    }


def quality_report(ohlcv: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One row of quality metrics per ticker, plus a comma-separated list of issues."""
    calendar = pd.DatetimeIndex(calendar).normalize().unique().sort_values()
    rows = []
    for ticker, prices in ohlcv.groupby("ticker", sort=True):
        metrics = ticker_quality(prices, calendar)
        metrics["ticker"] = ticker
        metrics["issues"] = ",".join(issues_for(metrics))
        rows.append(metrics)
    cols = ["ticker", *[k for k in rows[0] if k != "ticker"]] if rows else ["ticker"]
    return pd.DataFrame(rows, columns=cols)


def issues_for(m: dict) -> list[str]:
    issues = []
    if m["missing_pct"] > 5:
        issues.append("gaps")
    if m["duplicate_dates"]:
        issues.append("duplicates")
    if m["nonpositive_prices"] or m["nan_prices"] or m["high_below_low"]:
        issues.append("bad_prices")
    if m["jumps_over_threshold"]:
        issues.append("jumps")
    if m["longest_zero_volume_run"] >= SUSPENSION_RUN_DAYS:
        issues.append("suspended")
    if m["years"] < 1:
        issues.append("short_history")
    return issues
