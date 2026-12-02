"""Trading metrics on an equity curve and forecast metrics on price predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def cagr(equity: pd.Series) -> float:
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)


def sharpe(equity: pd.Series, risk_free_rate: float = 0.0) -> float:
    r = daily_returns(equity) - risk_free_rate / TRADING_DAYS
    sd = r.std()
    if not np.isfinite(sd) or sd == 0:
        return float("nan")
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS))


def volatility(equity: pd.Series) -> float:
    return float(daily_returns(equity).std() * np.sqrt(TRADING_DAYS))


def drawdown(equity: pd.Series) -> pd.Series:
    return equity / equity.cummax() - 1


def max_drawdown(equity: pd.Series) -> float:
    return float(drawdown(equity).min())


def annual_returns(equity: pd.Series) -> pd.Series:
    """Return of each calendar year, from the last close of the previous year."""
    year_end = equity.groupby(equity.index.year).last()
    start = pd.Series([equity.iloc[0]], index=[year_end.index[0] - 1])
    return pd.concat([start, year_end]).pct_change().dropna()


def trading_metrics(
    equity: pd.Series, totals: dict | None = None, risk_free_rate: float = 0.0
) -> dict:
    """Summary of one equity curve. `totals` comes from the portfolio engine, if any."""
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    out = {
        "start": equity.index[0].date().isoformat(),
        "end": equity.index[-1].date().isoformat(),
        "initial_value": float(equity.iloc[0]),
        "final_value": float(equity.iloc[-1]),
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "cagr": cagr(equity),
        "volatility": volatility(equity),
        "sharpe": sharpe(equity, risk_free_rate),
        "max_drawdown": max_drawdown(equity),
    }
    if totals is not None:
        mean_equity = float(equity.mean())
        out.update(
            {
                "commissions": totals["commissions"],
                "ftt": totals["ftt"],
                "capital_gains_tax": totals["capital_gains_tax"],
                "dividends_gross": totals["dividends_gross"],
                "dividend_tax": totals["dividend_tax"],
                "trades": totals["trades"],
                # one-way turnover: half of what was bought and sold, per year, over the
                # average portfolio value (1 = the whole portfolio replaced once a year)
                "turnover": totals["traded_value"] / 2 / mean_equity / years if years else np.nan,
                "latent_tax": totals["latent_tax"],
                "final_value_after_latent_tax": float(equity.iloc[-1]) - totals["latent_tax"],
            }
        )
    return out


def _values(df: pd.DataFrame) -> np.ndarray:
    v = df.to_numpy(float).ravel()
    return v[np.isfinite(v)]


def forecast_metrics(
    predicted: pd.DataFrame,
    current: pd.DataFrame,
    actual: pd.DataFrame,
    universe: pd.DataFrame,
    min_stocks: int = 5,
) -> dict:
    """Quality of price forecasts on the stocks in `universe` (dates x tickers booleans).

    - mae / rmse: error of the predicted log return, log(predicted / actual);
    - directional_accuracy: share of right up/down calls, on rows where both the
      predicted and the actual move are not zero (undefined for "price unchanged");
    - information_coefficient: mean over dates of the rank correlation between
      predicted and actual returns across stocks.
    """
    idx = predicted.index
    cols = predicted.columns
    cur = current.reindex(index=idx, columns=cols)
    act = actual.reindex(index=idx, columns=cols)
    uni = universe.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    mask = uni & predicted.notna() & cur.notna() & act.notna() & (predicted > 0)

    pred_ret = (predicted / cur - 1).where(mask)
    act_ret = (act / cur - 1).where(mask)
    err = _values(np.log(predicted / act).where(mask))

    moved = mask & (pred_ret != 0) & (act_ret != 0)
    hits = _values((np.sign(pred_ret) == np.sign(act_ret)).astype(float).where(moved))

    ics = []
    for day in idx:
        p, a = pred_ret.loc[day].dropna(), act_ret.loc[day].dropna()
        if len(p) < min_stocks or p.nunique() < 2 or a.nunique() < 2:
            continue
        ics.append(p.rank().corr(a.rank()))
    ics = pd.Series(ics, dtype=float)

    return {
        "observations": int(mask.to_numpy().sum()),
        "mae": float(np.abs(err).mean()) if len(err) else float("nan"),
        "rmse": float(np.sqrt((err**2).mean())) if len(err) else float("nan"),
        "directional_accuracy": float(hits.mean()) if len(hits) else float("nan"),
        "information_coefficient": float(ics.mean()) if len(ics) else float("nan"),
        "ic_days": int(len(ics)),
        "ic_positive_share": float((ics > 0).mean()) if len(ics) else float("nan"),
    }
