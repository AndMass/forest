"""How well the forecasts suit the strategy (increment 30, points 6 and 8 of the interview).

- calibration: the forecasts of the tradable stocks, (day, stock) pairs, split into groups
  of equal size from the lowest to the highest predicted return. For each group, the mean
  predicted return next to the realized one, measured from today's close (what the model
  predicts) and from tomorrow's open (the price we buy at). The gap between the two is the
  part of the move that happens overnight, before we can buy;
- signals: forecasts above the cost of a round trip, the only ones worth a purchase. How
  many there are, how often the stock then rose more than the costs from the open, and the
  mean return from the open net of the costs.
"""

from __future__ import annotations

import pandas as pd

from forest.backtest.panel import Panel


def realized_returns(panel: Panel, horizon: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return to the adjusted close `horizon` days later, from today's close and from
    tomorrow's open (on the adjusted scale, so a dividend is not a loss)."""
    adj = panel.adj_close
    adj_open = panel.open * adj / panel.close
    later = adj.shift(-horizon)
    return later / adj - 1, later / adj_open.shift(-1) - 1


def _pairs(predicted_returns: pd.DataFrame, panel: Panel, horizon: int) -> pd.DataFrame:
    from_close, from_open = realized_returns(panel, horizon)
    idx, cols = predicted_returns.index, predicted_returns.columns
    table = pd.DataFrame(
        {
            "predicted": predicted_returns.stack(),
            "from_close": from_close.reindex(index=idx, columns=cols).stack(),
            "from_open": from_open.reindex(index=idx, columns=cols).stack(),
            "tradable": panel.tradable.reindex(index=idx, columns=cols).stack(),
        }
    )
    table = table[table["tradable"].fillna(False).astype(bool)].dropna()
    return table.drop(columns="tradable")


def calibration(
    predicted_returns: pd.DataFrame, panel: Panel, horizon: int, bins: int
) -> pd.DataFrame:
    pairs = _pairs(predicted_returns, panel, horizon)
    group = pd.qcut(pairs["predicted"].rank(method="first"), bins, labels=False) + 1
    out = pairs.groupby(group).agg(
        observations=("predicted", "size"),
        predicted=("predicted", "mean"),
        realized_from_close=("from_close", "mean"),
        realized_from_open=("from_open", "mean"),
    )
    out.index.name = "group"
    return out.reset_index()


def signals(
    predicted_returns: pd.DataFrame, panel: Panel, horizon: int, threshold: float
) -> pd.DataFrame:
    """One row per year and one for the whole period."""
    pairs = _pairs(predicted_returns, panel, horizon)
    days = pairs.index.get_level_values(0)
    pairs = pairs.assign(year=days.year.astype(str), day=days)
    rows = []
    for year, part in [*pairs.groupby("year"), ("all", pairs)]:
        hits = part[part["predicted"] > threshold]
        rows.append(
            {
                "year": year,
                "days": int(part["day"].nunique()),
                "signals": int(len(hits)),
                "signals_per_day": len(hits) / part["day"].nunique(),
                "hit_rate": float((hits["from_open"] > threshold).mean()) if len(hits) else None,
                "mean_net_from_open": float((hits["from_open"] - threshold).mean())
                if len(hits)
                else None,
            }
        )
    return pd.DataFrame(rows)
