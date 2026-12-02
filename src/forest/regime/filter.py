"""BOCPD as a regime filter on any ranking (increment 10).

The filter never ranks stocks: it only decides, each evening, whether the strategy
stays in the market. It plugs into the portfolio engine without changing it:

    rf = load_regime_filter()
    stress = regime_stress(benchmark, panel, rf)        # True = out of the market
    scores, rebalance = apply_regime_filter(scores, rebalance, stress, rf)
    result = simulate(panel, scores, rebalance, bt, start, end)

The stress of day t uses only data up to the close of t, like the models' scores; the
engine acts on it at the next open.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from forest.backtest.panel import Panel
from forest.regime.bocpd import BocpdResult, bocpd
from forest.regime.config import TRIGGERS, RegimeFilterConfig


def market_returns(benchmark: pd.DataFrame | None, panel: Panel | None, series: str) -> pd.Series:
    """Daily log returns of the series the filter watches, on its own calendar.

    - ftse_mib: the index close (load_development_benchmark: columns date, close);
    - equal_weight: mean log return of the stocks tradable at the previous close.
    """
    if series == "ftse_mib":
        if benchmark is None:
            raise ValueError("series ftse_mib needs the benchmark table")
        level = benchmark.set_index("date")["close"].astype(float).sort_index()
        level = level[level > 0].dropna()
        level.index = pd.DatetimeIndex(level.index)
        return np.log(level).diff().dropna().rename("ftse_mib")
    if series == "equal_weight":
        if panel is None:
            raise ValueError("series equal_weight needs the panel")
        log_ret = np.log(panel.adj_close).diff()
        held = panel.tradable.shift(1, fill_value=False).astype(bool)
        return log_ret.where(held).mean(axis=1).dropna().rename("equal_weight")
    raise ValueError(f"unknown series {series}")


def regime_signals(returns: pd.Series, rf: RegimeFilterConfig) -> pd.DataFrame:
    """BOCPD summaries and the stress of each trigger, on the calendar of `returns`."""
    res: BocpdResult = bocpd(returns.to_numpy(float), rf.bocpd)
    sig = pd.DataFrame(
        {
            "return": returns.to_numpy(float),
            "regime_mean": res.regime_mean,
            "regime_vol": res.regime_vol,
            "expected_run": res.expected_run,
            "map_run": res.map_run,
            "p_recent": res.p_recent,
            "p_new": res.p_new,
        },
        index=returns.index,
    )
    # Historical volatility of all returns up to t (today's included): the reference
    # the regime volatility is compared with.
    sig["hist_vol"] = returns.expanding(min_periods=rf.warmup_days).std()
    warm = np.arange(len(sig)) >= rf.warmup_days - 1
    sig["stress_volatility"] = warm & (sig["regime_vol"] > rf.vol_multiplier * sig["hist_vol"])
    sig["stress_trend"] = warm & (sig["regime_mean"] < rf.trend_threshold)
    sig["stress_changepoint"] = warm & (sig["p_recent"] > rf.changepoint_min_prob)
    return sig


def with_min_off_days(raw_stress: pd.Series, min_off_days: int) -> pd.Series:
    """Hysteresis: once out of the market, stay out at least `min_off_days` days
    (the exit day included), then go back in on the first day without stress."""
    raw = raw_stress.fillna(False).to_numpy(bool)
    out = np.zeros(len(raw), dtype=bool)
    off_until = -1
    for i, s in enumerate(raw):
        if s and not (i > 0 and out[i - 1]):
            off_until = i + min_off_days - 1
        out[i] = s or i <= off_until
    return pd.Series(out, index=raw_stress.index, name="stress")


def align_to(stress: pd.Series, dates: Iterable[pd.Timestamp]) -> pd.Series:
    """State known at the close of each date: the last value on or before it, no stress
    before the first value."""
    dates = pd.DatetimeIndex(dates)
    s = stress.astype(float)
    s = s.reindex(s.index.union(dates)).ffill().reindex(dates)
    return (s.fillna(0.0) > 0.5).rename("stress")


def regime_stress(
    benchmark: pd.DataFrame | None,
    panel: Panel,
    rf: RegimeFilterConfig,
    trigger: str | None = None,
) -> pd.Series:
    """True on the panel dates when the filter keeps the strategy out of the market
    (hysteresis included). Day t uses only data up to the close of t."""
    trigger = trigger or rf.trigger
    if trigger not in TRIGGERS:
        raise ValueError(f"unknown trigger {trigger}")
    sig = regime_signals(market_returns(benchmark, panel, rf.series), rf)
    stress = with_min_off_days(sig[f"stress_{trigger}"], rf.min_off_days)
    return align_to(stress, panel.dates)


def apply_regime_filter(
    scores: pd.DataFrame,
    rebalance_dates: Iterable[pd.Timestamp],
    stress: pd.Series,
    rf: RegimeFilterConfig,
    tradable: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """Gate a ranking with the regime stress, for portfolio.simulate.

    - cash: no scores on stress days, so the engine sells everything at the next open
      and buys nothing until the stress ends;
    - freeze: no rebalancing on stress days, positions are kept as they are;
    - reduce: on stress days only the best `reduced_top_n` scores (among `tradable`
      stocks, if given) stay, so the portfolio shrinks to that many stocks.

    The days the stress starts or ends are added to the rebalancing days, so the
    portfolio reacts the next morning, also for the 5-day horizon.
    """
    rebalance = pd.DatetimeIndex(rebalance_dates)
    off_s = align_to(stress, scores.index)
    off = off_s.to_numpy(bool)
    switch = scores.index[off != np.r_[False, off[:-1]]]
    out = scores.copy()
    if rf.action == "cash":
        out.loc[off] = np.nan
        days = rebalance.union(switch)
    elif rf.action == "freeze":
        kept = rebalance[~align_to(stress, rebalance).to_numpy(bool)]
        days = kept.union(switch[~off_s.loc[switch].to_numpy(bool)])
    elif rf.action == "reduce":
        eligible = scores
        if tradable is not None:
            ok = tradable.reindex_like(scores).fillna(False).astype(bool)
            eligible = scores.where(ok)
        rank = eligible.rank(axis=1, ascending=False, method="first")
        out.loc[off] = scores.where(rank <= rf.reduced_top_n).loc[off]
        days = rebalance.union(switch)
    else:
        raise ValueError(f"unknown action {rf.action}")
    return out, days
