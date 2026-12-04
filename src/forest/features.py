"""Input features beyond the returns (increment 27) and their quick screen.

A feature is one value per day and stock, computed only with data up to the close of that
day, so it never looks ahead: a table dates x tickers on the panel calendar, NaN where it
is not known (too little history, missing prices).

The quick screen trains no network. For each feature it measures the information
coefficient (IC) against the log return over the next tuning.horizon_days, as the tuning
does with the forecasts, and the rank correlation between features, to find the ones that
say the same thing. It looks only at features.screen.years, before the validation years on
which the networks are judged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forest.backtest.panel import Panel
from forest.config import Config, FeaturesConfig

# Groups of the ablation: each is tried alone next to the returns.
GROUPS = {
    "prezzo": ("volatility", "momentum"),
    "relativo": ("relative_return",),
    "indice": ("index_return",),
    "volumi": ("volume_ratio", "turnover"),
    "giorno": ("range", "gap", "intraday"),
}
NAMES = tuple(name for names in GROUPS.values() for name in names)
GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}
# The screen compares stocks within each day, so it leaves out index_return, the same for
# every stock, and relative_return, which within a day ranks the stocks exactly like the
# day's return that the networks already read. Only the ablation judges these two.
SCREENED = tuple(n for n in NAMES if n not in ("index_return", "relative_return"))


def _log(values):
    """Natural log; a ratio with a zero or a missing price gives NaN, never an infinity."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(values).replace([np.inf, -np.inf], np.nan)


def feature(panel: Panel, name: str, cfg: FeaturesConfig) -> pd.DataFrame:
    """The feature `name` (one of NAMES) for every day and stock of the panel."""
    adj = panel.adj_close
    if name == "volatility":
        n = cfg.volatility_days
        return _log(_log(adj / adj.shift(1)).rolling(n, min_periods=n).std())
    if name == "momentum":
        return _log(adj / adj.shift(cfg.momentum_days))
    if name == "relative_return":
        returns = _log(adj / adj.shift(1))
        return returns.sub(returns.mean(axis=1), axis=0)  # mean of the stocks with a return
    if name == "index_return":
        # A day without the index (two in 2007-2024 on Yahoo) keeps the level of the day
        # before: a zero return, not a gap that would leave out every window across it.
        market = panel.market.ffill()
        returns = _log(market / market.shift(1)).to_numpy()
        return pd.DataFrame(
            np.repeat(returns[:, None], adj.shape[1], axis=1), index=adj.index, columns=adj.columns
        )
    if name == "volume_ratio":
        n = cfg.volume_days
        past = panel.volume.shift(1).rolling(n, min_periods=n).median()
        return np.log1p(panel.volume) - np.log1p(past)  # log1p: a day without trades is finite
    if name == "turnover":
        n = cfg.volume_days
        return np.log1p((panel.close * panel.volume).rolling(n, min_periods=n).median())
    if name == "range":
        return _log(panel.high / panel.low)
    if name == "gap":
        # Today's open on the adjusted scale against yesterday's adjusted close, so that an
        # ex-dividend day does not look like a fall.
        return _log(panel.open * (adj / panel.close) / adj.shift(1))
    if name == "intraday":
        return _log(panel.close / panel.open)
    raise ValueError(f"unknown feature: {name}")


def daily_ic(x: pd.DataFrame, y: pd.DataFrame, mask: pd.DataFrame, min_stocks: int) -> pd.Series:
    """Rank correlation between `x` and `y` across the stocks of `mask`, day by day, like the
    information coefficient of the forecasts (backtest.metrics.forecast_metrics): days with
    fewer than `min_stocks` stocks or with all values equal are left out."""
    ok = mask & x.notna() & y.notna()
    ic = x.where(ok).rank(axis=1).corrwith(y.where(ok).rank(axis=1), axis=1)
    return ic[ok.sum(axis=1) >= min_stocks].dropna()


def screen(panel: Panel, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IC of each screened feature, overall and by year, and the mean rank correlation
    between features. Every number uses the same sample: tradable stocks, on the days of
    features.screen.years, where the future return and every screened feature are known.
    The panel is cut at the end of the last year, so no return reaches into the next one."""
    fe = cfg.features
    first, last = fe.screen_years
    panel = panel.until(pd.Timestamp(f"{last}-12-31"))
    adj = panel.adj_close
    target = _log(adj.shift(-cfg.tuning.horizon_days) / adj)
    values = {name: feature(panel, name, fe) for name in SCREENED}
    mask = panel.tradable & target.notna()
    for v in values.values():
        mask &= v.notna()
    mask.loc[mask.index.year < first] = False

    rows = []
    for name, v in values.items():
        ic = daily_ic(v, target, mask, fe.min_stocks)
        by_year = ic.groupby(ic.index.year).mean()
        rows.append(
            {
                "feature": name,
                "gruppo": GROUP_OF[name],
                "ic_medio": ic.mean(),
                **{str(year): value for year, value in by_year.items()},
                "anni_stesso_segno": int((np.sign(by_year) == np.sign(ic.mean())).sum()),
                "giorni": len(ic),
            }
        )
    corr = pd.DataFrame(
        [
            [daily_ic(values[a], values[b], mask, fe.min_stocks).mean() for b in SCREENED]
            for a in SCREENED
        ],
        index=pd.Index(SCREENED, name="feature"),
        columns=SCREENED,
    )
    return pd.DataFrame(rows), corr
