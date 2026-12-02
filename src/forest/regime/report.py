"""Backtest a ranking with and without the regime filter, and chart the regimes.

The loading of the models' saved predictions and the combinations live in increment
11: here the filter is tried on any `scores` table, e.g. the momentum baseline.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from forest.backtest.metrics import annual_returns, trading_metrics
from forest.backtest.panel import Panel
from forest.backtest.portfolio import BacktestResult, simulate
from forest.config import BacktestConfig
from forest.regime.config import RegimeFilterConfig
from forest.regime.filter import apply_regime_filter


def stress_spells(stress: pd.Series) -> pd.DataFrame:
    """Each run of consecutive stress days: first day, last day, length in trading days."""
    s = stress.fillna(False).to_numpy(bool)
    edges = np.flatnonzero(np.diff(np.r_[0, s.astype(int), 0]))
    rows = [
        (stress.index[a], stress.index[b - 1], int(b - a))
        for a, b in zip(edges[::2], edges[1::2], strict=True)
    ]
    return pd.DataFrame(rows, columns=["start", "end", "days"])


def stress_stats(stress: pd.Series) -> dict:
    spells = stress_spells(stress)
    return {
        "days": int(len(stress)),
        "stress_share": float(stress.mean()) if len(stress) else float("nan"),
        "exits": int(len(spells)),
        "mean_spell_days": float(spells["days"].mean()) if len(spells) else 0.0,
        "longest_spell_days": int(spells["days"].max()) if len(spells) else 0,
    }


def filtered_name(base: str, trigger: str, action: str) -> str:
    return f"{base}+bocpd_{trigger}_{action}"


@dataclass
class FilterComparison:
    equity: pd.DataFrame
    trading: pd.DataFrame
    annual: pd.DataFrame
    results: dict[str, BacktestResult] = field(default_factory=dict)


def compare_filters(
    panel: Panel,
    bt: BacktestConfig,
    scores: pd.DataFrame,
    rebalance: Iterable[pd.Timestamp],
    start: pd.Timestamp,
    end: pd.Timestamp,
    stresses: dict[str, pd.Series],
    rf: RegimeFilterConfig,
    base: str,
    actions: Sequence[str] | None = None,
) -> FilterComparison:
    """Backtest `scores` as they are and gated by each trigger's stress and action."""
    rebalance = pd.DatetimeIndex(list(rebalance))
    runs = {base: simulate(panel, scores, rebalance, bt, start, end, name=base)}
    rows = [{"strategy": base, "base": base, "trigger": "none", "action": "none"}]
    for trigger, stress in stresses.items():
        for action in actions or [rf.action]:
            name = filtered_name(base, trigger, action)
            s, r = apply_regime_filter(
                scores, rebalance, stress, replace(rf, action=action), panel.tradable
            )
            runs[name] = simulate(panel, s, r, bt, start, end, name=name)
            st = stress_stats(stress.loc[start:end])
            rows.append(
                {
                    "strategy": name,
                    "base": base,
                    "trigger": trigger,
                    "action": action,
                    "stress_share": st["stress_share"],
                    "exits": st["exits"],
                }
            )
    equity = pd.DataFrame({n: r.equity for n, r in runs.items()})
    metrics = [
        trading_metrics(equity[n], runs[n].totals, bt.risk_free_rate) for n in equity.columns
    ]
    trading = pd.concat([pd.DataFrame(rows), pd.DataFrame(metrics)], axis=1)
    annual = pd.DataFrame({n: annual_returns(equity[n]) for n in equity.columns})
    annual.index.name = "year"
    return FilterComparison(equity=equity, trading=trading, annual=annual, results=runs)


# Same palette and inks as forest.reports.backtest.
LEVEL = "#257de0"
THRESHOLD = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SHADE = "#bdbdbd"
TRADING_DAYS = 252
TRIGGER_LABELS = {
    "volatility": "volatilità alta",
    "trend": "rendimento negativo",
    "changepoint": "cambio di regime recente",
}


def _it(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def plot_regime(
    signals: pd.DataFrame,
    stress: pd.Series,
    rf: RegimeFilterConfig,
    out_path: Path,
    title: str,
) -> Path:
    """Index level with the stress periods shaded, the regime volatility against the
    stress threshold, and the probability that the regime started recently."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker
    from matplotlib.patches import Patch

    idx = signals.index
    level = np.exp(signals["return"].fillna(0.0).cumsum()) * 100
    vol = signals["regime_vol"] * np.sqrt(TRADING_DAYS) * 100
    limit = rf.vol_multiplier * signals["hist_vol"] * np.sqrt(TRADING_DAYS) * 100
    spells = stress_spells(stress.reindex(idx).fillna(False).astype(bool))

    fig, axes = plt.subplots(
        3, 1, figsize=(11, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1.3, 1]}
    )
    fig.patch.set_facecolor("white")
    top, mid, bottom = axes
    for ax in axes:
        for row in spells.itertuples():
            ax.axvspan(row.start, row.end, color=SHADE, alpha=0.35, lw=0)

    top.plot(idx, level, color=LEVEL, lw=1.6)
    top.set_yscale("log")
    top.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    top.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    top.yaxis.set_minor_formatter(ticker.NullFormatter())
    top.set_ylabel("Livello (inizio = 100, scala log)", color=MUTED)
    top.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    shade = Patch(color=SHADE, alpha=0.6, label=f"Fuori mercato ({TRIGGER_LABELS[rf.trigger]})")
    top.legend(
        handles=[shade],
        loc="upper left",
        frameon=False,
        fontsize=9,
        labelcolor=TEXT,
    )

    mid.plot(idx, vol, color=LEVEL, lw=1.4, label="Volatilità del regime")
    mid.plot(
        idx,
        limit,
        color=THRESHOLD,
        lw=1.4,
        ls="--",
        label=f"Soglia: {_it(rf.vol_multiplier)} × volatilità storica",
    )
    mid.set_ylabel("Volatilità annua (%)", color=MUTED)
    mid.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)

    bottom.plot(idx, signals["p_recent"], color=LEVEL, lw=1.0)
    bottom.axhline(
        rf.changepoint_min_prob,
        color=THRESHOLD,
        lw=1.2,
        ls="--",
        label=f"Soglia della regola sul cambio recente: {_it(rf.changepoint_min_prob)}",
    )
    bottom.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    bottom.set_ylim(0, 1)
    bottom.set_ylabel(
        f"P(regime iniziato\nda ≤ {rf.bocpd.recent_days} giorni)", color=MUTED, fontsize=9
    )

    for ax in axes:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
