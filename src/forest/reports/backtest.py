"""Equity and drawdown chart of the strategies in a backtest report."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from forest.backtest.metrics import drawdown

# Categorical slots in fixed order (same palette as the other reports).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _euro(value: float) -> str:
    return f"{value:,.0f} €".replace(",", ".")


def _end_labels(ax, equity: pd.DataFrame, labels: dict[str, str]) -> None:
    """Name and final value of each series at its right end, spread so they never overlap."""
    import numpy as np

    last = equity.iloc[-1]
    lo, hi = np.log10(ax.get_ylim())
    gap = 0.045 * (hi - lo)
    order = np.argsort(np.log10(last.to_numpy()))
    pos = np.log10(last.to_numpy())[order]
    for k in range(1, len(pos)):
        pos[k] = max(pos[k], pos[k - 1] + gap)
    for k, col in zip(range(len(pos)), equity.columns[order], strict=True):
        ax.annotate(
            f"{labels.get(col, col)}  {_euro(last[col])}",
            xy=(equity.index[-1], last[col]),
            xytext=(equity.index[-1] + pd.Timedelta(days=60), 10 ** pos[k]),
            textcoords="data",
            va="center",
            fontsize=9,
            color=TEXT,
        )


def plot_equity(equity: pd.DataFrame, labels: dict[str, str], out_path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    fig.patch.set_facecolor("white")
    for k, name in enumerate(equity.columns):
        color = SERIES[k % len(SERIES)]
        top.plot(equity.index, equity[name], color=color, lw=2, label=labels.get(name, name))
        bottom.plot(equity.index, drawdown(equity[name]) * 100, color=color, lw=1.2)
    top.set_yscale("log")
    _end_labels(top, equity, labels)
    top.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5)))
    top.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: _euro(v)))
    top.yaxis.set_minor_formatter(ticker.NullFormatter())
    top.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    top.set_ylabel("Valore del portafoglio (scala log)", color=MUTED)
    top.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=TEXT)
    bottom.set_ylabel("Perdita dal massimo (%)", color=MUTED)
    bottom.axhline(0, color=MUTED, lw=0.8)

    for ax in (top, bottom):
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
    top.set_xlim(equity.index[0], equity.index[-1] + pd.Timedelta(days=1000))
    years = range(equity.index[0].year, equity.index[-1].year + 1, 2)
    bottom.xaxis.set_major_locator(
        ticker.FixedLocator([matplotlib.dates.date2num(pd.Timestamp(y, 1, 1)) for y in years])
    )
    bottom.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
