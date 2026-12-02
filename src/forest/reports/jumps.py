"""Small multiples of the large price jumps kept in the data, for a visual check."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from forest.config import Config
from forest.data.prepare import load_development
from forest.paths import HOLDOUT_DIR

SERIES = "#257de0"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
WINDOW_DAYS = 60  # trading days shown before and after each jump


def plot_jumps_to_review(
    processed_dir: Path, reports_dir: Path, out_path: Path, cfg: Config, cols: int = 5
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import ticker

    jumps = pd.read_csv(reports_dir / "jumps_to_review.csv", parse_dates=["prev_date", "date"])
    jumps = jumps.head(cfg.cleaning.review_top_jumps)
    dev = load_development(processed_dir, HOLDOUT_DIR)

    rows = max(1, math.ceil(len(jumps) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 2.3), squeeze=False)
    fig.patch.set_facecolor("white")
    for ax in axes.flat[len(jumps) :]:
        ax.set_visible(False)

    for ax, (_, j) in zip(axes.flat, jumps.iterrows(), strict=False):
        full = dev.loc[dev["ticker"] == j["ticker"]].set_index("date")["adj_close"]
        valid = full.dropna()
        # Pick the window on valid days, then plot every day so missing stretches show as gaps.
        pos = valid.index.get_indexer([j["date"]])[0]
        first = valid.index[max(0, pos - WINDOW_DAYS)]
        last = valid.index[min(len(valid) - 1, pos + WINDOW_DAYS)]
        window = full.loc[first:last]
        ax.plot(window.index, window.values, color=SERIES, linewidth=1.6)
        ax.axvline(j["date"], color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_title(
            f"{j['ticker']}  {j['date']:%d/%m/%Y}  {j['change_pct']:+.0f}%",
            fontsize=9,
            color=TEXT,
            loc="left",
        )
        ax.tick_params(labelsize=7, colors=MUTED, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m/%y"))
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)

    fig.suptitle(
        "Salti oltre il 40% tenuti nei dati: chiusura aggiustata, 60 giorni di borsa prima e "
        "dopo (scala logaritmica; i vuoti sono giorni mancanti)",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
