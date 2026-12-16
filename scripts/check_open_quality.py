"""Checks behind docs/incremento-39-note.md: how reliable Yahoo's open is in the development
data, and how much the overnight gap and the intraday return say about the 5-day target from
the close and from tomorrow's open. No network is trained and the holdout is never read.
Under a minute.

Usage:
    uv run python scripts/check_open_quality.py

Prints the tables; writes nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from forest.backtest.panel import build_panel, future_price
from forest.config import load_config
from forest.data.prepare import load_development
from forest.data.quality import open_flags
from forest.features import daily_ic, feature
from forest.paths import HOLDOUT_DIR, PROCESSED_DIR
from forest.series_checks import newey_west_t

CHECKS = [
    "missing",
    "outside_range",
    "zero_volume",
    "open_is_prev_close",
    "close_is_prev_close",
    "open_is_close",
    "spike",
]


def show(title: str, table: pd.DataFrame | pd.Series, digits: int = 2) -> None:
    print(f"\n{title}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.round(digits).to_string())


def log(x: pd.DataFrame) -> pd.DataFrame:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x).replace([np.inf, -np.inf], np.nan)


def main() -> None:
    cfg = load_config()
    dev = load_development(PROCESSED_DIR, HOLDOUT_DIR)
    flags = open_flags(dev)
    tradable = flags["tradable"]
    on = flags[tradable]

    show(
        "Aperture: % delle righe valide e dei giorni acquistabili",
        pd.DataFrame(
            {
                "righe valide %": 100 * flags[CHECKS].mean(),
                "acquistabili %": 100 * on[CHECKS].mean(),
                "giorni acquistabili": on[CHECKS].sum(),
            }
        ),
    )
    show(
        "Per anno, giorni acquistabili (%)",
        100 * on.groupby(on["date"].dt.year)[CHECKS].mean(),
    )
    moved = on[~on["zero_volume"]]
    show(
        "Spostamento dalla chiusura di ieri in tick (stima), giorni acquistabili con scambi (%)",
        pd.DataFrame(
            {
                f"{k} tick": [
                    100 * moved["gap_ticks"].eq(k).mean(),
                    100 * moved["close_ticks"].eq(k).mean(),
                ]
                for k in range(4)
            },
            index=["apertura", "chiusura"],
        ),
    )
    turnover = dev.loc[on.index, "median_turnover_past"]
    quintile = pd.qcut(
        turnover.rank(method="first"),
        5,
        labels=["1 (meno liquidi)", "2", "3", "4", "5 (più liquidi)"],
    )
    show(
        "Per liquidità (quinti del controvalore mediano), giorni acquistabili (%)",
        100
        * on.groupby(quintile, observed=True)[["open_is_prev_close", "close_is_prev_close"]].mean(),
    )
    show("Aperture a picco nei giorni acquistabili", on.loc[on["spike"], ["date", "ticker"]])

    panel = build_panel(dev)
    h, fe = cfg.tuning.horizon_days, cfg.features
    first, last_screen = fe.screen_years
    rows = []
    for last in (last_screen, max(cfg.tuning.years)):
        p = panel.until(pd.Timestamp(f"{last}-12-31"))  # no target reaches into the next year
        adj = p.adj_close
        inputs = {
            "rendimento del giorno": log(adj / adj.shift(1)),
            "gap": feature(p, "gap", fe),
            "intraday": feature(p, "intraday", fe),
        }
        for kind in ("close_price", "from_open"):
            target = log(future_price(p, h, kind) / adj)
            mask = p.tradable & target.notna()
            for x in inputs.values():
                mask &= x.notna()
            mask.loc[mask.index.year < first] = False
            for name, x in inputs.items():
                ic = daily_ic(x, target, mask, fe.min_stocks)
                by_year = ic.groupby(ic.index.year).mean()
                rows.append(
                    {
                        "anni": f"{first}-{last}",
                        "obiettivo": kind,
                        "ingresso": name,
                        "ic": ic.mean(),
                        "t newey-west": newey_west_t(ic, 2 * h),
                        "anni stesso segno": f"{(np.sign(by_year) == np.sign(ic.mean())).sum()}"
                        f"/{len(by_year)}",
                    }
                )
    show(f"IC con il rendimento a {h} giorni, titoli acquistabili", pd.DataFrame(rows), 4)


if __name__ == "__main__":
    main()
