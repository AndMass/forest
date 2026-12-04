"""Quick screen of the input features (increment 27), without networks: a couple of minutes
on the Mac.

Usage:
    uv run python scripts/screen_features.py

For each feature, the information coefficient (IC) against the log return over
tuning.horizon_days, day by day on the tradable stocks, over features.screen.years (before
the validation years of the tuning); then the mean rank correlation between features.

Results in artifacts/features/: screen_ic.csv (IC overall and by year) and
screen_correlations.csv (feature against feature).
"""

from __future__ import annotations

import pandas as pd

from forest.backtest.panel import build_panel
from forest.config import load_config
from forest.data.prepare import load_development
from forest.features import screen
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR


def main() -> None:
    cfg = load_config()
    panel = build_panel(load_development(PROCESSED_DIR, HOLDOUT_DIR))
    ic, corr = screen(panel, cfg)
    out = ARTIFACTS_DIR / "features"
    out.mkdir(parents=True, exist_ok=True)
    ic.to_csv(out / "screen_ic.csv", index=False)
    corr.to_csv(out / "screen_correlations.csv")
    first, last = cfg.features.screen_years
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(f"IC con il rendimento a {cfg.tuning.horizon_days} giorni, {first}-{last}:")
        print(ic.to_string(index=False))
        print("\nCorrelazione di rango media tra feature:")
        print(corr.to_string())
    print(f"\nrisultati in {out}")


if __name__ == "__main__":
    main()
