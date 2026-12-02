"""Seal the holdout and clean the development data (increment 3).

Usage:  python scripts/prepare_data.py
Reads data/raw/ (as written by download_data.py), moves the complete download into
data/holdout/ (sealed), writes data/processed/dev.parquet and the reports in
artifacts/reports/data_preparation/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from forest.config import load_config
from forest.data.prepare import run_prepare
from forest.paths import ARTIFACTS_DIR, HOLDOUT_DIR, PROCESSED_DIR, RAW_DIR

REPORTS_DIR = ARTIFACTS_DIR / "reports" / "data_preparation"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    parser.add_argument("--charts", action="store_true", help="also draw the jumps to review")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = run_prepare(cfg, RAW_DIR, HOLDOUT_DIR, PROCESSED_DIR, REPORTS_DIR)
    if args.charts:
        from forest.reports.jumps import plot_jumps_to_review

        plot_jumps_to_review(PROCESSED_DIR, REPORTS_DIR, REPORTS_DIR / "jumps_to_review.png", cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
