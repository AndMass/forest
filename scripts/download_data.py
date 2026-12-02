"""Download 20 years of daily OHLCV for every stock listed on Euronext Milan.

Usage:  python scripts/download_data.py [--out data/raw]
Writes universe.csv, ohlcv.parquet, benchmark.parquet, quality.csv and
download_report.json. The holdout is separated later (increment 3).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from forest.config import load_config
from forest.data.pipeline import run_download
from forest.paths import RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR, help="output directory")
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    summary = run_download(load_config(args.config), args.out)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
