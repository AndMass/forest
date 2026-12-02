"""Download 20 years of daily OHLCV for every stock listed on Euronext Milan.

Usage:  python scripts/download_data.py [--out data/raw]
Writes universe.csv, ohlcv.parquet, benchmark.parquet, quality.csv and
download_report.json, then seals the holdout: the complete files move to
data/holdout/ and data/raw/ keeps development dates only.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from forest.config import load_config
from forest.data.holdout import seal_holdout
from forest.data.pipeline import run_download
from forest.paths import HOLDOUT_DIR, RAW_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RAW_DIR, help="output directory")
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    cfg = load_config(args.config)
    summary = run_download(cfg, args.out)
    seal = seal_holdout(cfg, args.out, HOLDOUT_DIR)
    print(json.dumps({"tickers": summary["with_data"], "missing": summary["missing"]}, indent=2))
    print(f"Holdout sigillato in {HOLDOUT_DIR}; sviluppo fino al {seal['last_dev_date']}")


if __name__ == "__main__":
    main()
