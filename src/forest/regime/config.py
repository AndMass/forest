"""The `regime_filter` section of configs/default.yaml (increment 10).

It is read here, next to the filter, so that the model increments developed in
parallel can change forest.config without touching this section.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from forest.config import ConfigError
from forest.paths import CONFIG_DIR
from forest.regime.bocpd import BocpdParams

KNOWN_METHODS = {"bocpd"}
KNOWN_SERIES = {"ftse_mib", "equal_weight"}
TRIGGERS = ("volatility", "trend", "changepoint")
ACTIONS = ("cash", "freeze", "reduce")


@dataclass(frozen=True)
class RegimeFilterConfig:
    method: str
    series: str
    bocpd: BocpdParams
    warmup_days: int  # returns needed before any stress can be signalled
    trigger: str
    vol_multiplier: float  # volatility: regime vol above multiplier x historical vol
    trend_threshold: float  # trend: regime mean daily return below this
    changepoint_min_prob: float  # changepoint: P(regime started recently) above this
    action: str
    reduced_top_n: int
    min_off_days: int


def parse_regime_filter(raw: dict[str, Any]) -> RegimeFilterConfig:
    b = raw["bocpd"]
    p = b["prior"]
    return RegimeFilterConfig(
        method=raw["method"],
        series=raw["series"],
        bocpd=BocpdParams(
            expected_run_days=float(b["expected_run_days"]),
            max_run_length=int(b["max_run_length"]),
            prior_mean=float(p["mean"]),
            prior_kappa=float(p["kappa"]),
            prior_alpha=float(p["alpha"]),
            prior_daily_vol=float(p["daily_vol"]),
            recent_days=int(b["recent_days"]),
        ),
        warmup_days=int(raw["warmup_days"]),
        trigger=raw["trigger"],
        vol_multiplier=float(raw["volatility"]["multiplier"]),
        trend_threshold=float(raw["trend"]["threshold"]),
        changepoint_min_prob=float(raw["changepoint"]["min_prob"]),
        action=raw["action"],
        reduced_top_n=int(raw["reduced_top_n"]),
        min_off_days=int(raw["min_off_days"]),
    )


def validate_regime_filter(rf: RegimeFilterConfig, top_n: int | None = None) -> None:
    errors = []
    if rf.method not in KNOWN_METHODS:
        errors.append(f"regime_filter.method must be one of {sorted(KNOWN_METHODS)}")
    if rf.series not in KNOWN_SERIES:
        errors.append(f"regime_filter.series must be one of {sorted(KNOWN_SERIES)}")
    try:
        rf.bocpd.validate()
    except ValueError as exc:
        errors.append(f"regime_filter.bocpd: {exc}")
    if rf.warmup_days < 2:
        errors.append("regime_filter.warmup_days must be >= 2")
    if rf.trigger not in TRIGGERS:
        errors.append(f"regime_filter.trigger must be one of {list(TRIGGERS)}")
    if rf.vol_multiplier <= 0:
        errors.append("regime_filter.volatility.multiplier must be > 0")
    if not 0 < rf.changepoint_min_prob < 1:
        errors.append("regime_filter.changepoint.min_prob must be in (0, 1)")
    if rf.action not in ACTIONS:
        errors.append(f"regime_filter.action must be one of {list(ACTIONS)}")
    if rf.reduced_top_n < 0 or (top_n is not None and rf.reduced_top_n >= top_n):
        errors.append("regime_filter.reduced_top_n must be in [0, backtest.top_n)")
    if rf.min_off_days < 1:
        errors.append("regime_filter.min_off_days must be >= 1")
    if errors:
        raise ConfigError("; ".join(errors))


def load_regime_filter(path: str | Path | None = None) -> RegimeFilterConfig:
    """Read and validate the `regime_filter` section (default: configs/default.yaml)."""
    path = Path(path) if path is not None else CONFIG_DIR / "default.yaml"
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if "regime_filter" not in raw:
        raise ConfigError(f"{path} has no regime_filter section")
    rf = parse_regime_filter(raw["regime_filter"])
    validate_regime_filter(rf, raw.get("backtest", {}).get("top_n"))
    return rf
