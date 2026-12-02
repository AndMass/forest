"""Load and validate the project configuration (configs/default.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from forest.paths import CONFIG_DIR

KNOWN_MODELS = {"lstm", "gru", "tft", "deepar", "neuralprophet"}
KNOWN_COMBINATIONS = {"mean", "stacking", "bocpd_filter"}
KNOWN_WINDOWS = {"expanding", "rolling"}
KNOWN_REBALANCE = {"every_horizon"}


class ConfigError(ValueError):
    """Raised when the configuration is inconsistent."""


@dataclass(frozen=True)
class DataConfig:
    source: str
    market: str
    listed_only: bool
    start: date
    end: date | None
    min_median_turnover_eur: float
    price_column: str
    benchmark: str


@dataclass(frozen=True)
class HoldoutConfig:
    start: date
    gap_days: int
    unseal_env: str


@dataclass(frozen=True)
class CleaningConfig:
    jump_threshold: float
    spike_revert_days: int
    spike_revert_tolerance: float
    split_ratio_min: float
    suspension_min_days: int
    review_top_jumps: int


@dataclass(frozen=True)
class EligibilityConfig:
    liquidity_window_days: int
    min_history_days: int


@dataclass(frozen=True)
class TargetConfig:
    kind: str
    horizons_days: tuple[int, ...]

    @property
    def max_horizon(self) -> int:
        return max(self.horizons_days)


@dataclass(frozen=True)
class ModelsConfig:
    global_: bool
    enabled: tuple[str, ...]
    regime_filter: str | None


@dataclass(frozen=True)
class WindowConfig:
    kind: str
    years: int | None = None


@dataclass(frozen=True)
class CostsConfig:
    commission_rate: float
    commission_min_eur: float
    commission_max_eur: float
    capital_gains_tax: float
    loss_carryforward_years: int
    financial_transaction_tax: float


@dataclass(frozen=True)
class BacktestConfig:
    side: str
    top_n: int
    rebalance: str
    windows: tuple[WindowConfig, ...]
    retrain_every: str
    initial_capital_eur: float
    costs: CostsConfig
    metrics: tuple[str, ...]


@dataclass(frozen=True)
class ComputeConfig:
    device: str
    seed: int


@dataclass(frozen=True)
class Config:
    data: DataConfig
    holdout: HoldoutConfig
    cleaning: CleaningConfig
    eligibility: EligibilityConfig
    target: TargetConfig
    models: ModelsConfig
    combinations: tuple[str, ...]
    backtest: BacktestConfig
    compute: ComputeConfig


def _date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _parse(raw: dict[str, Any]) -> Config:
    sections = ("data", "holdout", "cleaning", "eligibility", "target", "models", "backtest")
    d, h, cl, el, t, m, b = (raw[k] for k in sections)
    c = raw["compute"]
    costs = b["costs"]
    return Config(
        data=DataConfig(
            source=d["source"],
            market=d["market"],
            listed_only=bool(d["listed_only"]),
            start=_date(d["start"]),
            end=_date(d.get("end")),
            min_median_turnover_eur=float(d["min_median_turnover_eur"]),
            price_column=d["price_column"],
            benchmark=d["benchmark"],
        ),
        holdout=HoldoutConfig(
            start=_date(h["start"]), gap_days=int(h["gap_days"]), unseal_env=h["unseal_env"]
        ),
        cleaning=CleaningConfig(
            jump_threshold=float(cl["jump_threshold"]),
            spike_revert_days=int(cl["spike_revert_days"]),
            spike_revert_tolerance=float(cl["spike_revert_tolerance"]),
            split_ratio_min=float(cl["split_ratio_min"]),
            suspension_min_days=int(cl["suspension_min_days"]),
            review_top_jumps=int(cl["review_top_jumps"]),
        ),
        eligibility=EligibilityConfig(
            liquidity_window_days=int(el["liquidity_window_days"]),
            min_history_days=int(el["min_history_days"]),
        ),
        target=TargetConfig(
            kind=t["kind"], horizons_days=tuple(int(x) for x in t["horizons_days"])
        ),
        models=ModelsConfig(
            global_=bool(m["global"]),
            enabled=tuple(m["enabled"]),
            regime_filter=m.get("regime_filter"),
        ),
        combinations=tuple(raw.get("combinations", ())),
        backtest=BacktestConfig(
            side=b["side"],
            top_n=int(b["top_n"]),
            rebalance=b["rebalance"],
            windows=tuple(WindowConfig(kind=w["kind"], years=w.get("years")) for w in b["windows"]),
            retrain_every=b["retrain_every"],
            initial_capital_eur=float(b["initial_capital_eur"]),
            costs=CostsConfig(
                commission_rate=float(costs["commission_rate"]),
                commission_min_eur=float(costs["commission_min_eur"]),
                commission_max_eur=float(costs["commission_max_eur"]),
                capital_gains_tax=float(costs["capital_gains_tax"]),
                loss_carryforward_years=int(costs["loss_carryforward_years"]),
                financial_transaction_tax=float(costs["financial_transaction_tax"]),
            ),
            metrics=tuple(b["metrics"]),
        ),
        compute=ComputeConfig(device=c["device"], seed=int(c["seed"])),
    )


def validate(cfg: Config) -> None:
    """Raise ConfigError if the configuration breaks one of the agreed rules."""
    errors: list[str] = []

    if cfg.data.end is not None and cfg.data.end <= cfg.data.start:
        errors.append("data.end must be after data.start")
    if cfg.holdout.start <= cfg.data.start:
        errors.append("holdout.start must be after data.start")
    horizons = cfg.target.horizons_days
    if not horizons or min(horizons) < 1:
        errors.append("target.horizons_days must be a non-empty list of values >= 1")
    elif len(set(horizons)) != len(horizons):
        errors.append("target.horizons_days must not contain duplicates")
    # The gap keeps the last training labels from peeking into the holdout.
    elif cfg.holdout.gap_days < cfg.target.max_horizon:
        errors.append("holdout.gap_days must be >= the longest horizon in target.horizons_days")

    if cfg.holdout.gap_days < 0:
        errors.append("holdout.gap_days must be >= 0")
    if not cfg.holdout.unseal_env:
        errors.append("holdout.unseal_env must name an environment variable")

    cl = cfg.cleaning
    if cl.jump_threshold <= 0:
        errors.append("cleaning.jump_threshold must be > 0")
    if cl.spike_revert_days < 1:
        errors.append("cleaning.spike_revert_days must be >= 1")
    if not 0 < cl.spike_revert_tolerance < cl.jump_threshold:
        errors.append("cleaning.spike_revert_tolerance must be in (0, jump_threshold)")
    if cl.split_ratio_min <= 1 + cl.jump_threshold:
        errors.append("cleaning.split_ratio_min must exceed 1 + jump_threshold")
    if cl.suspension_min_days < 1:
        errors.append("cleaning.suspension_min_days must be >= 1")
    el = cfg.eligibility
    if el.liquidity_window_days < 1 or el.min_history_days < 1:
        errors.append("eligibility windows must be >= 1 day")

    unknown_models = set(cfg.models.enabled) - KNOWN_MODELS
    if unknown_models:
        errors.append(f"unknown models: {sorted(unknown_models)}")
    unknown_combos = set(cfg.combinations) - KNOWN_COMBINATIONS
    if unknown_combos:
        errors.append(f"unknown combinations: {sorted(unknown_combos)}")

    bt = cfg.backtest
    if bt.side != "long_only":
        errors.append("backtest.side: only long_only is supported")
    if bt.top_n < 1:
        errors.append("backtest.top_n must be >= 1")
    if bt.rebalance not in KNOWN_REBALANCE:
        errors.append(f"backtest.rebalance must be one of {sorted(KNOWN_REBALANCE)}")
    if bt.initial_capital_eur <= 0:
        errors.append("backtest.initial_capital_eur must be > 0")
    for w in bt.windows:
        if w.kind not in KNOWN_WINDOWS:
            errors.append(f"unknown window kind: {w.kind}")
        if w.kind == "rolling" and (w.years is None or w.years < 1):
            errors.append("rolling window needs years >= 1")
    co = bt.costs
    if not 0 <= co.commission_rate < 1:
        errors.append("costs.commission_rate must be in [0, 1)")
    if co.commission_min_eur > co.commission_max_eur:
        errors.append("costs.commission_min_eur must be <= commission_max_eur")
    for name in ("capital_gains_tax", "financial_transaction_tax"):
        if not 0 <= getattr(co, name) < 1:
            errors.append(f"costs.{name} must be in [0, 1)")

    if errors:
        raise ConfigError("; ".join(errors))


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config (default: configs/default.yaml) and validate it."""
    path = Path(path) if path is not None else CONFIG_DIR / "default.yaml"
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = _parse(raw)
    validate(cfg)
    return cfg
