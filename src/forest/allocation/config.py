"""The `allocation` section of configs/default.yaml (increment 30).

It is read here, next to the strategy, like the regime filter, so that the threads that
change forest.config in parallel do not touch it.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from forest.config import ConfigError
from forest.paths import CONFIG_DIR

KNOWN_METHODS = {"markowitz"}


@dataclass(frozen=True)
class CommissionProfile:
    """A broker tariff. Either a rate with minimum and maximum per order, or a fixed fee
    that depends on how many orders were already executed that day (the count restarts
    every day): `per_order` lists (from the n-th execution of the day, fee in euros)."""

    name: str
    rate: float = 0.0
    min_eur: float = 0.0
    max_eur: float = 0.0
    per_order: tuple[tuple[int, float], ...] = ()

    def fee(self, value: float, nth: int) -> float:
        """Commission of an order of `value` euros, the `nth` executed that day (from 1)."""
        if self.per_order:
            k = bisect_right([n for n, _ in self.per_order], nth) - 1
            return self.per_order[k][1]
        return min(max(self.rate * value, self.min_eur), self.max_eur)


@dataclass(frozen=True)
class Chosen:
    """The strategy picked on the choice period, the only one run on the check period."""

    model: str
    window: str
    risk_aversion: float


@dataclass(frozen=True)
class AllocationConfig:
    horizon_days: int  # the forecast that decides
    info_horizon_days: int  # the forecast that is only measured
    method: str
    risk_aversion: tuple[float, ...]  # values tried on the choice period
    max_weight: float
    covariance_days: int
    min_history_days: int
    shrinkage: float
    capitals_eur: tuple[float, ...]
    benchmark_etf: str
    choice_years: tuple[int, int]
    check_years: tuple[int, int]
    chosen: Chosen | None
    commissions: tuple[CommissionProfile, ...]
    signal_threshold: float
    calibration_bins: int


def _profile(name: str, raw: dict[str, Any]) -> CommissionProfile:
    if "per_order_eur" in raw:
        steps = tuple((int(n), float(eur)) for n, eur in raw["per_order_eur"])
        return CommissionProfile(name=name, per_order=steps)
    return CommissionProfile(
        name=name,
        rate=float(raw["rate"]),
        min_eur=float(raw["min_eur"]),
        max_eur=float(raw["max_eur"]),
    )


def parse_allocation(raw: dict[str, Any]) -> AllocationConfig:
    chosen = raw.get("chosen")
    return AllocationConfig(
        horizon_days=int(raw["horizon_days"]),
        info_horizon_days=int(raw["info_horizon_days"]),
        method=raw["method"],
        risk_aversion=tuple(float(x) for x in raw["risk_aversion"]),
        max_weight=float(raw["max_weight"]),
        covariance_days=int(raw["covariance_days"]),
        min_history_days=int(raw["min_history_days"]),
        shrinkage=float(raw["shrinkage"]),
        capitals_eur=tuple(float(x) for x in raw["capitals_eur"]),
        benchmark_etf=str(raw["benchmark_etf"]),
        choice_years=tuple(int(y) for y in raw["choice_years"]),
        check_years=tuple(int(y) for y in raw["check_years"]),
        chosen=Chosen(
            model=str(chosen["model"]),
            window=str(chosen["window"]),
            risk_aversion=float(chosen["risk_aversion"]),
        )
        if chosen
        else None,
        commissions=tuple(_profile(k, v) for k, v in raw["commissions"].items()),
        signal_threshold=float(raw["signal_threshold"]),
        calibration_bins=int(raw["calibration_bins"]),
    )


def validate_allocation(al: AllocationConfig, first_test_year: int, last_test_year: int) -> None:
    errors = []
    if al.horizon_days < 1 or al.info_horizon_days < 1:
        errors.append("allocation horizons must be >= 1")
    if al.method not in KNOWN_METHODS:
        errors.append(f"allocation.method must be one of {sorted(KNOWN_METHODS)}")
    if not al.risk_aversion or min(al.risk_aversion) <= 0:
        errors.append("allocation.risk_aversion must list values > 0")
    if not 0 < al.max_weight < 1:
        errors.append("allocation.max_weight must be in (0, 1): never a single stock")
    if not 2 <= al.min_history_days <= al.covariance_days:
        errors.append("allocation.min_history_days must be in [2, covariance_days]")
    if not 0 <= al.shrinkage <= 1:
        errors.append("allocation.shrinkage must be in [0, 1]")
    if not al.capitals_eur or min(al.capitals_eur) <= 0:
        errors.append("allocation.capitals_eur must list values > 0")
    for name, (y0, y1) in (("choice_years", al.choice_years), ("check_years", al.check_years)):
        if not first_test_year <= y0 <= y1 <= last_test_year:
            errors.append(f"allocation.{name} must lie in the test years of the walk-forward")
    if al.choice_years[1] >= al.check_years[0]:
        errors.append("allocation.check_years must come after choice_years")
    if al.chosen is not None and al.chosen.risk_aversion <= 0:
        errors.append("allocation.chosen.risk_aversion must be > 0")
    if not al.commissions:
        errors.append("allocation.commissions must list at least one profile")
    for p in al.commissions:
        if p.per_order:
            starts = [n for n, _ in p.per_order]
            if starts[0] != 1 or starts != sorted(set(starts)):
                errors.append(f"commission {p.name}: steps must start at 1 and increase")
            if min(eur for _, eur in p.per_order) < 0:
                errors.append(f"commission {p.name}: fees must be >= 0")
        elif not (0 <= p.rate < 1 and 0 <= p.min_eur <= p.max_eur):
            errors.append(f"commission {p.name}: rate in [0, 1) and 0 <= min_eur <= max_eur")
    if al.signal_threshold < 0:
        errors.append("allocation.signal_threshold must be >= 0")
    if al.calibration_bins < 2:
        errors.append("allocation.calibration_bins must be >= 2")
    if errors:
        raise ConfigError("; ".join(errors))


def load_allocation(path: str | Path | None = None) -> AllocationConfig:
    """Read and validate the `allocation` section (default: configs/default.yaml)."""
    path = Path(path) if path is not None else CONFIG_DIR / "default.yaml"
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if "allocation" not in raw:
        raise ConfigError(f"{path} has no allocation section")
    al = parse_allocation(raw["allocation"])
    wf = raw["backtest"]["walk_forward"]
    validate_allocation(al, int(wf["first_test_year"]), int(wf["last_test_year"]))
    return al
