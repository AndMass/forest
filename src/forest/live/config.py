"""The `live` section of configs/default.yaml (increment 14).

It is read here, next to the pipeline, like the `regime_filter` section, so that the
pipeline can change without touching forest.config.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from forest.config import ConfigError
from forest.paths import CONFIG_DIR

MODES = ("paper", "confirm", "auto")
REAL_MODES = ("confirm", "auto")  # modes that would send real orders to the broker
IMPLEMENTED_MODES = ("paper",)  # confirm and auto arrive with increment 16
KNOWN_DATA = ("replay",)  # live data from Yahoo arrives with increment 18
KNOWN_STRATEGIES = ("momentum", "buy_and_hold")
KNOWN_ORDER_TYPES = ("limit",)
KNOWN_VALIDITY = ("day",)
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")  # Darwin listens only on this computer
_HHMM = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


@dataclass(frozen=True)
class OrdersConfig:
    type: str
    limit_offset: float  # buy limit = close x (1 + offset), sell limit = close x (1 - offset)
    validity: str


@dataclass(frozen=True)
class ScheduleConfig:
    plan_after: str  # Milan time, HH:MM
    send_window: tuple[str, str]


@dataclass(frozen=True)
class LimitsConfig:
    max_order_eur: float
    max_orders_per_day: int
    max_daily_value_eur: float
    max_daily_move: float
    max_volume_share: float
    volume_window_days: int


@dataclass(frozen=True)
class DirectaConfig:
    host: str
    trading_port: int
    timeout_seconds: float
    idle_seconds: float  # without FLOWPOINT, a list is over when Darwin is silent this long
    flowpoint: bool  # ask Darwin to frame lists with BEGIN/END lines
    ticker_suffix: str  # Yahoo ticker = Directa code + suffix
    ticker_overrides: dict[str, str]  # Yahoo ticker -> Directa code, for the exceptions


@dataclass(frozen=True)
class LiveConfig:
    mode: str
    data: str
    strategy: str
    hold: tuple[str, ...]  # buy_and_hold: bought in equal parts and kept
    horizon_days: int
    capital_eur: float
    state_dir: Path
    orders: OrdersConfig
    schedule: ScheduleConfig
    limits: LimitsConfig
    directa: DirectaConfig

    @property
    def mode_dir(self) -> Path:
        """Paper and real trading keep separate journals, proposals and logs."""
        return self.state_dir / ("paper" if self.mode == "paper" else "directa")

    @property
    def stop_file(self) -> Path:
        """The kill switch: while this file exists nothing is sent, in any mode."""
        return self.state_dir / "STOP"


def parse_live(raw: dict[str, Any]) -> LiveConfig:
    o, s, lim, d = raw["orders"], raw["schedule"], raw["limits"], raw["directa"]
    return LiveConfig(
        mode=raw["mode"],
        data=raw["data"],
        strategy=raw["strategy"],
        hold=tuple(str(x) for x in raw.get("hold") or ()),
        horizon_days=int(raw["horizon_days"]),
        capital_eur=float(raw["capital_eur"]),
        state_dir=Path(str(raw["state_dir"])).expanduser(),
        orders=OrdersConfig(
            type=o["type"], limit_offset=float(o["limit_offset"]), validity=o["validity"]
        ),
        schedule=ScheduleConfig(
            plan_after=str(s["plan_after"]), send_window=tuple(str(x) for x in s["send_window"])
        ),
        limits=LimitsConfig(
            max_order_eur=float(lim["max_order_eur"]),
            max_orders_per_day=int(lim["max_orders_per_day"]),
            max_daily_value_eur=float(lim["max_daily_value_eur"]),
            max_daily_move=float(lim["max_daily_move"]),
            max_volume_share=float(lim["max_volume_share"]),
            volume_window_days=int(lim["volume_window_days"]),
        ),
        directa=DirectaConfig(
            host=str(d["host"]),
            trading_port=int(d["trading_port"]),
            timeout_seconds=float(d["timeout_seconds"]),
            idle_seconds=float(d["idle_seconds"]),
            flowpoint=bool(d["flowpoint"]),
            ticker_suffix=str(d["ticker_suffix"]),
            ticker_overrides={str(k): str(v) for k, v in (d.get("ticker_overrides") or {}).items()},
        ),
    )


def validate_live(live: LiveConfig) -> None:
    errors = []
    for name, value, known in (
        ("mode", live.mode, MODES),
        ("data", live.data, KNOWN_DATA),
        ("strategy", live.strategy, KNOWN_STRATEGIES),
        ("orders.type", live.orders.type, KNOWN_ORDER_TYPES),
        ("orders.validity", live.orders.validity, KNOWN_VALIDITY),
    ):
        if value not in known:
            errors.append(f"live.{name} must be one of {list(known)}")
    if live.strategy == "buy_and_hold" and not live.hold:
        errors.append("live.hold: buy_and_hold needs at least one ticker")
    if live.horizon_days < 1:
        errors.append("live.horizon_days must be >= 1")
    if live.capital_eur <= 0:
        errors.append("live.capital_eur must be > 0")
    if not 0 < live.orders.limit_offset < 0.1:
        errors.append("live.orders.limit_offset must be in (0, 0.1)")
    times = (live.schedule.plan_after, *live.schedule.send_window)
    if len(live.schedule.send_window) != 2 or not all(_HHMM.match(t) for t in times):
        errors.append("live.schedule: times as HH:MM, send_window as [start, end]")
    elif live.schedule.send_window[0] >= live.schedule.send_window[1]:
        errors.append("live.schedule.send_window must start before it ends")
    lim = live.limits
    if lim.max_order_eur <= 0 or lim.max_daily_value_eur <= 0 or lim.max_orders_per_day < 1:
        errors.append(
            "live.limits: max_order_eur, max_daily_value_eur > 0, max_orders_per_day >= 1"
        )
    if lim.max_order_eur > lim.max_daily_value_eur:
        errors.append("live.limits.max_order_eur must be <= max_daily_value_eur")
    if not 0 < lim.max_daily_move < 1 or not 0 < lim.max_volume_share <= 1:
        errors.append("live.limits: max_daily_move in (0, 1), max_volume_share in (0, 1]")
    if lim.volume_window_days < 1:
        errors.append("live.limits.volume_window_days must be >= 1")
    d = live.directa
    if d.host not in LOOPBACK_HOSTS:
        errors.append(f"live.directa.host must be this computer: one of {list(LOOPBACK_HOSTS)}")
    if not 0 < d.trading_port < 65536:
        errors.append("live.directa.trading_port must be a TCP port")
    if not 0 < d.idle_seconds < d.timeout_seconds:
        errors.append("live.directa: 0 < idle_seconds < timeout_seconds")
    codes = list(d.ticker_overrides.values())
    if len(set(codes)) != len(codes):
        errors.append("live.directa.ticker_overrides: two tickers map to the same Directa code")
    if errors:
        raise ConfigError("; ".join(errors))


def load_live_config(path: str | Path | None = None) -> LiveConfig:
    path = Path(path) if path is not None else CONFIG_DIR / "default.yaml"
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    live = parse_live(raw["live"])
    validate_live(live)
    return live
