from dataclasses import replace

import pytest

from forest.config import ConfigError
from forest.live.config import load_live_config, validate_live


def test_default_live_config_is_paper_and_safe():
    live = load_live_config()
    assert live.mode == "paper"
    assert live.data == "replay"
    assert live.orders.type == "limit"
    assert live.orders.limit_offset == 0.01
    assert live.limits.max_order_eur == 1500
    assert live.limits.max_orders_per_day == 20
    assert live.limits.max_daily_value_eur == 10000
    assert live.capital_eur == 10000
    assert not str(live.state_dir).startswith("~")


def test_paper_and_real_trading_keep_separate_folders(tmp_path):
    live = replace(load_live_config(), state_dir=tmp_path)
    assert live.mode_dir == tmp_path / "paper"
    assert replace(live, mode="confirm").mode_dir == tmp_path / "directa"
    assert live.stop_file == tmp_path / "STOP"


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "yolo"},
        {"data": "yahoo"},
        {"horizon_days": 0},
        {"capital_eur": 0},
    ],
)
def test_invalid_values_are_refused(change):
    with pytest.raises(ConfigError):
        validate_live(replace(load_live_config(), **change))


def test_market_orders_and_wide_limits_are_refused():
    live = load_live_config()
    with pytest.raises(ConfigError):
        validate_live(replace(live, orders=replace(live.orders, type="market")))
    with pytest.raises(ConfigError):
        validate_live(replace(live, orders=replace(live.orders, limit_offset=0.2)))


def test_limits_and_schedule_are_checked():
    live = load_live_config()
    with pytest.raises(ConfigError):
        validate_live(replace(live, limits=replace(live.limits, max_order_eur=20000)))
    with pytest.raises(ConfigError):
        validate_live(
            replace(live, schedule=replace(live.schedule, send_window=("09:10", "08:30")))
        )
    with pytest.raises(ConfigError):
        validate_live(replace(live, schedule=replace(live.schedule, plan_after="25:00")))
