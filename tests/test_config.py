from dataclasses import replace
from datetime import date

import pytest

from forest.config import ConfigError, load_config, validate
from forest.live.config import load_live_config
from forest.paths import CONFIG_DIR
from forest.regime.config import load_regime_filter


@pytest.fixture
def cfg():
    return load_config()  # tests/config.yaml, see conftest.py


def test_project_config_is_valid():
    # configs/default.yaml is free to change: the tests only ask that every loader accepts it
    project = CONFIG_DIR / "default.yaml"
    validate(load_config(project))
    load_live_config(project)
    load_regime_filter(project)


def test_horizon_longer_than_the_holdout_gap_is_accepted(cfg):
    # Development never reads the holdout: the last days just have no target (increment 36)
    longer = cfg.holdout.gap_days + 5
    wf = replace(cfg.backtest.walk_forward, gap_days=longer)
    ok = replace(
        cfg,
        target=replace(cfg.target, horizons_days=(*cfg.target.horizons_days, longer)),
        backtest=replace(cfg.backtest, walk_forward=wf),
    )
    validate(ok)


def test_unknown_target_kind_is_rejected(cfg):
    bad = replace(cfg, target=replace(cfg.target, kind="from_midday"))
    with pytest.raises(ConfigError, match="from_midday"):
        validate(bad)


def test_holdout_before_data_start_is_rejected(cfg):
    bad = replace(cfg, holdout=replace(cfg.holdout, start=date(2000, 1, 1)))
    with pytest.raises(ConfigError, match="holdout.start"):
        validate(bad)


def test_unknown_model_is_rejected(cfg):
    bad = replace(cfg, models=replace(cfg.models, enabled=("lstm", "xgboost")))
    with pytest.raises(ConfigError, match="xgboost"):
        validate(bad)


def test_short_selling_is_rejected(cfg):
    bad = replace(cfg, backtest=replace(cfg.backtest, side="long_short"))
    with pytest.raises(ConfigError, match="long_only"):
        validate(bad)


def test_commission_min_above_max_is_rejected(cfg):
    costs = replace(cfg.backtest.costs, commission_min_eur=20.0)
    bad = replace(cfg, backtest=replace(cfg.backtest, costs=costs))
    with pytest.raises(ConfigError, match="commission_min_eur"):
        validate(bad)


def test_duplicate_horizons_are_rejected(cfg):
    bad = replace(cfg, target=replace(cfg.target, horizons_days=(5, 5)))
    with pytest.raises(ConfigError, match="duplicates"):
        validate(bad)


def test_empty_horizons_are_rejected(cfg):
    bad = replace(cfg, target=replace(cfg.target, horizons_days=()))
    with pytest.raises(ConfigError, match="horizons_days"):
        validate(bad)


def test_test_years_inside_the_holdout_are_rejected(cfg):
    wf = replace(cfg.backtest.walk_forward, last_test_year=2025)
    bad = replace(cfg, backtest=replace(cfg.backtest, walk_forward=wf))
    with pytest.raises(ConfigError, match="last_test_year"):
        validate(bad)


def test_walk_forward_gap_shorter_than_horizon_is_rejected(cfg):
    wf = replace(cfg.backtest.walk_forward, gap_days=2)
    bad = replace(cfg, backtest=replace(cfg.backtest, walk_forward=wf))
    with pytest.raises(ConfigError, match="walk_forward.gap_days"):
        validate(bad)


def test_unknown_lstm_device_is_rejected(cfg):
    lstm = replace(cfg.models.lstm, device="tpu")
    bad = replace(cfg, models=replace(cfg.models, lstm=lstm))
    with pytest.raises(ConfigError, match="models.lstm.device"):
        validate(bad)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"loss": "hinge"}, "loss"),
        ({"ar_layers": (32, 0)}, "ar_layers"),
        ({"newer_samples_weight": 0.5}, "newer_samples_weight"),
        ({"device": "tpu"}, "device"),
        ({"features": ("volumes",)}, "models.neuralprophet.features"),
        ({"features": ("gap", "gap")}, "models.neuralprophet.features"),
    ],
)
def test_bad_neuralprophet_settings_are_rejected(cfg, change, message):
    npc = replace(cfg.models.neuralprophet, **change)
    bad = replace(cfg, models=replace(cfg.models, neuralprophet=npc))
    with pytest.raises(ConfigError, match=message):
        validate(bad)


def test_bad_combination_settings_are_rejected(cfg):
    cb = cfg.combinations
    for bad, match in (
        (replace(cb, methods=("mean", "vote")), "vote"),
        (replace(cb, models=("lstm",)), "at least 2"),
        (replace(cb, models=("lstm", "xgboost")), "models.enabled"),
        (replace(cb, stacking=replace(cb.stacking, meta_model="lightgbm")), "meta_model"),
    ):
        with pytest.raises(ConfigError, match=match):
            validate(replace(cfg, combinations=bad))
