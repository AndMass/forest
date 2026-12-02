from dataclasses import replace
from datetime import date

import pytest

from forest.config import ConfigError, load_config, validate


@pytest.fixture
def cfg():
    return load_config()


def test_default_config_is_valid(cfg):
    validate(cfg)


def test_agreed_decisions_are_encoded(cfg):
    assert cfg.data.source == "yahoo"
    assert cfg.data.listed_only is True
    assert cfg.data.price_column == "adj_close"
    assert cfg.holdout.start == date(2025, 1, 1)
    assert cfg.target.kind == "close_price"
    assert cfg.target.horizons_days == (1, 5)
    assert cfg.models.global_ is True
    assert set(cfg.models.enabled) == {"lstm", "gru", "tft", "deepar", "neuralprophet"}
    assert cfg.models.regime_filter == "bocpd"
    assert cfg.backtest.side == "long_only"
    assert cfg.backtest.top_n == 10
    assert {w.kind for w in cfg.backtest.windows} == {"expanding", "rolling"}
    costs = cfg.backtest.costs
    assert costs.commission_rate == pytest.approx(0.0019)
    assert (costs.commission_min_eur, costs.commission_max_eur) == (1.5, 18.0)
    assert costs.capital_gains_tax == pytest.approx(0.26)
    assert costs.financial_transaction_tax == pytest.approx(0.002)
    assert cfg.backtest.initial_capital_eur == 10000


def test_gap_shorter_than_horizon_is_rejected(cfg):
    bad = replace(cfg, holdout=replace(cfg.holdout, gap_days=cfg.target.max_horizon - 1))
    with pytest.raises(ConfigError, match="gap_days"):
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
