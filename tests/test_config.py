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


def test_increment_4_decisions_are_encoded(cfg):
    bt = cfg.backtest
    assert bt.execution == "next_open"
    assert bt.sizing == "equal_entry"
    assert bt.whole_shares is True
    assert bt.cash_rate == 0.0
    assert bt.costs.dividend_tax == pytest.approx(0.26)
    assert bt.costs.loss_carryforward_years == 4
    assert bt.risk_free_rate == 0.0
    wf = bt.walk_forward
    assert (wf.first_test_year, wf.last_test_year) == (2012, 2024)
    assert wf.validation_years == 1 and wf.gap_days == 5
    expanding = next(w for w in bt.windows if w.kind == "expanding")
    rolling = next(w for w in bt.windows if w.kind == "rolling")
    assert expanding.start == date(2007, 1, 1)
    assert rolling.years == 5
    assert cfg.baselines.momentum_lookback_days == 252
    assert cfg.baselines.forecast == "random_walk"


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


def test_lstm_settings_and_device(cfg):
    lstm = cfg.models.lstm
    assert (lstm.lookback_days, lstm.hidden_size, lstm.num_layers) == (60, 64, 2)
    assert lstm.loss == "huber" and lstm.patience == 5 and lstm.device is None
    bad = replace(cfg, models=replace(cfg.models, lstm=replace(lstm, device="tpu")))
    with pytest.raises(ConfigError, match="models.lstm.device"):
        validate(bad)


def test_neuralprophet_settings(cfg):
    npc = cfg.models.neuralprophet
    assert npc.lookback_days == cfg.models.lstm.lookback_days
    assert npc.ar_layers == ()  # linear AR-Net
    assert npc.loss == "huber" and npc.newer_samples_weight == 1.0
    assert npc.device == "cpu"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"loss": "hinge"}, "loss"),
        ({"ar_layers": (32, 0)}, "ar_layers"),
        ({"newer_samples_weight": 0.5}, "newer_samples_weight"),
        ({"device": "tpu"}, "device"),
    ],
)
def test_bad_neuralprophet_settings_are_rejected(cfg, change, message):
    npc = replace(cfg.models.neuralprophet, **change)
    bad = replace(cfg, models=replace(cfg.models, neuralprophet=npc))
    with pytest.raises(ConfigError, match=message):
        validate(bad)


def test_combination_settings(cfg):
    cb = cfg.combinations
    assert cb.methods == ("mean", "stacking", "bocpd_filter")
    assert set(cb.models) == set(cfg.models.enabled)
    assert cb.mean == "equal_log_returns"
    st = cb.stacking
    assert (st.meta_model, st.target, st.universe) == ("nnls", "cross_sectional", "tradable")
    assert (st.history, st.fallback) == ("previous_test_years", "mean")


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
