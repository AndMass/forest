from dataclasses import replace

import pytest

from forest.config import ConfigError, load_config, validate


@pytest.fixture
def cfg():
    return load_config()


def test_deepar_mirrors_the_lstm(cfg):
    d, lstm = cfg.models.deepar, cfg.models.lstm
    for field in ("lookback_days", "hidden_size", "num_layers", "dropout", "learning_rate"):
        assert getattr(d, field) == getattr(lstm, field)
    assert (d.batch_size, d.max_epochs, d.patience) == (1024, 50, 5)
    assert d.batches_per_epoch is None  # whole training set at every epoch


@pytest.mark.parametrize(
    "change",
    [
        {"dropout": 1.0},
        {"learning_rate": 0.0},
        {"gradient_clip": -1.0},
        {"batches_per_epoch": 0},
        {"num_workers": -1},
        {"device": "tpu"},
    ],
)
def test_bad_deepar_settings_are_rejected(cfg, change):
    bad = replace(cfg, models=replace(cfg.models, deepar=replace(cfg.models.deepar, **change)))
    with pytest.raises(ConfigError, match="deepar"):
        validate(bad)
