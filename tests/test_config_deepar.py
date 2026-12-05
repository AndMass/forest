from dataclasses import replace

import pytest

from forest.config import ConfigError, load_config, validate


@pytest.fixture
def cfg():
    return load_config()


@pytest.mark.parametrize(
    "change",
    [
        {"dropout": 1.0},
        {"learning_rate": 0.0},
        {"gradient_clip": -1.0},
        {"batches_per_epoch": 0},
        {"num_workers": -1},
        {"device": "tpu"},
        {"cell": "rnn"},
        {"distribution": "laplace"},
        {"features": ("nope",)},
        {"features": ("momentum", "momentum")},
    ],
)
def test_bad_deepar_settings_are_rejected(cfg, change):
    bad = replace(cfg, models=replace(cfg.models, deepar=replace(cfg.models.deepar, **change)))
    with pytest.raises(ConfigError, match="deepar"):
        validate(bad)
