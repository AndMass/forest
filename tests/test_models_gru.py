"""GRU (increment 6): the shared recurrent forecaster with a GRU cell.

Fitting and predicting are tested for both cells in test_models_recurrent.py; here the
GRU settings and its wiring into the scripts that the user runs on the Mac.
"""

import importlib.util
from dataclasses import replace
from pathlib import Path

import pytest

from forest.config import ConfigError, load_config, validate

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cfg():
    return load_config()


def test_gru_settings_match_the_lstm(cfg):
    # same network size and training as the LSTM: the comparison isolates the cell
    assert replace(cfg.models.gru, device=None) == replace(cfg.models.lstm, device=None)
    assert cfg.models.gru.device is None  # compute.device until the Mac benchmark says otherwise


@pytest.mark.parametrize(
    "field, value",
    [("dropout", 1.0), ("loss", "mae"), ("device", "tpu"), ("patience", 0), ("lookback_days", 1)],
)
def test_bad_gru_settings_are_rejected(cfg, field, value):
    gru = replace(cfg.models.gru, **{field: value})
    bad = replace(cfg, models=replace(cfg.models, gru=gru))
    with pytest.raises(ConfigError, match="models.gru"):
        validate(bad)


def test_run_model_builds_a_gru(cfg):
    torch = pytest.importorskip("torch")
    run_model = load_script("run_model")
    assert "gru" in run_model.MODELS
    params, device, factory = run_model.make_factory(cfg, "gru", device="cpu")
    model = factory()
    assert params == cfg.models.gru and device == "cpu"
    assert model.name == "gru" and model.cell == "gru"
    assert model.params is cfg.models.gru and model.device == torch.device("cpu")


def test_benchmark_measures_the_gru_and_checks_it_against_the_cpu(cfg):
    pytest.importorskip("torch")
    bench = load_script("benchmark_device")
    small = replace(cfg.models.gru, batch_size=32, hidden_size=8, lookback_days=10)
    assert bench.samples_per_second("gru", small, "cpu", steps=2) > 0
    assert bench.gap_from_cpu("gru", small, "cpu") == 0.0
