import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from forest.backtest.forecasters import RandomWalk
from forest.config import load_config

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script():
    spec = importlib.util.spec_from_file_location("run_model", SCRIPTS / "run_model.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def run_with_toy_model(script, random_panel, tmp_path, monkeypatch, *extra):
    """The script on fake data with a toy model, so it runs without torch."""
    panel, benchmark = random_panel

    def make_factory(cfg, model, on_epoch=None, device=None):
        return cfg.models.lstm, "cpu", RandomWalk

    monkeypatch.setattr(script, "make_factory", make_factory)
    monkeypatch.setattr(script, "load_development", lambda *_: pd.DataFrame({"date": panel.dates}))
    monkeypatch.setattr(script, "build_panel", lambda *_: panel)
    monkeypatch.setattr(script, "load_development_benchmark", lambda *_: benchmark)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    argv = ["run_model.py", "--model", "lstm", "--years", "2024", "--windows", "rolling"]
    monkeypatch.setattr(sys, "argv", [*argv, "--horizons", "5", *extra])
    script.main()


def from_open_config(config_dir, tmp_path):
    text = (config_dir / "default.yaml").read_text(encoding="utf-8")
    path = tmp_path / "from_open.yaml"
    path.write_text(text.replace("kind: close_price", "kind: from_open"), encoding="utf-8")
    return path


def test_result_files_start_with_the_model_name(random_panel, tmp_path, monkeypatch):
    run_with_toy_model(load_script(), random_panel, tmp_path, monkeypatch)
    out = tmp_path / "backtests" / "lstm" / "years_2024"
    assert {p.name for p in out.iterdir()} == {
        "lstm_training_log.csv",
        "lstm_trades_rolling_h5.csv",  # the strategy lstm_rolling_h5, without repeating lstm
        "lstm_trading_metrics.csv",
        "lstm_forecast_metrics.csv",
        "lstm_equity.csv",
        "lstm_annual_returns.csv",
        "lstm_equity.png",
    }
    assert [p.name for p in tmp_path.glob("models*")] == ["models"]


def test_predictions_of_the_from_open_target_have_their_own_folder(
    random_panel, tmp_path, monkeypatch, config_dir
):
    """Increment 36: the predictions of one target are never read as the other's."""
    config = from_open_config(config_dir, tmp_path)
    run_with_toy_model(load_script(), random_panel, tmp_path, monkeypatch, "--config", str(config))
    assert [p.name for p in tmp_path.glob("models*")] == ["models_from_open"]
    assert (tmp_path / "models_from_open" / "lstm").is_dir()


@pytest.mark.parametrize("model", ["tft", "deepar", "neuralprophet"])
def test_from_open_target_is_only_for_lstm_and_gru_for_now(model, config_dir, tmp_path):
    cfg = load_config(from_open_config(config_dir, tmp_path))
    with pytest.raises(SystemExit, match=model):
        load_script().make_factory(cfg, model)
