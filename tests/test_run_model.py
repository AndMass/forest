import importlib.util
import sys
from pathlib import Path

import pandas as pd

from forest.backtest.forecasters import RandomWalk

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_result_files_start_with_the_model_name(random_panel, tmp_path, monkeypatch):
    """The script on fake data with a toy model, so it runs without torch."""
    panel, benchmark = random_panel
    spec = importlib.util.spec_from_file_location("run_model", SCRIPTS / "run_model.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def make_factory(cfg, model, on_epoch=None, device=None):
        return cfg.models.lstm, "cpu", RandomWalk

    monkeypatch.setattr(script, "make_factory", make_factory)
    monkeypatch.setattr(script, "load_development", lambda *_: pd.DataFrame({"date": panel.dates}))
    monkeypatch.setattr(script, "build_panel", lambda *_: panel)
    monkeypatch.setattr(script, "load_development_benchmark", lambda *_: benchmark)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    argv = ["run_model.py", "--model", "lstm", "--years", "2024", "--windows", "rolling"]
    monkeypatch.setattr(sys, "argv", [*argv, "--horizons", "5"])

    script.main()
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
