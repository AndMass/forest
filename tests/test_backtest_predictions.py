import os

import pandas as pd
import pytest

from forest.backtest.folds import make_folds
from forest.backtest.forecasters import RandomWalk, walk_forward_predict
from forest.backtest.predictions import (
    MissingPredictionsError,
    find_settings_dir,
    load_model_predictions,
    missing_folds,
)
from forest.config import load_config


@pytest.fixture
def setup(random_panel):
    cfg = load_config()
    panel, _ = random_panel
    folds = {
        w.kind: [f for f in make_folds(panel.dates, cfg.backtest, w) if f.test_year <= 2013]
        for w in cfg.backtest.windows
    }
    return panel, folds


def save_run(panel, folds, settings_dir, horizons=(1, 5)):
    """Save predictions with the same cache layout as scripts/run_model.py."""
    for window_folds in folds.values():
        for h in horizons:
            walk_forward_predict(RandomWalk, panel, window_folds, h, settings_dir / f"h{h}")


def test_saved_predictions_are_read_back(setup, tmp_path):
    panel, folds = setup
    save_run(panel, folds, tmp_path / "lstm" / "abc")
    save_run(panel, folds, tmp_path / "gru" / "def")
    preds, used = load_model_predictions(tmp_path, ["lstm", "gru"], folds, [1, 5], panel)
    assert used == {"lstm": tmp_path / "lstm" / "abc", "gru": tmp_path / "gru" / "def"}
    assert len(preds) == 2 * 2 * 2  # models x windows x horizons
    expected = walk_forward_predict(RandomWalk, panel, folds["rolling"], 5)
    pd.testing.assert_frame_equal(preds[("gru", "rolling", 5)], expected, check_freq=False)


def test_newest_complete_settings_are_used(setup, tmp_path):
    panel, folds = setup
    old, new = tmp_path / "lstm" / "old", tmp_path / "lstm" / "new"
    save_run(panel, folds, old)
    save_run(panel, {"expanding": folds["expanding"][:1]}, new, horizons=(1,))
    os.utime(old, (1, 1))
    assert find_settings_dir(tmp_path / "lstm", folds, [1, 5]) == old
    assert "expanding h1 2013" in missing_folds(new, folds, [1, 5])


def test_missing_predictions_are_reported(setup, tmp_path):
    panel, folds = setup
    with pytest.raises(MissingPredictionsError, match="run_model.py --model tft"):
        load_model_predictions(tmp_path, ["tft"], folds, [1], panel)
    partial = tmp_path / "tft" / "x"
    save_run(panel, {"rolling": folds["rolling"]}, partial, horizons=(1,))
    with pytest.raises(MissingPredictionsError, match="expanding h1 2013"):
        load_model_predictions(tmp_path, ["tft"], folds, [1], panel)
    with pytest.raises(MissingPredictionsError, match="expanding h1 2013"):
        load_model_predictions(tmp_path, ["tft"], folds, [1], panel, {"tft": partial})


def test_predictions_on_other_dates_are_rejected(setup, tmp_path):
    panel, folds = setup
    settings = tmp_path / "lstm" / "abc"
    save_run(panel, folds, settings, horizons=(1,))
    path = next((settings / "h1").glob("2013_*.parquet"))
    pd.read_parquet(path).iloc[:-1].to_parquet(path)  # the data changed since the run
    with pytest.raises(ValueError, match="rilancia il modello"):
        load_model_predictions(tmp_path, ["lstm"], folds, [1], panel)
