import pandas as pd

from forest.backtest.evaluate import evaluate_model, strategy_name
from forest.backtest.forecasters import RandomWalk
from forest.config import load_config


class LastMove(RandomWalk):
    """Toy model: tomorrow repeats today's move. Counts how often it is trained."""

    name = "last_move"
    fits = 0

    def fit(self, history, fold, horizon):
        LastMove.fits += 1
        self.training_log = {"train_samples": 1, "epochs": 1}

    def predict(self, history, dates, horizon):
        adj = history.adj_close
        return (adj * adj / adj.shift()).reindex(dates)


def test_evaluate_model_with_cache(random_panel, tmp_path):
    cfg = load_config()
    panel, _ = random_panel
    LastMove.fits = 0
    kwargs = dict(windows=["rolling"], horizons=[1, 5], years=[2023, 2024], cache_root=tmp_path)
    report = evaluate_model(cfg, panel, LastMove, "last_move", **kwargs)
    assert LastMove.fits == 4  # 2 horizons x 2 years
    assert list(report.equity.columns) == [
        strategy_name("last_move", "rolling", 1),
        strategy_name("last_move", "rolling", 5),
    ]
    assert report.equity.index[0] == pd.Timestamp("2023-01-02")
    assert set(report.forecasts["horizon"]) == {1, 5}
    assert len(report.training) == 4
    assert (report.trading["trades"] > 0).all()

    again = evaluate_model(cfg, panel, LastMove, "last_move", **kwargs)
    assert LastMove.fits == 4  # every fold came from the cache
    assert len(again.training) == 4
    pd.testing.assert_frame_equal(again.equity, report.equity)


def test_identical_folds_are_trained_once(random_panel, tmp_path):
    cfg = load_config()
    panel, _ = random_panel
    LastMove.fits = 0
    # in 2012 the expanding and the rolling windows both start in 2007
    report = evaluate_model(
        cfg, panel, LastMove, "last_move", horizons=[1], years=[2012], cache_root=tmp_path
    )
    assert LastMove.fits == 1
    assert len(report.equity.columns) == 2 and len(report.training) == 2
