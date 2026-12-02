import pandas as pd
import pytest

from forest.backtest.folds import make_folds
from forest.backtest.forecasters import (
    LookaheadError,
    RandomWalk,
    check_no_lookahead,
    expected_returns,
    walk_forward_predict,
)
from forest.config import load_config


class Peeker(RandomWalk):
    """Cheats: returns tomorrow's price."""

    name = "peeker"

    def predict(self, history, dates, horizon):
        return history.adj_close.shift(-horizon).reindex(dates)


class Spy(RandomWalk):
    seen: list = []

    def fit(self, history, fold, horizon):
        Spy.seen.append((fold.test_year, history.dates[-1], fold.fit_until))


@pytest.fixture
def cfg():
    return load_config()


def test_random_walk_predicts_todays_price(random_panel):
    panel, _ = random_panel
    dates = panel.dates[100:105]
    pred = RandomWalk().predict(panel, dates, 5)
    pd.testing.assert_frame_equal(pred, panel.adj_close.loc[dates])
    assert (expected_returns(pred, panel) == 0).all().all()


def test_walk_forward_covers_each_test_day_once(random_panel, cfg):
    panel, _ = random_panel
    for w in cfg.backtest.windows:
        folds = make_folds(panel.dates, cfg.backtest, w)
        pred = walk_forward_predict(RandomWalk, panel, folds, 1)
        assert pred.index.is_unique and pred.index.is_monotonic_increasing
        assert pred.index[0] == folds[0].test_start
        assert pred.index[-1] == panel.dates[-1]
        assert len(pred) == (panel.dates >= folds[0].test_start).sum()


def test_fit_never_sees_the_test_year(random_panel, cfg):
    panel, _ = random_panel
    Spy.seen = []
    folds = make_folds(panel.dates, cfg.backtest, cfg.backtest.windows[0])
    walk_forward_predict(Spy, panel, folds, 5)
    assert len(Spy.seen) == len(folds)
    for year, last_seen, fit_until in Spy.seen:
        assert last_seen == fit_until
        assert last_seen.year < year


def test_lookahead_check(random_panel):
    panel, _ = random_panel
    dates = panel.dates[[600, 1500, 3000]]
    check_no_lookahead(RandomWalk(), panel, dates, 1)
    with pytest.raises(LookaheadError, match="peeker"):
        check_no_lookahead(Peeker(), panel, dates, 1)
