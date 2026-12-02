import pandas as pd
import pytest

from forest.backtest.folds import folds_table, make_folds
from forest.config import load_config

CALENDAR = pd.bdate_range("2006-12-01", "2024-12-18")


@pytest.fixture
def bt():
    return load_config().backtest


def window(bt, kind):
    return next(w for w in bt.windows if w.kind == kind)


def days_between(a, b):
    """Trading days strictly between a and b."""
    return CALENDAR.get_loc(b) - CALENDAR.get_loc(a) - 1


@pytest.mark.parametrize("kind", ["expanding", "rolling"])
def test_one_fold_per_test_year_with_gaps(bt, kind):
    folds = make_folds(CALENDAR, bt, window(bt, kind))
    assert [f.test_year for f in folds] == list(range(2012, 2025))
    gap = bt.walk_forward.gap_days
    for f in folds:
        assert f.train_start < f.train_end < f.val_start <= f.val_end < f.test_start <= f.test_end
        assert days_between(f.train_end, f.val_start) == gap
        assert days_between(f.val_end, f.test_start) == gap
        assert f.val_start.year == f.test_year - 1
        assert f.test_start.year == f.test_end.year == f.test_year
        assert CALENDAR.get_loc(f.fit_until) == CALENDAR.get_loc(f.test_start) - 1
    assert folds[-1].test_end == CALENDAR[-1]


def test_expanding_starts_in_2007_and_rolling_moves(bt):
    expanding = make_folds(CALENDAR, bt, window(bt, "expanding"))
    rolling = make_folds(CALENDAR, bt, window(bt, "rolling"))
    assert {f.train_start for f in expanding} == {pd.Timestamp("2007-01-01")}
    for f in rolling:
        assert f.train_start.year == f.test_year - 5
    # 2012: 5 years before is 2007, so the two windows coincide
    assert expanding[0].train_start == rolling[0].train_start


def test_test_years_cover_the_period_once(bt):
    folds = make_folds(CALENDAR, bt, window(bt, "expanding"))
    test_days = sum(((CALENDAR >= f.test_start) & (CALENDAR <= f.test_end)).sum() for f in folds)
    assert test_days == (CALENDAR >= "2012-01-01").sum()


def test_short_history_is_rejected(bt):
    with pytest.raises(ValueError, match="not enough data"):
        make_folds(pd.bdate_range("2011-06-01", "2013-12-31"), bt, window(bt, "expanding"))


def test_folds_table_has_dates_as_text(bt):
    table = folds_table(make_folds(CALENDAR, bt, window(bt, "rolling")))
    assert table.loc[0, "test_start"] == "2012-01-02"
    assert len(table) == 13
