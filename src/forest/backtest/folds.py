"""Walk-forward folds: one test year at a time, with expanding or rolling training.

For test year Y:
- test: every trading day of Y (the last fold ends with the development data);
- validation: the `validation_years` before Y, ending `gap_days` trading days before
  the first test day;
- training: from the window start to `gap_days` trading days before validation.

With the gap at least as long as the longest horizon, a training sample dated on
the last training day has its target before validation starts, and a validation
sample has its target before the test starts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from forest.config import BacktestConfig, WindowConfig


@dataclass(frozen=True)
class Fold:
    window: str
    test_year: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    fit_until: pd.Timestamp  # last day the model may see while fitting (day before the test)

    def as_dict(self) -> dict:
        return {
            k: (v.date().isoformat() if isinstance(v, pd.Timestamp) else v)
            for k, v in asdict(self).items()
        }


def _first_on_or_after(calendar: pd.DatetimeIndex, day: pd.Timestamp) -> int:
    return int(calendar.searchsorted(day, side="left"))


def make_folds(calendar: pd.DatetimeIndex, bt: BacktestConfig, window: WindowConfig) -> list[Fold]:
    wf = bt.walk_forward
    folds = []
    for year in range(wf.first_test_year, wf.last_test_year + 1):
        i_test = _first_on_or_after(calendar, pd.Timestamp(year, 1, 1))
        i_next = _first_on_or_after(calendar, pd.Timestamp(year + 1, 1, 1))
        if i_test >= i_next:
            continue  # no trading days in this year
        i_val = _first_on_or_after(calendar, pd.Timestamp(year - wf.validation_years, 1, 1))
        if window.kind == "expanding":
            i_train = _first_on_or_after(calendar, pd.Timestamp(window.start))
        elif window.kind == "rolling":
            i_train = _first_on_or_after(calendar, pd.Timestamp(year - window.years, 1, 1))
        else:
            raise ValueError(f"unknown window kind: {window.kind}")
        i_val_end = i_test - wf.gap_days - 1
        i_train_end = i_val - wf.gap_days - 1
        if not 0 <= i_train <= i_train_end < i_val <= i_val_end:
            raise ValueError(f"not enough data for the {window.kind} fold of {year}")
        folds.append(
            Fold(
                window=window.kind,
                test_year=year,
                train_start=calendar[i_train],
                train_end=calendar[i_train_end],
                val_start=calendar[i_val],
                val_end=calendar[i_val_end],
                test_start=calendar[i_test],
                test_end=calendar[i_next - 1],
                fit_until=calendar[i_test - 1],
            )
        )
    return folds


def folds_table(folds: list[Fold]) -> pd.DataFrame:
    return pd.DataFrame([f.as_dict() for f in folds])
