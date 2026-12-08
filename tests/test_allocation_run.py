from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forest.allocation.config import Chosen, load_allocation
from forest.allocation.measures import calibration, realized_returns, signals
from forest.allocation.run import run_allocation
from forest.config import load_config


def test_realized_returns_from_the_close_and_from_the_next_open(make_panel):
    panel = make_panel({"A.MI": [10.0, 11.0, 12.0, 12.0]}, open_={"A.MI": [10.0, 10.5, 11.5, 12.0]})
    from_close, from_open = realized_returns(panel, 1)
    assert from_close["A.MI"].iloc[0] == pytest.approx(0.1)
    assert from_open["A.MI"].iloc[0] == pytest.approx(11 / 10.5 - 1)
    assert np.isnan(from_open["A.MI"].iloc[-1])


def year_of(random_panel, year=2024):
    panel, _ = random_panel
    return panel, panel.dates[panel.dates.year == year]


def test_a_perfect_forecast_is_calibrated(random_panel):
    panel, dates = year_of(random_panel)
    from_close, _ = realized_returns(panel, 1)
    table = calibration(from_close.loc[dates], panel, 1, 10)
    assert table["group"].tolist() == list(range(1, 11))
    assert table["observations"].max() - table["observations"].min() <= 1
    assert np.allclose(table["predicted"], table["realized_from_close"])
    assert table["predicted"].is_monotonic_increasing


def test_signals_count_forecasts_above_the_costs(random_panel):
    panel, dates = year_of(random_panel)
    _, from_open = realized_returns(panel, 5)
    table = signals(from_open.loc[dates], panel, 5, 0.0058).set_index("year")
    assert table.index.tolist() == ["2024", "all"]
    expected = (from_open.loc[dates].where(panel.tradable.loc[dates]) > 0.0058).sum().sum()
    assert table.loc["all", "signals"] == expected > 0
    assert table.loc["all", "hit_rate"] == 1.0  # a perfect forecast from the open
    assert table.loc["all", "mean_net_from_open"] > 0


@pytest.fixture
def setup(random_panel):
    panel, dates = year_of(random_panel)
    rng = np.random.default_rng(7)
    preds = {}
    for h in (1, 5):
        noise = rng.normal(0.0, 0.01, (len(dates), len(panel.tickers)))
        preds[("fake", "expanding", h)] = panel.adj_close.loc[dates] * (1 + noise)
    etf = pd.DataFrame({"date": dates, "open": np.linspace(10, 12, len(dates))})
    etf["close"] = etf["open"] * 1.001
    return panel, preds, etf


def test_choice_period_runs_every_strategy_next_to_its_references(setup):
    panel, preds, etf = setup
    al = load_allocation()
    report = run_allocation(load_config(), al, panel, preds, etf, (2024, 2024))
    kinds = report.trading["kind"].value_counts().to_dict()
    n_profiles, n_capitals = len(al.commissions), len(al.capitals_eur)
    assert kinds == {
        "markowitz": len(al.risk_aversion) * n_profiles * n_capitals,
        "etf": n_profiles * n_capitals,
        "top10": n_capitals,
        "equal_weight": n_capitals,
    }
    first = report.equity.iloc[0]
    capital = report.trading.set_index("strategy")["capital"]
    assert np.allclose(first[capital.index], capital)
    assert report.annual.index.tolist() == [2024]
    assert report.forecasts["horizon"].tolist() == [1, 5]
    assert len(report.calibration) == 2 * al.calibration_bins
    assert set(report.signals["horizon"]) == {1, 5}


def test_check_period_runs_only_the_chosen_strategy(setup):
    panel, preds, _ = setup
    al = replace(load_allocation(), chosen=Chosen("fake", "expanding", 10.0))
    report = run_allocation(load_config(), al, panel, preds, None, (2024, 2024), al.chosen)
    markowitz = report.trading[report.trading["kind"] == "markowitz"]
    assert set(markowitz["risk_aversion"]) == {10.0}
    assert len(markowitz) == len(al.commissions) * len(al.capitals_eur)
    assert "etf" not in set(report.trading["kind"])
    engine = report.trading[report.trading["kind"] != "equal_weight"]
    assert set(report.engine_results) == set(engine["strategy"])


def test_equal_weight_reference_holds_the_same_stocks_without_costs(setup):
    panel, preds, _ = setup
    report = run_allocation(load_config(), load_allocation(), panel, preds, None, (2024, 2024))
    ref = report.trading.set_index("strategy").loc["equal_weight_10000"]
    assert ref["kind"] == "equal_weight" and ref["capital"] == 10000
    assert report.equity["equal_weight_10000"].iloc[0] == 10000


def test_five_day_forecast_decides_with_the_risk_over_five_days(setup, monkeypatch):
    import forest.allocation.run as run

    panel, preds, _ = setup
    seen = []
    real = run.markowitz_targets

    def spy(*args, **kwargs):
        seen.append(args[4])  # risk_aversion
        return real(*args, **kwargs)

    monkeypatch.setattr(run, "markowitz_targets", spy)
    al = replace(load_allocation(), horizon_days=5, info_horizon_days=1, risk_aversion=(10.0,))
    report = run_allocation(load_config(), al, panel, preds, None, (2024, 2024))
    assert seen == [50.0]  # the variance of 5 days is 5 times the daily one
    assert set(report.trading.loc[report.trading["kind"] == "markowitz", "risk_aversion"]) == {10.0}
