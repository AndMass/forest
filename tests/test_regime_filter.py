from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yaml

from forest.backtest.baselines import momentum_scores, rebalance_dates
from forest.backtest.portfolio import simulate
from forest.config import ConfigError, load_config
from forest.paths import CONFIG_DIR
from forest.regime.config import load_regime_filter
from forest.regime.filter import (
    align_to,
    apply_regime_filter,
    market_returns,
    regime_signals,
    regime_stress,
    with_min_off_days,
)
from forest.regime.report import compare_filters, plot_regime, stress_spells, stress_stats


@pytest.fixture
def rf():
    return load_regime_filter()


@pytest.fixture
def bt():
    return replace(load_config().backtest, top_n=2)


def flags(values, start="2024-01-01"):
    return pd.Series(
        np.asarray(values, dtype=bool), index=pd.bdate_range(start, periods=len(values))
    )


def calm_then_crash(n_calm=600, n_crash=60, n_after=300, seed=0):
    """A benchmark table: calm market, a high-volatility crash, calm again."""
    rng = np.random.default_rng(seed)
    r = np.r_[
        rng.normal(0.0003, 0.008, n_calm),
        rng.normal(-0.004, 0.035, n_crash),
        rng.normal(0.0005, 0.008, n_after),
    ]
    dates = pd.bdate_range("2010-01-01", periods=len(r) + 1)
    close = 20000 * np.exp(np.r_[0.0, np.cumsum(r)])
    return pd.DataFrame({"date": dates, "ticker": "FTSEMIB.MI", "close": close})


# --- configuration --------------------------------------------------------------------


def test_default_section_is_valid_and_encodes_the_proposals(rf):
    assert rf.method == "bocpd"
    assert rf.series == "ftse_mib"
    assert rf.bocpd.expected_run_days == 250
    assert rf.bocpd.prior_beta == pytest.approx(0.01**2)
    assert rf.trigger == "volatility" and rf.vol_multiplier == 1.5
    assert rf.action == "cash" and rf.min_off_days == 5


@pytest.mark.parametrize(
    "path, value",
    [
        (("trigger",), "moon"),
        (("action",), "short"),
        (("series",), "sp500"),
        (("reduced_top_n",), 10),
        (("min_off_days",), 0),
        (("changepoint", "min_prob"), 1.0),
        (("bocpd", "prior", "alpha"), 0.8),
    ],
)
def test_bad_values_are_rejected(tmp_path, path, value):
    raw = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))
    node = raw["regime_filter"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_regime_filter(bad)


# --- stress and hysteresis --------------------------------------------------------------


def test_min_off_days_holds_short_stress_and_ends_long_stress_at_once():
    raw = flags([0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0])
    out = with_min_off_days(raw, 3)
    assert out.astype(int).tolist() == [0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0]


def test_align_uses_the_last_known_state_and_starts_in_the_market():
    stress = flags([1, 0, 1], start="2024-01-02")  # Tue, Wed, Thu
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"])
    assert align_to(stress, dates).tolist() == [False, True, False, True]


def test_market_returns(make_panel):
    bench = pd.DataFrame(
        {"date": pd.bdate_range("2024-01-01", periods=3), "close": [100.0, 110.0, 99.0]}
    )
    r = market_returns(bench, None, "ftse_mib")
    np.testing.assert_allclose(r.to_numpy(), np.log([1.1, 0.9]))
    panel = make_panel(
        close={"A": [10, 11, 11], "B": [20, 20, 22]},
        tradable={"A": [True, True, True], "B": [False, True, True]},
    )
    ew = market_returns(None, panel, "equal_weight")
    np.testing.assert_allclose(ew.to_numpy(), [np.log(1.1), np.log(1.1) / 2])


def test_volatility_stress_starts_soon_after_the_crash_and_ends_after(rf):
    bench = calm_then_crash()
    sig = regime_signals(market_returns(bench, None, "ftse_mib"), rf)
    assert not sig["stress_volatility"].iloc[: rf.warmup_days - 1].any()
    assert not sig["stress_volatility"].iloc[300:595].any()
    assert sig["stress_volatility"].iloc[610:655].all()
    assert not sig["stress_volatility"].iloc[-150:].any()


def test_regime_stress_never_looks_ahead(random_panel, rf):
    panel, _ = random_panel
    bench = calm_then_crash(n_calm=1500, n_crash=80, n_after=500)
    bench["date"] = panel.dates[: len(bench)]
    for trigger in ("volatility", "trend", "changepoint"):
        full = regime_stress(bench, panel, rf, trigger)
        for i in (300, 1505, 1530, 1600, 2000):
            day = panel.dates[i]
            cut = regime_stress(bench[bench["date"] <= day], panel.until(day), rf, trigger)
            assert cut.loc[day] == full.loc[day], (trigger, day)


# --- the filter on a ranking ------------------------------------------------------------


def ranking(make_panel, n_days=12):
    panel = make_panel(close={t: [10.0] * n_days for t in "ABCD"})
    scores = pd.DataFrame(
        np.tile([4.0, 3.0, 2.0, 1.0], (n_days, 1)), index=panel.dates, columns=panel.tickers
    )
    return panel, scores


def test_cash_sells_everything_and_comes_back(make_panel, rf, bt):
    panel, scores = ranking(make_panel)
    stress = pd.Series(False, index=panel.dates)
    stress.iloc[4:7] = True  # stress decided at the close of days 4, 5, 6
    weekly = panel.dates[::5]
    s, reb = apply_regime_filter(scores, weekly, stress, rf)
    assert s.iloc[4:7].isna().all().all() and s.iloc[7].notna().all()
    assert {panel.dates[4], panel.dates[7]} <= set(reb) and set(weekly) <= set(reb)
    res = simulate(panel, s, reb, bt, panel.dates[0], panel.dates[-1])
    held = res.positions.tolist()
    assert held[1:5] == [2, 2, 2, 2]  # bought at the open of day 1
    assert held[5:8] == [0, 0, 0]  # sold at the open of day 5, back at the open of day 8
    assert held[8:] == [2] * 4


def test_freeze_keeps_positions_and_skips_rebalancing(make_panel, rf, bt):
    panel, scores = ranking(make_panel)
    scores.iloc[5:, 0] = 0.0  # A drops out of the top 2 from day 5
    stress = pd.Series(False, index=panel.dates)
    stress.iloc[4:8] = True
    s, reb = apply_regime_filter(scores, panel.dates, stress, replace(rf, action="freeze"))
    assert not set(panel.dates[4:8]) & set(reb)
    res = simulate(panel, s, reb, bt, panel.dates[0], panel.dates[-1])
    trades = res.trades
    assert trades[trades["date"].isin(panel.dates[5:9])].empty  # nothing until day 8 is on
    sold = trades[trades["side"] == "sell"]
    assert sold["ticker"].tolist() == ["A"] and sold["date"].iloc[0] == panel.dates[9]


def test_reduce_keeps_only_the_best(make_panel, rf, bt):
    panel, scores = ranking(make_panel)
    stress = pd.Series(False, index=panel.dates)
    stress.iloc[4:7] = True
    rf1 = replace(rf, action="reduce", reduced_top_n=1)
    s, reb = apply_regime_filter(scores, panel.dates[::5], stress, rf1, panel.tradable)
    assert s.iloc[5].notna().tolist() == [True, False, False, False]
    res = simulate(panel, s, reb, bt, panel.dates[0], panel.dates[-1])
    assert res.positions.iloc[5:8].tolist() == [1, 1, 1]
    assert res.positions.iloc[-1] == 2


# --- end to end on synthetic data (no training, a few seconds) --------------------------


def test_compare_filters_and_chart_end_to_end(random_panel, rf, tmp_path):
    panel, _ = random_panel
    cfg = load_config()
    bench = calm_then_crash(n_calm=1500, n_crash=80, n_after=len(panel.dates) - 1581)
    bench["date"] = panel.dates
    stresses = {t: regime_stress(bench, panel, rf, t) for t in ("volatility", "trend")}
    start, end = panel.dates[1400], panel.dates[1800]
    dates = panel.dates[1400:1801]
    comp = compare_filters(
        panel,
        cfg.backtest,
        momentum_scores(panel, 252),
        rebalance_dates(dates, 5),
        start,
        end,
        stresses,
        rf,
        "momentum_h5",
    )
    assert comp.trading["strategy"].tolist() == [
        "momentum_h5",
        "momentum_h5+bocpd_volatility_cash",
        "momentum_h5+bocpd_trend_cash",
    ]
    vol = comp.results["momentum_h5+bocpd_volatility_cash"]
    off = stresses["volatility"].loc[start:end]
    assert off.any()
    # one day after each stress day starts, the filtered portfolio is in cash
    first_off = off[off & ~off.shift(fill_value=False)].index[0]
    nxt = panel.dates[panel.dates.get_loc(first_off) + 1]
    assert vol.positions.loc[nxt] == 0
    st = stress_stats(off)
    assert st["exits"] == len(stress_spells(off)) >= 1
    sig = regime_signals(market_returns(bench, None, "ftse_mib"), rf)
    out = plot_regime(
        sig, with_min_off_days(sig["stress_volatility"], 5), rf, tmp_path / "r.png", "t"
    )
    assert out.exists() and out.stat().st_size > 0
