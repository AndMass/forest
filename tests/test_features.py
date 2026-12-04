"""Input features and quick screen (increment 27)."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import forest.features as features
from forest.backtest.metrics import forecast_metrics
from forest.backtest.panel import Panel
from forest.config import ConfigError, load_config, validate
from forest.features import NAMES, SCREENED, daily_ic, feature, screen

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def cfg():
    return load_config()


def full_panel(end: str = "2015-12-31", n_tickers: int = 12, seed: int = 0) -> Panel:
    """Random prices with every field the features read, a suspension and a dividend."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2006-12-01", end)
    tickers = [f"T{i:02d}.MI" for i in range(n_tickers)]
    shape = (len(dates), n_tickers)

    def table(values):
        return pd.DataFrame(values, index=dates, columns=tickers)

    close = table(20 * np.exp(np.cumsum(rng.normal(0.0, 0.015, shape), axis=0)))
    open_ = close.shift(1).fillna(close) * np.exp(rng.normal(0.0, 0.005, shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 0.005, shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 0.005, shape)))
    volume = table(rng.integers(0, 100_000, shape).astype(float))
    adj = close.copy()
    adj.iloc[:400, 0] *= 0.95  # a dividend paid on day 400
    suspended = slice(600, 640)
    for t in (open_, close, adj, high, low, volume):
        t.iloc[suspended, 1] = np.nan
    return Panel(
        open=open_,
        close=close,
        adj_close=adj,
        dividends=table(0.0),
        tradable=close.notna() & (np.arange(len(dates))[:, None] >= 300),
        high=high,
        low=low,
        volume=volume,
        market=close.mean(axis=1) * 1000,
    )


def small_panel() -> Panel:
    dates = pd.bdate_range("2024-01-01", periods=6)

    def table(a, b):
        return pd.DataFrame({"A": a, "B": b}, index=dates, dtype=float)

    close = table([10, 11, 12, 11, 13, 14], [5, 5, 5, 5, 5, 5])
    return Panel(
        open=table([10, 10, 11, 12, 12, 13], [5, 5, 5, 5, 5, 5]),
        close=close,
        adj_close=close.copy(),
        dividends=table([0] * 6, [0] * 6),
        tradable=close.notna(),
        high=table([11, 12, 13, 12, 14, 15], [6, 6, 6, 6, 6, 6]),
        low=table([9, 10, 11, 10, 12, 13], [4, 4, 4, 4, 4, 4]),
        volume=table([100, 100, 100, 300, 0, 100], [10, 10, 10, 10, 10, 10]),
        market=pd.Series([100, 101, 102, 101, 103, 104], index=dates, dtype=float),
    )


def test_values(cfg):
    fe = replace(cfg.features, volatility_days=3, momentum_days=2, volume_days=2)
    p = small_panel()
    a = p.close["A"].to_numpy()
    r = np.log(a[1:] / a[:-1])

    def f(name, ticker="A"):
        return feature(p, name, fe)[ticker].to_numpy()

    vol = f("volatility")
    assert np.isnan(vol[:3]).all()
    assert vol[3] == pytest.approx(np.log(np.std(r[:3], ddof=1)))
    assert np.isnan(f("volatility", "B")).all()  # price never moves: no finite log
    assert f("momentum")[2] == pytest.approx(np.log(12 / 10))
    assert np.isnan(f("momentum")[:2]).all()
    rel = feature(p, "relative_return", fe)
    assert rel["A"].iloc[1] == pytest.approx(np.log(1.1) / 2)
    assert rel.iloc[1:].sum(axis=1).to_numpy() == pytest.approx(0.0)
    index = feature(p, "index_return", fe)
    assert index.iloc[1].to_numpy() == pytest.approx([np.log(1.01)] * 2)
    ratio = f("volume_ratio")
    assert np.isnan(ratio[:2]).all()
    assert ratio[2] == pytest.approx(0.0)
    assert ratio[3] == pytest.approx(np.log1p(300) - np.log1p(100))
    assert ratio[4] == pytest.approx(-np.log1p(200))  # no trades: still finite
    assert f("turnover")[1] == pytest.approx(np.log1p(np.median([10 * 100, 11 * 100])))
    assert f("range")[0] == pytest.approx(np.log(11 / 9))
    assert f("intraday")[1] == pytest.approx(np.log(11 / 10))
    assert f("gap")[1] == pytest.approx(np.log(10 / 10))
    assert f("gap")[3] == pytest.approx(np.log(12 / 12))


def test_index_return_across_a_day_without_the_index(cfg):
    p = small_panel()
    market = p.market.copy()
    market.iloc[3] = np.nan  # 101 missing: the index stays at 102 that day
    index = feature(replace(p, market=market), "index_return", cfg.features)["A"]
    assert index.iloc[3] == 0.0
    assert index.iloc[4] == pytest.approx(np.log(103 / 102))


def test_gap_ignores_the_dividend(cfg):
    """Ex-dividend day: yesterday 10 with a 0.5 dividend, today opens at 9.5. The adjusted
    close of yesterday is 9.5, so nothing happened overnight."""
    dates = pd.bdate_range("2024-01-01", periods=2)
    close = pd.DataFrame({"A": [10.0, 9.5]}, index=dates)
    p = Panel(
        open=pd.DataFrame({"A": [10.0, 9.5]}, index=dates),
        close=close,
        adj_close=pd.DataFrame({"A": [9.5, 9.5]}, index=dates),
        dividends=pd.DataFrame({"A": [0.0, 0.5]}, index=dates),
        tradable=close.notna(),
    )
    assert feature(p, "gap", cfg.features)["A"].iloc[1] == pytest.approx(0.0)


@pytest.mark.parametrize("name", NAMES)
def test_no_feature_looks_ahead(cfg, name):
    """The value of day t is the same whether or not the days after t exist."""
    full = full_panel(end="2009-12-31")
    values = feature(full, name, cfg.features)
    assert values.notna().to_numpy().mean() > 0.5
    for day in (full.dates[300], full.dates[620], full.dates[-6]):
        cut = feature(full.until(day), name, cfg.features)
        pd.testing.assert_frame_equal(values.loc[:day], cut)


def test_unknown_feature(cfg):
    with pytest.raises(ValueError, match="unknown feature"):
        feature(small_panel(), "volumes", cfg.features)


def test_daily_ic_is_the_ic_of_the_forecasts():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2024-01-01", periods=40)
    cols = [f"T{i}" for i in range(8)]
    x = pd.DataFrame(rng.normal(size=(40, 8)), index=dates, columns=cols)
    y = 0.3 * x + pd.DataFrame(rng.normal(size=(40, 8)), index=dates, columns=cols)
    mask = pd.DataFrame(rng.random((40, 8)) > 0.2, index=dates, columns=cols)
    mask.iloc[0, 3:] = False  # 3 stocks: too few
    x.iloc[1] = 0.5  # all equal: no ranking
    x.iloc[2, 0] = np.nan
    price = pd.DataFrame(10.0, index=dates, columns=cols)
    ref = forecast_metrics(price * np.exp(x), price, price * np.exp(y), mask)
    ic = daily_ic(x, y, mask, min_stocks=5)
    assert ic.mean() == pytest.approx(ref["information_coefficient"])
    assert len(ic) == ref["ic_days"]
    assert dates[0] not in ic.index and dates[1] not in ic.index


def test_screen(cfg):
    panel = full_panel()
    ic, corr = screen(panel, cfg)
    assert list(ic["feature"]) == list(SCREENED)
    years = [c for c in ic.columns if c.isdigit()]
    assert years == [str(y) for y in range(2008, 2014)]  # tradable only from day 300
    assert (ic["giorni"] > 1000).all() and ic["ic_medio"].abs().max() < 0.2
    assert list(corr.index) == list(corr.columns) == list(SCREENED)
    assert np.diag(corr) == pytest.approx(1.0)
    assert corr.to_numpy() == pytest.approx(corr.to_numpy().T)

    later = panel.dates >= "2014-01-01"  # nothing after the last year changes the screen
    noisy = replace(panel, adj_close=panel.adj_close.mul(np.where(later, 2.0, 1.0), axis=0))
    volume = panel.volume.copy()
    volume.loc[later] = 0.0
    noisy = replace(noisy, volume=volume)
    ic2, corr2 = screen(noisy, cfg)
    pd.testing.assert_frame_equal(ic, ic2)
    pd.testing.assert_frame_equal(corr, corr2)


def test_screen_finds_a_feature_that_knows_the_future(cfg, monkeypatch):
    real = features.feature

    def cheat(panel, name, fe):
        if name == "momentum":
            adj = panel.adj_close
            return np.log(adj.shift(-cfg.tuning.horizon_days) / adj)
        return real(panel, name, fe)

    monkeypatch.setattr(features, "feature", cheat)
    ic, _ = screen(full_panel(), cfg)
    assert ic.set_index("feature").loc["momentum", "ic_medio"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "change",
    [
        {"screen_years": (2007, 2014)},  # 2014 is a validation year of the tuning
        {"screen_years": (2005, 2013)},  # before the data
        {"screen_years": (2013, 2010)},
        {"volatility_days": 1},
        {"volume_days": 0},
        {"min_stocks": 1},
    ],
)
def test_invalid_settings(cfg, change):
    with pytest.raises(ConfigError, match="features"):
        validate(replace(cfg, features=replace(cfg.features, **change)))


def test_script(cfg, monkeypatch, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("screen", SCRIPTS / "screen_features.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    panel = full_panel()
    monkeypatch.setattr(script, "load_config", lambda: cfg)
    monkeypatch.setattr(script, "load_development", lambda *_: None)
    monkeypatch.setattr(script, "build_panel", lambda _: panel)
    monkeypatch.setattr(script, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["screen_features.py"])
    script.main()
    out = tmp_path / "features"
    assert list(pd.read_csv(out / "screen_ic.csv")["feature"]) == list(SCREENED)
    assert pd.read_csv(out / "screen_correlations.csv", index_col=0).shape == (7, 7)
    assert "2007-2013" in capsys.readouterr().out
