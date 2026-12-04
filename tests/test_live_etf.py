"""The test strategy of the live pipeline: an FTSE MIB ETF bought and held."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forest.config import ConfigError, load_config
from forest.data import pipeline as data_pipeline
from forest.data.holdout import HoldoutLeakError
from forest.data.prepare import load_development_etfs, run_prepare
from forest.live.broker import Account
from forest.live.config import load_live_config, validate_live
from forest.live.market import MarketData, market_from_development
from forest.live.orders import BUY, Order, limit_price, order_id
from forest.live.pipeline import Pipeline, PipelineError
from forest.live.planner import score_table, strategy_top_n
from forest.live.replay import backtest_reference, replay
from forest.live.safety import check_orders

ETF = "ETF.MI"
CALENDAR = pd.bdate_range("2021-06-01", "2025-03-31")


def prices(ticker: str) -> pd.DataFrame:
    close = 10.0 * 1.0005 ** np.arange(len(CALENDAR))
    df = pd.DataFrame({"date": CALENDAR, "ticker": ticker, "volume": 50_000.0})
    for col in ["open", "high", "low", "close", "adj_close"]:
        df[col] = close
    df["dividends"] = 0.0
    df["splits"] = 0.0
    return df


# --- data: downloaded next to the stocks, sealed the same way ------------------------------
def test_etf_prices_are_sealed_like_the_stocks(tmp_path, monkeypatch):
    cfg = load_config()
    raw, holdout, processed = tmp_path / "raw", tmp_path / "holdout", tmp_path / "processed"
    raw.mkdir()
    prices("A.MI").to_parquet(raw / "ohlcv.parquet", index=False)
    prices("FTSEMIB.MI").to_parquet(raw / "benchmark.parquet", index=False)
    dirs = dict(raw_dir=raw, holdout_dir=holdout, processed_dir=processed)
    run_prepare(cfg, **dirs, reports_dir=tmp_path / "reports")  # stocks sealed first
    assert load_development_etfs(processed, holdout).empty  # not downloaded yet

    monkeypatch.setattr(data_pipeline, "download_ohlcv", lambda tickers, start, end: prices(ETF))
    assert data_pipeline.download_etfs(cfg, raw, holdout) == {ETF: "2021-06-01"}
    assert pd.read_parquet(holdout / "etf_full.parquet")["date"].max() == CALENDAR[-1]
    assert pd.read_parquet(raw / "etf.parquet")["date"].max() == pd.Timestamp("2024-12-24")

    run_prepare(cfg, **dirs, reports_dir=tmp_path / "reports")
    etf = load_development_etfs(processed, holdout)
    assert set(etf["ticker"]) == {ETF} and etf["date"].max() == pd.Timestamp("2024-12-24")

    prices(ETF).to_parquet(processed / "etf.parquet", index=False)  # 2025 sneaks in
    with pytest.raises(HoldoutLeakError):
        load_development_etfs(processed, holdout)


def test_etfs_pay_no_tobin_tax():
    costs = load_config().backtest.costs
    assert costs.ftt(ETF) == 0.0
    assert costs.ftt("A.MI") == costs.financial_transaction_tax > 0


# --- strategy -------------------------------------------------------------------------------
def test_buy_and_hold_scores_only_what_it_holds(make_market):
    panel = make_market(n_days=30, n_tickers=3).panel
    scores = score_table("buy_and_hold", panel, 20, ("T01.MI",))
    assert (scores["T01.MI"] == 1.0).all() and scores.drop(columns="T01.MI").isna().all().all()
    assert strategy_top_n("buy_and_hold", ("T01.MI",), 10) == 1
    assert strategy_top_n("momentum", ("T01.MI",), 10) == 10


def test_buy_and_hold_needs_something_to_hold():
    live = load_live_config()
    validate_live(replace(live, strategy="buy_and_hold"))
    with pytest.raises(ConfigError, match="live.hold"):
        validate_live(replace(live, strategy="buy_and_hold", hold=()))


def test_etf_joins_the_market_and_is_tradable_when_it_has_a_price():
    dates = pd.bdate_range("2024-01-01", periods=3)
    dev = pd.DataFrame(
        {
            "date": dates,
            "ticker": "A.MI",
            "open": 10.0,
            "close": 10.0,
            "adj_close": 10.0,
            "dividends": 0.0,
            "tradable": [False, True, True],
            "volume": 1000.0,
        }
    )
    etf = prices(ETF).iloc[:3].assign(date=dates)
    etf.loc[0, "close"] = np.nan
    market = market_from_development(dev, etf)
    assert list(market.panel.tickers) == ["A.MI", ETF]
    assert market.panel.tradable[ETF].tolist() == [False, True, True]
    assert market.volume[ETF].tolist() == [50_000.0] * 3


# --- safety: the volume rule is for stocks --------------------------------------------------
def test_volume_rule_does_not_apply_to_etfs(make_market):
    market = make_market(n_days=40, n_tickers=3)
    market.volume.loc[:, "T01.MI"] = 100.0  # 1% of the volume = 1 share
    day, live, costs = market.dates[-1], load_live_config(), load_config().backtest.costs
    close = float(market.panel.close.loc[day, "T01.MI"])
    order = Order(
        order_id(day, BUY, "T01.MI"),
        day.date().isoformat(),
        "T01.MI",
        BUY,
        20,
        limit_price(close, BUY, 0.01),
        close,
        "t",
    )
    args = ([order], Account(cash=5_000.0), market, day, live.limits, 0.01, costs)
    assert any("volume medio" in e for e in check_orders(*args))
    assert check_orders(*args, etfs=("T01.MI",)) == []


# --- end to end -----------------------------------------------------------------------------
def etf_market(make_market) -> MarketData:
    """The synthetic market with T00.MI renamed to the ETF."""
    m = make_market()
    rename = {"T00.MI": ETF}
    panel = type(m.panel)(
        **{
            f: getattr(m.panel, f).rename(columns=rename)
            for f in ("open", "close", "adj_close", "dividends", "tradable")
        }
    )
    return MarketData(panel=panel, volume=m.volume.rename(columns=rename))


def test_missing_etf_data_is_explained(make_market, live_setup):
    cfg, live = live_setup
    live = replace(live, strategy="buy_and_hold", hold=(ETF,))
    with pytest.raises(PipelineError, match="--etfs-only"):
        Pipeline(live, cfg, make_market())


def test_replay_buys_the_etf_once_and_keeps_it(make_market, live_setup):
    cfg, live = live_setup
    live = replace(live, strategy="buy_and_hold", hold=(ETF,), capital_eur=1_000.0)
    pipe = Pipeline(live, cfg, etf_market(make_market))
    start, end = (pipe.market.dates[i].date().isoformat() for i in (60, 140))
    days = replay(pipe, start, end)

    assert days["sent"].sum() == 1 and days["sent"].iloc[0] == 1
    assert (days["positions"].iloc[1:] == 1).all()
    pos = pipe.broker.account().positions[ETF]
    assert 0 < pos.cost_basis <= 1_000
    assert pipe.broker.account().cash + pos.cost_basis == pytest.approx(1_000)  # no Tobin tax
    ref = backtest_reference(pipe, start, end)
    assert days["value"].iloc[-1] == pytest.approx(ref.iloc[-1], rel=0.01)
