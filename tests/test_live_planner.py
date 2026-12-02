import numpy as np
import pandas as pd
import pytest

from forest.config import load_config
from forest.live.broker import Account, Position
from forest.live.orders import BUY, SELL
from forest.live.planner import plan_orders, strategy_scores


@pytest.fixture
def costs():
    return load_config().backtest.costs


def ranked(market, order):
    """Scores that rank the tickers in the given order (first = best)."""
    s = pd.Series(np.nan, index=market.panel.tickers)
    for i, t in enumerate(order):
        s[t] = len(order) - i
    return s


def plan(account, market, scores, costs, top_n=3, capital=10_000.0, offset=0.01):
    day = market.dates[-1]
    return plan_orders(
        account,
        market,
        day,
        scores,
        top_n=top_n,
        capital_eur=capital,
        limit_offset=offset,
        costs=costs,
    )


def test_empty_account_buys_the_top_n_in_ranking_order(make_market, costs):
    market = make_market(n_days=40, n_tickers=6)
    order = ["T03.MI", "T01.MI", "T05.MI"]
    p = plan(Account(cash=20_000.0), market, ranked(market, order), costs, capital=9_000.0)
    assert p.target == ["T03.MI", "T01.MI", "T05.MI"]
    assert [o.ticker for o in p.orders] == p.target
    assert all(o.side == BUY for o in p.orders)
    close = market.panel.close.iloc[-1]
    for o in p.orders:
        assert o.shares == int(3000 // close[o.ticker])
        assert o.limit_price <= close[o.ticker] * 1.01
    assert p.orders[0].reason == "entra nei primi 3 (posizione 1)"


def test_exits_are_sold_and_stayers_untouched(make_market, costs):
    market = make_market(n_days=40, n_tickers=6)
    held = {
        "T00.MI": Position("T00.MI", 50, 1000.0),
        "T01.MI": Position("T01.MI", 50, 1000.0),
    }
    p = plan(
        Account(cash=5_000.0, positions=held),
        market,
        ranked(market, ["T01.MI", "T02.MI", "T03.MI"]),
        costs,
    )
    sides = {o.ticker: o.side for o in p.orders}
    assert sides == {"T00.MI": SELL, "T02.MI": BUY, "T03.MI": BUY}
    sale = next(o for o in p.orders if o.side == SELL)
    assert sale.shares == 50
    assert sale.limit_price >= market.panel.close.iloc[-1]["T00.MI"] * 0.99


def test_capital_cap_limits_the_budget(make_market, costs):
    market = make_market(n_days=40, n_tickers=6)
    p = plan(
        Account(cash=100_000.0),
        market,
        ranked(market, ["T00.MI", "T01.MI"]),
        costs,
        top_n=2,
        capital=4_000.0,
    )
    assert p.budget == pytest.approx(2_000.0)
    assert sum(o.value for o in p.orders) <= 4_000.0 * 1.011


def test_purchases_fit_the_cash_in_the_worst_case(make_market, costs):
    market = make_market(n_days=40, n_tickers=6)
    p = plan(
        Account(cash=2_500.0),
        market,
        ranked(market, ["T00.MI", "T01.MI", "T02.MI"]),
        costs,
        capital=10_000.0,
    )
    spent = sum(o.value * 1.002 + costs.commission(o.value) for o in p.orders)
    assert spent <= 2_500.0
    assert any("liquidità" in n for n in p.notes)


def test_held_stock_without_close_is_not_sold_today(make_market, costs):
    market = make_market(n_days=40, n_tickers=6)
    market.panel.close.iloc[-1, 0] = np.nan  # T00 suspended today
    held = {"T00.MI": Position("T00.MI", 50, 1000.0)}
    p = plan(
        Account(cash=5_000.0, positions=held), market, ranked(market, ["T01.MI"]), costs, top_n=1
    )
    assert [o.ticker for o in p.orders] == ["T01.MI"]
    assert any("T00.MI" in n and "rimandata" in n for n in p.notes)


def test_momentum_scores_match_the_backtest_baseline(make_market):
    market = make_market(n_days=60, n_tickers=4)
    day = market.dates[-1]
    s = strategy_scores("momentum", market, day, 20)
    adj = market.panel.adj_close
    assert s["T02.MI"] == pytest.approx(adj.iloc[-1]["T02.MI"] / adj.iloc[-21]["T02.MI"] - 1)
    with pytest.raises(ValueError):
        strategy_scores("lstm", market, day, 20)
