from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from forest.backtest.portfolio import affordable_shares, select_top, simulate
from forest.config import load_config


@pytest.fixture
def bt():
    return replace(load_config().backtest, top_n=1)


def scores_for(panel, rows: dict) -> pd.DataFrame:
    """Scores by row position: {0: {"A": 1.0}} gives A a score of 1 on the first day."""
    s = pd.DataFrame(np.nan, index=panel.dates, columns=panel.tickers)
    for i, values in rows.items():
        for ticker, v in values.items():
            s.iloc[i, s.columns.get_loc(ticker)] = v
    return s


def run(panel, scores, bt, rebalance_rows=None):
    rows = rebalance_rows if rebalance_rows is not None else range(len(panel.dates))
    return simulate(
        panel, scores, panel.dates[list(rows)], bt, panel.dates[0], panel.dates[-1], name="t"
    )


def test_commission_has_minimum_and_maximum(bt):
    costs = bt.costs
    assert costs.commission(100.0) == 1.5
    assert costs.commission(5000.0) == pytest.approx(9.5)
    assert costs.commission(20000.0) == 18.0


def test_affordable_shares_counts_commission_and_tobin_tax(bt):
    # 100 shares at 100 cost 10,000 + 20 Tobin tax + 18 commission: one share less fits
    assert affordable_shares(100, 100.0, 10_000.0, bt.costs) == 99
    assert affordable_shares(5, 100.0, 10_000.0, bt.costs) == 5
    assert affordable_shares(10, 100.0, 50.0, bt.costs) == 0


def test_select_top_skips_untradable_missing_and_too_expensive():
    scores = np.array([5.0, 4.0, np.nan, 3.0, 2.0, 2.0])
    tradable = np.array([False, True, True, True, True, True])
    close = np.array([10.0, 2000.0, 10.0, 10.0, 10.0, 10.0])
    # 0 not tradable, 1 costs more than the budget, 2 has no score; tie 4/5 -> first
    assert select_top(scores, tradable, close, budget=1000.0, top_n=2).tolist() == [3, 4]


def test_buy_at_next_open_then_switch_with_tax(make_panel, bt):
    panel = make_panel(
        close={"A": [100, 100, 110, 120, 120], "B": [50, 50, 50, 50, 50]},
        open_={"A": [100, 100, 105, 120, 120]},
    )
    scores = scores_for(panel, {0: {"A": 2, "B": 1}, 2: {"A": 1, "B": 2}})
    res = run(panel, scores, bt, rebalance_rows=[0, 2])
    t = res.trades
    assert t["side"].tolist() == ["buy", "sell", "buy"]
    buy_a, sell_a, buy_b = (t.iloc[k] for k in range(3))

    assert buy_a["date"] == panel.dates[1] and buy_a["price"] == 100
    assert buy_a["shares"] == 99
    assert buy_a["ftt"] == pytest.approx(9900 * 0.002)
    assert sell_a["date"] == panel.dates[3] and sell_a["price"] == 120
    gain = 99 * 120 - 18 - (9900 + 18)
    assert sell_a["gain"] == pytest.approx(gain)
    assert sell_a["tax"] == pytest.approx(0.26 * gain)
    assert buy_b["date"] == panel.dates[3]

    cash_after_sale = 10_000 - (9900 + 18 + 19.8) + 99 * 120 - 18 - 0.26 * gain
    b_cost = buy_b["value"] + buy_b["commission"] + buy_b["ftt"]
    assert res.cash.iloc[3] == pytest.approx(cash_after_sale - b_cost)
    assert res.equity.iloc[0] == 10_000
    assert res.equity.iloc[4] == pytest.approx(res.cash.iloc[4] + buy_b["shares"] * 50)
    assert res.totals["capital_gains_tax"] == pytest.approx(0.26 * gain)


def test_held_stock_is_not_traded_again(make_panel, bt):
    panel = make_panel(close={"A": [10.0] * 6, "B": [10.0] * 6})
    scores = scores_for(panel, {i: {"A": 2, "B": 1} for i in range(6)})
    res = run(panel, scores, bt)
    assert len(res.trades) == 1


def test_dividend_goes_to_shares_held_before_the_open(make_panel, bt):
    panel = make_panel(close={"A": [100.0] * 5}, dividends={"A": [0, 1.0, 2.0, 0, 0]})
    scores = scores_for(panel, {0: {"A": 1}})
    res = run(panel, scores, bt, rebalance_rows=[0])
    # bought at the open of day 1: the day-1 dividend is not ours, the day-2 one is
    assert res.dividends["date"].tolist() == [panel.dates[2]]
    assert res.totals["dividends_gross"] == pytest.approx(99 * 2.0)
    assert res.totals["dividend_tax"] == pytest.approx(0.26 * 99 * 2.0)


def test_sale_waits_for_a_valid_open(make_panel, bt):
    panel = make_panel(
        close={"A": [10.0, 10, 10, 10, 10], "B": [10.0] * 5},
        open_={"A": [10.0, 10, np.nan, np.nan, 11]},
    )
    scores = scores_for(panel, {0: {"A": 2, "B": 1}, 1: {"A": 1, "B": 2}})
    res = run(panel, scores, bt, rebalance_rows=[0, 1])
    sells = res.trades[res.trades["side"] == "sell"]
    assert sells["date"].tolist() == [panel.dates[4]]
    assert sells["price"].tolist() == [11.0]


def test_untradable_holding_is_sold(make_panel, bt):
    panel = make_panel(
        close={"A": [10.0] * 4, "B": [10.0] * 4},
        tradable={"A": [True, True, False, False], "B": [False, False, False, False]},
    )
    scores = scores_for(panel, {i: {"A": 1, "B": 2} for i in range(4)})
    res = run(panel, scores, bt)
    assert res.trades["side"].tolist() == ["buy", "sell"]
    assert res.trades["date"].tolist() == [panel.dates[1], panel.dates[3]]


def test_no_orders_on_the_last_day_and_latent_tax(make_panel, bt):
    panel = make_panel(close={"A": [10.0, 10.0, 20.0]})
    scores = scores_for(panel, {i: {"A": 1} for i in range(3)})
    res = run(panel, scores, bt)
    assert len(res.trades) == 1
    shares = res.trades.iloc[0]["shares"]
    basis = shares * 10 + res.trades.iloc[0]["commission"]
    value = shares * 20
    expected = 0.26 * (value - bt.costs.commission(value) - basis)
    assert res.totals["latent_tax"] == pytest.approx(expected)


def test_ten_positions_with_equal_entry(make_panel):
    bt = load_config().backtest
    tickers = {f"S{i}": [20.0] * 3 for i in range(12)}
    panel = make_panel(close=tickers)
    scores = scores_for(panel, {0: {f"S{i}": 12 - i for i in range(12)}})
    res = run(panel, scores, bt, rebalance_rows=[0])
    assert res.trades["ticker"].tolist() == [f"S{i}" for i in range(10)]  # in ranking order
    # 1,000 € each at 20 €; costs leave too little cash for the last one in full
    assert res.trades["shares"].tolist() == [50] * 9 + [48]
    assert res.positions.iloc[-1] == 10


def test_sale_that_does_not_cover_the_commission_is_not_made(make_panel, bt):
    # 3 € buy one share of A at 1 € (1,5 € commission): what is left is less than the
    # commission, so selling A would leave the account below zero
    bt = replace(bt, initial_capital_eur=3.0)
    panel = make_panel(close={"A": [1.0] * 5, "B": [1.0] * 5})
    scores = scores_for(panel, {0: {"A": 2, "B": 1}, 1: {"A": 1, "B": 2}})
    res = run(panel, scores, bt, rebalance_rows=[0, 1])
    assert res.trades["side"].tolist() == ["buy"]
    assert (res.cash >= 0).all() and (res.equity >= 0).all()
    assert res.positions.iloc[-1] == 1
