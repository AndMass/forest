import numpy as np
import pandas as pd
import pytest

from forest.allocation.config import load_allocation
from forest.allocation.engine import affordable, buy_and_hold, order_costs, simulate_allocation
from forest.config import load_config

TICKERS = ["A.MI", "B.MI", "C.MI"]


@pytest.fixture
def al():
    return load_allocation()


@pytest.fixture
def costs():
    return load_config().backtest.costs


def profile(al, name):
    return {p.name: p for p in al.commissions}[name]


def flat_market(make_panel, days=8, **kwargs):
    """A at 10 €, B at 20 €, C at 50 €, prices that never move."""
    return make_panel(
        {"A.MI": [10.0] * days, "B.MI": [20.0] * days, "C.MI": [50.0] * days}, **kwargs
    )


def weights(panel, rows):
    """Targets per day: {first day: {ticker: weight}}, each held until the next entry."""
    out = pd.DataFrame(np.nan, index=panel.dates, columns=panel.tickers)
    for day, w in rows.items():
        out.iloc[day] = [w.get(t, 0.0) for t in panel.tickers]
    return out.ffill()


def run(panel, mu, targets, al, prof, costs, capital=10000.0):
    log_returns = np.log(panel.adj_close).diff()
    return simulate_allocation(
        panel, mu, targets, log_returns, al, 10.0, prof, costs, capital,
        panel.dates[0], panel.dates[-1],
    )  # fmt: skip


def test_affordable_counts_commission_and_tobin_tax():
    assert affordable(10, 10.0, 100.0, lambda v: 1.5, 0.002) == 9
    assert affordable(10, 10.0, 1000.0, lambda v: 1.5, 0.002) == 10
    assert affordable(10, 10.0, 1.0, lambda v: 1.5, 0.0) == 0


def test_order_costs_count_sales_first_and_no_tobin_on_etfs(al, costs):
    tickers = pd.Index(["A.MI", "ETF.MI"])
    price = np.array([10.0, 20.0])
    tiered = profile(al, "tiered")
    # the ETF sale is the 1st execution (8 €), the purchase of A the 2nd (7 €) plus Tobin
    assert order_costs({0: 10, 1: -5}, price, tickers, tiered, costs) == pytest.approx(15.2)
    assert order_costs({1: 5}, price, tickers, profile(al, "percent"), costs) == 1.5


def test_first_day_invests_and_small_gains_do_not_pay_the_orders(make_panel, al, costs):
    panel = flat_market(make_panel)
    mu = pd.DataFrame(0.001, index=panel.dates, columns=panel.tickers)
    targets = weights(panel, {0: {"A.MI": 0.5, "B.MI": 0.5}})
    res = run(panel, mu, targets, al, profile(al, "percent"), costs)
    # bought at the open after the first close; B gets what the cash still allows
    assert res.trades["date"].unique().tolist() == [panel.dates[1]]
    assert res.trades.set_index("ticker")["shares"].to_dict() == {"A.MI": 500, "B.MI": 248}
    # one more share of B would bring the weights to the target, but it does not pay
    assert res.totals["trades"] == 2
    assert res.equity.iloc[0] == 10000.0
    assert res.cash.iloc[-1] < 20.0  # always invested, up to whole shares


def test_moves_when_the_gain_beats_the_costs_and_the_count_restarts_daily(make_panel, al, costs):
    panel = flat_market(make_panel)
    mu = pd.DataFrame(0.001, index=panel.dates, columns=panel.tickers)
    mu.iloc[4:, 2] = 0.05  # from day 4 the model expects C to rise a lot
    targets = weights(panel, {0: {"A.MI": 0.5, "B.MI": 0.5}, 4: {"B.MI": 0.5, "C.MI": 0.5}})
    res = run(panel, mu, targets, al, profile(al, "tiered"), costs)
    trades = res.trades.set_index("date")
    first, move = trades.loc[[panel.dates[1]]], trades.loc[[panel.dates[5]]]
    assert first["commission"].tolist() == [8.0, 7.0]
    # sale of A first, then the purchases by size: C, then one share of B
    assert move[["ticker", "side"]].values.tolist() == [
        ["A.MI", "sell"], ["C.MI", "buy"], ["B.MI", "buy"],
    ]  # fmt: skip
    assert move["commission"].tolist() == [8.0, 7.0, 6.0]
    assert res.positions.iloc[-1] == 2
    assert set(trades.index) == {panel.dates[1], panel.dates[5]}


def test_a_sale_without_price_waits_for_the_next_open(make_panel, al, costs):
    days = 8
    open_a = [10.0] * days
    open_a[5] = np.nan  # A does not trade on day 5
    panel = flat_market(make_panel, open_={"A.MI": open_a})
    mu = pd.DataFrame(0.001, index=panel.dates, columns=panel.tickers)
    mu.iloc[4:, 2] = 0.05
    targets = weights(panel, {0: {"A.MI": 0.5, "B.MI": 0.5}, 4: {"B.MI": 0.5, "C.MI": 0.5}})
    res = run(panel, mu, targets, al, profile(al, "percent"), costs)
    sales = res.trades[res.trades["side"] == "sell"]
    assert sales["date"].tolist() == [panel.dates[6]]
    assert sales["shares"].tolist() == [500]


def test_dividends_reach_the_cash_net_of_tax(make_panel, al, costs):
    days = 8
    panel = flat_market(make_panel, dividends={"B.MI": [0, 0, 0, 1.0, 0, 0, 0, 0]})
    mu = pd.DataFrame(0.001, index=panel.dates, columns=panel.tickers)
    targets = weights(panel, {0: {"A.MI": 0.5, "B.MI": 0.5}})
    res = run(panel, mu, targets, al, profile(al, "percent"), costs)
    assert res.dividends["shares"].tolist() == [248]
    assert res.totals["dividends_gross"] == 248.0
    assert res.cash.iloc[3] - res.cash.iloc[2] == pytest.approx(248 * (1 - costs.dividend_tax))
    assert len(res.equity) == days


def test_etf_bought_at_the_first_open_and_held_without_tobin_tax(al, costs):
    dates = pd.bdate_range("2024-01-01", periods=5)
    close = pd.Series([10.0, 10.0, 11.0, 12.0, 12.0], index=dates)
    open_ = pd.Series([10.0, np.nan, 10.5, 11.5, 12.0], index=dates)
    res = buy_and_hold(open_, close, 1000.0, profile(al, "percent"), costs, "ETF.MI")
    assert res.trades["date"].tolist() == [dates[2]]  # no price on day 1: the next open
    # 95 shares at 10.5 = 997.5 € plus 1.9 per mille of commission fit in 1000 €
    assert res.trades["shares"].tolist() == [95]
    assert res.totals["ftt"] == 0.0
    cash = 1000.0 - 997.5 * 1.0019
    expected = [1000.0, 1000.0, cash + 95 * 11, cash + 95 * 12, cash + 95 * 12]
    assert res.equity.tolist() == pytest.approx(expected)
    assert res.totals["latent_tax"] > 0
