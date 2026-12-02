import pandas as pd
import pytest

from forest.config import load_config
from forest.live.broker import DuplicateOrderError, PaperBroker
from forest.live.orders import BUY, SELL, Order

D0, D1, D2 = pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-04"), pd.Timestamp("2024-06-05")


@pytest.fixture
def costs():
    return load_config().backtest.costs


@pytest.fixture
def broker(tmp_path, costs):
    return PaperBroker(tmp_path / "paper.json", costs, initial_cash=10_000.0)


def order(side, ticker="AAA.MI", shares=100, limit=10.1, day=D0):
    oid = f"F{day:%y%m%d}{'B' if side == BUY else 'S'}{ticker[:3]}"
    return Order(oid, day.date().isoformat(), ticker, side, shares, limit, 10.0, "test")


def prices(**values):
    return pd.Series({f"{k}.MI": v for k, v in values.items()}, dtype=float)


NO_DIV = pd.Series(dtype=float)


def test_buy_fills_at_the_open_with_commission_and_tobin_tax(broker, costs):
    broker.place(order(BUY))
    [e] = broker.settle(D1, prices(AAA=10.0), NO_DIV)
    assert e.kind == "filled" and e.price == 10.0 and e.shares == 100
    assert e.commission == pytest.approx(costs.commission(1000.0))
    assert e.ftt == pytest.approx(2.0)
    acc = broker.account()
    assert acc.cash == pytest.approx(10_000 - 1000 - e.commission - 2.0)
    assert acc.positions["AAA.MI"].shares == 100
    assert acc.positions["AAA.MI"].cost_basis == pytest.approx(1000 + e.commission)
    assert broker.open_orders() == []


def test_open_above_the_buy_limit_expires_the_order(broker):
    broker.place(order(BUY, limit=10.1))
    [e] = broker.settle(D1, prices(AAA=10.2), NO_DIV)
    assert e.kind == "expired"
    assert broker.account().cash == 10_000
    assert broker.open_orders() == []


def test_missing_open_expires_the_order(broker):
    broker.place(order(BUY))
    [e] = broker.settle(D1, prices(BBB=10.0), NO_DIV)
    assert e.kind == "expired"


def test_purchase_beyond_cash_is_rejected_whole(broker):
    broker.place(order(BUY, shares=2000, limit=10.1))
    [e] = broker.settle(D1, prices(AAA=10.0), NO_DIV)
    assert e.kind == "rejected"
    assert broker.account().positions == {}


def test_sales_run_before_purchases_and_pay_tax_on_the_gain(broker, costs):
    broker.place(order(BUY, "AAA.MI"))
    broker.settle(D1, prices(AAA=10.0), NO_DIV)
    basis = broker.account().positions["AAA.MI"].cost_basis
    cash_before = broker.account().cash
    broker.place(order(BUY, "BBB.MI", shares=50, limit=20.2, day=D1))
    broker.place(order(SELL, "AAA.MI", shares=100, limit=11.0, day=D1))
    events = broker.settle(D2, prices(AAA=12.0, BBB=20.0), NO_DIV)
    assert [e.side for e in events] == [SELL, BUY]
    sell = events[0]
    gain = 1200 - costs.commission(1200) - basis
    assert sell.tax == pytest.approx(0.26 * gain)
    acc = broker.account()
    assert "AAA.MI" not in acc.positions and acc.positions["BBB.MI"].shares == 50
    expected = cash_before + 1200 - costs.commission(1200) - sell.tax
    expected -= 1000 + costs.commission(1000) + 2.0
    assert acc.cash == pytest.approx(expected)


def test_selling_shares_not_held_is_rejected(broker):
    broker.place(order(SELL, shares=10, limit=9.9))
    [e] = broker.settle(D1, prices(AAA=10.0), NO_DIV)
    assert e.kind == "rejected"


def test_dividends_are_paid_net_of_tax(broker):
    broker.place(order(BUY))
    broker.settle(D1, prices(AAA=10.0), NO_DIV)
    cash = broker.account().cash
    [e] = broker.settle(D2, prices(AAA=10.0), prices(AAA=0.5))
    assert e.kind == "dividend"
    assert broker.account().cash == pytest.approx(cash + 50 * 0.74)


def test_duplicate_ids_are_refused_even_after_execution(broker):
    o = order(BUY)
    broker.place(o)
    with pytest.raises(DuplicateOrderError):
        broker.place(o)
    broker.settle(D1, prices(AAA=10.0), NO_DIV)
    with pytest.raises(DuplicateOrderError):
        broker.place(o)


def test_settling_a_day_twice_does_nothing(broker):
    broker.place(order(BUY))
    assert len(broker.settle(D1, prices(AAA=10.0), NO_DIV)) == 1
    assert broker.settle(D1, prices(AAA=10.0), NO_DIV) == []
    assert broker.account().positions["AAA.MI"].shares == 100


def test_orders_decided_on_the_session_stay_open(broker):
    broker.place(order(BUY, day=D1))
    assert broker.settle(D1, prices(AAA=10.0), NO_DIV) == []
    assert len(broker.open_orders()) == 1


def test_state_survives_a_restart(tmp_path, costs, broker):
    broker.place(order(BUY))
    broker.settle(D1, prices(AAA=10.0), NO_DIV)
    again = PaperBroker(tmp_path / "paper.json", costs, initial_cash=1.0)
    assert again.account().positions["AAA.MI"].shares == 100
    assert again.last_session == D1
    assert again.known_order_ids() == broker.known_order_ids()


def test_cancel_all_empties_the_open_orders(broker):
    broker.place(order(BUY))
    broker.place(order(BUY, "BBB.MI"))
    assert sorted(broker.cancel_all()) == sorted(["F240603BAAA", "F240603BBBB"])
    assert broker.open_orders() == []
    assert broker.settle(D1, prices(AAA=10.0, BBB=10.0), NO_DIV) == []
