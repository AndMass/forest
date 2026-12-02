import pandas as pd
import pytest

from forest.live.orders import BUY, SELL, Order, limit_price, order_id, orders_table


def test_order_id_is_fixed_by_day_side_and_ticker():
    day = pd.Timestamp("2024-06-03")
    assert order_id(day, BUY, "ENI.MI") == "F240603BENI"
    assert order_id(day, SELL, "ENI.MI") == "F240603SENI"
    assert order_id(day, BUY, "ENI.MI") == order_id(pd.Timestamp("2024-06-03 18:45"), BUY, "ENI.MI")
    assert order_id(day, BUY, "A2A.MI") != order_id(day + pd.Timedelta(days=1), BUY, "A2A.MI")


@pytest.mark.parametrize("close", [0.4567, 1.0, 13.37, 99.99, 1234.5])
def test_limit_price_stays_within_the_offset(close):
    buy = limit_price(close, BUY, 0.01)
    sell = limit_price(close, SELL, 0.01)
    assert close <= buy <= close * 1.01 + 1e-9
    assert close * 0.99 - 1e-9 <= sell <= close
    assert round(buy, 4) == buy and round(sell, 4) == sell


def test_order_value_and_table():
    o = Order("F240603BENI", "2024-06-03", "ENI.MI", BUY, 10, 14.1, 14.0, "entra")
    assert o.value == pytest.approx(141.0)
    assert Order.from_dict(o.as_dict()) == o
    table = orders_table([o])
    assert table.loc[0, "value"] == pytest.approx(141.0)
    assert list(table.columns)[:3] == ["order_id", "side", "ticker"]
