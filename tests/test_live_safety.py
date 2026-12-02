from dataclasses import replace

import pytest

from forest.config import load_config
from forest.live.broker import Account, Position
from forest.live.config import load_live_config
from forest.live.orders import BUY, SELL, Order, limit_price, order_id
from forest.live.safety import check_orders


@pytest.fixture
def ctx(make_market):
    market = make_market(n_days=40, n_tickers=6)
    return market, market.dates[-1], load_live_config(), load_config().backtest.costs


def buy(market, day, ticker="T01.MI", shares=40, limit=None):
    close = float(market.panel.close.loc[day, ticker])
    lim = limit if limit is not None else limit_price(close, BUY, 0.01)
    return Order(
        order_id(day, BUY, ticker), day.date().isoformat(), ticker, BUY, shares, lim, close, "t"
    )


def sell(market, day, ticker="T00.MI", shares=40):
    close = float(market.panel.close.loc[day, ticker])
    lim = limit_price(close, SELL, 0.01)
    return Order(
        order_id(day, SELL, ticker), day.date().isoformat(), ticker, SELL, shares, lim, close, "t"
    )


def check(orders, account, ctx, **limits):
    market, day, live, costs = ctx
    lim = replace(live.limits, **limits)
    return check_orders(orders, account, market, day, lim, live.orders.limit_offset, costs)


def test_sensible_orders_pass(ctx):
    market, day, *_ = ctx
    account = Account(cash=1_000.0, positions={"T00.MI": Position("T00.MI", 40, 800.0)})
    assert check([sell(market, day), buy(market, day)], account, ctx) == []


def test_order_above_the_maximum_value_blocks(ctx):
    market, day, *_ = ctx
    errors = check([buy(market, day, shares=40)], Account(cash=5_000.0), ctx, max_order_eur=500)
    assert any("oltre il massimo" in e for e in errors)


def test_too_many_orders_or_too_much_value_in_a_day_blocks(ctx):
    market, day, *_ = ctx
    orders = [buy(market, day, f"T0{i}.MI", shares=10) for i in range(1, 4)]
    assert any(
        "ordini, oltre" in e
        for e in check(orders, Account(cash=5_000.0), ctx, max_orders_per_day=2)
    )
    assert any(
        "controvalore del giorno" in e
        for e in check(orders, Account(cash=5_000.0), ctx, max_daily_value_eur=300)
    )


def test_limit_far_from_the_close_blocks(ctx):
    market, day, *_ = ctx
    close = float(market.panel.close.loc[day, "T01.MI"])
    errors = check([buy(market, day, limit=round(close * 1.05, 4))], Account(cash=5_000.0), ctx)
    assert any("oltre ±1%" in e for e in errors)


def test_selling_more_than_held_or_buying_without_cash_blocks(ctx):
    market, day, *_ = ctx
    account = Account(cash=100.0, positions={"T00.MI": Position("T00.MI", 10, 200.0)})
    errors = check([sell(market, day, shares=40), buy(market, day)], account, ctx)
    assert any("vendita di 40 azioni, possedute 10" in e for e in errors)
    assert any("superano la liquidità" in e for e in errors)


def test_buying_a_stock_already_held_blocks(ctx):
    market, day, *_ = ctx
    account = Account(cash=5_000.0, positions={"T01.MI": Position("T01.MI", 10, 200.0)})
    assert any("raddoppierebbe" in e for e in check([buy(market, day)], account, ctx))


def test_stale_or_missing_close_blocks(ctx):
    market, day, live, costs = ctx
    o = buy(market, day)
    market.panel.close.loc[day, "T01.MI"] = float("nan")
    errors = check_orders([o], Account(cash=5_000.0), market, day, live.limits, 0.01, costs)
    assert any("nessuna chiusura" in e for e in errors)
    earlier = market.until(market.dates[-2])
    errors = check_orders([o], Account(cash=5_000.0), earlier, day, live.limits, 0.01, costs)
    assert any("i dati finiscono" in e for e in errors)


def test_big_move_or_low_volume_blocks(ctx):
    market, day, *_ = ctx
    market.panel.close.loc[day, "T01.MI"] *= 1.3
    errors = check([buy(market, day)], Account(cash=5_000.0), ctx)
    assert any("si è mosso del" in e for e in errors)
    market.volume.loc[:, "T02.MI"] = 1_000.0
    errors = check([buy(market, day, "T02.MI", shares=40)], Account(cash=5_000.0), ctx)
    assert any("volume medio" in e for e in errors)


def test_untradable_stock_and_stale_decision_date_block(ctx):
    market, day, *_ = ctx
    market.panel.tradable.loc[day, "T01.MI"] = False
    o = replace(buy(market, day), decision_date="2020-01-01")
    errors = check([o], Account(cash=5_000.0), ctx)
    assert any("non acquistabile" in e for e in errors)
    assert any("deciso il 2020-01-01" in e for e in errors)
