import json
from dataclasses import replace

import pandas as pd
import pytest

from forest.backtest.baselines import momentum_scores
from forest.backtest.portfolio import simulate
from forest.live.pipeline import (
    BLOCKED,
    CONFIRMED,
    NO_ORDERS,
    PENDING,
    REJECTED,
    SENT,
    KillSwitchError,
    Pipeline,
    PipelineError,
    auto_allowed,
)
from forest.live.replay import backtest_reference, replay


@pytest.fixture
def pipe(make_market, live_setup):
    cfg, live = live_setup
    return Pipeline(live, cfg, make_market())


def day(pipe, i):
    return pipe.market.dates[i]


def test_plan_confirm_send_reaches_the_broker(pipe):
    d = day(pipe, 100)
    prop = pipe.plan(d)
    assert prop.status == PENDING and len(prop.orders) == 10
    assert pipe.broker.open_orders() == []
    assert pipe.confirm(d, approved=True).status == CONFIRMED
    sent = pipe.send(d)
    assert sorted(sent) == sorted(o.order_id for o in prop.orders)
    assert pipe.load_proposal(d).status == SENT
    events = [r["event"] for r in pipe.journal.records()]
    assert events.count("sending") == events.count("sent") == 10
    saved = pipe.proposal_path(d)
    assert saved.exists() and saved.with_suffix(".csv").exists()


def test_orders_execute_at_the_next_plan(pipe):
    d0, d1 = day(pipe, 100), day(pipe, 101)
    pipe.plan(d0)
    pipe.confirm(d0, approved=True)
    pipe.send(d0)
    prop = pipe.plan(d1)
    assert prop.status == NO_ORDERS  # horizon 5: next rebalance in 4 sessions
    assert len(pipe.broker.account().positions) > 0
    assert any(r["event"] == "filled" for r in pipe.journal.records())


def test_orders_are_never_sent_twice(pipe):
    d = day(pipe, 100)
    pipe.plan(d)
    pipe.confirm(d, approved=True)
    first = pipe.send(d)
    with pytest.raises(PipelineError):  # the proposal is already sent
        pipe.send(d)
    with pytest.raises(PipelineError):  # and cannot be planned again
        pipe.plan(d)
    assert len(pipe.broker.known_order_ids()) == len(first)


def test_journal_blocks_resending_after_a_crash(pipe):
    d = day(pipe, 100)
    prop = pipe.plan(d)
    pipe.confirm(d, approved=True)
    crashed = prop.orders[0].order_id
    pipe.journal.write("sending", order_id=crashed)  # written, then the process died
    sent = pipe.send(d)
    assert crashed not in sent and len(sent) == len(prop.orders) - 1


def test_unconfirmed_or_rejected_proposals_are_not_sent(pipe):
    d = day(pipe, 100)
    pipe.plan(d)
    with pytest.raises(PipelineError):
        pipe.send(d)
    assert pipe.confirm(d, approved=False).status == REJECTED
    with pytest.raises(PipelineError):
        pipe.send(d)
    assert pipe.broker.open_orders() == []


def test_orders_changed_after_confirmation_are_refused(pipe):
    d = day(pipe, 100)
    pipe.plan(d)
    pipe.confirm(d, approved=True)
    path = pipe.proposal_path(d)
    data = json.loads(path.read_text())
    data["orders"][0]["shares"] += 1
    path.write_text(json.dumps(data))
    with pytest.raises(PipelineError, match="cambiati dopo la conferma"):
        pipe.send(d)


def test_old_proposals_expire(pipe):
    d0, d1 = day(pipe, 100), day(pipe, 101)
    pipe.plan(d0)
    pipe.plan(d1)  # the market moved on: d0's orders would be stale
    with pytest.raises(PipelineError, match="scaduta"):
        pipe.confirm(d0, approved=True)
    with pytest.raises(PipelineError, match="non si torna indietro"):
        pipe.plan(day(pipe, 90))


def test_blocked_proposal_cannot_be_confirmed(pipe):
    pipe.live = replace(pipe.live, limits=replace(pipe.live.limits, max_orders_per_day=3))
    d = day(pipe, 100)
    prop = pipe.plan(d)
    assert prop.status == BLOCKED and prop.violations
    with pytest.raises(PipelineError, match="bloccata"):
        pipe.confirm(d, approved=True)
    assert any(r["event"] == "blocked" for r in pipe.journal.records())


def test_rejected_rebalance_is_proposed_again_the_next_day(pipe):
    d0, d1 = day(pipe, 100), day(pipe, 101)
    pipe.plan(d0)
    pipe.confirm(d0, approved=False)
    assert pipe.plan(d1).status == PENDING


def test_kill_switch_cancels_open_orders_and_blocks_everything(pipe):
    d = day(pipe, 100)
    pipe.plan(d)
    pipe.confirm(d, approved=True)
    sent = pipe.send(d)
    cancelled = pipe.stop("prova")
    assert sorted(cancelled) == sorted(sent)
    assert pipe.broker.open_orders() == []
    assert pipe.live.stop_file.exists()
    assert "prova" in pipe.stopped()
    for step in (lambda: pipe.plan(day(pipe, 101)), lambda: pipe.send(d)):
        with pytest.raises(KillSwitchError):
            step()
    pipe.live.stop_file.unlink()  # removed by hand
    assert pipe.plan(day(pipe, 101)).status == PENDING


def test_kill_switch_blocks_between_confirmation_and_send(pipe):
    d = day(pipe, 100)
    pipe.plan(d)
    pipe.confirm(d, approved=True)
    pipe.stop()
    with pytest.raises(KillSwitchError):
        pipe.send(d)
    assert pipe.broker.known_order_ids() == set()


def test_auto_needs_two_keys_for_real_money():
    assert auto_allowed("paper", True)
    assert not auto_allowed("paper", False)
    assert auto_allowed("auto", True)
    assert not auto_allowed("auto", False)  # without the flag the pipeline asks
    with pytest.raises(PipelineError):
        auto_allowed("confirm", True)


def test_real_modes_are_not_available_yet(make_market, live_setup):
    cfg, live = live_setup
    for mode in ("confirm", "auto"):
        with pytest.raises(PipelineError, match="incremento 16"):
            Pipeline(replace(live, mode=mode), cfg, make_market())


def test_status_works_without_market_data(live_setup):
    cfg, live = live_setup
    status = Pipeline(live, cfg, None).status()
    assert status["mode"] == "paper" and status["cash"] == live.capital_eur
    assert status["stop"] is None and status["latest_proposal"] is None


def test_replay_holds_the_same_stocks_as_the_backtest(make_market, live_setup):
    cfg, live = live_setup
    # Wide limits so that every order fills, as in the backtest engine.
    live = replace(live, orders=replace(live.orders, limit_offset=0.09))
    pipe = Pipeline(live, cfg, make_market())
    start, end = day(pipe, 60).date().isoformat(), day(pipe, 140).date().isoformat()
    days = replay(pipe, start, end)
    assert len(days) == 81 and (days["status"] != BLOCKED).all()
    assert set(days["status"]) == {SENT, NO_ORDERS} and days["sent"].sum() > 10
    assert (days["cash"] >= 0).all() and (days["positions"] <= cfg.backtest.top_n).all()

    panel = pipe.market.panel
    sessions = pipe.market.dates[60:141]
    bt = replace(cfg.backtest, initial_capital_eur=live.capital_eur)
    scores = momentum_scores(panel, cfg.baselines.momentum_lookback_days)
    res = simulate(panel, scores, sessions[::5], bt, sessions[0], sessions[-1])
    trades = res.trades
    signed = trades["shares"].where(trades["side"] == "buy", -trades["shares"])
    net = signed.groupby(trades["ticker"]).sum()
    held_bt = set(net[net > 0].index)
    assert set(pipe.broker.account().positions) == held_bt

    ref = backtest_reference(pipe, start, end)
    assert ref.index[0] == pd.Timestamp(start) and len(ref) == 81
    assert days["value"].iloc[-1] == pytest.approx(ref.iloc[-1], rel=0.05)


def test_unfilled_orders_repeat_the_rebalance_next_session(make_market, live_setup):
    cfg, live = live_setup
    market = make_market()
    d0, d1 = market.dates[100], market.dates[101]
    market.panel.open.loc[d1] = market.panel.close.loc[d0] * 1.05  # every buy misses its limit
    pipe = Pipeline(live, cfg, market)
    pipe.plan(d0)
    pipe.confirm(d0, approved=True)
    pipe.send(d0)
    prop = pipe.plan(d1)
    assert pipe.broker.account().positions == {}
    assert sum(r["event"] == "expired" for r in pipe.journal.records()) == 10
    assert prop.rebalance and prop.status == PENDING
