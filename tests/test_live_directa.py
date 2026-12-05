from dataclasses import replace

import pandas as pd
import pytest

from forest.config import ConfigError
from forest.live.broker import Account, Position
from forest.live.check import run_check, ticker_exceptions
from forest.live.config import load_live_config, validate_live
from forest.live.darwin import DarwinClient, ReadOnlyError
from forest.live.directa import DirectaReadOnlyBroker, to_directa, to_yahoo
from forest.live.orders import BUY, Order
from forest.live.reconcile import ManagedBook, managed_account, reconcile, unmanaged


@pytest.fixture
def live(tmp_path):
    return replace(load_live_config(), state_dir=tmp_path / "forest-live")


def make_client_for(server, live):
    d = live.directa
    return lambda: DarwinClient(d.host, server.port, timeout=1.0, idle=0.2)


# --- tickers and configuration ------------------------------------------------------------
def test_tickers_drop_the_suffix_unless_overridden(live):
    d = replace(live.directa, ticker_overrides={"TIT.MI": "TIT1"})
    assert to_directa("ENI.MI", d) == "ENI" and to_yahoo("ENI", d) == "ENI.MI"
    assert to_directa("TIT.MI", d) == "TIT1" and to_yahoo("TIT1", d) == "TIT.MI"


def test_directa_settings_are_checked(live):
    with pytest.raises(ConfigError, match="this computer"):
        validate_live(replace(live, directa=replace(live.directa, host="10.0.0.5")))
    dup = {"A.MI": "X", "B.MI": "X"}
    with pytest.raises(ConfigError, match="same Directa code"):
        validate_live(replace(live, directa=replace(live.directa, ticker_overrides=dup)))
    with pytest.raises(ConfigError):
        validate_live(replace(live, directa=replace(live.directa, idle_seconds=9)))


# --- read-only broker ---------------------------------------------------------------------
def test_broker_reads_cash_and_positions_by_yahoo_ticker(fake_darwin, darwin_answers, live):
    server = fake_darwin(darwin_answers)
    broker = DirectaReadOnlyBroker(live.directa, make_client_for(server, live))
    acc = broker.account()
    assert acc.cash == 8500.5
    assert set(acc.positions) == {"A2A.MI", "ENI.MI"}  # zero shares left out
    assert acc.positions["ENI.MI"].shares == 20
    assert acc.positions["ENI.MI"].cost_basis == pytest.approx(270.0)
    assert broker.open_order_ids() == ["F240603BA2A"]
    assert broker.known_order_ids() == {"F240603BENI", "F240603BA2A"}


def test_broker_refuses_to_place_or_cancel(fake_darwin, darwin_answers, live):
    server = fake_darwin(darwin_answers)
    broker = DirectaReadOnlyBroker(live.directa, make_client_for(server, live))
    order = Order("F240603BENI", "2024-06-03", "ENI.MI", BUY, 1, 13.6, 13.5, "t")
    with pytest.raises(ReadOnlyError, match="incremento 16"):
        broker.place(order)
    with pytest.raises(ReadOnlyError):
        broker.cancel_all()
    assert not any(c.startswith(("ACQ", "VEN", "REV")) for c in server.received)


# --- managed book and reconciliation ------------------------------------------------------
def account(**shares):
    return Account(
        cash=50_000.0,
        positions={f"{t}.MI": Position(f"{t}.MI", n, 10.0 * n) for t, n in shares.items()},
    )


def test_book_survives_a_restart_and_follows_fills(tmp_path):
    book = ManagedBook(tmp_path / "managed.json")
    book.apply_fill("ENI.MI", "buy", 20)
    book.apply_fill("A2A.MI", "buy", 100)
    book.apply_fill("A2A.MI", "sell", 100)
    book.save()
    assert ManagedBook(tmp_path / "managed.json").positions == {"ENI.MI": 20}
    with pytest.raises(ValueError):
        book.apply_fill("ENI.MI", "sell", 21)


def test_reconcile_stops_on_any_difference_in_managed_stocks():
    book = {"ENI.MI": 20, "A2A.MI": 100}
    assert reconcile(book, account(ENI=20, A2A=100, ISP=5)) == []
    assert reconcile(book, account(ENI=10, A2A=100)) == [
        "ENI.MI: attese 20 azioni gestite, nel conto 10"
    ]
    assert len(reconcile(book, account(ENI=25, A2A=100))) == 1  # bought by hand too
    assert len(reconcile(book, account(ENI=20))) == 1  # sold by hand


def test_unmanaged_stocks_are_listed_and_left_out(live):
    book = {"ENI.MI": 20}
    real = account(ENI=20, ISP=500)
    assert unmanaged(book, real) == {"ISP.MI": 500}
    mine = managed_account(real, book, capital_eur=10_000)
    assert set(mine.positions) == {"ENI.MI"} and mine.cash == 10_000


# --- check-directa ------------------------------------------------------------------------
UNIVERSE = pd.DataFrame(
    {
        "symbol": ["A2A", "ENI", "TIT"],
        "yahoo": ["A2A.MI", "ENI.MI", "TLIT.MI"],
    }
)


def test_check_reads_everything_and_sends_no_order(fake_darwin, darwin_answers, live):
    server = fake_darwin(darwin_answers)
    report = run_check(live, make_client_for(server, live), UNIVERSE, table="A1;PRIMA")
    text = "\n".join(report.lines)
    assert report.problems == []
    assert "liquidità per azioni 8,500.50 €" in text
    assert "liste con FLOWPOINT" in text
    assert "ENI -> ENI.MI nell'universo" in text
    assert "nessuna: la pipeline non ha ancora comprato nulla" in text
    assert "non gestiti, mai toccati: A2A.MI (100), ENI.MI (20)" in text
    assert "A0;PORTAFOGLIO, A1;PRIMA" in text
    assert "assente: TLIT.MI -> TLIT" in text
    assert "assente: ETF.MI -> ETF" in text  # live.hold is checked too
    assert "TLIT.MI: codice Euronext TIT, la regola dà TLIT" in text
    assert server.received.index("TABLELIST") < server.received.index("TABLE A1;PRIMA")
    assert all(c in DarwinClientCommands for c in (x.split()[0] for x in server.received))
    assert not any("4751123" in line for line in report.transcript)


DarwinClientCommands = {
    "FLOWPOINT",
    "DARWINSTATUS",
    "INFOAVAILABILITY",
    "INFOACCOUNT",
    "INFOSTOCKS",
    "ORDERLIST",
    "TABLELIST",
    "TABLE",
}


def test_check_flags_a_book_mismatch(fake_darwin, darwin_answers, live):
    book = ManagedBook(live.state_dir / "directa" / "managed.json")
    book.positions = {"ENI.MI": 30}
    book.save()
    server = fake_darwin(darwin_answers)
    report = run_check(live, make_client_for(server, live))
    assert report.problems == ["ENI.MI: attese 30 azioni gestite, nel conto 20"]


def test_check_goes_on_when_one_command_fails(fake_darwin, darwin_answers, live):
    darwin_answers["ORDERLIST"] = ["ERR;N/A;1011"]
    server = fake_darwin(darwin_answers)
    report = run_check(live, make_client_for(server, live))
    assert report.problems == ["ordini: ORDERLIST: trading non disponibile (1011)"]
    assert any("ENI -> ENI.MI" in line for line in report.lines)


def test_check_explains_when_darwin_is_off(fake_darwin, darwin_answers, live):
    server = fake_darwin(darwin_answers)
    make = make_client_for(server, live)
    server.close()
    report = run_check(live, make)
    assert len(report.problems) == 1 and "Darwin non risponde" in report.problems[0]


def test_ticker_exceptions_skip_stocks_without_a_yahoo_ticker(live):
    universe = pd.concat([UNIVERSE, pd.DataFrame({"symbol": ["JUVEAA"], "yahoo": [float("nan")]})])
    assert ticker_exceptions(universe, live) == ticker_exceptions(UNIVERSE, live)


def test_ticker_exceptions_skip_overrides(live):
    assert ticker_exceptions(UNIVERSE, live) == ["TLIT.MI: codice Euronext TIT, la regola dà TLIT"]
    fixed = replace(live, directa=replace(live.directa, ticker_overrides={"TLIT.MI": "TIT"}))
    assert ticker_exceptions(UNIVERSE, fixed) == []


def test_check_flags_flowpoint_not_confirmed(fake_darwin, darwin_answers, live):
    darwin_answers.pop("FLOWPOINT TRUE")
    server = fake_darwin(darwin_answers)
    report = run_check(live, make_client_for(server, live))
    assert report.problems == ["FLOWPOINT non confermato: liste chiuse dopo 0.2 s di silenzio"]
