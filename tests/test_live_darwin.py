import math

import pytest

from forest.live.darwin import (
    DarwinClient,
    DarwinError,
    ReadOnlyError,
    error_code,
    mask_line,
    parse_account,
    parse_availability,
    parse_darwin_status,
    parse_order,
    parse_stock,
)


def client(server, timeout=1.0, idle=0.2, flowpoint=True):
    return DarwinClient("127.0.0.1", server.port, timeout=timeout, idle=idle, flowpoint=flowpoint)


def unframed(answers):
    """The answers of a Darwin that ignores FLOWPOINT: no BEGIN/END around lists."""
    out = {k: [x for x in v if not x.startswith(("BEGIN", "END"))] for k, v in answers.items()}
    out.pop("FLOWPOINT TRUE")
    return out


# --- parsing, on the examples of the documentation ----------------------------------------
def test_status_with_and_without_the_datafeed_field():
    new = parse_darwin_status("DARWIN_STATUS;CONN_OK;TRUE;Release 1.2.1 build 01/08/2020")
    assert new.ok and new.datafeed_enabled and new.release == "Release 1.2.1 build 01/08/2020"
    old = parse_darwin_status("DARWIN_STATUS;CONN_SLOW;Release 1.00 20130101")
    assert not old.ok and not old.datafeed_enabled and old.release == "Release 1.00 20130101"


def test_availability_uses_the_stocks_cash_and_survives_the_doc_typo():
    real = parse_availability("AVAILABILITY;17:20:44;539899.8;542133.0;0.0;0.0;541257.3")
    assert real.stocks == 539899.8 and real.total == 541257.3 and real.stocks_leverage == 542133.0
    typo = parse_availability("AVAILABILITY;14:47:04;1000;5000:0;0;5000")
    assert typo.stocks == 1000 and typo.total == 5000 and math.isnan(typo.stocks_leverage)


def test_stock_lines_with_extra_fields_and_markers():
    a = parse_stock("STOCK;A2A;10:40:58;4;0;4;1.2375;-1;-1")
    assert (a.ticker, a.portfolio_qty, a.trading_qty, a.avg_price) == ("A2A", 4, 4, 1.2375)
    assert not a.pending
    b = parse_stock("STOCK;A2A;16:41:49;82;70;70> -70;1.1326;-4")
    assert b.portfolio_qty == 82 and b.directa_qty == 70 and b.trading_qty == 70 and b.pending
    c = parse_stock("STOCK; FCA; 10: 03: 16; 0; 1; 1> 1; 0.0")
    assert c.ticker == "FCA" and c.time == "10:03:16" and c.portfolio_qty == 0 and c.pending


def test_order_lines_with_and_without_execution_fields():
    o = parse_order("ORDER;FCA;12:49:11;ORD001;ACQAZ;4.20;0.00;10;2000")
    assert (o.order_id, o.operation, o.quantity, o.limit_price) == ("ORD001", "ACQAZ", 10, 4.2)
    assert o.is_open and o.status == "in negoziazione"
    filled = parse_order(
        "ORDER;A2A;10:51:32;ORD105037;ACQAZ;1.345;0.0;1;2003;1.3400;1.3440;0;P3710513238520"
    )
    assert filled.status_code == 2003 and not filled.is_open


def test_account_code_is_masked():
    acc = parse_account("INFOACCOUNT;12:49:11;4751123;150000;1200;430")
    assert acc.account == "*****23" and acc.liquidity == 150000
    assert mask_line("INFOACCOUNT;12:49:11;4751123;150000;1200;430").count("4751123") == 0
    assert mask_line("STOCK;A2A;10:40:58;4;0;4;1.2375;-1") == "STOCK;A2A;10:40:58;4;0;4;1.2375;-1"


def test_error_code():
    assert error_code("ERR;N/A;1018") == 1018
    assert error_code("ERR;FFFF;1007") == 1007


# --- read-only: nothing that can change orders reaches the socket -------------------------
@pytest.mark.parametrize(
    "command",
    [
        "ACQAZ F1,ENI,10,13.5",
        "VENAZ F1,ENI,10,13.5",
        "ACQMARKET F1,ENI,10",
        "REVORD F1",
        "REVALL ENI",
        "MODORD F1,13.6",
        "CONFORD F1",
        "CLOSEDARWIN",
        "FLOWPOINT FALSE",
        "UPDATEORDER TRUE",
        "PRICEEXE TRUE",
        "acqaz F1,ENI,10,13.5",
        "",
    ],
)
def test_order_commands_are_refused_before_the_socket(fake_darwin, darwin_answers, command):
    server = fake_darwin(darwin_answers)
    with client(server) as darwin:
        with pytest.raises(ReadOnlyError):
            darwin._send(command)
        darwin.status()
    assert server.received == ["FLOWPOINT TRUE", "DARWINSTATUS"]


def test_only_this_computer_is_allowed():
    with pytest.raises(DarwinError, match="solo da questo computer"):
        DarwinClient("192.168.1.10", 10002)


# --- conversation with the fake Darwin ----------------------------------------------------
def test_reads_status_cash_holdings_and_orders(fake_darwin, darwin_answers):
    server = fake_darwin(darwin_answers)
    with client(server) as darwin:
        assert darwin.status().ok
        assert darwin.availability().stocks == 8500.5
        assert darwin.account().account.endswith("23")
        holdings = darwin.holdings()
        orders = darwin.orders()
    assert [h.ticker for h in holdings] == ["A2A", "ENI", "OLD"]
    assert [o.order_id for o in orders if o.is_open] == ["F240603BA2A"]
    assert server.received == [
        "FLOWPOINT TRUE",
        "DARWINSTATUS",
        "INFOAVAILABILITY",
        "INFOACCOUNT",
        "INFOSTOCKS",
        "ORDERLIST",
    ]


def test_unsolicited_lines_and_heartbeats_are_set_aside(fake_darwin, darwin_answers):
    greeting = ("DARWIN_STATUS;CONN_OK;TRUE;Release X", "H", "Trading Disconnesso;false;1024")
    darwin_answers["INFOSTOCKS"] = [
        "H",
        "BEGIN STOCKLIST",
        "STOCK;ENI;16:41:49;20;0;20;13.50;4",
        "H",
        "END STOCKLIST",
    ]
    server = fake_darwin(darwin_answers, greeting)
    with client(server) as darwin:
        assert darwin.availability().stocks == 8500.5
        assert [h.ticker for h in darwin.holdings()] == ["ENI"]
    assert any("DARWIN_STATUS" in x for x in darwin.unsolicited)
    assert all(not line.endswith(" H") for line in darwin.transcript)


def test_empty_portfolio_and_order_list_are_empty_answers(fake_darwin, darwin_answers):
    darwin_answers["INFOSTOCKS"] = ["ERR;N/A;1018"]
    darwin_answers["ORDERLIST"] = ["ERR;N/A;1019"]
    server = fake_darwin(darwin_answers)
    with client(server) as darwin:
        assert darwin.holdings() == []
        assert darwin.orders() == []


def test_flowpoint_frames_lists_up_to_the_end_line(fake_darwin, darwin_answers):
    server = fake_darwin(darwin_answers)
    with client(server, idle=0.05, timeout=3.0) as darwin:
        assert darwin.framed and darwin.notes == []
        assert [h.ticker for h in darwin.holdings()] == ["A2A", "ENI", "OLD"]
        assert darwin.tables() == ["A0;PORTAFOGLIO", "A1;PRIMA"]
    assert server.received[0] == "FLOWPOINT TRUE"


def test_framed_list_without_end_line_is_an_error(fake_darwin, darwin_answers):
    darwin_answers["INFOSTOCKS"] = ["BEGIN STOCKLIST", "STOCK;ENI;16:41:49;20;0;20;13.50;4"]
    server = fake_darwin(darwin_answers)
    with client(server, timeout=0.5, idle=0.05) as darwin:
        with pytest.raises(DarwinError, match="manca la riga END"):
            darwin.holdings()


def test_framed_empty_list(fake_darwin, darwin_answers):
    darwin_answers["ORDERLIST"] = ["BEGIN ORDERLIST", "END ORDERLIST"]
    server = fake_darwin(darwin_answers)
    with client(server) as darwin:
        assert darwin.orders() == []


def test_without_flowpoint_lists_end_after_silence(fake_darwin, darwin_answers):
    server = fake_darwin(unframed(darwin_answers))
    with client(server, idle=0.2, timeout=2.0) as darwin:
        assert not darwin.framed
        assert "FLOWPOINT non confermato" in darwin.notes[0]
        assert [h.ticker for h in darwin.holdings()] == ["A2A", "ENI", "OLD"]
        assert len(darwin.orders()) == 2


def test_flowpoint_can_be_left_alone(fake_darwin, darwin_answers):
    server = fake_darwin(unframed(darwin_answers))
    with client(server, flowpoint=False) as darwin:
        assert len(darwin.holdings()) == 3
    assert "FLOWPOINT TRUE" not in server.received and darwin.notes == []


def test_errors_and_silence_become_darwin_errors(fake_darwin, darwin_answers):
    darwin_answers["INFOAVAILABILITY"] = ["ERR;N/A;1031"]
    darwin_answers["INFOACCOUNT"] = None
    server = fake_darwin(darwin_answers)
    with client(server, timeout=0.3, idle=0.1) as darwin:
        with pytest.raises(DarwinError, match="rifai il login") as err:
            darwin.availability()
        assert err.value.code == 1031
        with pytest.raises(DarwinError, match="nessuna risposta"):
            darwin.account()


def test_darwin_closed_is_explained(fake_darwin, darwin_answers):
    server = fake_darwin(darwin_answers)
    port = server.port
    server.close()
    with pytest.raises(DarwinError, match="Darwin non risponde"):
        with DarwinClient("127.0.0.1", port, timeout=0.5, idle=0.1):
            pass


def test_transcript_masks_the_account(fake_darwin, darwin_answers):
    server = fake_darwin(darwin_answers)
    with client(server) as darwin:
        darwin.account()
    assert "> INFOACCOUNT" in darwin.transcript
    assert not any("4751123" in line for line in darwin.transcript)
