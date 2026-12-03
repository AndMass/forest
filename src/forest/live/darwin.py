"""Client of the trading port of Darwin, Directa's desktop platform (increment 15).

Darwin, open and logged in on the Mac, listens on 127.0.0.1:10002. The protocol is
plain text: one command per line, answers as lines of fields separated by ";". There is
no login: the session is the one opened by hand in Darwin. Formats follow Directa's API
documentation (2019-2020); what it leaves unclear is checked on the Mac with
`scripts/live.py check-directa`, which saves what Darwin answered.

In this increment the client is read-only: any command outside READ_COMMANDS and
SETTINGS is refused before it reaches the socket, so it cannot place, change or cancel
an order, or close Darwin (CLOSEDARWIN works on every port).

Multi-line answers have no end marker by default. On connection the client turns on
FLOWPOINT, the only setting it may change, so that Darwin frames lists with BEGIN and
END lines ("BEGIN STOCKLIST" ... "END STOCKLIST"), and a list without its END line is an
error. If Darwin does not confirm FLOWPOINT, the client falls back to closing a list
when Darwin is silent for `idle` seconds, and says so in `notes`. TABLELIST and TABLE
always have END lines. An empty portfolio or order list comes back as error 1018 or 1019.
"""

from __future__ import annotations

import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass

READ_COMMANDS = frozenset(
    {
        "DARWINSTATUS",
        "INFOACCOUNT",
        "INFOAVAILABILITY",
        "INFOSTOCKS",
        "ORDERLIST",
        "ORDERLISTPENDING",
        "TABLELIST",
        "TABLE",
    }
)

# Settings the client may send, exactly as written: FLOWPOINT frames lists with BEGIN/END.
FLOWPOINT_ON = "FLOWPOINT TRUE"
SETTINGS = frozenset({FLOWPOINT_ON})

ERROR_CODES = {
    0: "errore sconosciuto",
    1003: "comando sconosciuto",
    1004: "comando non eseguito",
    1006: "Darwin in chiusura",
    1008: "flusso non disponibile",
    1009: "comando incompleto",
    1010: "comando errato",
    1011: "trading non disponibile",
    1018: "nessun titolo in portafoglio",
    1019: "nessun ordine",
    1024: "trading disconnesso",
    1026: "trading in ricaricamento",
    1030: "mercato non abilitato per il conto",
    1031: "sessione non attiva: rifai il login su Darwin",
}
HEARTBEAT = "H"  # sent by Darwin every 10 seconds on the price port, maybe here too
EMPTY_CODES = {1018, 1019}  # an empty portfolio or order list is an answer, not an error

ORDER_STATUS = {
    2000: "in negoziazione",
    2001: "errore di immissione",
    2002: "in negoziazione dopo la convalida",
    2003: "eseguito",
    2004: "annullato",
    2005: "in attesa di convalida",
    2006: "modificato",
}
OPEN_STATUSES = {2000, 2002, 2005, 2006}


class DarwinError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class ReadOnlyError(DarwinError):
    """A command that could change orders, refused in read-only mode."""


@dataclass(frozen=True)
class DarwinStatus:
    connection: str  # CONN_OK | CONN_SLOW | CONN_TROUBLE | CONN_UNAVAILABLE
    datafeed_enabled: bool
    release: str

    @property
    def ok(self) -> bool:
        return self.connection == "CONN_OK"


@dataclass(frozen=True)
class Availability:
    time: str
    stocks: float  # cash available for stocks, without leverage
    stocks_leverage: float
    derivatives: float
    derivatives_leverage: float
    total: float


@dataclass(frozen=True)
class AccountInfo:
    time: str
    account: str  # masked: only the last two characters are kept
    liquidity: float
    gain: float
    open_pl: float


@dataclass(frozen=True)
class Holding:
    ticker: str  # Directa code
    time: str
    portfolio_qty: int
    directa_qty: int
    trading_qty: int
    avg_price: float
    pending: bool  # the ">" marker: an order on the stock has been taken by Directa
    raw: str


@dataclass(frozen=True)
class DarwinOrder:
    ticker: str
    time: str
    order_id: str
    operation: str  # ACQAZ, VENAZ, ...
    limit_price: float
    trigger_price: float
    quantity: int
    status_code: int

    @property
    def status(self) -> str:
        return ORDER_STATUS.get(self.status_code, f"stato {self.status_code}")

    @property
    def is_open(self) -> bool:
        return self.status_code in OPEN_STATUSES


# --- parsing ----------------------------------------------------------------------------
def fields(line: str) -> list[str]:
    return [f.strip() for f in line.strip().split(";")]


def _num(value: str) -> float:
    return float(value.replace(" ", "").replace(",", "."))


def _qty(value: str) -> int:
    match = re.match(r"-?\d+", value.replace(" ", ""))
    if match is None:
        raise ValueError(f"not a quantity: {value!r}")
    return int(match.group())


def mask(account: str) -> str:
    return "*" * max(0, len(account) - 2) + account[-2:]


def error_code(line: str) -> int:
    """The code of an `ERR;<ticker or N/A>;<code>` line."""
    for f in reversed(fields(line)):
        if f.lstrip("-").isdigit():
            return int(f)
    return 0


def parse_darwin_status(line: str) -> DarwinStatus:
    """`DARWIN_STATUS;<connection>[;<datafeed TRUE|FALSE>];<release>`: older releases do not
    have the datafeed field."""
    f = fields(line)
    flag = len(f) > 2 and f[2].upper() in ("TRUE", "FALSE")
    return DarwinStatus(
        connection=f[1],
        datafeed_enabled=flag and f[2].upper() == "TRUE",
        release=";".join(f[3:] if flag else f[2:]),
    )


def _maybe(value: str) -> float:
    try:
        return _num(value)
    except ValueError:
        return float("nan")


def parse_availability(line: str) -> Availability:
    """`AVAILABILITY;<time>;<stocks>;<stocks with leverage>;<derivatives>;<derivatives with
    leverage>;<total liquidity>`. Only the first value, the cash for stocks without
    leverage, is used; the others are read when they parse (the documentation's own
    example has a typo)."""
    f = fields(line)
    stocks = _num(f[2])
    middle = [_maybe(x) for x in f[3:6]] + [float("nan")] * 3
    return Availability(f[1], stocks, *middle[:3], _maybe(f[-1]))


def parse_account(line: str) -> AccountInfo:
    f = fields(line)
    return AccountInfo(f[1], mask(f[2]), _num(f[3]), _num(f[4]), _num(f[5]))


def parse_stock(line: str) -> Holding:
    f = fields(line)
    return Holding(
        ticker=f[1],
        time=f[2].replace(" ", ""),
        portfolio_qty=_qty(f[3]),
        directa_qty=_qty(f[4]),
        trading_qty=_qty(f[5]),
        avg_price=_num(f[6]),
        pending=">" in f[5],
        raw=line.strip(),
    )


def parse_order(line: str) -> DarwinOrder:
    f = fields(line)
    return DarwinOrder(
        ticker=f[1],
        time=f[2],
        order_id=f[3],
        operation=f[4],
        limit_price=_num(f[5]),
        trigger_price=_num(f[6]),
        quantity=_qty(f[7]),
        status_code=int(f[8]),
    )


def mask_line(line: str) -> str:
    """The line as it can be saved or printed: the account code is masked."""
    if line.startswith("INFOACCOUNT;"):
        f = line.split(";")
        if len(f) > 2:
            f[2] = mask(f[2].strip())
        return ";".join(f)
    return line


# --- client -----------------------------------------------------------------------------
class DarwinClient:
    """One connection to the trading port. Use it as a context manager."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10002,
        timeout: float = 5.0,
        idle: float = 0.5,
        connect: Callable[..., socket.socket] = socket.create_connection,
        flowpoint: bool = True,
    ):
        from forest.live.config import LOOPBACK_HOSTS

        if host not in LOOPBACK_HOSTS:
            raise DarwinError(f"Darwin si raggiunge solo da questo computer, non da {host}")
        self.host, self.port, self.timeout, self.idle = host, port, timeout, idle
        self._connect = connect
        self._sock: socket.socket | None = None
        self._buf = ""
        self.flowpoint = flowpoint
        self.framed = False  # True once Darwin confirmed FLOWPOINT on this connection
        self.transcript: list[str] = []  # commands and answers, account code masked
        self.unsolicited: list[str] = []  # lines that answered nothing we asked
        self.notes: list[str] = []  # how the connection went, for the report

    def __enter__(self) -> DarwinClient:
        try:
            self._sock = self._connect((self.host, self.port), timeout=self.timeout)
        except OSError as exc:
            raise DarwinError(
                f"Darwin non risponde su {self.host}:{self.port}: è aperto, collegato e con "
                f"l'API attiva? ({exc})"
            ) from exc
        if self.flowpoint:
            self._enable_flowpoint()
        return self

    def _enable_flowpoint(self) -> None:
        """Ask Darwin to frame lists with BEGIN/END; fall back to silence if it does not."""
        self._send(FLOWPOINT_ON)
        deadline = time.monotonic() + self.timeout
        while (line := self._next_line(deadline, None)) is not None:
            if line.upper().startswith("FLOWPOINT"):
                self.framed = "TRUE" in line.upper()
                break
            if line.startswith("ERR"):
                break
            self.unsolicited.append(line)
        if not self.framed:
            self.notes.append(
                f"FLOWPOINT non confermato da Darwin: liste chiuse dopo {self.idle:g} s di silenzio"
            )

    def __exit__(self, *exc) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None

    def _send(self, command: str) -> None:
        verb = command.split(maxsplit=1)[0].upper() if command.strip() else ""
        if verb not in READ_COMMANDS and command not in SETTINGS:
            raise ReadOnlyError(f"comando {verb or command!r} rifiutato: client in sola lettura")
        if self._sock is None:
            raise DarwinError("client non collegato: usa 'with DarwinClient(...)'")
        self.transcript.append(f"> {command}")
        try:
            self._sock.sendall((command + "\n").encode("utf-8"))
        except OSError as exc:
            raise DarwinError(f"connessione con Darwin persa ({exc})") from exc

    def _next_line(self, deadline: float, idle: float | None) -> str | None:
        """The next non-empty line; None if `idle` seconds pass in silence or time is up."""
        while True:
            if "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.strip("\r ")
                if line and line != HEARTBEAT:
                    self.transcript.append(f"< {mask_line(line)}")
                    return line
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            wait = remaining if idle is None else min(remaining, idle)
            self._sock.settimeout(wait)
            try:
                chunk = self._sock.recv(65536)
            except TimeoutError:
                if idle is not None:
                    return None
                continue
            except OSError as exc:
                raise DarwinError(f"connessione con Darwin persa ({exc})") from exc
            if not chunk:
                raise DarwinError("Darwin ha chiuso la connessione")
            self._buf += chunk.decode("utf-8", errors="replace")

    def _error(self, command: str, line: str) -> DarwinError:
        code = error_code(line)
        return DarwinError(f"{command}: {ERROR_CODES.get(code, 'errore')} ({code})", code)

    def request_one(self, command: str, prefix: str) -> str:
        """Send `command` and return the first answer line starting with `prefix`."""
        self._send(command)
        deadline = time.monotonic() + self.timeout
        while (line := self._next_line(deadline, None)) is not None:
            if line.startswith(prefix):
                return line
            if line.startswith("ERR"):
                raise self._error(command, line)
            self.unsolicited.append(line)
        raise DarwinError(f"nessuna risposta a {command} entro {self.timeout:g} s")

    def request_many(self, command: str, prefix: str | None) -> list[str]:
        """Send `command` and collect the answer lines starting with `prefix` (any line if
        None) up to the END line. Without FLOWPOINT, also stop when Darwin is silent for
        `idle` seconds after the first line."""
        self._send(command)
        deadline = time.monotonic() + self.timeout
        lines: list[str] = []
        while True:
            idle = self.idle if lines and not self.framed else None
            line = self._next_line(deadline, idle)
            if line is None:
                if self.framed:
                    raise DarwinError(f"{command}: lista incompleta, manca la riga END")
                if lines:
                    return lines
                raise DarwinError(f"nessuna risposta a {command} entro {self.timeout:g} s")
            if line.startswith("ERR"):
                err = self._error(command, line)
                if err.code in EMPTY_CODES:
                    return []
                raise err
            if line.startswith("END"):
                return lines
            if line.startswith("BEGIN"):
                continue
            if prefix is None or line.startswith(prefix):
                lines.append(line)
            else:
                self.unsolicited.append(line)

    # --- read-only commands -------------------------------------------------------------
    def status(self) -> DarwinStatus:
        return parse_darwin_status(self.request_one("DARWINSTATUS", "DARWIN_STATUS;"))

    def availability(self) -> Availability:
        return parse_availability(self.request_one("INFOAVAILABILITY", "AVAILABILITY;"))

    def account(self) -> AccountInfo:
        return parse_account(self.request_one("INFOACCOUNT", "INFOACCOUNT;"))

    def holdings(self) -> list[Holding]:
        return [parse_stock(x) for x in self.request_many("INFOSTOCKS", "STOCK;")]

    def orders(self, pending_only: bool = False) -> list[DarwinOrder]:
        command = "ORDERLISTPENDING" if pending_only else "ORDERLIST"
        return [parse_order(x) for x in self.request_many(command, "ORDER;")]

    def tables(self) -> list[str]:
        return self.request_many("TABLELIST", None)

    def table(self, name: str) -> list[str]:
        return self.request_many(f"TABLE {name}", None)
