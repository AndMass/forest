"""`check-directa`: what Darwin says about the account, without sending any order.

It is the first contact with the real account, run by hand on the Mac. Each section is
read on its own, so one failing command does not hide the others, and the whole
conversation with Darwin (account code masked) is saved to check the formats of the
documentation against reality.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd

from forest.live.broker import Account
from forest.live.config import LiveConfig
from forest.live.darwin import DarwinClient, DarwinError, fields
from forest.live.directa import positions_from, to_directa, to_yahoo
from forest.live.reconcile import ManagedBook, reconcile, unmanaged


@dataclass
class CheckReport:
    lines: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    transcript: list[str] = field(default_factory=list)

    def say(self, text: str = "") -> None:
        self.lines.append(text)

    def problem(self, text: str) -> None:
        self.problems.append(text)
        self.lines.append(f"  PROBLEMA: {text}")


def ticker_exceptions(universe: pd.DataFrame, live: LiveConfig) -> list[str]:
    """Stocks whose Euronext code differs from the Yahoo ticker without the suffix and
    has no override: candidates for `live.directa.ticker_overrides`."""
    out = []
    for _, row in universe.dropna(subset=["yahoo", "symbol"]).iterrows():  # no Yahoo ticker
        yahoo, symbol = str(row["yahoo"]), str(row["symbol"])
        if yahoo and symbol and to_directa(yahoo, live.directa) != symbol:
            rule = to_directa(yahoo, live.directa)
            out.append(f"{yahoo}: codice Euronext {symbol}, la regola dà {rule}")
    return out


def run_check(
    live: LiveConfig,
    make_client: Callable[[], DarwinClient],
    universe: pd.DataFrame | None = None,
    table: str | None = None,
) -> CheckReport:
    rep = CheckReport()
    book = ManagedBook(live.state_dir / "directa" / "managed.json")
    client = make_client()
    try:
        with client as darwin:
            _sections(rep, darwin, live, book, universe, table)
    except DarwinError as exc:
        rep.problem(str(exc))
    rep.transcript = client.transcript
    if client.unsolicited:
        rep.say(f"Righe non richieste da Darwin: {len(client.unsolicited)} (nella trascrizione)")
    return rep


def _sections(rep, darwin, live, book, universe, table) -> None:
    cfg = live.directa
    rep.say("== Darwin")
    try:
        st = darwin.status()
        feed = "sì" if st.datafeed_enabled else "no"
        rep.say(f"  connessione {st.connection}, dati in tempo reale {feed}")
        rep.say(f"  {st.release}")
        if not st.ok:
            rep.problem(f"Darwin non è collegato bene ({st.connection})")
    except DarwinError as exc:
        rep.problem(f"stato: {exc}")
    if darwin.framed:
        rep.say("  liste con FLOWPOINT: righe BEGIN e END attive")
    elif darwin.flowpoint:
        rep.problem(f"FLOWPOINT non confermato: liste chiuse dopo {darwin.idle:g} s di silenzio")

    rep.say("== Conto")
    cash = None
    try:
        av = darwin.availability()
        cash = av.stocks
        rep.say(f"  liquidità per azioni {av.stocks:,.2f} €, liquidità totale {av.total:,.2f} €")
    except (DarwinError, ValueError, IndexError) as exc:
        rep.problem(f"liquidità: {exc}")
    try:
        acc = darwin.account()
        rep.say(f"  conto {acc.account}, liquidità {acc.liquidity:,.2f} €")
    except (DarwinError, ValueError, IndexError) as exc:
        rep.problem(f"conto: {exc}")

    rep.say("== Portafoglio")
    holdings = []
    try:
        holdings = darwin.holdings()
    except (DarwinError, ValueError, IndexError) as exc:
        rep.problem(f"portafoglio: {exc}")
    known = set(universe["yahoo"].dropna()) if universe is not None else None
    for h in holdings:
        yahoo = to_yahoo(h.ticker, cfg)
        where = (
            ""
            if known is None
            else (" nell'universo" if yahoo in known else " FUORI dall'universo")
        )
        rep.say(
            f"  {h.ticker} -> {yahoo}{where}: portafoglio {h.portfolio_qty}, "
            f"Directa {h.directa_qty}, trading {h.trading_qty}{' (>)' if h.pending else ''}, "
            f"prezzo medio {h.avg_price:,.4f}"
        )
    if not holdings:
        rep.say("  nessun titolo")

    rep.say("== Ordini")
    try:
        orders = darwin.orders()
        open_ = [o for o in orders if o.is_open]
        rep.say(f"  {len(orders)} ordini oggi, {len(open_)} aperti")
        for o in open_:
            what = f"{o.operation} {o.ticker} {o.quantity} a {o.limit_price}"
            rep.say(f"  {o.order_id} {what}: {o.status}")
    except (DarwinError, ValueError, IndexError) as exc:
        rep.problem(f"ordini: {exc}")

    rep.say("== Posizioni gestite dalla pipeline")
    if cash is not None:
        account = Account(cash=cash, positions=positions_from(holdings, cfg))
        if not book.positions:
            rep.say("  nessuna: la pipeline non ha ancora comprato nulla")
        for p in reconcile(book.positions, account):
            rep.problem(p)
        others = unmanaged(book.positions, account)
        if others:
            listed = ", ".join(f"{t} ({n})" for t, n in others.items())
            rep.say(f"  non gestiti, mai toccati: {listed}")

    rep.say("== Tabelle dei titoli")
    try:
        tables = darwin.tables()  # Darwin wants TABLELIST before any TABLE
        rep.say(f"  {', '.join(tables) or 'nessuna'}")
    except DarwinError as exc:
        rep.problem(f"tabelle: {exc}")
    if table and universe is not None:
        try:
            rows = darwin.table(table)
            codes = {fields(r)[0] for r in rows if ";" in r}
            wanted = sorted(known | set(live.hold))  # the universe and the ETFs it trades
            missing = [t for t in wanted if to_directa(t, cfg) not in codes]
            rep.say(f"  {table}: {len(codes)} codici, {len(missing)} titoli assenti")
            for t in missing:
                rep.say(f"  assente: {t} -> {to_directa(t, cfg)}")
        except DarwinError as exc:
            rep.problem(f"tabella {table}: {exc}")

    if universe is not None:
        rep.say("== Ticker")
        exceptions = ticker_exceptions(universe, live)
        rep.say(f"  {len(exceptions)} titoli con codice Euronext diverso dal ticker Yahoo")
        for e in exceptions:
            rep.say(f"  {e}")
