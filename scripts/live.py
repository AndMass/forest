"""Daily trading pipeline (increments 14-15): simulated broker, Directa read-only check.

Usage:
    python scripts/live.py plan --date 2024-06-03     # the evening: ranking and proposed orders
    python scripts/live.py confirm                    # shows the proposal and asks si/no
    python scripts/live.py send                       # before the open: sends the confirmed orders
    python scripts/live.py run --date 2024-06-03      # the three steps together, asking
    python scripts/live.py run --date 2024-06-03 --auto   # without asking (paper only, for now)
    python scripts/live.py replay --start 2024-01-02 --end 2024-06-28  # many days, no questions
    python scripts/live.py status                     # cash, positions, open orders, last proposal
    python scripts/live.py stop --reason "..."        # kill switch: cancels open orders, blocks all
    python scripts/live.py check-directa              # reads the Directa account, no orders

The data are the development data (`live.data: replay`), so --date is a past session up
to 2024-12-18: the holdout stays sealed. Journal, proposals, logs and the simulated
account live in `live.state_dir` (default ~/forest-live), outside the repository. To start
the simulation again from scratch, delete ~/forest-live/paper.

check-directa (increment 15) needs Darwin open and logged in on this Mac, with the API
enabled; it only reads, and saves what Darwin answered in ~/forest-live/directa/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from forest.config import load_config
from forest.live.check import run_check
from forest.live.config import load_live_config
from forest.live.directa import client_factory
from forest.live.market import load_replay_market
from forest.live.orders import orders_table
from forest.live.pipeline import (
    PENDING,
    KillSwitchError,
    Pipeline,
    PipelineError,
    Proposal,
    auto_allowed,
)
from forest.live.replay import backtest_reference, replay
from forest.paths import HOLDOUT_DIR, PROCESSED_DIR, RAW_DIR

STATUS_LABELS = {
    "da_confermare": "da confermare",
    "bloccata": "BLOCCATA",
    "nessun_ordine": "nessun ordine",
    "confermata": "confermata",
    "rifiutata": "rifiutata",
    "inviata": "inviata",
}


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(
        log_dir / f"{date.today().isoformat()}.log", encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console.setLevel(logging.WARNING)
    root = logging.getLogger("forest.live")
    root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    root.addHandler(console)


def show(prop: Proposal) -> None:
    print(f"\nProposta del {prop.day}: {STATUS_LABELS.get(prop.status, prop.status)}")
    print(f"Valore del conto alla chiusura: {prop.value:,.2f} €")
    if prop.rebalance and prop.target:
        print(f"Quota per titolo: {prop.budget:,.2f} €. Obiettivo: {', '.join(prop.target)}")
    if prop.orders:
        with pd.option_context("display.width", 160, "display.max_columns", None):
            print(orders_table(prop.orders).to_string(index=False))
        buys = sum(o.value for o in prop.orders if o.side == "buy")
        sells = sum(o.value for o in prop.orders if o.side == "sell")
        print(f"Acquisti al limite: {buys:,.2f} €, vendite al limite: {sells:,.2f} €")
    for note in prop.notes:
        print(f"  nota: {note}")
    for v in prop.violations:
        print(f"  BLOCCO: {v}")


def ask_and_confirm(pipe: Pipeline, prop: Proposal, auto: bool) -> Proposal:
    if prop.status != PENDING:
        return prop
    if auto:
        return pipe.confirm(prop.day, approved=True, by="automatica")
    show(prop)
    answer = input(f"\nConfermi tutti i {len(prop.orders)} ordini? [si/no] ").strip().lower()
    if answer in ("si", "sì", "s"):
        return pipe.confirm(prop.day, approved=True)
    if answer in ("no", "n"):
        return pipe.confirm(prop.day, approved=False)
    print("Nessuna decisione: la proposta resta da confermare.")
    return prop


def latest_day(pipe: Pipeline, given: str | None) -> str:
    if given:
        return given
    day = pipe.latest_proposal_day()
    if day is None:
        raise PipelineError("nessuna proposta: lancia prima 'plan'")
    return day.date().isoformat()


def check_directa(live, table: str | None) -> int:
    """Read the real account through Darwin and save the conversation; sends no order."""
    universe_file = RAW_DIR / "universe.csv"
    universe = pd.read_csv(universe_file, dtype=str) if universe_file.exists() else None
    print(f"Collegamento a Darwin su {live.directa.host}:{live.directa.trading_port}, sola lettura")
    report = run_check(live, client_factory(live.directa), universe, table)
    print("\n".join(report.lines))
    out_dir = live.state_dir / "directa"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"check-{datetime.now():%Y%m%d-%H%M%S}.txt"
    text = report.lines + ["", "== Trascrizione (codice conto mascherato)"] + report.transcript
    out.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"\nRapporto e trascrizione in {out}")
    if report.problems:
        print(f"{len(report.problems)} problemi: vedi sopra.", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan", help="proposta della sera")
    p.add_argument("--date", required=True)
    p = sub.add_parser("confirm", help="mostra la proposta e chiede si/no")
    p.add_argument("--date")
    p = sub.add_parser("send", help="invia gli ordini confermati")
    p.add_argument("--date")
    p = sub.add_parser("run", help="plan, confirm e send insieme")
    p.add_argument("--date", required=True)
    p.add_argument("--auto", action="store_true", help="senza chiedere conferma")
    p = sub.add_parser("replay", help="simulazione su più giorni, senza domande")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    sub.add_parser("status", help="conto, posizioni, ordini aperti, ultima proposta")
    p = sub.add_parser("stop", help="kill switch: annulla gli ordini aperti e blocca tutto")
    p.add_argument("--reason", default="")
    p = sub.add_parser("check-directa", help="legge il conto Directa da Darwin, senza ordini")
    p.add_argument("--table", help="tabella dei titoli di Darwin per controllare i ticker")
    args = parser.parse_args()

    cfg = load_config(args.config)
    live = load_live_config(args.config)
    if args.command == "check-directa":
        return check_directa(live, args.table)
    setup_logging(live.mode_dir / "logs")
    # The kill switch and the status must work even without data.
    needs_data = args.command not in ("stop", "status")
    market = load_replay_market(PROCESSED_DIR, HOLDOUT_DIR) if needs_data else None
    pipe = Pipeline(live, cfg, market)
    print(f"Modalità {live.mode}, broker {pipe.broker.name}, stato in {live.mode_dir}")

    try:
        if args.command == "plan":
            show(pipe.plan(args.date))
        elif args.command == "confirm":
            prop = ask_and_confirm(pipe, pipe.load_proposal(latest_day(pipe, args.date)), False)
            print(f"Proposta del {prop.day}: {STATUS_LABELS[prop.status]}")
        elif args.command == "send":
            sent = pipe.send(latest_day(pipe, args.date))
            print(f"Inviati {len(sent)} ordini: {', '.join(sent) or '-'}")
        elif args.command == "run":
            auto = auto_allowed(live.mode, args.auto)
            prop = pipe.plan(args.date)
            if not auto or prop.status != PENDING:
                show(prop)
            prop = ask_and_confirm(pipe, prop, auto)
            if prop.status == "confermata":
                sent = pipe.send(prop.day)
                print(f"Inviati {len(sent)} ordini: {', '.join(sent) or '-'}")
        elif args.command == "replay":
            days = replay(pipe, args.start, args.end)
            ref = backtest_reference(pipe, args.start, args.end)
            out = live.mode_dir / f"replay_{args.start}_{args.end}.csv"
            days.join(ref.rename("backtest")).to_csv(out)
            print(days["status"].value_counts().to_string())
            print(
                f"Valore finale: pipeline {days['value'].iloc[-1]:,.2f} €, "
                f"backtest {ref.iloc[-1]:,.2f} €. Dettaglio in {out}"
            )
            blocked = days[days["blocked_by"] != ""]
            for day, row in blocked.iterrows():
                print(f"  {day.date()} bloccata: {row['blocked_by']}")
        elif args.command == "status":
            print(json.dumps(pipe.status(), indent=2, ensure_ascii=False))
        elif args.command == "stop":
            cancelled = pipe.stop(args.reason)
            print(f"Blocco attivo, {len(cancelled)} ordini annullati. File: {live.stop_file}")
            print("Per riprendere cancella quel file a mano.")
    except KillSwitchError as exc:
        print(f"FERMO: {exc}", file=sys.stderr)
        return 2
    except PipelineError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
