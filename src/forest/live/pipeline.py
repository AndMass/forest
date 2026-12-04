"""The daily pipeline: plan in the evening, confirm, send before the open.

1. plan(day): after the close of `day`, the simulated broker runs the sessions since the
   last plan (orders at the open, dividends); on a rebalance day the strategy ranks the
   stocks and the planner proposes the orders, which the safety checks may block. The
   proposal is saved in `<state_dir>/<mode>/proposals/<day>.json` and `.csv`.
2. confirm(day): you approve or reject the whole proposal.
3. send(day): before the next open, the confirmed orders go to the broker, each written
   in the journal first; an order already sent is never sent again.

Rebalancing follows `live.horizon_days`, counted in sessions from the last rebalance
that was sent. When an order does not execute (open beyond the limit, not enough cash,
cancelled by the kill switch) the rebalance is repeated at the next plan, with that
day's ranking. A rejected proposal is proposed again the next day as well.

`stop()` is the kill switch: it cancels the open orders and creates the STOP file. While
the file exists the pipeline refuses to plan, confirm or send, in every mode. It is
removed by hand.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from forest.config import Config
from forest.live.broker import Broker, PaperBroker
from forest.live.config import IMPLEMENTED_MODES, LiveConfig
from forest.live.journal import Journal
from forest.live.market import MarketData
from forest.live.orders import Order, orders_table
from forest.live.planner import Plan, plan_orders, strategy_scores, strategy_top_n
from forest.live.safety import check_orders

log = logging.getLogger("forest.live")

PENDING, BLOCKED, NO_ORDERS = "da_confermare", "bloccata", "nessun_ordine"
CONFIRMED, REJECTED, SENT = "confermata", "rifiutata", "inviata"


class PipelineError(RuntimeError):
    """The pipeline refuses the step; the message says why."""


class KillSwitchError(PipelineError):
    """The STOP file exists."""


@dataclass
class Proposal:
    day: str
    status: str
    rebalance: bool
    value: float
    budget: float
    target: list[str]
    orders: list[Order]
    violations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    created: str = ""
    decided_by: str = ""  # utente | automatica
    decided_at: str = ""
    digest: str = ""  # fingerprint of the orders that were confirmed

    def to_json(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "orders"}
        return {**d, "orders": [o.as_dict() for o in self.orders]}

    @staticmethod
    def from_json(d: dict) -> Proposal:
        return Proposal(**{**d, "orders": [Order.from_dict(o) for o in d["orders"]]})


def orders_digest(orders: list[Order]) -> str:
    payload = json.dumps([o.as_dict() for o in orders], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def auto_allowed(mode: str, auto_flag: bool) -> bool:
    """Whether the orders can go out without asking. Real money needs two keys: the mode
    `auto` in the configuration and the --auto flag on the command line. Without the flag
    the pipeline asks; the flag alone is refused unless the broker is simulated."""
    if not auto_flag:
        return False
    if mode in ("paper", "auto"):
        return True
    raise PipelineError("--auto richiede live.mode: auto nella configurazione")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Pipeline:
    def __init__(
        self,
        live: LiveConfig,
        cfg: Config,
        market: MarketData | None,
        broker: Broker | None = None,
    ):
        """`market` can be None for the steps that do not need data: stop and status."""
        if live.mode not in IMPLEMENTED_MODES:
            raise PipelineError(
                f"la modalità {live.mode!r} arriva con l'incremento 16; per ora solo 'paper'"
            )
        missing = sorted(set(live.hold) - set(market.panel.tickers)) if market else []
        if live.strategy == "buy_and_hold" and missing:
            raise PipelineError(
                f"{', '.join(missing)} non è nei dati: per un ETF lancia "
                "download_data.py --etfs-only e poi prepare_data.py"
            )
        self.live, self.cfg, self.market = live, cfg, market
        self.dir = live.mode_dir
        self.journal = Journal(self.dir / "journal.jsonl")
        self.broker = broker or PaperBroker(
            self.dir / "paper_broker.json", cfg.backtest.costs, live.capital_eur
        )

    # --- kill switch --------------------------------------------------------------------
    def stopped(self) -> str | None:
        f = self.live.stop_file
        if not f.exists():
            return None
        return f.read_text(encoding="utf-8").strip() or "STOP"

    def _check_not_stopped(self) -> None:
        reason = self.stopped()
        if reason is not None:
            raise KillSwitchError(
                f"blocco attivo ({reason}). Per riprendere cancella a mano {self.live.stop_file}"
            )

    def stop(self, reason: str = "") -> list[str]:
        """Cancel every open order and create the STOP file."""
        self.live.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.live.stop_file.write_text(f"{_now()} {reason}".strip() + "\n", encoding="utf-8")
        cancelled = self.broker.cancel_all()
        for oid in cancelled:
            self.journal.write("cancelled", order_id=oid, note="kill switch")
        if cancelled:
            self._rebalance_again()
        self.journal.write("kill", reason=reason, cancelled=cancelled)
        log.warning("Kill switch attivo: %d ordini annullati", len(cancelled))
        return cancelled

    # --- state --------------------------------------------------------------------------
    def _state(self) -> dict:
        p = self.dir / "state.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def _save_state(self, **changes) -> None:
        p = self.dir / "state.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({**self._state(), **changes}, indent=2), encoding="utf-8")

    def proposal_path(self, day: pd.Timestamp) -> Path:
        return self.dir / "proposals" / f"{day.date().isoformat()}.json"

    def load_proposal(self, day: str | pd.Timestamp) -> Proposal:
        p = self.proposal_path(pd.Timestamp(day))
        if not p.exists():
            raise PipelineError(f"nessuna proposta per il {pd.Timestamp(day).date()}")
        return Proposal.from_json(json.loads(p.read_text(encoding="utf-8")))

    def latest_proposal_day(self) -> pd.Timestamp | None:
        files = sorted((self.dir / "proposals").glob("*.json"))
        return pd.Timestamp(files[-1].stem) if files else None

    def _save_proposal(self, prop: Proposal) -> None:
        p = self.proposal_path(pd.Timestamp(prop.day))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(prop.to_json(), indent=2, ensure_ascii=False), encoding="utf-8")
        orders_table(prop.orders).to_csv(p.with_suffix(".csv"), index=False)

    # --- 1. plan ------------------------------------------------------------------------
    def plan(self, day: str | pd.Timestamp) -> Proposal:
        self._check_not_stopped()
        day = self.market.session(day)
        if self.proposal_path(day).exists():
            old = self.load_proposal(day)
            if old.status in (CONFIRMED, SENT):
                raise PipelineError(f"la proposta del {day.date()} è già {old.status}")
        self._settle_paper(day)

        market = self.market.until(day)
        account = self.broker.account()
        state = self._state()
        last = state.get("last_rebalance")
        due = last is None or self.market.sessions_between(pd.Timestamp(last), day) >= (
            self.live.horizon_days
        )
        bt = self.cfg.backtest
        if due:
            live = self.live
            lookback = self.cfg.baselines.momentum_lookback_days
            scores = strategy_scores(live.strategy, market, day, lookback, live.hold)
            plan = plan_orders(
                account,
                market,
                day,
                scores,
                top_n=strategy_top_n(live.strategy, live.hold, bt.top_n),
                capital_eur=self.live.capital_eur,
                limit_offset=self.live.orders.limit_offset,
                costs=bt.costs,
            )
        else:
            left = self.live.horizon_days - self.market.sessions_between(pd.Timestamp(last), day)
            mark = market.panel.close.ffill().iloc[-1]
            plan = Plan(day=day, value=account.value(mark), budget=0.0, target=[])
            plan.notes.append(f"nessun ribilanciamento oggi: il prossimo tra {left} sedute")

        violations = []
        if plan.orders:
            violations = check_orders(
                plan.orders,
                account,
                market,
                day,
                self.live.limits,
                self.live.orders.limit_offset,
                bt.costs,
                self.cfg.data.etfs,
            )
        status = BLOCKED if violations else PENDING if plan.orders else NO_ORDERS
        prop = Proposal(
            day=day.date().isoformat(),
            status=status,
            rebalance=due,
            value=round(plan.value, 2),
            budget=round(plan.budget, 2),
            target=plan.target,
            orders=plan.orders,
            violations=violations,
            notes=plan.notes,
            created=_now(),
        )
        self._save_proposal(prop)
        for o in plan.orders:
            self.journal.write("proposed", day=prop.day, order_id=o.order_id, order=o.as_dict())
        if violations:
            self.journal.write("blocked", day=prop.day, violations=violations)
            log.warning("Proposta del %s bloccata: %s", prop.day, "; ".join(violations))
        if due and status == NO_ORDERS:
            self._save_state(last_rebalance=prop.day)
        log.info("Proposta del %s: %s, %d ordini", prop.day, status, len(plan.orders))
        return prop

    def _settle_paper(self, day: pd.Timestamp) -> None:
        """Let the simulated broker run every session after its last one, up to `day`."""
        if not isinstance(self.broker, PaperBroker):
            return
        last = self.broker.last_session
        if last is not None and last > day:
            raise PipelineError(
                f"il broker simulato è già al {last.date()}: non si torna indietro. "
                f"Per ricominciare cancella {self.dir}"
            )
        sessions = (
            [day]
            if last is None
            else self.market.dates[(self.market.dates > last) & (self.market.dates <= day)]
        )
        panel = self.market.panel
        missed = False
        for s in sessions:
            for e in self.broker.settle(s, panel.open.loc[s], panel.dividends.loc[s]):
                self.journal.write(e.kind, **e.as_dict())
                if e.kind != "dividend":
                    log.info("%s %s %s: %s %s", e.day, e.order_id, e.ticker, e.kind, e.note)
                missed |= e.kind in ("expired", "rejected")
        if missed:
            self._rebalance_again()

    def _rebalance_again(self) -> None:
        """Some orders of the last rebalance did not execute: rebalance at the next plan."""
        self._save_state(last_rebalance=None)
        log.info("Ordini non eseguiti: il ribilanciamento si ripete alla prossima seduta")

    # --- 2. confirm ---------------------------------------------------------------------
    def confirm(self, day: str | pd.Timestamp, approved: bool, by: str = "utente") -> Proposal:
        self._check_not_stopped()
        prop = self.load_proposal(day)
        if prop.status == BLOCKED:
            raise PipelineError("proposta bloccata: " + "; ".join(prop.violations))
        if prop.status != PENDING:
            raise PipelineError(f"la proposta del {prop.day} è {prop.status}, non da confermare")
        self._check_fresh(prop)
        prop.status = CONFIRMED if approved else REJECTED
        prop.decided_by, prop.decided_at = by, _now()
        prop.digest = orders_digest(prop.orders) if approved else ""
        self._save_proposal(prop)
        self.journal.write(prop.status, day=prop.day, by=by, orders=len(prop.orders))
        log.info("Proposta del %s %s (%s)", prop.day, prop.status, by)
        return prop

    def _check_fresh(self, prop: Proposal) -> None:
        """Only the proposal of the last planned session can go ahead."""
        latest = self.latest_proposal_day()
        if latest is not None and latest > pd.Timestamp(prop.day):
            raise PipelineError(
                f"la proposta del {prop.day} è scaduta: esiste quella del {latest.date()}"
            )
        if isinstance(self.broker, PaperBroker):
            last = self.broker.last_session
            if last is not None and last > pd.Timestamp(prop.day):
                raise PipelineError(
                    f"la proposta del {prop.day} è scaduta: il mercato è al {last.date()}"
                )

    # --- 3. send ------------------------------------------------------------------------
    def send(self, day: str | pd.Timestamp) -> list[str]:
        """Send the confirmed orders of `day`; return the ids actually sent."""
        self._check_not_stopped()
        prop = self.load_proposal(day)
        if prop.status == SENT:
            raise PipelineError(f"la proposta del {prop.day} è già stata inviata")
        if prop.status != CONFIRMED:
            raise PipelineError(f"la proposta del {prop.day} è {prop.status}: serve la conferma")
        if prop.digest != orders_digest(prop.orders):
            raise PipelineError("gli ordini sono cambiati dopo la conferma: rifai la proposta")
        self._check_fresh(prop)
        d = pd.Timestamp(prop.day)
        violations = check_orders(
            prop.orders,
            self.broker.account(),
            self.market.until(d),
            d,
            self.live.limits,
            self.live.orders.limit_offset,
            self.cfg.backtest.costs,
            self.cfg.data.etfs,
        )
        if violations:
            prop.status, prop.violations = BLOCKED, violations
            self._save_proposal(prop)
            self.journal.write("blocked", day=prop.day, violations=violations)
            raise PipelineError("controlli non superati all'invio: " + "; ".join(violations))

        known = self.journal.sent_ids() | self.broker.known_order_ids()
        sent = []
        for o in prop.orders:
            if o.order_id in known:
                log.warning("%s già inviato in passato: non lo rimando", o.order_id)
                continue
            self._check_not_stopped()
            self.journal.write(
                "sending", day=prop.day, order_id=o.order_id, broker=self.broker.name
            )
            try:
                self.broker.place(o)
            except Exception as exc:
                self.journal.write("send_error", order_id=o.order_id, error=str(exc))
                raise PipelineError(f"invio di {o.order_id} fallito: {exc}") from exc
            self.journal.write("sent", order_id=o.order_id, broker=self.broker.name)
            sent.append(o.order_id)
        prop.status = SENT
        self._save_proposal(prop)
        self._save_state(last_rebalance=prop.day)
        log.info("Proposta del %s inviata: %d ordini", prop.day, len(sent))
        return sent

    # --- status -------------------------------------------------------------------------
    def status(self) -> dict:
        account = self.broker.account()
        latest = self.latest_proposal_day()
        out = {
            "mode": self.live.mode,
            "broker": self.broker.name,
            "stop": self.stopped(),
            "cash": round(account.cash, 2),
            "positions": {t: p.shares for t, p in sorted(account.positions.items())},
            "open_orders": self.broker.open_order_ids(),
            "last_rebalance": self._state().get("last_rebalance"),
            "latest_proposal": None,
        }
        if latest is not None:
            prop = self.load_proposal(latest)
            out["latest_proposal"] = {
                "day": prop.day,
                "status": prop.status,
                "orders": len(prop.orders),
            }
        if isinstance(self.broker, PaperBroker):
            last = self.broker.last_session
            out["paper_session"] = None if last is None else last.date().isoformat()
        return out
