"""Which positions of the real account belong to the pipeline, and whether they add up.

The Directa account can hold stocks and cash that the pipeline must not touch. The
pipeline manages only the positions it bought itself, written in its book
(`~/forest-live/directa/managed.json`); everything else is left alone and never sold.
Every day, before planning and before sending, the book is compared with the account:
a managed stock with a different number of shares (sold or bought by hand, a split, an
order the pipeline did not see) stops the pipeline until a person checks it. A stock held
both by the pipeline and by hand counts as a difference too: the two cannot be told apart.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from forest.live.broker import Account, Position


class ManagedBook:
    """Shares of each stock bought by the pipeline, saved in one JSON file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.positions: dict[str, int] = {t: int(n) for t, n in data.get("positions", {}).items()}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated": datetime.now(UTC).isoformat(timespec="seconds"),
            "positions": dict(sorted(self.positions.items())),
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def apply_fill(self, ticker: str, side: str, shares: int) -> None:
        held = self.positions.get(ticker, 0) + (shares if side == "buy" else -shares)
        if held < 0:
            raise ValueError(f"{ticker}: the book would go below zero shares")
        if held == 0:
            self.positions.pop(ticker, None)
        else:
            self.positions[ticker] = held


def reconcile(book: dict[str, int], account: Account) -> list[str]:
    """Differences between the managed book and the real account, in words."""
    problems = []
    for ticker, expected in sorted(book.items()):
        pos = account.positions.get(ticker)
        actual = pos.shares if pos else 0
        if actual != expected:
            problems.append(f"{ticker}: attese {expected} azioni gestite, nel conto {actual}")
    return problems


def unmanaged(book: dict[str, int], account: Account) -> dict[str, int]:
    """Stocks in the account that the pipeline does not manage and never touches."""
    return {t: p.shares for t, p in sorted(account.positions.items()) if t not in book}


def managed_account(account: Account, book: dict[str, int], capital_eur: float) -> Account:
    """The part of the real account the pipeline may use: its own positions, and cash up
    to the agreed capital. Call it only after `reconcile` found no problems."""
    positions = {}
    for ticker, shares in book.items():
        pos = account.positions[ticker]
        positions[ticker] = Position(ticker, shares, pos.cost_basis * shares / pos.shares)
    return Account(cash=min(account.cash, capital_eur), positions=positions)
