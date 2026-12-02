"""Append-only order journal, one JSON line per event.

Every order is written here before it reaches the broker ("sending"), and again with
the outcome. An order whose id has any of these events is never sent again, even after
a crash between the two writes: in doubt, it is up to a person to check the broker.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

SENT_EVENTS = {"sending", "sent", "send_error", "filled", "expired", "rejected", "cancelled"}


class Journal:
    def __init__(self, path: Path):
        self.path = Path(path)

    def write(self, event: str, **fields) -> dict:
        record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), "event": event, **fields}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return record

    def records(self) -> list[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]

    def sent_ids(self) -> set[str]:
        """Ids of the orders that reached, or may have reached, the broker."""
        return {r["order_id"] for r in self.records() if r["event"] in SENT_EVENTS}
