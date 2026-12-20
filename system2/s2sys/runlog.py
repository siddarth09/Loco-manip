"""Append-only JSONL run log."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any


class RunLog:
    """Writes one JSON object per line; every line has 'event' and 't'."""

    def __init__(self, path: str | Path | None):
        """Opens path for appending (None = keep events in memory only)."""
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> dict[str, Any]:
        """Appends one event line to run_log.jsonl and returns the record."""
        entry = {"event": event, "t": time.time(), **fields}
        self.events.append(entry)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return entry
