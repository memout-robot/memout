"""Two memories that differ only in whether repetition survives consolidation.

This is the experiment docs/DESIGN.md section 4.2 argues for, made concrete on a
task whose success depends on a count. EventLog keeps every occurrence;
SummarisingLog merges identical events the way a natural summary does. Both
answer the same question -- what has happened so far -- and only one of them can
still answer "how many times".

The policy records its own passes rather than reading a counter out of the
simulator: it commanded the move and the servo reported arrival, so the event is
proprioceptive, not privileged.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from ..core.budget import Budget
from ..core.memory import MemoryStore
from ..core.types import MemoryPayload, Observation


@dataclass
class Event:
    t: float
    kind: str
    detail: dict = field(default_factory=dict)

    def render(self) -> str:
        extra = " ".join(f"{k}={v}" for k, v in self.detail.items())
        return f"[t={self.t:.0f}] {self.kind}{(' ' + extra) if extra else ''}"


class EventLog(MemoryStore):
    """Append-only, count-preserving.

    Writes are verbatim and nothing is ever merged, so three passes read back as
    three lines. That is the whole point: a summary that collapses them reads
    just as well and answers the counting question wrong.
    """

    name = "event_log"

    def __init__(self) -> None:
        self._events: list[Event] = []

    def record(self, kind: str, t: float = 0.0, **detail) -> None:
        self._events.append(Event(t=t, kind=kind, detail=detail))

    def write(self, obs: Observation) -> None:
        event = (obs.meta or {}).get("event")
        if event:
            self.record(event, t=obs.t, **(obs.meta.get("detail") or {}))

    def count(self, kind: str) -> int:
        return sum(1 for e in self._events if e.kind == kind)

    def counts(self) -> dict[str, int]:
        return dict(Counter(e.kind for e in self._events))

    def read(self, query: str | None = None) -> MemoryPayload:
        lines = [e.render() for e in self._events] or ["(nothing yet)"]
        return MemoryPayload(text="\n".join(lines),
                             meta={"counts": self.counts(), "n_events": len(self._events)})

    def reset(self) -> None:
        self._events.clear()

    def snapshot(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([{"t": e.t, "kind": e.kind, **e.detail}
                                 for e in self._events], indent=2))


class SummarisingLog(EventLog):
    """The same log, consolidated the way a summary naturally consolidates.

    flush() merges identical events into one mention. The text stays truthful --
    the robot did move to the right-side target -- and shorter, and it is exactly
    what an LLM asked to summarise a history produces. It also destroys the only
    information a counting task needs.

    Kept as a baseline rather than as a method: it exists to be beaten.
    """

    name = "summarising_log"

    def flush(self, budget: Budget | None = None) -> None:
        seen: dict[str, Event] = {}
        for e in self._events:
            seen.setdefault(e.kind, e)
        self._events = sorted(seen.values(), key=lambda e: e.t)

    def read(self, query: str | None = None) -> MemoryPayload:
        self.flush()
        return super().read(query)
