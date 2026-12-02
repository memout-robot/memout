"""Baseline 0: no memory, current observation only. Lower bound."""

from __future__ import annotations

from ..core.memory import MemoryStore
from ..core.types import MemoryPayload, Observation


class NoMemory(MemoryStore):
    def __init__(self) -> None:
        self._last: Observation | None = None

    def write(self, obs: Observation) -> None:
        self._last = obs

    def read(self, query: str | None = None) -> MemoryPayload:
        o = self._last
        if o is None:
            return MemoryPayload()
        return MemoryPayload(
            text=f"[t={int(o.t)}] {o.lang}" if o.lang else None,
            images=[x for x in (o.rgb, o.wrist) if x is not None] or None,
        )

    def reset(self) -> None:
        self._last = None
