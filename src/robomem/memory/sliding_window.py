"""Baseline 1: last N steps. Naive lower bound.

Its failure mode is predictable: evidence farther back than N is unreachable.
Useful mainly as a floor to check that a method is doing something a window
does not already do.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

from ..core.memory import MemoryStore
from ..core.types import MemoryPayload, Observation


class SlidingWindow(MemoryStore):
    def __init__(self, n: int = 5, use_wrist: bool = True) -> None:
        self.n = n
        self.use_wrist = use_wrist
        self._buf: deque[Observation] = deque(maxlen=n)

    def write(self, obs: Observation) -> None:
        self._buf.append(obs)

    def read(self, query: str | None = None) -> MemoryPayload:
        obss = list(self._buf)
        text = "\n".join(f"[t={int(o.t)}] {o.lang}" for o in obss if o.lang)
        images = None
        if any(o.rgb is not None for o in obss):
            images = []
            for o in obss:
                if o.rgb is not None:
                    images.append(o.rgb)
                if self.use_wrist and o.wrist is not None:
                    images.append(o.wrist)
        return MemoryPayload(
            text=text or None,
            images=images,
            meta={"window": self.n, "n_entries": len(obss)},
        )

    def reset(self) -> None:
        self._buf.clear()

    def snapshot(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.read().text or "", encoding="utf-8")
