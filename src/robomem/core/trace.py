"""Traces are a first-class artifact: most debugging time on agentic systems is spent reading them.

One directory per run, JSONL, one record per step. The closed-loop track also
records staleness -- how many control steps behind a plan was when consumed.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TraceEvent:
    kind: str                      # "write" | "read" | "flush" | "plan" | "tool" | "answer"
    step: int = -1
    payload: dict = field(default_factory=dict)
    tokens: int = 0
    latency_s: float = 0.0
    cost_usd: float = 0.0
    staleness: int = 0
    ts: float = field(default_factory=time.time)


class TraceWriter:
    """Append-only JSONL writer."""

    def __init__(self, run_dir: str | Path, name: str = "trace.jsonl",
                 enabled: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.enabled = enabled
        self._fh = None
        if enabled:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._fh = (self.run_dir / name).open("a", encoding="utf-8")

    def log(self, event: TraceEvent) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(asdict(event), ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def event(self, kind: str, **kwargs: Any) -> None:
        self.log(TraceEvent(kind=kind, **kwargs))

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def render_html(trace_path: str | Path, out_path: str | Path) -> None:
    """Minimal trace viewer. High payoff, but wait until the closed-loop track runs."""
    raise NotImplementedError
