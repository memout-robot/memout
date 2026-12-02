"""The method plug-in point. Everything we call "the method" lives in a MemoryStore subclass.

The three methods map onto three timescales:
  write()  -- every control step; must be very cheap
  read()   -- inline fast path; lookup-level, no multi-turn reasoning
  flush()  -- background slow path; sleep-time compute, agentic reasoning goes here
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from .budget import Budget
from .tools import Tool
from .types import MemoryPayload, Observation


class MemoryStore(ABC):
    @abstractmethod
    def write(self, obs: Observation) -> None:
        """Ingest one observation. Decides what is worth remembering, and in what form.

        Called synchronously inside the control loop, so it must be cheap:
        no LLM calls here.
        """

    @abstractmethod
    def read(self, query: str | None = None) -> MemoryPayload:
        """Fast path. Inline call, milliseconds to low hundreds of milliseconds."""

    def flush(self, budget: Budget | None = None) -> None:
        """Slow path / sleep-time compute. Called asynchronously in the background.

        Consolidate, reorganize, resolve contradictions, update object locations, forget.

        Constraint (DESIGN 5.2): compression must be count-preserving.
        Summarizing consolidation collapses a repeated action into a single
        mention, which destroys counting tasks. Implementations must
        distinguish mergeable state from non-dedupable events.

        Evidence: on RoboMME, Astra scores 69.50 on the Counting suite against
        an oracle of 83.86 -- a 14-point gap, three quarters of all remaining
        planning headroom, and by far the worst suite. Its memory is a history
        log plus subtask progress.
        """
        return None

    def update(self, key: str, value: object) -> None:
        """Revise an existing memory.

        Objects move and states change; append-only memory necessarily
        contradicts itself over a long horizon.
        """
        return None

    def invalidate(self, key: str) -> None:
        return None

    def tools(self) -> list[Tool]:
        """Retrieval tools exposed to the agent.

        Use with care on the closed-loop inline path -- multi-turn tool use is too slow.
        """
        return []

    def reset(self) -> None:
        """Episode boundary. Cross-episode methods may choose not to clear."""
        return None

    def snapshot(self, path: str | Path) -> None:
        """Dump to disk. Memory content must be human-readable, or it cannot be debugged."""
        return None
