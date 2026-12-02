"""Baseline 6: this project's method. Undecided.

The only design commitment so far (DESIGN 5.1):
  - read() is a lookup-level fast path with no multi-turn reasoning;
  - all expensive agentic reasoning is pushed into flush(), run in the background;
  - flush() produces a compact, human-readable memory state that read() serves directly.

Working hypothesis (unvalidated): this allows a strong model to be used without
slowing the control frequency, whereas the reference piles up images synchronously
and is both slow and unstructured.

The memory representation (file tree / scene graph / structured records) is
deliberately left open.
"""

from ..core.budget import Budget
from ..core.memory import MemoryStore
from ..core.tools import Tool
from ..core.types import MemoryPayload, Observation


class AgenticMemory(MemoryStore):
    def __init__(self, **kwargs) -> None:
        ...

    def write(self, obs: Observation) -> None:
        # Cheap ingest: enqueue only; deciding what is worth keeping is flush()'s job.
        raise NotImplementedError

    def read(self, query: str | None = None) -> MemoryPayload:
        # Return the compact state maintained by flush().
        raise NotImplementedError

    def flush(self, budget: Budget | None = None) -> None:
        # Agentic multi-step: drain the queue -> revise memory -> recompress the state.
        raise NotImplementedError

    def tools(self) -> list[Tool]:
        raise NotImplementedError
