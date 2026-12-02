"""Synchronous planner. Used by the offline QA track and for debugging."""

from __future__ import annotations

from ..core.memory import MemoryStore
from ..core.model import Model
from ..core.types import Observation, Plan


class Planner:
    def __init__(self, model: Model, memory: MemoryStore, task_block: str = "") -> None:
        self.model = model
        self.memory = memory
        self.task_block = task_block    # task description from the RoboMemArena task table

    def decide(self, obs: Observation, step_idx: int) -> Plan:
        """memory.read() -> build messages -> model emits a subtask."""
        raise NotImplementedError
