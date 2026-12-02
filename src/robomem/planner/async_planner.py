"""Asynchronous planner. Required by the closed-loop track.

The robot does not stop while the LLM thinks. The structure follows the
RoboMemArena reference: a worker thread plus a single-slot subtask buffer, with
the control loop consuming the previous planning result.

Two paths (DESIGN 5.1):
  inline      memory.read() -> Planner.decide(), hard latency cap, no multi-turn tool use
  background  memory.flush(), where expensive agentic reasoning lives

Staleness must be reported: how many control steps behind a plan was when it was
consumed. This is a correctness metric, not a performance one -- past some
threshold, TSR drops.
"""

from __future__ import annotations

from ..core.budget import Budget
from ..core.types import Observation, Plan


class AsyncPlanner:
    def __init__(self, planner, budget: Budget | None = None, trace=None) -> None:
        self.planner = planner
        self.budget = budget
        self.trace = trace
        self._slot: Plan | None = None      # single-slot buffer

    def start(self) -> None:
        """Start the worker thread (planning plus background flush)."""
        raise NotImplementedError

    def submit(self, obs: Observation, step_idx: int) -> None:
        """Non-blocking planning request. An in-flight request is dropped or superseded."""
        raise NotImplementedError

    def latest(self, step_idx: int) -> Plan:
        """Return the plan currently in the slot immediately, with staleness filled in."""
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError
