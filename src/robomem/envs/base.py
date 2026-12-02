"""Env abstraction. Offline replay and closed-loop sim share one observation interface,

so the memory layer never needs to know whether it is replaying a dataset or
running on a real robot / simulator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from ..core.types import Observation


class Env(ABC):
    """Offline replay interface."""

    @abstractmethod
    def episodes(self) -> list[str]:
        ...

    @abstractmethod
    def stream(self, episode_id: str) -> Iterator[Observation]:
        ...

    def get_frame(self, episode_id: str, t: float) -> Any:
        """Fetch a raw frame on demand.

        The memory layer locates a timestep from text, then pulls the frame to
        confirm details.
        """
        raise NotImplementedError


class ClosedLoopEnv(Env):
    """Closed-loop sim. Driven by an adapter; success metrics are computed by the benchmark."""

    @abstractmethod
    def reset(self, task_id: int, seed: int) -> Observation:
        ...

    @abstractmethod
    def step(self, action_chunk: Any) -> tuple[Observation, bool, dict]:
        ...
