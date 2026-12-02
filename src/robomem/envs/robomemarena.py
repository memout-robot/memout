"""RoboMemArena: 26 memory tasks, LIBERO fork + BDDL, metrics CSR / TSR.

The sim is not reimplemented here. This module:
  - locates the repo and data root
  - loads the task table (memory_type / challenge / primitive_order) for Query.kind breakdowns
  - converts raw HDF5 / env obs into Observation

Upstream locations are resolved from ROBOMEMARENA_REPO_ROOT and
ROBOMEMARENA_DATA_ROOT, with home-relative discovery fallbacks.
  tasks  evaluation_benchmark/async_vlm26_reference/fullvlm_v2_26_memory_tasks.json
"""

from __future__ import annotations

from pathlib import Path

from ..core.runtime import first_existing_path
from ..core.types import Observation
from .base import ClosedLoopEnv

REPO_ROOT = first_existing_path(
    "ROBOMEMARENA_REPO_ROOT",
    [Path.home() / "repos/RoboMemArena"],
) or Path.home() / "repos/RoboMemArena"
DATA_ROOT = first_existing_path(
    "ROBOMEMARENA_DATA_ROOT",
    [Path.home() / "datasets/robomemarena"],
)
TASKS_JSON = "evaluation_benchmark/async_vlm26_reference/fullvlm_v2_26_memory_tasks.json"


def load_task_table() -> dict[int, dict]:
    """Return task_id -> {suite, memory_type, challenge, task_block, primitive_order, ...}."""
    raise NotImplementedError


class RoboMemArenaEnv(ClosedLoopEnv):
    def __init__(self, task_id: int, seed: int = 100) -> None:
        self.task_id = task_id
        self.seed = seed

    def episodes(self):  # noqa: D102
        raise NotImplementedError

    def stream(self, episode_id):  # noqa: D102
        raise NotImplementedError

    def reset(self, task_id: int, seed: int) -> Observation:  # noqa: D102
        raise NotImplementedError

    def step(self, action_chunk):  # noqa: D102
        raise NotImplementedError
