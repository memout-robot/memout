"""Metrics.

The headline number is closed-loop task success (CSR / TSR), computed by the
benchmark itself; this module parses and aggregates it.

The number that decides whether this project has room is not success rate but
the *failure taxonomy*. RoboMME's 84.08 oracle is the ceiling of a screw-motion
planner with RRT retry given a correct target, not a ceiling on the task. So
every failure has to be attributed:

    planner_timeout     no path found            <- our headroom
    planner_infeasible  IK or collision failure  <- our headroom
    execution_error     right goal, bad tracking <- the executor's, not ours
    wrong_goal          should not occur under an oracle subtask

Until those counts exist, "memory improves success" is unfalsifiable.
"""

from __future__ import annotations

from collections import Counter

FAILURE_CAUSES = (
    "planner_timeout",
    "planner_infeasible",
    "execution_error",
    "wrong_goal",
    "other",
)


def parse_csr_tsr(out_root: str) -> dict:
    """Pull CSR / TSR out of a benchmark output directory."""
    raise NotImplementedError


def failure_taxonomy(records: list[dict]) -> dict:
    """records: [{task, success: bool, cause: str | None, ...}]

    Reports the share of failures the planner is responsible for, which is the
    quantity the whole plan turns on.
    """
    raise NotImplementedError
