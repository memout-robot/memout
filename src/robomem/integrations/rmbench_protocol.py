"""Single-attempt decision protocol: who may retry, and whose fault a failure is.

Configured under the ``decision_protocol`` key (``protocol`` is XPolicyLab's
wire protocol).  The agent is a high-level planner with memory.  Under
``single_attempt`` it
decides each skill exactly once: a semantic mistake ends the episode as a
planning failure, while a perception or physics failure is re-executed by the
harness without a new model call and, if it keeps failing, ends the episode as
an execution failure that the memory metric does not count against the model.
See ``docs/superpowers/specs/2026-10-09-rmbench-single-attempt-protocol-design.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..core.skill import FailureCode


TARGET_SPECS = ("query", "point")
ARM_SELECTIONS = ("model", "harness")

# Failures the model could have avoided with a better decision.
PLANNING_FAILURES = frozenset(
    {
        FailureCode.INVALID_REQUEST,
        FailureCode.POINT_OFF_OBJECT,
        FailureCode.TARGET_IDENTITY_REJECTED,
        FailureCode.OBJECT_NOT_ATTACHED,
        FailureCode.AMBIGUOUS_TARGET,
        FailureCode.TARGET_NOT_FOUND,
        FailureCode.DESTINATION_NOT_FOUND,
        FailureCode.NO_FREE_REGION,
        FailureCode.UNREACHABLE_TARGET,
    }
)

# Ideal decision counts per task, counting the final ``done`` and any observe
# the task itself requires.  Tasks without an implemented skill set are absent
# so their budget falls back to the configured ``max_model_calls``.
PLAN_LENGTHS: dict[str, int] = {
    "observe_and_pickup": 3,
    "place_block_mat": 19,
    "cover_blocks": 19,
    # two moves of up to grasp+transport+place, one press, done
    "put_back_block": 8,
    "rearrange_blocks": 8,
    # three moves, one press, done
    "swap_blocks": 11,
    # Both starting spots are occupied: one block aside, the other rotated
    # into the first's spot, the first rotated into the second's spot, done.
    # Hand-overs across the table are the harness's and do not count.
    "swap_T": 10,
    # both batteries in (two grasp+place), then up to three flips of one
    # battery (grasp, rotate 180, place), done
    "battery_try": 14,
}

BUDGET_SLACK_CALLS = 2

# Trial-and-error tasks have no fixed plan length: the number of attempts
# depends on what the robot has already tried.  They get a hard call cap
# instead, so a planner that cannot tell what it has tried stops instead of
# looping until the evaluator timeout.  Both caps lie above every episode of
# the symbolic_visual_memory baseline (at most 36 and 12 calls).
OPEN_ENDED_CALL_CAPS: dict[str, int] = {
    "blocks_ranking_try": 40,
    "press_button": 20,
}


def classify_failure(code: FailureCode | None) -> str:
    """Return ``planning``, ``execution`` or ``budget`` for one failure code."""

    if code is None:
        return "execution"
    if code is FailureCode.BUDGET_EXHAUSTED:
        return "budget"
    if code in PLANNING_FAILURES:
        return "planning"
    return "execution"


def plan_length_for_task(task: str) -> int | None:
    return PLAN_LENGTHS.get(str(task).strip())


@dataclass(frozen=True)
class ProtocolConfig:
    single_attempt: bool = False
    execution_retries: int = 2
    target_spec: str = "query"
    arm_selection: str = "model"

    def __post_init__(self) -> None:
        if isinstance(self.execution_retries, bool) or int(self.execution_retries) < 0:
            raise ValueError("execution_retries must be a non-negative integer")
        if self.target_spec not in TARGET_SPECS:
            raise ValueError(f"target_spec must be one of {TARGET_SPECS}")
        if self.arm_selection not in ARM_SELECTIONS:
            raise ValueError(f"arm_selection must be one of {ARM_SELECTIONS}")

    @property
    def points(self) -> bool:
        return self.target_spec == "point"

    @property
    def harness_selects_arm(self) -> bool:
        return self.arm_selection == "harness"

    @classmethod
    def from_config(cls, raw: Mapping[str, Any] | None) -> "ProtocolConfig":
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError("protocol must be an object")
        unknown = set(raw) - {
            "single_attempt",
            "execution_retries",
            "target_spec",
            "arm_selection",
        }
        if unknown:
            raise ValueError(f"unknown protocol keys: {sorted(unknown)}")
        single_attempt = raw.get("single_attempt", False)
        if not isinstance(single_attempt, bool):
            raise ValueError("protocol.single_attempt must be a boolean")
        return cls(
            single_attempt=single_attempt,
            execution_retries=int(raw.get("execution_retries", 2)),
            target_spec=str(raw.get("target_spec", "query")).strip().lower(),
            arm_selection=str(raw.get("arm_selection", "model")).strip().lower(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "single_attempt": self.single_attempt,
            "execution_retries": self.execution_retries,
            "target_spec": self.target_spec,
            "arm_selection": self.arm_selection,
        }


def max_model_calls_for(protocol: ProtocolConfig, task: str) -> int | None:
    """Budget the single-attempt protocol derives from the task's plan length."""

    if not protocol.single_attempt:
        return None
    length = plan_length_for_task(task)
    if length is None:
        return OPEN_ENDED_CALL_CAPS.get(str(task).strip())
    return int(length) + BUDGET_SLACK_CALLS


__all__ = [
    "ARM_SELECTIONS",
    "BUDGET_SLACK_CALLS",
    "OPEN_ENDED_CALL_CAPS",
    "PLANNING_FAILURES",
    "PLAN_LENGTHS",
    "ProtocolConfig",
    "TARGET_SPECS",
    "classify_failure",
    "max_model_calls_for",
    "plan_length_for_task",
]
