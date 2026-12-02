"""Benchmark-independent semantic skill and memory-event contracts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ArmName(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BOTH = "both"
    AUTO = "auto"


class SkillName(str, Enum):
    OBSERVE = "observe"
    REACH = "reach"
    GRASP = "grasp"
    LIFT = "lift"
    TRANSPORT = "transport"
    PLACE = "place"
    RELEASE = "release"
    MOVE_RELATIVE = "move_relative"
    ROTATE = "rotate"
    PUSH = "push"
    PULL = "pull"
    PRESS = "press"
    INSERT = "insert"
    WAIT = "wait"
    DONE = "done"


class SkillStatus(str, Enum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"


class FailureCode(str, Enum):
    INVALID_REQUEST = "INVALID_REQUEST"
    AMBIGUOUS_TARGET = "AMBIGUOUS_TARGET"
    TARGET_NOT_FOUND = "TARGET_NOT_FOUND"
    MISSING_DEPTH = "MISSING_DEPTH"
    MISSING_CALIBRATION = "MISSING_CALIBRATION"
    UNREACHABLE_TARGET = "UNREACHABLE_TARGET"
    COLLISION_ONLY = "COLLISION_ONLY"
    PLANNING_FAILED = "PLANNING_FAILED"
    EXECUTION_TIMEOUT = "EXECUTION_TIMEOUT"
    GRASP_NOT_ESTABLISHED = "GRASP_NOT_ESTABLISHED"
    OBJECT_SLIPPED = "OBJECT_SLIPPED"
    CONTACT_NOT_ESTABLISHED = "CONTACT_NOT_ESTABLISHED"
    UNVERIFIED_EFFECT = "UNVERIFIED_EFFECT"
    GLOBAL_GROUNDING_LOW_QUALITY = "GLOBAL_GROUNDING_LOW_QUALITY"
    TARGET_NOT_VISIBLE_IN_WRIST = "TARGET_NOT_VISIBLE_IN_WRIST"
    TARGET_IDENTITY_REJECTED = "TARGET_IDENTITY_REJECTED"
    LOCAL_REFINEMENT_AMBIGUOUS = "LOCAL_REFINEMENT_AMBIGUOUS"
    LOCAL_CORRECTION_OUT_OF_BOUNDS = "LOCAL_CORRECTION_OUT_OF_BOUNDS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    DESTINATION_NOT_FOUND = "DESTINATION_NOT_FOUND"
    DESTINATION_TOO_SMALL = "DESTINATION_TOO_SMALL"
    NO_FREE_REGION = "NO_FREE_REGION"
    OBJECT_NOT_ATTACHED = "OBJECT_NOT_ATTACHED"
    PLACE_NOT_CONTAINED = "PLACE_NOT_CONTAINED"
    ORIENTATION_AMBIGUOUS = "ORIENTATION_AMBIGUOUS"
    ALIGNMENT_OUT_OF_BOUNDS = "ALIGNMENT_OUT_OF_BOUNDS"
    INSERTION_NO_PROGRESS = "INSERTION_NO_PROGRESS"
    CONTACT_UNVERIFIED = "CONTACT_UNVERIFIED"
    POINT_OFF_OBJECT = "POINT_OFF_OBJECT"


class TargetRole(str, Enum):
    OBJECT = "object"
    SURFACE = "surface"
    REGION = "region"
    PART = "part"


TARGET_REQUIRED = frozenset(
    {
        SkillName.REACH,
        SkillName.GRASP,
        SkillName.TRANSPORT,
        SkillName.PLACE,
        SkillName.ROTATE,
        SkillName.PUSH,
        SkillName.PULL,
        SkillName.PRESS,
        SkillName.INSERT,
    }
)


def _enum(enum_type, value: Any, label: str):
    try:
        return enum_type(str(value).strip())
    except ValueError as exc:
        choices = ", ".join(item.value for item in enum_type)
        raise ValueError(f"unknown {label} {value!r}; expected one of {choices}") from exc


def _validate_public(value: Any, path: str) -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} numbers must be finite")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_public(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_public(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain only JSON-compatible values")


def parse_point(raw: Any) -> tuple[int, int]:
    """Validate one image pixel given as ``[row, col]`` integers."""

    if isinstance(raw, dict):
        raw = [raw.get("row"), raw.get("col")]
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("point must be [row, col]")
    values = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("point coordinates must be numbers")
        if isinstance(item, float):
            if not math.isfinite(item) or item != int(item):
                raise ValueError("point coordinates must be integers")
        values.append(int(item))
    if any(value < 0 for value in values):
        raise ValueError("point coordinates must be non-negative")
    return values[0], values[1]


@dataclass(frozen=True)
class SemanticTarget:
    """What the model refers to: a text query, an image point, or both.

    ``query`` describes the target for a text-driven detector.  ``point`` is a
    ``(row, col)`` pixel in the grounding camera image for point-prompted
    segmentation.  At least one must be given.
    """

    query: str
    part: str | None = None
    spatial_hint: str | None = None
    point: tuple[int, int] | None = None

    @classmethod
    def from_value(cls, raw: Any) -> "SemanticTarget":
        if isinstance(raw, str):
            raw = {"query": raw}
        if not isinstance(raw, dict):
            raise ValueError("target must be a string or object")
        query = str(raw.get("query", "") or "").strip()
        point = None if raw.get("point") is None else parse_point(raw["point"])
        if not query and point is None:
            raise ValueError("target query must not be empty")

        def optional_text(name: str) -> str | None:
            value = raw.get(name)
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        return cls(
            query=query,
            part=optional_text("part"),
            spatial_hint=optional_text("spatial_hint"),
            point=point,
        )

    @property
    def label(self) -> str:
        """Short human-readable name used in artifacts and memory text."""

        if self.query:
            return self.query
        assert self.point is not None
        return f"point[{self.point[0]},{self.point[1]}]"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "part": self.part,
            "spatial_hint": self.spatial_hint,
        }
        if self.point is not None:
            payload["point"] = [int(self.point[0]), int(self.point[1])]
        return payload


@dataclass(frozen=True)
class SkillRequest:
    skill: SkillName
    arm: ArmName = ArmName.AUTO
    target: SemanticTarget | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, Any] = field(default_factory=dict)
    record: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SkillRequest":
        if not isinstance(raw, dict):
            raise ValueError("skill request must be a JSON object")
        skill = _enum(SkillName, raw.get("skill", ""), "skill")
        arm = _enum(ArmName, raw.get("arm", ArmName.AUTO.value), "arm")
        target = None
        if raw.get("target") is not None:
            target = SemanticTarget.from_value(raw["target"])
        if skill in TARGET_REQUIRED and target is None:
            raise ValueError(f"skill {skill.value!r} requires target")

        parameters = raw.get("parameters", {})
        constraints = raw.get("constraints", {})
        if not isinstance(parameters, dict):
            raise ValueError("parameters must be an object")
        if not isinstance(constraints, dict):
            raise ValueError("constraints must be an object")
        _validate_public(parameters, "parameters")
        _validate_public(constraints, "constraints")

        record = raw.get("record")
        if record is not None:
            if not isinstance(record, str):
                raise ValueError("record must be text or null")
            record = record.strip() or None
        return cls(
            skill=skill,
            arm=arm,
            target=target,
            parameters=dict(parameters),
            constraints=dict(constraints),
            record=record,
        )


@dataclass(frozen=True)
class SkillResult:
    status: SkillStatus
    skill: SkillName
    arm: ArmName
    observed_effects: dict[str, Any] = field(default_factory=dict)
    failure_code: FailureCode | None = None
    message: str = ""
    private: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class CanonicalEvent:
    decision: int
    skill: SkillName
    arm: ArmName
    target: SemanticTarget | None
    parameters: dict[str, Any]
    status: SkillStatus
    effects: dict[str, Any]
    failure_code: FailureCode | None = None
    record: str | None = None

    @classmethod
    def from_result(
        cls,
        decision: int,
        request: SkillRequest,
        result: SkillResult,
    ) -> "CanonicalEvent":
        parameters = dict(request.parameters)
        if request.constraints:
            parameters["constraints"] = dict(request.constraints)
        return cls(
            decision=int(decision),
            skill=result.skill,
            arm=result.arm,
            target=request.target,
            parameters=parameters,
            status=result.status,
            effects=dict(result.observed_effects),
            failure_code=result.failure_code,
            record=request.record,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "skill": self.skill.value,
            "arm": self.arm.value,
            "target": None if self.target is None else self.target.to_dict(),
            "parameters": self.parameters,
            "status": self.status.value,
            "effects": self.effects,
            "failure_code": None if self.failure_code is None else self.failure_code.value,
            "record": self.record,
        }

    def render(self) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )

    def render_compact(self) -> str:
        """One short line per event: no effects, no coordinates, no parameters.

        This is the memory text for the single-attempt protocol, where the
        model only needs to know what it did, where it pointed, and what it
        chose to remember.
        """

        parts = [f"{self.decision}", self.skill.value]
        if self.target is not None and self.target.point is not None:
            parts.append(f"point=[{self.target.point[0]},{self.target.point[1]}]")
        elif self.target is not None and self.target.query:
            parts.append(f"target={self.target.query!r}")
        parts.append(self.status.value)
        if self.failure_code is not None:
            parts.append(self.failure_code.value)
        if self.record:
            parts.append(f"record: {self.record}")
        return " ".join(parts)
