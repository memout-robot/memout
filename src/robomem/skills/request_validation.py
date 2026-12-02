"""Benchmark-independent manipulation request validation."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

from ..core.skill import SkillName, SkillRequest, TargetRole


_DEFAULT_TARGET_ROLES = {
    SkillName.REACH: TargetRole.OBJECT,
    SkillName.GRASP: TargetRole.OBJECT,
    SkillName.ROTATE: TargetRole.OBJECT,
    SkillName.PUSH: TargetRole.OBJECT,
    SkillName.PULL: TargetRole.OBJECT,
    SkillName.TRANSPORT: TargetRole.SURFACE,
    SkillName.PLACE: TargetRole.SURFACE,
    SkillName.PRESS: TargetRole.PART,
    SkillName.INSERT: TargetRole.PART,
}


@dataclass(frozen=True)
class ManipulationLimits:
    max_distance_m: float = 0.40
    max_angle_deg: float = 90.0
    max_clearance_m: float = 0.20
    max_contact_increment_m: float = 0.01

    def __post_init__(self) -> None:
        for definition in fields(self):
            value = getattr(self, definition.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{definition.name} must be a finite positive number")
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{definition.name} must be a finite positive number")


def role_for_request(request: SkillRequest) -> TargetRole:
    """Resolve a public grounding role from a generic skill request."""

    if request.target is None:
        raise ValueError(f"skill {request.skill.value!r} has no target grounding role")
    explicit = request.constraints.get("target_role")
    if explicit is not None:
        try:
            return TargetRole(str(explicit).strip())
        except ValueError as exc:
            choices = ", ".join(role.value for role in TargetRole)
            raise ValueError(
                f"target_role must be one of {choices}; got {explicit!r}"
            ) from exc
    try:
        return _DEFAULT_TARGET_ROLES[request.skill]
    except KeyError as exc:
        raise ValueError(
            f"skill {request.skill.value!r} has no target grounding role"
        ) from exc


def _bounded_argument(
    request: SkillRequest,
    container_name: str,
    field_name: str,
    maximum: float,
) -> None:
    container = getattr(request, container_name)
    if field_name not in container:
        return
    value = container[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > maximum:
        raise ValueError(f"{field_name} must be between 0 and {maximum}")


def validate_manipulation_request(
    request: SkillRequest,
    limits: ManipulationLimits,
) -> None:
    """Validate generic physical arguments before grounding or execution."""

    if not isinstance(request, SkillRequest):
        raise TypeError("request must be a SkillRequest")
    if not isinstance(limits, ManipulationLimits):
        raise TypeError("limits must be ManipulationLimits")
    if request.target is not None:
        role_for_request(request)
    _bounded_argument(request, "parameters", "distance_m", limits.max_distance_m)
    _bounded_argument(request, "parameters", "angle_deg", limits.max_angle_deg)
    _bounded_argument(request, "constraints", "clearance_m", limits.max_clearance_m)
    _bounded_argument(
        request,
        "parameters",
        "contact_increment_m",
        limits.max_contact_increment_m,
    )


__all__ = [
    "ManipulationLimits",
    "TargetRole",
    "role_for_request",
    "validate_manipulation_request",
]
