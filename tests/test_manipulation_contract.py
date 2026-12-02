"""Portable manipulation request roles and physical limit validation."""

from __future__ import annotations

import math
import importlib

import pytest

from robomem.core.skill import FailureCode, SkillRequest


def contracts():
    try:
        return importlib.import_module("robomem.skills.manipulation")
    except ModuleNotFoundError:
        pytest.fail("portable manipulation contracts are not implemented")


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"skill": "grasp", "target": "green block"}, "object"),
        ({"skill": "rotate", "target": "held T block"}, "object"),
        ({"skill": "place", "target": "green mat"}, "surface"),
        ({"skill": "transport", "target": "empty tray"}, "surface"),
        ({"skill": "press", "target": "button cap"}, "part"),
        ({"skill": "insert", "target": "battery slot"}, "part"),
    ],
)
def test_skill_semantics_select_default_target_role(raw, expected):
    module = contracts()
    assert module.role_for_request(SkillRequest.from_dict(raw)).value == expected


@pytest.mark.parametrize("role", ["object", "surface", "region", "part"])
def test_explicit_target_role_overrides_skill_default(role):
    module = contracts()
    request = SkillRequest.from_dict(
        {
            "skill": "place",
            "target": "center workspace",
            "constraints": {"target_role": role},
        }
    )
    assert module.role_for_request(request) is module.TargetRole(role)


def test_unknown_target_role_is_rejected_by_manipulation_validation():
    module = contracts()
    request = SkillRequest.from_dict(
        {
            "skill": "place",
            "target": "green mat",
            "constraints": {"target_role": "task_specific_mat"},
        }
    )
    with pytest.raises(ValueError, match="target_role"):
        module.validate_manipulation_request(request, module.ManipulationLimits())


def test_target_free_skill_has_no_grounding_role():
    module = contracts()
    with pytest.raises(ValueError, match="target"):
        module.role_for_request(SkillRequest.from_dict({"skill": "done"}))


@pytest.mark.parametrize(
    "field,container,limit_name,limit",
    [
        ("distance_m", "parameters", "max_distance_m", 0.40),
        ("angle_deg", "parameters", "max_angle_deg", 90.0),
        ("clearance_m", "constraints", "max_clearance_m", 0.20),
        ("contact_increment_m", "parameters", "max_contact_increment_m", 0.01),
    ],
)
def test_physical_arguments_accept_zero_and_configured_boundary(
    field, container, limit_name, limit
):
    module = contracts()
    limits = module.ManipulationLimits(**{limit_name: limit})
    for value in (0.0, limit):
        raw = {"skill": "place", "target": "mat", container: {field: value}}
        module.validate_manipulation_request(SkillRequest.from_dict(raw), limits)


@pytest.mark.parametrize(
    "field,container,value",
    [
        ("distance_m", "parameters", -0.01),
        ("angle_deg", "parameters", -1.0),
        ("clearance_m", "constraints", -0.01),
        ("contact_increment_m", "parameters", -0.001),
        ("distance_m", "parameters", math.inf),
        ("angle_deg", "parameters", math.nan),
    ],
)
def test_invalid_physical_arguments_are_rejected(field, container, value):
    module = contracts()
    raw = {"skill": "place", "target": "mat", container: {field: value}}
    if math.isfinite(value):
        request = SkillRequest.from_dict(raw)
        with pytest.raises(ValueError, match=field):
            module.validate_manipulation_request(
                request, module.ManipulationLimits()
            )
    else:
        with pytest.raises(ValueError, match="finite"):
            SkillRequest.from_dict(raw)


@pytest.mark.parametrize(
    "field,container,value",
    [
        ("distance_m", "parameters", 0.400001),
        ("angle_deg", "parameters", 90.001),
        ("clearance_m", "constraints", 0.200001),
        ("contact_increment_m", "parameters", 0.010001),
    ],
)
def test_physical_arguments_above_limits_are_rejected(field, container, value):
    module = contracts()
    raw = {"skill": "place", "target": "mat", container: {field: value}}
    with pytest.raises(ValueError, match=field):
        module.validate_manipulation_request(
            SkillRequest.from_dict(raw), module.ManipulationLimits()
        )


def test_new_failure_codes_are_stable_wire_values():
    expected = {
        "DESTINATION_NOT_FOUND",
        "DESTINATION_TOO_SMALL",
        "NO_FREE_REGION",
        "OBJECT_NOT_ATTACHED",
        "PLACE_NOT_CONTAINED",
        "ORIENTATION_AMBIGUOUS",
        "ALIGNMENT_OUT_OF_BOUNDS",
        "INSERTION_NO_PROGRESS",
        "CONTACT_UNVERIFIED",
    }
    assert expected <= {code.value for code in FailureCode}
