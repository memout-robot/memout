"""Canonical skill contracts shared by every benchmark adapter."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import (  # noqa: E402
    ArmName,
    CanonicalEvent,
    FailureCode,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
)
from robomem.core.types import Observation  # noqa: E402


def assert_rejected(raw: dict, fragment: str) -> None:
    try:
        SkillRequest.from_dict(raw)
    except ValueError as exc:
        assert fragment in str(exc)
        return
    raise AssertionError(f"request was accepted: {raw}")


def test_parses_semantic_and_target_free_skills():
    grasp = SkillRequest.from_dict(
        {
            "skill": "grasp",
            "arm": "auto",
            "target": {
                "query": "green block",
                "part": "body",
                "spatial_hint": "leftmost",
            },
            "parameters": {"clearance_m": 0.08},
            "constraints": {"approach": "top"},
        }
    )
    assert grasp.skill is SkillName.GRASP
    assert grasp.arm is ArmName.AUTO
    assert grasp.target.query == "green block"
    assert grasp.target.spatial_hint == "leftmost"
    assert grasp.parameters == {"clearance_m": 0.08}

    observe = SkillRequest.from_dict({"skill": "observe", "arm": "both"})
    done = SkillRequest.from_dict({"skill": "done"})
    assert observe.target is None and observe.arm is ArmName.BOTH
    assert done.target is None and done.arm is ArmName.AUTO


def test_existing_semantic_target_wire_shape_remains_unchanged():
    request = SkillRequest.from_dict(
        {
            "skill": "grasp",
            "target": {
                "query": "green block",
                "part": "body",
                "spatial_hint": "leftmost",
            },
        }
    )
    assert request.target.to_dict() == {
        "query": "green block",
        "part": "body",
        "spatial_hint": "leftmost",
    }


def test_rejects_unknown_and_task_named_skills():
    assert_rejected({"skill": "teleport"}, "unknown skill")
    assert_rejected({"skill": "solve_swap_blocks"}, "unknown skill")


def test_rejects_invalid_arm_and_missing_target():
    assert_rejected(
        {"skill": "grasp", "arm": "center", "target": "green block"},
        "unknown arm",
    )
    for skill in ("reach", "grasp", "transport", "place", "press", "insert"):
        assert_rejected({"skill": skill}, "requires target")


def test_rejects_non_finite_numbers_anywhere_in_public_arguments():
    for value in (math.nan, math.inf, -math.inf):
        assert_rejected(
            {
                "skill": "grasp",
                "target": "green block",
                "parameters": {"pose": [0.1, value, 0.3]},
            },
            "finite",
        )


def test_canonical_event_is_stable_json_and_omits_private_metadata():
    request = SkillRequest.from_dict(
        {
            "skill": "grasp",
            "arm": "right",
            "target": {
                "query": "green block",
                "part": "body",
                "spatial_hint": "leftmost",
            },
            "parameters": {"approach": "top"},
            "record": "picked",
        }
    )
    result = SkillResult(
        status=SkillStatus.SUCCEEDED,
        skill=SkillName.GRASP,
        arm=ArmName.RIGHT,
        observed_effects={"object_attached": True},
        private={"actor_id": 91, "ground_truth_pose": [1, 2, 3]},
    )
    event = CanonicalEvent.from_result(3, request, result)
    expected = (
        '{"arm":"right","decision":3,"effects":{"object_attached":true},'
        '"failure_code":null,"parameters":{"approach":"top"},"record":"picked",'
        '"skill":"grasp","status":"succeeded","target":{"part":"body",'
        '"query":"green block","spatial_hint":"leftmost"}}'
    )
    assert event.render() == expected
    assert "actor_id" not in event.render()
    assert "ground_truth_pose" not in event.render()
    assert json.loads(event.render())["target"]["query"] == "green block"


def test_separate_repetitions_remain_separate_events():
    request = SkillRequest.from_dict({"skill": "press", "target": "left button"})
    result = SkillResult(
        status=SkillStatus.SUCCEEDED,
        skill=SkillName.PRESS,
        arm=ArmName.LEFT,
    )
    rendered = "\n".join(
        CanonicalEvent.from_result(decision, request, result).render()
        for decision in (4, 5)
    )
    assert rendered.count('"skill":"press"') == 2
    assert '"decision":4' in rendered and '"decision":5' in rendered


def test_failure_code_survives_canonicalization():
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    result = SkillResult(
        status=SkillStatus.FAILED,
        skill=SkillName.GRASP,
        arm=ArmName.RIGHT,
        failure_code=FailureCode.OBJECT_SLIPPED,
        message="object moved but did not remain between the fingers",
    )
    payload = CanonicalEvent.from_result(7, request, result).to_dict()
    assert payload["failure_code"] == "OBJECT_SLIPPED"
    assert "message" not in payload


def test_observation_extension_is_backward_compatible():
    old = Observation(t=0, episode_id="old", rgb="rgb", wrist="wrist")
    assert old.views == {} and old.depth == {} and old.camera == {}

    new = Observation(
        t=1,
        episode_id="new",
        views={"head": "rgb"},
        depth={"head": "depth"},
        camera={"head": {"intrinsics": "K", "extrinsics": "T"}},
    )
    assert new.views["head"] == "rgb"
    assert new.depth["head"] == "depth"
    assert new.camera["head"]["intrinsics"] == "K"


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"skill_contract: {len(tests)} tests passed")
