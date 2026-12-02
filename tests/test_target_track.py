"""Persistent target identity and benchmark-independent acquisition gates."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import ArmName, FailureCode, SemanticTarget  # noqa: E402
from robomem.perception.grounding import GroundedTarget, GroundingError  # noqa: E402
from robomem.perception.target_track import (  # noqa: E402
    GroundingQualityConfig,
    TargetTrack,
    TrackState,
    assess_global_grounding,
)


def registry_type():
    import robomem.perception.target_track as target_track_module

    value = getattr(target_track_module, "HeldObjectRegistry", None)
    if value is None:
        pytest.fail("HeldObjectRegistry is missing")
    return value


def grounded_target(**changes) -> GroundedTarget:
    values = {
        "query": "slender white object",
        "source_camera": "head",
        "mask_bbox_xyxy": (20, 30, 39, 59),
        "world_centroid": np.array([0.20, -0.10, 0.78]),
        "top_surface": np.array([0.20, -0.10, 0.81]),
        "extents": np.array([0.04, 0.08, 0.06]),
        "principal_axes": np.eye(3),
        "confidence": 0.91,
        "uncertainty_m": 0.012,
        "point_count": 480,
        "mask_area_px": 600,
        "raw_point_count": 500,
    }
    values.update(changes)
    return GroundedTarget(**values)


def planned_track(**changes) -> TargetTrack:
    values = {
        "track_id": "track-0001",
        "semantic_target": SemanticTarget(
            "slender white object", "middle section", "center-left"
        ),
        "grounding": grounded_target(),
        "source_observation_id": "episode-7:12",
        "source_observation_version": 12,
        "state": TrackState.REFINED,
        "appearance_image_path": "tracks/track-0001/appearance.png",
        "active_arm": ArmName.LEFT,
        "grasp_position_m": np.array([0.20, -0.10, 0.79]),
        "grasp_quaternion_xyzw": np.array([0.0, 1.0, 0.0, 0.0]),
        "pregrasp_position_m": np.array([0.20, -0.10, 0.89]),
        "pregrasp_quaternion_xyzw": np.array([0.0, 1.0, 0.0, 0.0]),
        "diagnostics": {"quality": "accepted", "correction_m": [0.01, 0.0, 0.0]},
    }
    values.update(changes)
    return TargetTrack(**values)


def test_target_track_round_trip_preserves_identity_geometry_plan_and_diagnostics():
    restored = TargetTrack.from_dict(planned_track().to_dict())

    assert restored.track_id == "track-0001"
    assert restored.semantic_target.to_dict() == {
        "query": "slender white object",
        "part": "middle section",
        "spatial_hint": "center-left",
    }
    assert restored.source_observation_id == "episode-7:12"
    assert restored.source_observation_version == 12
    assert restored.state is TrackState.REFINED
    assert restored.appearance_image_path == "tracks/track-0001/appearance.png"
    assert restored.active_arm is ArmName.LEFT
    assert np.array_equal(restored.grounding.world_centroid, [0.20, -0.10, 0.78])
    assert restored.grounding.mask_bbox_xyxy == (20, 30, 39, 59)
    assert restored.grounding.mask_area_px == 600
    assert restored.grounding.raw_point_count == 500
    assert np.array_equal(restored.grasp_position_m, [0.20, -0.10, 0.79])
    assert np.array_equal(restored.grasp_quaternion_xyzw, [0.0, 1.0, 0.0, 0.0])
    assert np.array_equal(restored.pregrasp_position_m, [0.20, -0.10, 0.89])
    assert restored.diagnostics == {
        "quality": "accepted",
        "correction_m": [0.01, 0.0, 0.0],
    }


def test_with_grasp_plan_returns_a_new_pregrasp_track():
    acquired = TargetTrack(
        track_id="track-2",
        semantic_target=SemanticTarget("white object"),
        grounding=grounded_target(),
        source_observation_id="episode:1",
        source_observation_version=1,
        state=TrackState.ACQUIRED,
    )
    planned = acquired.with_grasp_plan(
        arm=ArmName.RIGHT,
        grasp_position_m=[0.2, -0.1, 0.79],
        grasp_quaternion_xyzw=[0.0, 1.0, 0.0, 0.0],
        pregrasp_position_m=[0.2, -0.1, 0.89],
        pregrasp_quaternion_xyzw=[0.0, 1.0, 0.0, 0.0],
    )

    assert acquired.active_arm is None and acquired.grasp_position_m is None
    assert planned.state is TrackState.PREGRASP
    assert planned.active_arm is ArmName.RIGHT
    assert np.array_equal(planned.pregrasp_position_m, [0.2, -0.1, 0.89])


def lifted_track(arm, suffix):
    planned = planned_track(
        track_id=f"track-{suffix}",
        active_arm=arm,
        appearance_image_path=f"tracks/track-{suffix}/appearance.png",
    )
    return TargetTrack.from_dict({**planned.to_dict(), "state": "lifted"})


def test_held_registry_keeps_independent_immutable_per_arm_snapshots():
    HeldObjectRegistry = registry_type()
    registry = HeldObjectRegistry()
    left = lifted_track(ArmName.LEFT, "left")
    right = lifted_track(ArmName.RIGHT, "right")

    registry.set(ArmName.LEFT, left)
    registry.set(ArmName.RIGHT, right)
    snapshot = registry.active_tracks

    assert isinstance(snapshot, MappingProxyType)
    assert snapshot == {ArmName.LEFT: left, ArmName.RIGHT: right}
    assert registry.get(ArmName.LEFT).appearance_image_path != registry.get(
        ArmName.RIGHT
    ).appearance_image_path
    with pytest.raises(TypeError):
        snapshot[ArmName.LEFT] = right

    assert registry.clear(ArmName.LEFT) is left
    assert registry.get(ArmName.LEFT) is None
    assert registry.get(ArmName.RIGHT) is right


@pytest.mark.parametrize("arm", [ArmName.AUTO, ArmName.BOTH])
def test_held_registry_rejects_nonconcrete_arm_keys(arm):
    HeldObjectRegistry = registry_type()
    registry = HeldObjectRegistry()
    with pytest.raises(ValueError, match="concrete arm"):
        registry.get(arm)
    with pytest.raises(ValueError, match="concrete arm"):
        registry.set(arm, lifted_track(ArmName.LEFT, "left"))
    with pytest.raises(ValueError, match="concrete arm"):
        registry.clear(arm)


def test_held_registry_json_round_trip_preserves_both_slots():
    HeldObjectRegistry = registry_type()
    registry = HeldObjectRegistry()
    registry.set(ArmName.LEFT, lifted_track(ArmName.LEFT, "left"))
    registry.set(ArmName.RIGHT, lifted_track(ArmName.RIGHT, "right"))

    restored = HeldObjectRegistry.from_dict(registry.to_dict())

    assert restored.get(ArmName.LEFT).track_id == "track-left"
    assert restored.get(ArmName.RIGHT).track_id == "track-right"
    assert restored.to_dict() == registry.to_dict()


def test_invalidated_held_track_remains_restorable_for_diagnostics():
    HeldObjectRegistry = registry_type()
    registry = HeldObjectRegistry()
    registry.set(ArmName.LEFT, lifted_track(ArmName.LEFT, "left"))
    assert registry.invalidate_stale("other-episode", 0) is True

    restored = HeldObjectRegistry.from_dict(registry.to_dict())

    assert restored.get(ArmName.LEFT).state is TrackState.INVALID
    assert restored.get(ArmName.LEFT).diagnostics["invalidation_reason"] == (
        "episode identity changed"
    )


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"track_id": "  "}, "track_id"),
        ({"source_observation_id": ""}, "source_observation_id"),
        ({"source_observation_version": -1}, "source_observation_version"),
        ({"grasp_position_m": np.array([math.nan, 0.0, 0.0])}, "finite"),
        ({"grasp_quaternion_xyzw": np.array([0.0, 1.0, 0.0])}, "shape.*4"),
        ({"diagnostics": {"bad": math.inf}}, "finite"),
    ],
)
def test_target_track_rejects_invalid_identity_arrays_and_diagnostics(changes, fragment):
    with pytest.raises(ValueError, match=fragment):
        planned_track(**changes)


def test_refined_track_requires_one_concrete_arm_and_a_complete_pose_plan():
    for changes in (
        {"active_arm": None},
        {"active_arm": ArmName.AUTO},
        {"grasp_position_m": None},
        {"pregrasp_quaternion_xyzw": None},
    ):
        with pytest.raises(ValueError, match="refined track"):
            planned_track(**changes)


def assert_low_quality(target: GroundedTarget, image_shape=(100, 100, 3)) -> None:
    with pytest.raises(GroundingError) as raised:
        assess_global_grounding(target, image_shape, GroundingQualityConfig())
    assert raised.value.code is FailureCode.GLOBAL_GROUNDING_LOW_QUALITY


def test_global_quality_rejects_empty_or_nearly_full_image_boxes():
    assert_low_quality(grounded_target(mask_bbox_xyxy=(20, 20, 19, 30)))
    assert_low_quality(
        grounded_target(mask_bbox_xyxy=(0, 0, 99, 99), mask_area_px=9_600)
    )


def test_global_quality_rejects_nonfinite_geometry_and_excessive_uncertainty():
    assert_low_quality(
        grounded_target(world_centroid=np.array([0.2, math.nan, 0.78]))
    )
    assert_low_quality(grounded_target(uncertainty_m=0.081))


def test_global_quality_rejects_dominant_support_spill():
    assert_low_quality(grounded_target(point_count=40, raw_point_count=1_000))


def test_global_quality_accepts_a_small_object_without_category_size_priors():
    config = GroundingQualityConfig(
        max_mask_fraction=0.85,
        max_uncertainty_m=0.08,
        max_support_spill_fraction=0.90,
    )
    target = grounded_target(
        mask_bbox_xyxy=(45, 45, 47, 48),
        mask_area_px=9,
        extents=np.array([0.002, 0.004, 0.003]),
        point_count=9,
        raw_point_count=9,
    )
    accepted = assess_global_grounding(target, (100, 100), config)
    assert accepted is target
