"""Calibrated, local-only wrist RGB-D grasp refinement."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import ArmName, FailureCode, SemanticTarget, TargetRole  # noqa: E402
from robomem.core.types import Observation  # noqa: E402
from robomem.perception.grounding import (  # noqa: E402
    GroundedTarget,
    GroundingError,
    MaskProposal,
)
from robomem.perception.destination import GroundedDestination  # noqa: E402
from robomem.perception.hf_grounder import HFGrounder  # noqa: E402
from robomem.perception.target_track import TargetTrack, TrackState  # noqa: E402
from robomem.perception.wrist_refinement import (  # noqa: E402
    _destination_proxy,
    _target_support_points,
    _target_vertical_bounds,
    RefinementPurpose,
    WristRGBDRefiner,
    WristRefinementConfig,
    project_world_points,
    symmetric_yaw_delta_rad,
    validate_correction,
)


IMAGE_SHAPE = (100, 100)
K = np.array([[100.0, 0.0, 50.0], [0.0, 100.0, 50.0], [0.0, 0.0, 1.0]])


def calibration(*, extrinsics=None, convention="world_to_camera"):
    return {
        "intrinsics": K.copy(),
        "extrinsics": np.eye(4) if extrinsics is None else np.asarray(extrinsics, dtype=float),
        "extrinsics_convention": convention,
        "depth_scale_m": 0.001,
    }


def grounded(
    *,
    centroid=(0.0, 0.0, 1.0),
    axes=None,
    extents=(0.08, 0.08, 0.04),
    uncertainty=0.005,
):
    center = np.asarray(centroid, dtype=float)
    return GroundedTarget(
        query="white tool",
        source_camera="head",
        mask_bbox_xyxy=(40, 40, 60, 60),
        world_centroid=center,
        top_surface=center + np.array([0.0, 0.0, 0.01]),
        extents=np.asarray(extents, dtype=float),
        principal_axes=np.eye(3) if axes is None else np.asarray(axes, dtype=float),
        confidence=0.95,
        uncertainty_m=uncertainty,
        point_count=100,
        mask_area_px=200,
        raw_point_count=100,
    )


def track(
    *,
    centroid=(0.0, 0.0, 1.0),
    axes=None,
    extents=(0.08, 0.08, 0.04),
    uncertainty=0.005,
):
    center = np.asarray(centroid, dtype=float)
    return TargetTrack(
        track_id="locked-target",
        semantic_target=SemanticTarget("white tool", "middle", "center"),
        grounding=grounded(
            centroid=center,
            axes=axes,
            extents=extents,
            uncertainty=uncertainty,
        ),
        source_observation_id="episode:0",
        source_observation_version=0,
        state=TrackState.PREGRASP,
        active_arm=ArmName.LEFT,
        grasp_position_m=center.copy(),
        grasp_quaternion_xyzw=np.array([0.0, 1.0, 0.0, 0.0]),
        pregrasp_position_m=center + np.array([0.0, 0.0, 0.10]),
        pregrasp_quaternion_xyzw=np.array([0.0, 1.0, 0.0, 0.0]),
    )


class BoxBackend:
    def __init__(self, mode="center"):
        self.mode = mode
        self.calls = []

    def segment_box(self, rgb, box_xyxy):
        box = tuple(int(value) for value in np.asarray(box_xyxy).tolist())
        self.calls.append((np.asarray(rgb).shape, box))
        x1, y1, x2, y2 = box
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        if self.mode == "center":
            mask[49:52, 49:52] = True
        elif self.mode == "two_components":
            mask[49:52, 49:52] = True
            mask[y2 - 3 : y2 - 1, x2 - 3 : x2 - 1] = True
        elif self.mode == "touch_roi":
            mask[y1, 49:52] = True
        elif self.mode == "roi_with_metric_target":
            mask[y1 : y2 + 1, x1 : x2 + 1] = True
        elif self.mode == "support_without_center":
            mask[y1 : y2 + 1, x1 : x2 + 1] = True
            mask[48:53, 48:53] = False
        elif self.mode == "expected_capped_target":
            mask[y1 : y2 + 1, x1 : x2 + 1] = True
        elif self.mode == "empty":
            pass
        elif self.mode == "shift_three_px":
            mask[49:52, 52:55] = True
        return MaskProposal(mask=mask, confidence=1.0, label="local-box")


class PointAwareBackend(BoxBackend):
    def __init__(self):
        super().__init__()
        self.point_calls = []

    def segment_box_point(self, rgb, box_xyxy, point_xy):
        self.point_calls.append(
            (
                tuple(int(value) for value in np.asarray(box_xyxy).tolist()),
                tuple(float(value) for value in np.asarray(point_xy).tolist()),
            )
        )
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        mask[49:52, 49:52] = True
        return MaskProposal(mask=mask, confidence=1.0, label="local-box-point")


class WideSurfaceBackend(BoxBackend):
    def segment_box(self, rgb, box_xyxy):
        self.calls.append((np.asarray(rgb).shape, tuple(box_xyxy)))
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        mask[8:93, 8:93] = True
        return MaskProposal(mask=mask, confidence=1.0, label="wide-surface")


class SemanticFallbackBackend(BoxBackend):
    def segment(self, query, rgb):
        assert query == "blue block"
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        mask[49:52, 53:56] = True
        return [MaskProposal(mask=mask, confidence=0.9, label="blue block")]


class HeadSemanticFallbackBackend(BoxBackend):
    def segment(self, query, rgb):
        assert query == "blue block"
        assert int(np.asarray(rgb)[0, 0, 0]) == 2
        mask = np.zeros(IMAGE_SHAPE, dtype=bool)
        mask[49:52, 49:52] = True
        return [MaskProposal(mask=mask, confidence=0.9, label="blue block")]


def observation(*, depth=True, camera=True, c2w=None):
    views = {
        "left_wrist": np.zeros((*IMAGE_SHAPE, 3), dtype=np.uint8),
        "right_wrist": np.ones((*IMAGE_SHAPE, 3), dtype=np.uint8),
    }
    depths = {}
    if depth:
        depths = {
            "left_wrist": np.full(IMAGE_SHAPE, 1000.0),
            "right_wrist": np.full(IMAGE_SHAPE, 1000.0),
        }
    cameras = {}
    if camera:
        if c2w is None:
            cameras = {
                "left_wrist": calibration(),
                "right_wrist": calibration(),
            }
        else:
            cameras = {
                "left_wrist": calibration(
                    extrinsics=c2w, convention="camera_to_world"
                ),
                "right_wrist": calibration(),
            }
    return Observation(
        t=1,
        episode_id="episode",
        views=views,
        depth=depths,
        camera=cameras,
    )


def assert_failure(code, call):
    with pytest.raises(GroundingError) as raised:
        call()
    assert raised.value.code is code


def generic_refinement_api():
    import robomem.perception.wrist_refinement as module

    required = (
        "RefinementPurpose",
        "directed_yaw_delta_rad",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        pytest.fail(f"generic refinement API is missing: {missing}")
    from robomem.skills.base import (
        PrecontactRefinementFeedback,
        PrecontactRefinementRequest,
        PregraspRefinementFeedback,
        PregraspRefinementRequest,
    )

    return (
        module.RefinementPurpose,
        module.directed_yaw_delta_rad,
        PrecontactRefinementRequest,
        PrecontactRefinementFeedback,
        PregraspRefinementRequest,
        PregraspRefinementFeedback,
    )


def destination(role):
    return GroundedDestination(
        role=role,
        center_m=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=np.array([0.08, 0.08]),
        footprint_bounds_xy_m=np.array([[-0.02, -0.02], [0.02, 0.02]]),
        support_bounds_xy_m=np.array([[-0.04, -0.04], [0.04, 0.04]]),
        source_camera="head",
        uncertainty_m=0.005,
        diagnostics={"query": "visible contact target"},
    )


def test_pregrasp_types_are_backward_compatible_aliases_of_generic_types():
    (
        RefinementPurpose,
        _,
        PrecontactRefinementRequest,
        PrecontactRefinementFeedback,
        PregraspRefinementRequest,
        PregraspRefinementFeedback,
    ) = generic_refinement_api()

    assert PregraspRefinementRequest is PrecontactRefinementRequest
    assert PregraspRefinementFeedback is PrecontactRefinementFeedback
    request = PregraspRefinementRequest(
        track=track(),
        arm=ArmName.LEFT,
        active_wrist_camera="left_wrist",
        observation_id="episode",
        observation_version=1,
    )
    assert request.purpose is RefinementPurpose.GRASP
    assert request.track is request.target


@pytest.mark.parametrize(
    "purpose_name,role",
    [
        ("place", "surface"),
        ("press", "part"),
        ("insert", "part"),
    ],
)
def test_destination_purposes_build_roi_from_destination_and_use_active_wrist(
    purpose_name, role
):
    RefinementPurpose, *_ = generic_refinement_api()
    purpose = RefinementPurpose(purpose_name)
    backend = BoxBackend()
    result = WristRGBDRefiner(backend).refine(
        observation(),
        destination(role),
        ArmName.RIGHT,
        purpose=purpose,
    )

    assert result.purpose is purpose
    assert result.camera == "right_wrist"
    assert result.grounded_destination is not None
    assert result.grounded_destination.role.value == role
    assert backend.calls == [((100, 100, 3), result.roi_bbox_xyxy)]


def test_directed_and_symmetric_yaw_have_different_pi_periodicity():
    _, directed_yaw_delta_rad, *_ = generic_refinement_api()
    assert np.isclose(symmetric_yaw_delta_rad(0.0, math.pi), 0.0)
    assert np.isclose(abs(directed_yaw_delta_rad(0.0, math.pi)), math.pi)


@pytest.mark.parametrize(
    "purpose_name,accepted,rejected",
    [
        ("grasp", 0.03, 0.0301),
        ("place", 0.04, 0.0401),
        ("press", 0.015, 0.0151),
        ("insert", 0.01, 0.0101),
    ],
)
def test_purpose_specific_translation_bounds(purpose_name, accepted, rejected):
    RefinementPurpose, *_ = generic_refinement_api()
    config = WristRefinementConfig(
        max_translation_m=0.03,
        max_place_translation_m=0.04,
        max_press_translation_m=0.015,
        max_insert_translation_m=0.01,
    )
    purpose = RefinementPurpose(purpose_name)
    validate_correction([accepted, 0.0, 0.0], 0.0, config, purpose=purpose)
    assert_failure(
        FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
        lambda: validate_correction(
            [rejected, 0.0, 0.0], 0.0, config, purpose=purpose
        ),
    )


@pytest.mark.parametrize("purpose_name", ["place", "press", "insert"])
def test_destination_refinement_rejects_missing_public_inputs_before_contact(purpose_name):
    RefinementPurpose, *_ = generic_refinement_api()
    assert_failure(
        FailureCode.MISSING_DEPTH,
        lambda: WristRGBDRefiner(BoxBackend()).refine(
            observation(depth=False),
            destination("part"),
            ArmName.LEFT,
            purpose=RefinementPurpose(purpose_name),
        ),
    )


def test_world_projection_round_trips_with_world_to_camera_calibration():
    world = np.array([[0.0, 0.0, 1.0], [0.10, -0.20, 2.0]])
    projected = project_world_points(world, K, np.eye(4), "world_to_camera")
    expected = np.array([[50.0, 50.0, 1.0], [55.0, 40.0, 2.0]])
    assert np.allclose(projected, expected)


def test_pregrasp_alignment_recenters_projected_target_with_bounded_world_translation():
    refiner = WristRGBDRefiner(
        BoxBackend(),
        WristRefinementConfig(
            alignment_tolerance_px=2.0,
            max_alignment_translation_m=0.08,
            alignment_target_x_fraction=0.5,
            alignment_target_y_fraction=0.5,
        ),
    )
    shifted = track(centroid=(0.05, 0.0, 1.0))

    alignment = refiner.alignment(observation(), shifted, ArmName.LEFT)

    assert alignment is not None
    assert alignment.camera == "left_wrist"
    assert np.allclose(alignment.translation_m, [0.05, 0.0, 0.0])
    assert alignment.projected_center_px == pytest.approx([55.0, 50.0])
    assert alignment.desired_center_px == pytest.approx([50.0, 50.0])
    assert refiner.alignment(observation(), track(), ArmName.LEFT) is None


def test_pregrasp_alignment_uses_clipped_source_wrist_bbox_over_biased_projection():
    refiner = WristRGBDRefiner(
        BoxBackend(),
        WristRefinementConfig(
            alignment_tolerance_px=2.0,
            max_alignment_translation_m=0.08,
            alignment_target_x_fraction=0.5,
            alignment_target_y_fraction=0.5,
        ),
    )
    locked = track()
    locked = replace(
        locked,
        grounding=replace(
            locked.grounding,
            source_camera="left_wrist",
            mask_bbox_xyxy=(70, 60, 99, 99),
        ),
    )

    alignment = refiner.alignment(observation(), locked, ArmName.LEFT)

    assert alignment is not None
    assert alignment.projected_center_px == pytest.approx([84.5, 79.5])
    assert np.linalg.norm(alignment.translation_m) == pytest.approx(0.08)
    assert np.all(alignment.translation_m[:2] > 0.0)


def test_alignment_accepts_a_grounded_destination_for_precontact_visibility():
    refiner = WristRGBDRefiner(
        BoxBackend(),
        WristRefinementConfig(
            alignment_tolerance_px=2.0,
            max_alignment_translation_m=0.08,
            alignment_target_x_fraction=0.2,
            alignment_target_y_fraction=0.5,
        ),
    )
    shifted = replace(destination("surface"), center_m=np.array([0.05, 0.0, 1.0]))

    alignment = refiner.alignment(observation(), shifted, ArmName.LEFT)

    assert alignment is not None
    assert alignment.camera == "left_wrist"
    assert np.allclose(alignment.translation_m, [0.05, 0.0, 0.0])
    assert alignment.desired_center_px == pytest.approx([50.0, 50.0])


def test_precontact_surface_uses_a_wider_roi_than_grasp_refinement():
    refiner = WristRGBDRefiner(
        WideSurfaceBackend(),
        WristRefinementConfig(
            max_roi_fraction=0.75,
            max_precontact_roi_fraction=0.95,
            max_place_translation_m=0.1,
        ),
    )
    obs = observation()
    obs.depth["left_wrist"][:] = 150.0
    surface = replace(
        destination("surface"),
        center_m=np.array([0.0, 0.0, 0.15]),
        extents_m=np.array([0.16, 0.16]),
    )

    result = refiner.refine(
        obs,
        surface,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.purpose is RefinementPurpose.PLACE
    assert result.roi_bbox_xyxy == (3, 3, 97, 97)
    pixels = np.asarray(result.diagnostics["selected_mask_pixels_rc"])
    assert pixels.min(axis=0).tolist() == [8, 8]
    assert pixels.max(axis=0).tolist() == [92, 92]


def test_place_accepts_a_center_supported_surface_clipped_by_the_wrist_roi():
    refiner = WristRGBDRefiner(
        BoxBackend("roi_with_metric_target"),
        WristRefinementConfig(
            max_roi_fraction=0.75,
            max_precontact_roi_fraction=0.95,
            max_place_translation_m=0.1,
        ),
    )
    obs = observation()
    obs.depth["left_wrist"][:] = 150.0
    surface = replace(
        destination("surface"),
        center_m=np.array([0.0, 0.0, 0.15]),
        extents_m=np.array([0.16, 0.16]),
    )

    result = refiner.refine(
        obs,
        surface,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.purpose is RefinementPurpose.PLACE
    assert result.diagnostics["expected_surface_clipped_by_roi"] is True
    assert result.translation_m == pytest.approx(np.zeros(3), abs=1e-3)


def test_camera_to_world_convention_projects_to_the_same_pixels():
    c2w = np.eye(4)
    c2w[:3, 3] = [0.2, -0.1, 0.3]
    world = np.array([[0.2, -0.1, 1.3], [0.3, -0.3, 2.3]])
    by_camera_to_world = project_world_points(world, K, c2w, "camera_to_world")
    by_world_to_camera = project_world_points(
        world, K, np.linalg.inv(c2w), "world_to_camera"
    )
    assert np.allclose(by_camera_to_world, by_world_to_camera)
    assert np.allclose(by_camera_to_world, [[50.0, 50.0, 1.0], [55.0, 40.0, 2.0]])


@pytest.mark.parametrize("center", [(0.0, 0.0, -1.0), (1.0, 0.0, 1.0)])
def test_target_behind_or_outside_wrist_returns_structured_visibility_failure(center):
    refiner = WristRGBDRefiner(BoxBackend())
    assert_failure(
        FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
        lambda: refiner.refine(observation(), track(centroid=center), ArmName.LEFT),
    )


def test_center_outside_clipped_roi_preserves_projection_diagnostics():
    refiner = WristRGBDRefiner(BoxBackend())

    with pytest.raises(GroundingError) as raised:
        refiner.refine(
            observation(),
            track(centroid=(0.6, 0.0, 1.0), extents=(1.2, 0.08, 0.04)),
            ArmName.LEFT,
        )

    assert raised.value.code is FailureCode.TARGET_NOT_VISIBLE_IN_WRIST
    assert raised.value.diagnostics["camera"] == "left_wrist"
    assert raised.value.diagnostics["projected_center_px"] == [110.0, 50.0]
    assert len(raised.value.diagnostics["projected_support_px_depth"]) == 9
    assert raised.value.diagnostics["roi_bbox_xyxy"] == [41, 37, 99, 63]
    assert raised.value.diagnostics["image_size"] == [100, 100]


def test_selected_arm_maps_to_exactly_its_active_wrist_camera():
    backend = BoxBackend()
    result = WristRGBDRefiner(backend).refine(
        observation(),
        track(),
        ArmName.RIGHT,
    )
    assert result.camera == "right_wrist"
    assert backend.calls == [((100, 100, 3), result.roi_bbox_xyxy)]


def test_hf_segment_box_uses_sam_without_open_vocabulary_detection():
    class ImageType:
        @staticmethod
        def fromarray(array, mode):
            assert mode == "RGB"
            return array

    grounder = object.__new__(HFGrounder)
    grounder._image_type = ImageType
    grounder._detect = lambda *args: (_ for _ in ()).throw(
        AssertionError("detector must not run")
    )
    grounder._segment_box = lambda image, box: np.pad(
        np.ones((2, 2), dtype=bool), ((1, 1), (1, 1))
    )
    proposal = grounder.segment_box(
        np.zeros((4, 4, 3), dtype=np.uint8), np.array([1, 1, 2, 2])
    )
    assert proposal.label == "local-box"
    assert proposal.confidence == 1.0
    assert proposal.mask.sum() == 4


def test_hf_segment_box_point_uses_positive_point_without_detector():
    class ImageType:
        @staticmethod
        def fromarray(array, mode):
            assert mode == "RGB"
            return array

    grounder = object.__new__(HFGrounder)
    grounder._image_type = ImageType
    grounder._detect = lambda *args: (_ for _ in ()).throw(
        AssertionError("detector must not run")
    )
    calls = []
    grounder._segment_box_point = lambda image, box, point: (
        calls.append((box.tolist(), point.tolist()))
        or np.pad(np.ones((2, 2), dtype=bool), ((1, 1), (1, 1)))
    )
    proposal = grounder.segment_box_point(
        np.zeros((4, 4, 3), dtype=np.uint8),
        np.array([0, 0, 3, 3]),
        np.array([2, 1]),
    )
    assert calls == [([0.0, 0.0, 3.0, 3.0], [2.0, 1.0])]
    assert proposal.label == "local-box-point"
    assert proposal.mask.sum() == 4


def test_refiner_prefers_combined_box_and_projected_positive_point_prompt():
    backend = PointAwareBackend()
    result = WristRGBDRefiner(backend).refine(
        observation(), track(), ArmName.LEFT
    )

    assert backend.calls == []
    assert backend.point_calls == [
        (result.roi_bbox_xyxy, (50.0, 50.0)),
    ]


def test_component_nearest_projected_support_is_selected():
    result = WristRGBDRefiner(BoxBackend("two_components")).refine(
        observation(), track(), ArmName.LEFT
    )
    assert result.grounded_target.mask_bbox_xyxy == (49, 49, 51, 51)
    assert sorted(result.diagnostics["selected_mask_pixels_rc"]) == [
        [row, col] for row in range(49, 52) for col in range(49, 52)
    ]


def test_projection_roi_is_capped_around_center_for_close_range_uncertainty():
    backend = BoxBackend()
    obs = observation()
    obs.depth["left_wrist"][:] = 2000.0
    result = WristRGBDRefiner(
        backend,
        WristRefinementConfig(max_roi_fraction=0.5),
    ).refine(
        obs,
        track(
            centroid=(0.0, 0.0, 2.0),
            extents=(0.8, 0.8, 0.2),
            uncertainty=0.2,
        ),
        ArmName.LEFT,
    )

    x1, y1, x2, y2 = result.roi_bbox_xyxy
    assert x2 - x1 + 1 <= 50
    assert y2 - y1 + 1 <= 50
    assert x1 <= 50 <= x2
    assert y1 <= 50 <= y2


def test_expected_close_target_clip_can_refine_when_center_depth_is_consistent():
    obs = observation()
    obs.depth["left_wrist"][:] = 980.0
    result = WristRGBDRefiner(
        BoxBackend("expected_capped_target"),
        WristRefinementConfig(max_roi_fraction=0.5),
    ).refine(
        obs,
        track(extents=(0.8, 0.8, 0.2)),
        ArmName.LEFT,
    )

    assert result.diagnostics["expected_target_clipped_by_roi"] is True
    assert result.grounded_target.mask_bbox_xyxy == (25, 25, 74, 74)
    assert result.translation_m[2] == pytest.approx(-0.02)


def test_projection_support_padding_caps_large_rgbd_uncertainty_by_object_scale():
    item = track(
        centroid=(0.0, 0.0, 1.0),
        extents=(0.12, 0.12, 0.10),
        uncertainty=0.057,
    )

    support = _target_support_points(item)
    maximum_delta = np.max(
        np.abs(support - item.grounding.world_centroid), axis=0
    )

    assert maximum_delta == pytest.approx([0.08, 0.08, 0.07])


def test_part_destination_proxy_preserves_observed_vertical_extent():
    item = replace(
        destination(TargetRole.PART),
        diagnostics={"query": "blue block", "vertical_extent_m": 0.08},
    )

    proxy = _destination_proxy(item)

    assert proxy.grounding.extents[2] == pytest.approx(0.08)


def test_destination_refinement_compares_contact_surfaces_not_view_dependent_centroids():
    obs = observation()
    obs.depth["left_wrist"][49:52, 49] = 970.0
    obs.depth["left_wrist"][49:52, 50] = 980.0
    obs.depth["left_wrist"][49:52, 51] = 1000.0
    part = replace(
        destination(TargetRole.PART),
        diagnostics={
            "query": "blue block",
            "vertical_extent_m": 0.08,
        },
    )

    result = WristRGBDRefiner(BoxBackend()).refine(
        obs,
        part,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.grounded_target.world_centroid[2] == pytest.approx(0.98)
    assert result.grounded_target.top_surface[2] == pytest.approx(1.0)
    assert result.translation_m[2] == pytest.approx(0.0)
    assert result.grounded_destination.center_m[2] == pytest.approx(1.0)


def test_destination_refinement_reacquires_semantically_when_local_roi_hits_support():
    obs = observation()
    obs.depth["left_wrist"][49:52, 49:52] = 950.0
    obs.depth["left_wrist"][49:52, 53:56] = 1000.0
    part = replace(
        destination(TargetRole.PART),
        diagnostics={
            "query": "blue block",
            "vertical_extent_m": 0.20,
        },
    )
    refiner = WristRGBDRefiner(
        SemanticFallbackBackend(),
        WristRefinementConfig(max_place_translation_m=0.045),
    )

    result = refiner.refine(
        obs,
        part,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.diagnostics["semantic_fallback_used"] is True
    assert result.grounded_target.mask_bbox_xyxy == (53, 49, 55, 51)
    assert result.translation_m == pytest.approx([0.04, 0.0, 0.0], abs=1e-3)
    assert result.grounded_destination.center_m == pytest.approx([0.04, 0.0, 1.0])


def test_destination_refinement_uses_public_source_camera_when_wrist_is_occluded():
    obs = observation()
    obs.views["head"] = np.full((*IMAGE_SHAPE, 3), 2, dtype=np.uint8)
    obs.depth["head"] = np.full(IMAGE_SHAPE, 1000.0)
    obs.camera["head"] = calibration()
    # The local point prompt sees the held object above the destination, so no
    # wrist depth is geometrically compatible with the locked destination.
    obs.depth["left_wrist"][49:52, 49:52] = 1150.0
    part = replace(
        destination(TargetRole.PART),
        diagnostics={"query": "blue block", "vertical_extent_m": 0.08},
    )

    result = WristRGBDRefiner(HeadSemanticFallbackBackend()).refine(
        obs,
        part,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.camera == "head"
    assert result.grounded_target.source_camera == "head"
    assert result.translation_m == pytest.approx([0.0, 0.0, 0.0], abs=1e-3)
    assert result.diagnostics["source_camera_fallback_used"] is True
    assert (
        result.diagnostics["local_failure_code"]
        == FailureCode.LOCAL_REFINEMENT_AMBIGUOUS.value
    )


def test_place_rejects_transport_locked_destination_when_fallback_is_out_of_bounds():
    obs = observation()
    obs.views["head"] = np.full((*IMAGE_SHAPE, 3), 2, dtype=np.uint8)
    obs.depth["head"] = np.full(IMAGE_SHAPE, 1150.0)
    obs.camera["head"] = calibration()
    obs.depth["left_wrist"][49:52, 49:52] = 1150.0
    locked = replace(
        destination(TargetRole.PART),
        diagnostics={
            "query": "blue block",
            "vertical_extent_m": 0.08,
            "locked_by_successful_transport": True,
        },
    )

    with pytest.raises(GroundingError) as raised:
        WristRGBDRefiner(HeadSemanticFallbackBackend()).refine(
            obs,
            locked,
            ArmName.LEFT,
            purpose=RefinementPurpose.PLACE,
        )

    assert raised.value.code is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS


def test_place_keeps_transport_locked_free_region_without_semantic_query():
    locked = replace(
        destination(TargetRole.REGION),
        diagnostics={"locked_by_successful_transport": True},
    )

    result = WristRGBDRefiner(BoxBackend("touch_roi")).refine(
        observation(),
        locked,
        ArmName.LEFT,
        purpose=RefinementPurpose.PLACE,
    )

    assert result.translation_m == pytest.approx([0.0, 0.0, 0.0])
    assert result.grounded_destination.center_m == pytest.approx(locked.center_m)
    assert result.diagnostics["transport_locked_destination_used"] is True
    assert result.diagnostics["source_camera_fallback_unavailable"] is True


def test_metric_gate_vertical_bounds_use_oriented_target_extent():
    angle = math.radians(30.0)
    axes = np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ]
    )
    item = track(
        centroid=(0.0, 0.0, 0.82),
        axes=axes,
        extents=(0.12, 0.10, 0.08),
    )

    lower, upper = _target_vertical_bounds(item, margin_m=0.01)

    projected_half_height = 0.5 * (
        abs(axes[0, 2]) * 0.12
        + abs(axes[1, 2]) * 0.10
        + abs(axes[2, 2]) * 0.08
    )
    assert lower == pytest.approx(0.82 - projected_half_height - 0.01)
    assert upper == pytest.approx(0.82 + projected_half_height + 0.01)


def test_metric_gate_removes_table_and_arm_pixels_before_boundary_check():
    obs = observation()
    obs.depth["left_wrist"][:] = 1100.0
    obs.depth["left_wrist"][49:52, 49:52] = 1000.0

    result = WristRGBDRefiner(BoxBackend("roi_with_metric_target")).refine(
        obs,
        track(),
        ArmName.LEFT,
    )

    assert result.grounded_target.mask_bbox_xyxy == (49, 49, 51, 51)
    assert result.diagnostics["sam_component_pixels"] > 9
    assert result.diagnostics["metric_gated_pixels"] == 9


def test_metric_roi_fallback_recovers_locked_object_when_sam_selects_support():
    obs = observation()
    obs.depth["left_wrist"][:] = 1000.0
    obs.depth["left_wrist"][48:53, 48:53] = 900.0

    result = WristRGBDRefiner(BoxBackend("support_without_center")).refine(
        obs,
        track(centroid=(0.0, 0.0, 0.9)),
        ArmName.LEFT,
    )

    assert result.diagnostics["metric_roi_fallback_used"] is True
    assert result.grounded_target.mask_bbox_xyxy == (48, 48, 52, 52)


@pytest.mark.parametrize(
    "backend, obs_factory, code",
    [
        (BoxBackend("touch_roi"), lambda: observation(), FailureCode.LOCAL_REFINEMENT_AMBIGUOUS),
        (BoxBackend("empty"), lambda: observation(), FailureCode.LOCAL_REFINEMENT_AMBIGUOUS),
        (BoxBackend(), lambda: observation(depth=False), FailureCode.MISSING_DEPTH),
        (BoxBackend(), lambda: observation(camera=False), FailureCode.MISSING_CALIBRATION),
    ],
)
def test_invalid_local_masks_and_missing_public_inputs_are_rejected(
    backend, obs_factory, code
):
    assert_failure(
        code,
        lambda: WristRGBDRefiner(backend).refine(obs_factory(), track(), ArmName.LEFT),
    )


def test_boundary_rejection_preserves_projection_and_mask_diagnostics():
    refiner = WristRGBDRefiner(
        BoxBackend("touch_roi"),
        WristRefinementConfig(max_translation_m=0.2),
    )

    with pytest.raises(GroundingError) as raised:
        refiner.refine(observation(), track(), ArmName.LEFT)

    assert raised.value.code is FailureCode.LOCAL_REFINEMENT_AMBIGUOUS
    assert raised.value.diagnostics["roi_bbox_xyxy"] == [37, 37, 63, 63]
    assert raised.value.diagnostics["projected_center_px"] == [50.0, 50.0]
    assert raised.value.diagnostics["selected_mask_bbox_xyxy"] == [49, 37, 51, 37]
    assert raised.value.diagnostics["selected_mask_pixels_rc"] == [
        [37, 49],
        [37, 50],
        [37, 51],
    ]


def test_depthless_local_mask_is_rejected_without_motion():
    obs = observation()
    obs.depth["left_wrist"][49:52, 49:52] = 0.0
    assert_failure(
        FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
        lambda: WristRGBDRefiner(BoxBackend()).refine(obs, track(), ArmName.LEFT),
    )


def test_oblique_wrist_depth_is_transformed_to_world_height():
    angle = math.radians(45.0)
    c2w = np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle), 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    center = c2w[:3, :3] @ np.array([0.0, 0.0, 1.0])
    result = WristRGBDRefiner(BoxBackend()).refine(
        observation(c2w=c2w), track(centroid=center), ArmName.LEFT
    )
    assert np.isclose(result.grounded_target.world_centroid[2], math.sqrt(0.5), atol=1e-6)
    assert not np.isclose(result.grounded_target.world_centroid[2], 1.0)


def test_correction_limits_accept_boundaries_and_reject_values_immediately_above():
    config = WristRefinementConfig(max_translation_m=0.03, max_yaw_delta_deg=15.0)
    validate_correction(np.array([0.03, 0.0, 0.0]), math.radians(15.0), config)
    assert_failure(
        FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
        lambda: validate_correction(
            np.array([0.030001, 0.0, 0.0]), math.radians(15.0), config
        ),
    )
    assert_failure(
        FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
        lambda: validate_correction(
            np.array([0.03, 0.0, 0.0]), math.radians(15.001), config
        ),
    )


def test_out_of_bounds_translation_reports_the_measured_correction_and_limit():
    config = WristRefinementConfig(max_place_translation_m=0.04)

    with pytest.raises(GroundingError) as raised:
        validate_correction(
            np.array([0.002, -0.075, -0.009]),
            math.radians(3.0),
            config,
            purpose=RefinementPurpose.PLACE,
        )

    assert raised.value.code is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS
    assert raised.value.diagnostics == {
        "purpose": "place",
        "translation_m": pytest.approx([0.002, -0.075, -0.009]),
        "translation_norm_m": pytest.approx(0.0755645),
        "translation_limit_m": 0.04,
        "yaw_delta_deg": pytest.approx(3.0),
        "yaw_limit_deg": 15.0,
    }


def test_refinement_out_of_bounds_preserves_projection_mask_and_surface_diagnostics():
    obs = observation()
    obs.depth["left_wrist"][49:52, 49:52] = 950.0
    part = replace(
        destination(TargetRole.PART),
        diagnostics={
            "query": "blue block",
            "vertical_extent_m": 0.20,
        },
    )
    refiner = WristRGBDRefiner(
        BoxBackend(),
        WristRefinementConfig(max_place_translation_m=0.01),
    )

    with pytest.raises(GroundingError) as raised:
        refiner.refine(
            obs,
            part,
            ArmName.LEFT,
            purpose=RefinementPurpose.PLACE,
        )

    assert raised.value.code is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS
    diagnostics = raised.value.diagnostics
    assert diagnostics["camera"] == "left_wrist"
    assert diagnostics["roi_bbox_xyxy"] == [36, 36, 64, 64]
    assert diagnostics["projected_center_px"] == [50.0, 50.0]
    assert diagnostics["selected_mask_bbox_xyxy"] == [49, 49, 51, 51]
    assert diagnostics["measured_centroid_m"][2] == pytest.approx(0.95)
    assert diagnostics["measured_contact_surface_m"][2] == pytest.approx(0.95)
    assert diagnostics["reference_contact_surface_m"] == [0.0, 0.0, 1.0]


def test_symmetric_principal_axes_compare_yaw_modulo_180_degrees():
    assert np.isclose(symmetric_yaw_delta_rad(0.0, math.pi), 0.0)
    assert np.isclose(
        symmetric_yaw_delta_rad(math.radians(10.0), math.radians(185.0)),
        math.radians(-5.0),
    )
