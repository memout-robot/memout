"""Synthetic tests for public RGB-D semantic grounding."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import FailureCode, SemanticTarget  # noqa: E402
from robomem.core.types import Observation  # noqa: E402
from robomem.perception.grounding import (  # noqa: E402
    GroundingError,
    MaskProposal,
    ground_target,
)
from robomem.perception.hf_grounder import HFGrounder  # noqa: E402
import robomem.perception.rgbd as rgbd_module  # noqa: E402
from robomem.perception.rgbd import (  # noqa: E402
    _remove_support_plane,
    estimate_geometry,
    lift_depth_to_world,
)


class FakeGrounder:
    def __init__(self, proposals):
        self.proposals = proposals
        self.calls = []

    def segment(self, query, rgb):
        self.calls.append((query, np.asarray(rgb).copy()))
        return list(self.proposals)


def calibration():
    world_to_camera = np.eye(4)
    world_to_camera[:3, 3] = [-1.0, -2.0, -3.0]
    return {
        "intrinsics": np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
        "extrinsics": world_to_camera,
        "extrinsics_convention": "world_to_camera",
        "depth_scale_m": 0.001,
    }


def observation(*, with_depth=True, with_calibration=True):
    mask_depth = {"head": np.full((3, 3), 1000.0)} if with_depth else {}
    camera = {"head": calibration()} if with_calibration else {}
    return Observation(
        t=0,
        episode_id="synthetic",
        views={"head": np.zeros((3, 3, 3), dtype=np.uint8)},
        depth=mask_depth,
        camera=camera,
    )


def proposal(mask, confidence=0.9, label="green block"):
    return MaskProposal(mask=np.asarray(mask, dtype=bool), confidence=confidence, label=label)


def assert_code(call, expected):
    try:
        call()
    except GroundingError as exc:
        assert exc.code is expected
        return
    raise AssertionError(f"expected GroundingError({expected.value})")


def test_depth_lifting_uses_millimetres_and_world_to_camera_extrinsics():
    depth = np.full((3, 3), 1000.0)
    mask = np.zeros((3, 3), dtype=bool)
    mask[1:, 1:] = True
    points = lift_depth_to_world(
        depth,
        calibration()["intrinsics"],
        calibration()["extrinsics"],
        mask=mask,
        depth_scale_m=0.001,
        extrinsics_convention="world_to_camera",
    )
    expected = np.array(
        [[1.0, 2.0, 4.0], [2.0, 2.0, 4.0], [1.0, 3.0, 4.0], [2.0, 3.0, 4.0]]
    )
    assert np.allclose(points, expected)


def test_depth_lifting_removes_zero_negative_nan_and_overrange_values():
    depth = np.array([[0.0, -1.0, np.nan], [1000.0, np.inf, 50_000.0]])
    intrinsics = np.eye(3)
    points = lift_depth_to_world(
        depth,
        intrinsics,
        np.eye(4),
        depth_scale_m=0.001,
        max_depth_m=10.0,
    )
    assert points.shape == (1, 3)
    assert np.allclose(points[0], [0.0, 1.0, 1.0])


def test_geometry_has_robust_surface_centroid_extents_axes_and_uncertainty():
    points = np.array(
        [
            [0.0, 0.0, 0.10],
            [0.1, 0.0, 0.10],
            [0.0, 0.2, 0.12],
            [0.1, 0.2, 0.12],
            [20.0, 20.0, 20.0],  # finite outlier must not define the grasp surface
        ]
    )
    geometry = estimate_geometry(points)
    assert np.allclose(geometry.centroid, [0.05, 0.10, 0.11])
    assert np.allclose(geometry.top_surface, [0.05, 0.10, 0.12])
    assert np.all(geometry.extents >= 0.0)
    assert geometry.principal_axes.shape == (3, 3)
    assert np.all(np.isfinite(geometry.principal_axes))
    assert np.isfinite(geometry.uncertainty_m) and geometry.uncertainty_m >= 0.0


def test_plane_fit_returns_upward_normal_tangent_frame_and_residual():
    x, y = np.meshgrid(np.linspace(-0.1, 0.1, 8), np.linspace(-0.2, 0.2, 9))
    points = np.column_stack(
        [x.ravel(), y.ravel(), (0.8 + 0.1 * x - 0.05 * y).ravel()]
    )

    fit_plane = getattr(rgbd_module, "fit_plane", None)
    assert callable(fit_plane), "fit_plane is missing"
    plane = fit_plane(points)

    assert plane.normal[2] > 0.0
    assert plane.tangent_axes.shape == (2, 3)
    assert np.allclose(plane.tangent_axes @ plane.normal, 0.0, atol=1e-7)
    assert np.isclose(np.linalg.norm(plane.normal), 1.0)
    assert plane.residual_m < 1e-8


def test_geometry_removes_dominant_horizontal_support_plane_from_mask_spill():
    table_x, table_y = np.meshgrid(np.linspace(-0.1, 0.5, 20), np.linspace(-0.3, 0.2, 20))
    table = np.column_stack(
        [table_x.reshape(-1), table_y.reshape(-1), np.full(table_x.size, 0.74)]
    )
    object_x, object_z = np.meshgrid(np.linspace(0.19, 0.21, 8), np.linspace(0.745, 0.785, 10))
    object_points = np.column_stack(
        [object_x.reshape(-1), np.full(object_x.size, -0.10), object_z.reshape(-1)]
    )

    geometry = estimate_geometry(np.vstack([table, object_points]))

    assert np.allclose(geometry.centroid[:2], [0.20, -0.10], atol=0.01)
    assert geometry.centroid[2] > 0.75
    assert geometry.top_surface[2] > 0.775
    assert geometry.point_count <= len(object_points)


def test_support_plane_removal_handles_object_smaller_than_ten_percent_of_spill():
    table_x, table_y = np.meshgrid(np.linspace(-0.3, 0.3, 25), np.linspace(-0.3, 0.3, 25))
    table = np.column_stack(
        [table_x.reshape(-1), table_y.reshape(-1), np.full(table_x.size, 0.74)]
    )
    object_x, object_y = np.meshgrid(np.linspace(-0.01, 0.01, 4), np.linspace(-0.01, 0.01, 4))
    object_points = np.column_stack(
        [object_x.reshape(-1), object_y.reshape(-1), np.full(object_x.size, 0.79)]
    )

    selected = _remove_support_plane(np.vstack([table, object_points]))

    assert len(selected) == len(object_points)
    assert np.all(selected[:, 2] > 0.78)


def test_support_plane_removal_preserves_legitimate_object_base_and_raised_top():
    base_x, base_y = np.meshgrid(np.linspace(-0.04, 0.04, 12), np.linspace(-0.02, 0.02, 8))
    base = np.column_stack(
        [base_x.reshape(-1), base_y.reshape(-1), np.full(base_x.size, 0.74)]
    )
    top_x, top_y = np.meshgrid(np.linspace(-0.015, 0.015, 5), np.linspace(-0.008, 0.008, 3))
    raised_top = np.column_stack(
        [top_x.reshape(-1), top_y.reshape(-1), np.full(top_x.size, 0.78)]
    )
    points = np.vstack([base, raised_top])

    selected = _remove_support_plane(points)

    assert np.array_equal(selected, points)


def test_geometry_uses_silhouette_midpoint_not_view_biased_surface_median_for_xy():
    # A top/oblique camera can contribute many more points from one visible side.
    # The mask silhouette still brackets the object's planar center.
    dense_visible_side = np.column_stack(
        [np.full(20, 0.18), np.linspace(-0.12, -0.08, 20), np.full(20, 0.78)]
    )
    silhouette_edges = np.repeat(
        np.array(
        [
            [0.10, -0.10, 0.78],
            [0.30, -0.10, 0.78],
            [0.20, -0.20, 0.78],
            [0.20, 0.00, 0.78],
        ]
        ),
        repeats=5,
        axis=0,
    )

    geometry = estimate_geometry(np.vstack([dense_visible_side, silhouette_edges]))

    assert np.allclose(geometry.centroid[:2], [0.20, -0.10], atol=0.01)


def test_geometry_requests_thin_svd_for_realistic_point_cloud(monkeypatch=None):
    original = np.linalg.svd
    calls = []

    def checked_svd(matrix, *args, **kwargs):
        calls.append(kwargs.get("full_matrices"))
        assert kwargs.get("full_matrices") is False
        return original(matrix, *args, **kwargs)

    np.linalg.svd = checked_svd
    try:
        rng = np.random.default_rng(7)
        estimate_geometry(rng.normal(size=(20_000, 3)))
    finally:
        np.linalg.svd = original

    assert calls == [False]


def test_ground_target_composes_semantics_mask_and_public_geometry():
    mask = np.zeros((3, 3), dtype=bool)
    mask[1:, 1:] = True
    backend = FakeGrounder([proposal(mask, confidence=0.87)])
    grounded = ground_target(
        observation(), SemanticTarget(query="green block", part="top"), backend, camera="head"
    )
    assert backend.calls[0][0] == "green block top"
    assert grounded.query == "green block"
    assert grounded.source_camera == "head"
    assert grounded.mask_bbox_xyxy == (1, 1, 2, 2)
    assert np.allclose(grounded.world_centroid, [1.5, 2.5, 4.0])
    assert np.allclose(grounded.top_surface, [1.5, 2.5, 4.0])
    assert np.allclose(grounded.extents, [1.0, 1.0, 0.0])
    assert grounded.confidence == 0.87
    assert np.isfinite(grounded.uncertainty_m)
    assert not hasattr(grounded, "actor_id")


def test_missing_public_inputs_have_stable_failure_codes():
    mask = np.ones((3, 3), dtype=bool)
    backend = FakeGrounder([proposal(mask)])
    target = SemanticTarget(query="block")
    assert_code(
        lambda: ground_target(observation(with_depth=False), target, backend),
        FailureCode.MISSING_DEPTH,
    )
    assert_code(
        lambda: ground_target(observation(with_calibration=False), target, backend),
        FailureCode.MISSING_CALIBRATION,
    )


def test_zero_and_ambiguous_proposals_have_stable_failure_codes():
    target = SemanticTarget(query="block")
    assert_code(
        lambda: ground_target(observation(), target, FakeGrounder([])),
        FailureCode.TARGET_NOT_FOUND,
    )
    left = np.zeros((3, 3), dtype=bool)
    left[:, 0] = True
    right = np.zeros((3, 3), dtype=bool)
    right[:, 2] = True
    proposals = [proposal(left), proposal(right)]
    assert_code(
        lambda: ground_target(observation(), target, FakeGrounder(proposals)),
        FailureCode.AMBIGUOUS_TARGET,
    )


def test_spatial_hint_can_disambiguate_multiple_masks():
    left = np.zeros((3, 3), dtype=bool)
    left[1, 0] = True
    right = np.zeros((3, 3), dtype=bool)
    right[1, 2] = True
    grounded = ground_target(
        observation(),
        SemanticTarget(query="block", spatial_hint="leftmost"),
        FakeGrounder([proposal(right), proposal(left)]),
    )
    assert grounded.mask_bbox_xyxy == (0, 1, 0, 1)


def test_semantic_image_region_hint_can_select_non_extreme_instance():
    left = np.zeros((3, 5), dtype=bool)
    left[1, 0] = True
    center_left = np.zeros((3, 5), dtype=bool)
    center_left[1, 1] = True
    right = np.zeros((3, 5), dtype=bool)
    right[1, 4] = True
    obs = observation()
    obs.views["head"] = np.zeros((3, 5, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((3, 5), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(query="gray stapler", spatial_hint="center-left in the current view"),
        FakeGrounder([proposal(right), proposal(left), proposal(center_left)]),
    )

    assert grounded.mask_bbox_xyxy == (1, 1, 1, 1)


def test_ordinal_spatial_hint_selects_second_instance_from_left():
    masks = []
    for col in (0, 2, 4):
        mask = np.zeros((3, 5), dtype=bool)
        mask[1, col] = True
        masks.append(proposal(mask))
    obs = observation()
    obs.views["head"] = np.zeros((3, 5, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((3, 5), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(query="red block", spatial_hint="second from the left"),
        FakeGrounder([masks[2], masks[0], masks[1]]),
    )

    assert grounded.mask_bbox_xyxy == (2, 1, 2, 1)


def test_ordinal_direction_binding_ignores_other_numbered_entity_mentions():
    masks = []
    for col in range(6):
        mask = np.zeros((3, 6), dtype=bool)
        mask[1, col] = True
        masks.append(proposal(mask))
    obs = observation()
    obs.views["head"] = np.zeros((3, 6, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((3, 6), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(
            query="blue rectangular mat",
            spatial_hint=(
                "fourth blue mat from the left in the head view, "
                "the second block's original support"
            ),
        ),
        FakeGrounder(list(reversed(masks))),
    )

    assert grounded.mask_bbox_xyxy == (3, 1, 3, 1)


def test_natural_bottom_of_view_hint_selects_the_bottommost_instance():
    top = np.zeros((5, 3), dtype=bool)
    top[0, 1] = True
    bottom = np.zeros((5, 3), dtype=bool)
    bottom[4, 1] = True
    obs = observation()
    obs.views["head"] = np.zeros((5, 3, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((5, 3), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(
            query="red block",
            spatial_hint="on the green mat at the bottom of the head view",
        ),
        FakeGrounder([proposal(top), proposal(bottom)]),
    )

    assert grounded.mask_bbox_xyxy == (1, 4, 1, 4)


def test_spatial_hint_ignores_lower_confidence_nested_duplicate():
    """A loose same-instance mask must not beat its tighter semantic detection."""

    top = np.zeros((9, 9), dtype=bool)
    top[1:3, 1:3] = True
    tight_bottom = np.zeros((9, 9), dtype=bool)
    tight_bottom[4:8, 4:7] = True
    loose_bottom = np.zeros((9, 9), dtype=bool)
    loose_bottom[4:9, 3:8] = True
    obs = observation()
    obs.views["head"] = np.zeros((9, 9, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((9, 9), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(query="red block", spatial_hint="bottommost"),
        FakeGrounder(
            [
                proposal(top, confidence=0.52),
                proposal(tight_bottom, confidence=0.55),
                proposal(loose_bottom, confidence=0.27),
            ]
        ),
    )

    assert grounded.mask_bbox_xyxy == (4, 4, 6, 7)


def test_ordinal_hint_ignores_a_composite_mask_containing_smaller_instances():
    left = np.zeros((3, 7), dtype=bool)
    middle = np.zeros((3, 7), dtype=bool)
    right = np.zeros((3, 7), dtype=bool)
    left[1, 1] = True
    middle[1, 3] = True
    right[1, 5] = True
    composite = left | middle
    obs = observation()
    obs.views["head"] = np.zeros((3, 7, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((3, 7), 1000.0)

    grounded = ground_target(
        obs,
        SemanticTarget(query="mat", spatial_hint="second from the left"),
        FakeGrounder(
            [proposal(composite), proposal(right), proposal(left), proposal(middle)]
        ),
    )

    assert grounded.mask_bbox_xyxy == (3, 1, 3, 1)


def test_hf_segment_prefers_multiple_compact_text_labeled_detections():
    class ImageType:
        @staticmethod
        def fromarray(array, mode):
            assert mode == "RGB"
            return array

    grounder = object.__new__(HFGrounder)
    grounder._image_type = ImageType
    grounder._detect = lambda query, image: [
        (np.array([0, 0, 20, 20]), 0.2, ""),
        (np.array([30, 30, 45, 45]), 0.8, "red block"),
        (np.array([60, 30, 75, 45]), 0.7, "red block"),
    ]
    grounder._segment_box = lambda image, box: np.ones((100, 100), dtype=bool)

    proposals = grounder.segment("red block", np.zeros((100, 100, 3), dtype=np.uint8))

    assert [(item.confidence, item.label) for item in proposals] == [
        (0.8, "red block"),
        (0.7, "red block"),
    ]


def test_hf_segment_keeps_unlabeled_instances_when_labeled_boxes_are_composites():
    class ImageType:
        @staticmethod
        def fromarray(array, mode):
            return array

    grounder = object.__new__(HFGrounder)
    grounder._image_type = ImageType
    grounder._detect = lambda query, image: [
        (np.array([0, 0, 100, 100]), 0.5, "blue mat"),
        (np.array([10, 40, 25, 55]), 0.2, ""),
        (np.array([35, 40, 50, 55]), 0.2, ""),
    ]
    grounder._segment_box = lambda image, box: np.ones((100, 100), dtype=bool)

    proposals = grounder.segment("blue mat", np.zeros((100, 100, 3), dtype=np.uint8))

    assert len(proposals) == 3


def test_hf_segment_uses_explicit_query_color_to_reject_wrong_color_masks():
    class ImageType:
        @staticmethod
        def fromarray(array, mode):
            return array

    rgb = np.zeros((10, 20, 3), dtype=np.uint8)
    rgb[:, :10] = [0, 80, 255]
    rgb[:, 10:] = [0, 220, 40]
    grounder = object.__new__(HFGrounder)
    grounder._image_type = ImageType
    grounder._detect = lambda query, image: [
        (np.array([0, 0, 10, 10]), 0.4, query),
        (np.array([10, 0, 20, 10]), 0.9, query),
    ]

    def segment_box(image, box):
        mask = np.zeros((10, 20), dtype=bool)
        if box[0] < 5:
            mask[:, :10] = True
        else:
            mask[:, 10:] = True
        return mask

    grounder._segment_box = segment_box

    blue = grounder.segment("blue rectangular mat", rgb)
    uncolored = grounder.segment("rectangular mat", rgb)

    assert len(blue) == 1
    assert np.all(blue[0].mask[:, :10])
    assert not np.any(blue[0].mask[:, 10:])
    assert len(uncolored) == 2


def test_world_reference_tracks_moved_instance_when_original_image_hint_is_stale():
    left = np.zeros((3, 3), dtype=bool)
    left[1, 0] = True
    right = np.zeros((3, 3), dtype=bool)
    right[1, 2] = True

    grounded = ground_target(
        observation(),
        SemanticTarget(query="stapler", spatial_hint="leftmost"),
        FakeGrounder([proposal(left), proposal(right)]),
        reference_world_m=np.array([2.0, 2.0, 4.0]),
    )

    assert grounded.mask_bbox_xyxy == (2, 1, 2, 1)
    assert np.allclose(grounded.world_centroid, [2.0, 2.0, 4.0])


def test_world_reference_rejects_nearly_tied_same_category_candidates():
    left = np.zeros((3, 5), dtype=bool)
    left[1, 1] = True
    right = np.zeros((3, 5), dtype=bool)
    right[1, 3] = True
    obs = observation()
    obs.views["head"] = np.zeros((3, 5, 3), dtype=np.uint8)
    obs.depth["head"] = np.full((3, 5), 1000.0)
    obs.camera["head"]["intrinsics"] = np.array(
        [[100.0, 0.0, 2.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]]
    )

    assert_code(
        lambda: ground_target(
            obs,
            SemanticTarget(query="stapler"),
            FakeGrounder([proposal(left), proposal(right)]),
            reference_world_m=np.array([1.0, 2.0, 4.0]),
            reference_ambiguity_margin_m=0.02,
        ),
        FailureCode.AMBIGUOUS_TARGET,
    )


def test_empty_mask_depth_is_target_not_found_not_a_nan_geometry():
    depthless = observation()
    depthless.depth["head"][:] = 0.0
    assert_code(
        lambda: ground_target(
            depthless,
            SemanticTarget(query="block"),
            FakeGrounder([proposal(np.ones((3, 3), dtype=bool))]),
        ),
        FailureCode.TARGET_NOT_FOUND,
    )


def test_hf_backend_module_is_lazy_and_does_not_import_torch():
    assert HFGrounder.__name__ == "HFGrounder"
    assert "torch" not in HFGrounder.__module__
    assert "torch" not in sys.modules


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rgbd_grounding: {len(tests)} tests passed")
