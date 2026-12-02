"""Synthetic public-RGB-D destination and free-region tests."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import FailureCode, SemanticTarget, TargetRole  # noqa: E402
from robomem.core.types import Observation  # noqa: E402
from robomem.perception.grounding import (  # noqa: E402
    GroundedTarget,
    GroundingError,
    MaskProposal,
)


def destination_api():
    try:
        from robomem.perception.destination import (
            DestinationGrounder,
            FreeRegionEstimator,
            GroundedDestination,
        )
    except ImportError as exc:
        pytest.fail(f"destination grounding API is missing: {exc}")
    return GroundedDestination, DestinationGrounder, FreeRegionEstimator


class QueryGrounder:
    def __init__(self, masks):
        self.masks = {name: np.asarray(mask, dtype=bool) for name, mask in masks.items()}
        self.calls = []

    def segment(self, query, rgb):
        self.calls.append(query)
        mask = self.masks.get(query)
        return [] if mask is None else [MaskProposal(mask, 0.95, query)]


def scene(*, obstacle_slices=()):
    height = width = 21
    depth = np.full((height, width), 1000.0)
    for rows, cols in obstacle_slices:
        depth[rows, cols] = 1050.0
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    intrinsics = np.array(
        [[100.0, 0.0, 10.0], [0.0, 100.0, 10.0], [0.0, 0.0, 1.0]]
    )
    return Observation(
        t=0,
        episode_id="destination-scene",
        views={"head": rgb},
        depth={"head": depth},
        camera={
            "head": {
                "intrinsics": intrinsics,
                "extrinsics": np.eye(4),
                "extrinsics_convention": "camera_to_world",
                "depth_scale_m": 0.001,
            }
        },
    )


def assert_failure(code, function):
    with pytest.raises(GroundingError) as raised:
        function()
    assert raised.value.code is code


def test_visible_surface_has_public_center_normal_axes_and_contained_footprint():
    GroundedDestination, DestinationGrounder, _ = destination_api()
    mask = np.zeros((21, 21), dtype=bool)
    mask[5:16, 4:17] = True
    grounder = DestinationGrounder(QueryGrounder({"green mat": mask}))

    result = grounder.ground(
        scene(),
        SemanticTarget("green mat"),
        TargetRole.SURFACE,
        footprint_xy_m=np.array([0.04, 0.04]),
    )

    assert isinstance(result, GroundedDestination)
    assert result.role is TargetRole.SURFACE
    assert np.allclose(result.center_m[:2], [0.0, 0.0], atol=0.01)
    assert np.allclose(result.normal, [0.0, 0.0, 1.0], atol=1e-6)
    assert result.tangent_axes.shape == (2, 3)
    assert np.all(result.footprint_bounds_xy_m[0] >= result.support_bounds_xy_m[0])
    assert np.all(result.footprint_bounds_xy_m[1] <= result.support_bounds_xy_m[1])
    with pytest.raises(ValueError):
        result.center_m[0] = 4.0


def test_surface_rejects_an_object_footprint_larger_than_the_mask():
    _, DestinationGrounder, _ = destination_api()
    mask = np.zeros((21, 21), dtype=bool)
    mask[9:12, 9:12] = True
    grounder = DestinationGrounder(QueryGrounder({"small mat": mask}))

    assert_failure(
        FailureCode.DESTINATION_TOO_SMALL,
        lambda: grounder.ground(
            scene(),
            SemanticTarget("small mat"),
            TargetRole.SURFACE,
            footprint_xy_m=[0.08, 0.08],
        ),
    )


def test_part_destination_allows_a_held_cover_to_enclose_a_smaller_target():
    _, DestinationGrounder, _ = destination_api()
    mask = np.zeros((21, 21), dtype=bool)
    mask[9:12, 9:12] = True
    grounder = DestinationGrounder(QueryGrounder({"blue block": mask}))

    result = grounder.ground(
        scene(),
        SemanticTarget("blue block"),
        TargetRole.PART,
        footprint_xy_m=[0.08, 0.08],
    )

    assert result.role is TargetRole.PART
    assert np.all(np.ptp(result.footprint_bounds_xy_m, axis=0) > result.extents_m)
    assert result.diagnostics["vertical_extent_m"] >= 0.0


def test_surface_rejects_geometry_whose_fitted_normal_is_not_supporting(monkeypatch):
    _, DestinationGrounder, _ = destination_api()
    import robomem.perception.destination as module

    vertical = GroundedTarget(
        query="mat",
        source_camera="head",
        mask_bbox_xyxy=(0, 0, 20, 20),
        world_centroid=np.array([0.0, 0.0, 0.8]),
        top_surface=np.array([0.0, 0.0, 0.82]),
        extents=np.array([0.2, 0.1, 0.01]),
        principal_axes=np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
        ),
        confidence=0.9,
        uncertainty_m=0.01,
        point_count=200,
    )
    monkeypatch.setattr(module, "ground_target", lambda *args, **kwargs: vertical)

    assert_failure(
        FailureCode.DESTINATION_NOT_FOUND,
        lambda: DestinationGrounder(QueryGrounder({})).ground(
            scene(),
            SemanticTarget("mat"),
            TargetRole.SURFACE,
            footprint_xy_m=[0.04, 0.04],
        ),
    )


def test_free_region_hints_choose_left_center_and_right_feasible_centers():
    _, _, FreeRegionEstimator = destination_api()
    estimator = FreeRegionEstimator()
    obs = scene(obstacle_slices=[(slice(8, 13), slice(9, 12))])

    left = estimator.estimate(obs, "left side", [0.03, 0.03], 0.005)
    center = estimator.estimate(obs, "center", [0.03, 0.03], 0.005)
    right = estimator.estimate(obs, "right side", [0.03, 0.03], 0.005)

    assert left.center_m[0] < center.center_m[0] < right.center_m[0]
    for result in (left, center, right):
        assert np.all(result.footprint_bounds_xy_m[0] >= result.support_bounds_xy_m[0])
        assert np.all(result.footprint_bounds_xy_m[1] <= result.support_bounds_xy_m[1])
        assert not (
            result.footprint_bounds_xy_m[0, 0] <= 0.01
            and result.footprint_bounds_xy_m[1, 0] >= -0.01
            and result.footprint_bounds_xy_m[0, 1] <= 0.02
            and result.footprint_bounds_xy_m[1, 1] >= -0.02
        )


def test_free_region_obstacle_filter_uses_bounded_grid_not_pairwise_tensor():
    from robomem.perception.destination import _exclude_obstacle_overlaps

    axis = np.linspace(-0.4, 0.4, 225)
    xx, yy = np.meshgrid(axis, axis)
    candidates = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size)))
    obstacle_axis = np.linspace(-0.02, 0.02, 100)
    ox, oy = np.meshgrid(obstacle_axis, obstacle_axis)
    obstacles = np.column_stack((ox.ravel(), oy.ravel(), np.ones(ox.size)))

    free = _exclude_obstacle_overlaps(
        candidates,
        obstacles,
        edge_half=np.array([0.03, 0.03]),
    )

    assert len(free) < len(candidates)
    assert not np.any(np.all(np.abs(free[:, :2]) <= 0.05, axis=1))
    assert np.any(np.all(np.abs(free[:, :2] - [0.3, 0.3]) < 0.01, axis=1))


def test_between_landmarks_prefers_the_midpoint_without_overlapping_them():
    _, _, FreeRegionEstimator = destination_api()
    red = np.zeros((21, 21), dtype=bool)
    blue = np.zeros((21, 21), dtype=bool)
    red[9:12, 3:6] = True
    blue[9:12, 15:18] = True
    backend = QueryGrounder({"red block": red, "blue block": blue})
    estimator = FreeRegionEstimator(backend)
    obs = scene(
        obstacle_slices=[(slice(9, 12), slice(3, 6)), (slice(9, 12), slice(15, 18))]
    )

    result = estimator.estimate(
        obs,
        "between red block and blue block",
        footprint_xy_m=[0.03, 0.03],
        margin_m=0.005,
    )

    assert abs(result.center_m[0]) < 0.02
    assert backend.calls == ["red block", "blue block"]


def test_no_free_region_and_workspace_edge_crossing_are_rejected_not_clipped():
    _, _, FreeRegionEstimator = destination_api()
    estimator = FreeRegionEstimator()
    obs = scene()

    assert_failure(
        FailureCode.NO_FREE_REGION,
        lambda: estimator.estimate(obs, "center", [0.30, 0.30], 0.0),
    )

    left = estimator.estimate(obs, "leftmost", [0.08, 0.08], 0.0)
    assert left.footprint_bounds_xy_m[0, 0] >= left.support_bounds_xy_m[0, 0]
    assert left.center_m[0] > left.support_bounds_xy_m[0, 0]


def test_destination_grounder_routes_semantic_region_to_free_space_estimation():
    _, DestinationGrounder, _ = destination_api()
    result = DestinationGrounder(QueryGrounder({})).ground(
        scene(),
        SemanticTarget("free tabletop", spatial_hint="right side"),
        TargetRole.REGION,
        footprint_xy_m=[0.04, 0.04],
    )
    assert result.role is TargetRole.REGION
    assert result.center_m[0] > 0.0
