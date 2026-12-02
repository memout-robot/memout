"""Ground public RGB-D placement surfaces and collision-clear free regions."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.skill import FailureCode, SemanticTarget, TargetRole
from ..core.types import Observation
from .grounding import GroundingBackend, GroundingError, ground_target
from .rgbd import PlaneEstimate, depth_world_grid, fit_plane


def _readonly(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must have finite shape {shape}")
    result = array.copy()
    result.setflags(write=False)
    return result


def _footprint(value: Any) -> np.ndarray:
    footprint = _readonly(value, (2,), "footprint_xy_m")
    if np.any(footprint <= 0.0):
        raise ValueError("footprint_xy_m must be positive")
    return footprint


@dataclass(frozen=True)
class GroundedDestination:
    role: TargetRole
    center_m: np.ndarray
    normal: np.ndarray
    tangent_axes: np.ndarray
    extents_m: np.ndarray
    footprint_bounds_xy_m: np.ndarray
    support_bounds_xy_m: np.ndarray
    source_camera: str
    uncertainty_m: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", TargetRole(self.role))
        object.__setattr__(self, "center_m", _readonly(self.center_m, (3,), "center_m"))
        normal = _readonly(self.normal, (3,), "normal")
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            raise ValueError("normal must be non-zero")
        normal = normal / norm
        normal.setflags(write=False)
        object.__setattr__(self, "normal", normal)
        object.__setattr__(
            self, "tangent_axes", _readonly(self.tangent_axes, (2, 3), "tangent_axes")
        )
        object.__setattr__(self, "extents_m", _readonly(self.extents_m, (2,), "extents_m"))
        object.__setattr__(
            self,
            "footprint_bounds_xy_m",
            _readonly(self.footprint_bounds_xy_m, (2, 2), "footprint_bounds_xy_m"),
        )
        object.__setattr__(
            self,
            "support_bounds_xy_m",
            _readonly(self.support_bounds_xy_m, (2, 2), "support_bounds_xy_m"),
        )
        if np.any(self.extents_m < 0.0):
            raise ValueError("extents_m must be non-negative")
        if not str(self.source_camera).strip():
            raise ValueError("source_camera must be named")
        if not np.isfinite(self.uncertainty_m) or self.uncertainty_m < 0.0:
            raise ValueError("uncertainty_m must be finite and non-negative")


def _camera_geometry(observation: Observation, camera: str) -> tuple[np.ndarray, PlaneEstimate]:
    if camera not in observation.depth:
        raise GroundingError(FailureCode.MISSING_DEPTH, f"{camera}.depth is unavailable")
    calibration = observation.camera.get(camera)
    if not isinstance(calibration, dict) or not {
        "intrinsics",
        "extrinsics",
    }.issubset(calibration):
        raise GroundingError(
            FailureCode.MISSING_CALIBRATION,
            f"{camera} intrinsics/extrinsics are unavailable",
        )
    try:
        grid = depth_world_grid(
            observation.depth[camera],
            calibration["intrinsics"],
            calibration["extrinsics"],
            depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
            extrinsics_convention=str(
                calibration.get("extrinsics_convention", "world_to_camera")
            ),
        )
    except ValueError as exc:
        raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
    points = grid[np.all(np.isfinite(grid), axis=-1)]
    if len(points) < 3:
        raise GroundingError(
            FailureCode.DESTINATION_NOT_FOUND,
            "not enough public depth points to estimate a support plane",
        )
    rounded_z = np.round(points[:, 2] / 0.003).astype(np.int64)
    values, counts = np.unique(rounded_z, return_counts=True)
    mode_z = values[int(np.argmax(counts))] * 0.003
    support = points[np.abs(points[:, 2] - mode_z) <= 0.0045]
    if len(support) < 3:
        raise GroundingError(
            FailureCode.DESTINATION_NOT_FOUND,
            "no dominant public support surface was found",
        )
    return grid, fit_plane(support)


def _exclude_obstacle_overlaps(
    candidates: np.ndarray,
    obstacles: np.ndarray,
    edge_half: np.ndarray,
) -> np.ndarray:
    """Reject footprint-obstacle overlaps with a bounded 2-D occupancy grid.

    Candidate and obstacle clouds can each contain tens of thousands of RGB-D
    pixels.  Materializing their pairwise deltas is quadratic in both work and
    memory.  A conservative millimetre-scale occupancy integral gives constant
    work per deduplicated candidate while preserving public-geometry semantics.
    """

    candidate_points = np.asarray(candidates, dtype=float)
    obstacle_points = np.asarray(obstacles, dtype=float)
    half = np.asarray(edge_half, dtype=float)
    if len(candidate_points) == 0 or len(obstacle_points) == 0:
        return candidate_points.copy()
    if (
        candidate_points.ndim != 2
        or candidate_points.shape[1] != 3
        or obstacle_points.ndim != 2
        or obstacle_points.shape[1] != 3
        or half.shape != (2,)
        or np.any(half <= 0.0)
    ):
        raise ValueError("candidate, obstacle, and footprint geometry is malformed")

    xy = np.vstack((candidate_points[:, :2], obstacle_points[:, :2]))
    lower = np.min(xy, axis=0)
    span = np.maximum(np.max(xy, axis=0) - lower, 0.0)
    resolution = min(0.003, 0.25 * float(np.min(half)))
    resolution = max(resolution, float(np.max(span)) / 2048.0, 1e-5)
    origin = lower - resolution

    candidate_cells = np.floor(
        (candidate_points[:, :2] - origin) / resolution
    ).astype(np.int64)
    obstacle_cells = np.floor(
        (obstacle_points[:, :2] - origin) / resolution
    ).astype(np.int64)
    unique_cells, first_indices = np.unique(
        candidate_cells,
        axis=0,
        return_index=True,
    )
    candidate_points = candidate_points[first_indices]

    maximum = np.max(np.vstack((unique_cells, obstacle_cells)), axis=0) + 2
    width, height = int(maximum[0] + 1), int(maximum[1] + 1)
    occupancy = np.zeros((height, width), dtype=np.uint8)
    occupancy[obstacle_cells[:, 1], obstacle_cells[:, 0]] = 1
    integral = np.zeros((height + 1, width + 1), dtype=np.int64)
    integral[1:, 1:] = occupancy.cumsum(axis=0).cumsum(axis=1)

    radius = np.ceil(half / resolution).astype(np.int64) + 1
    x0 = np.maximum(unique_cells[:, 0] - radius[0], 0)
    x1 = np.minimum(unique_cells[:, 0] + radius[0], width - 1)
    y0 = np.maximum(unique_cells[:, 1] - radius[1], 0)
    y1 = np.minimum(unique_cells[:, 1] + radius[1], height - 1)
    occupied = (
        integral[y1 + 1, x1 + 1]
        - integral[y0, x1 + 1]
        - integral[y1 + 1, x0]
        + integral[y0, x0]
    )
    return candidate_points[occupied == 0]


class FreeRegionEstimator:
    def __init__(self, backend: GroundingBackend | None = None, camera: str = "head") -> None:
        self.backend = backend
        self.camera = camera

    def _between_anchor(
        self, observation: Observation, spatial_hint: str
    ) -> np.ndarray | None:
        match = re.search(r"between\s+(.+?)\s+and\s+(.+)$", spatial_hint, re.I)
        if match is None:
            return None
        if self.backend is None:
            raise GroundingError(
                FailureCode.DESTINATION_NOT_FOUND,
                "between-landmark regions require public landmark grounding",
            )
        first = ground_target(
            observation, SemanticTarget(match.group(1).strip()), self.backend, self.camera
        )
        second = ground_target(
            observation, SemanticTarget(match.group(2).strip()), self.backend, self.camera
        )
        return 0.5 * (first.world_centroid[:2] + second.world_centroid[:2])

    def estimate(
        self,
        observation: Observation,
        spatial_hint: str | None,
        footprint_xy_m: Any,
        margin_m: float,
        *,
        anchor_xy_m: Any | None = None,
        avoid_xy_m: Any | None = None,
        avoid_radius_m: float = 0.0,
        reach_xy_m: Any | None = None,
        reach_radius_m: float | None = None,
    ) -> GroundedDestination:
        """Free support patch for the footprint; ``anchor_xy_m`` picks the one
        nearest a world xy (a pointed-at spot on the table) instead of a hint.
        Candidates within ``avoid_radius_m`` of any ``avoid_xy_m`` point are
        dropped: the arms' rest positions, where a set-down object ends up
        hidden behind the arm.  With ``reach_xy_m``, only candidates within
        ``reach_radius_m`` of every listed point remain (a spot both arms
        reach)."""

        footprint = _footprint(footprint_xy_m)
        if not np.isfinite(margin_m) or margin_m < 0.0:
            raise ValueError("margin_m must be finite and non-negative")
        grid, plane = _camera_geometry(observation, self.camera)
        finite = np.all(np.isfinite(grid), axis=-1)
        signed = np.full(finite.shape, np.nan)
        signed[finite] = (grid[finite] - plane.center) @ plane.normal
        support_mask = finite & (np.abs(signed) <= 0.006)
        obstacle_mask = finite & (signed > 0.012)
        support_points = grid[support_mask]
        if len(support_points) == 0:
            raise GroundingError(FailureCode.NO_FREE_REGION, "support surface is empty")
        support_bounds = np.vstack(
            (np.min(support_points[:, :2], axis=0), np.max(support_points[:, :2], axis=0))
        )
        half = 0.5 * footprint
        edge_half = half + float(margin_m)
        candidates = support_points.copy()
        inside = np.all(candidates[:, :2] - edge_half >= support_bounds[0], axis=1)
        inside &= np.all(candidates[:, :2] + edge_half <= support_bounds[1], axis=1)
        candidates = candidates[inside]
        if len(candidates) and avoid_xy_m is not None and float(avoid_radius_m) > 0.0:
            avoid = np.asarray(avoid_xy_m, dtype=float).reshape(-1, 2)
            keep = np.ones(len(candidates), dtype=bool)
            for point in avoid:
                keep &= np.linalg.norm(candidates[:, :2] - point, axis=1) > float(avoid_radius_m)
            candidates = candidates[keep]
        if len(candidates) and reach_xy_m is not None and reach_radius_m is not None:
            for point in np.asarray(reach_xy_m, dtype=float).reshape(-1, 2):
                candidates = candidates[
                    np.linalg.norm(candidates[:, :2] - point, axis=1) <= float(reach_radius_m)
                ]
        obstacles = grid[obstacle_mask]
        if len(candidates) and len(obstacles):
            candidates = _exclude_obstacle_overlaps(
                candidates,
                obstacles,
                edge_half,
            )
        if len(candidates) == 0:
            raise GroundingError(
                FailureCode.NO_FREE_REGION,
                "no support patch contains the full footprint and clearance",
                diagnostics={
                    "footprint_xy_m": footprint.tolist(),
                    "margin_m": float(margin_m),
                    "support_bounds_xy_m": support_bounds.tolist(),
                },
            )

        hint = " ".join(str(spatial_hint or "center").lower().replace("-", " ").split())
        between = self._between_anchor(observation, hint)
        center_xy = np.mean(support_bounds, axis=0)
        anchor = None
        if anchor_xy_m is not None:
            anchor = np.asarray(anchor_xy_m, dtype=float).reshape(-1)[:2]
            if anchor.shape != (2,) or not np.all(np.isfinite(anchor)):
                raise ValueError("anchor_xy_m must contain two finite values")
        if anchor is not None:
            scores = np.linalg.norm(candidates[:, :2] - anchor, axis=1)
        elif between is not None:
            scores = np.linalg.norm(candidates[:, :2] - between, axis=1)
        elif "left" in hint:
            scores = candidates[:, 0] + 0.05 * np.abs(candidates[:, 1] - center_xy[1])
        elif "right" in hint:
            scores = -candidates[:, 0] + 0.05 * np.abs(candidates[:, 1] - center_xy[1])
        else:
            scores = np.linalg.norm(candidates[:, :2] - center_xy, axis=1)
        selected = candidates[int(np.argmin(scores))]
        footprint_bounds = np.vstack((selected[:2] - half, selected[:2] + half))
        return GroundedDestination(
            role=TargetRole.REGION,
            center_m=selected,
            normal=plane.normal,
            tangent_axes=plane.tangent_axes,
            extents_m=footprint,
            footprint_bounds_xy_m=footprint_bounds,
            support_bounds_xy_m=support_bounds,
            source_camera=self.camera,
            uncertainty_m=plane.residual_m,
            diagnostics={
                "spatial_hint": spatial_hint,
                "anchor_xy_m": None if anchor is None else anchor.tolist(),
                "candidate_count": int(len(candidates)),
                "obstacle_point_count": int(len(obstacles)),
                "margin_m": float(margin_m),
            },
        )


class DestinationGrounder:
    def __init__(
        self,
        backend: GroundingBackend,
        camera: str = "head",
        *,
        free_region_margin_m: float = 0.005,
    ) -> None:
        self.backend = backend
        self.camera = camera
        self.free_regions = FreeRegionEstimator(backend, camera)
        self.free_region_margin_m = float(free_region_margin_m)

    def ground(
        self,
        observation: Observation,
        target: SemanticTarget,
        role: TargetRole,
        footprint_xy_m: Any,
    ) -> GroundedDestination:
        role = TargetRole(role)
        footprint = _footprint(footprint_xy_m)
        if role is TargetRole.REGION:
            return self.free_regions.estimate(
                observation,
                target.spatial_hint,
                footprint,
                self.free_region_margin_m,
            )
        if role not in (TargetRole.SURFACE, TargetRole.PART):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                f"destination role must be surface, region, or part; got {role.value}",
            )
        grounded = ground_target(observation, target, self.backend, self.camera)
        axes = np.asarray(grounded.principal_axes, dtype=float)
        normal = axes[-1].copy()
        if normal[2] < 0.0:
            normal = -normal
        normal /= np.linalg.norm(normal)
        if role is TargetRole.SURFACE and normal[2] < 0.5:
            raise GroundingError(
                FailureCode.DESTINATION_NOT_FOUND,
                "visible destination geometry is not an upward supporting surface",
                diagnostics={
                    "query": target.query,
                    "normal": normal.tolist(),
                    "mask_bbox_xyxy": list(grounded.mask_bbox_xyxy),
                },
            )
        tangent0 = axes[0] - normal * float(np.dot(axes[0], normal))
        if np.linalg.norm(tangent0) <= 1e-9:
            tangent0 = np.array([1.0, 0.0, 0.0])
        tangent0 /= np.linalg.norm(tangent0)
        tangent1 = np.cross(normal, tangent0)
        tangent1 /= np.linalg.norm(tangent1)
        center = np.asarray(grounded.top_surface, dtype=float)
        extents = np.asarray(grounded.extents[:2], dtype=float)
        support_bounds = np.vstack((center[:2] - 0.5 * extents, center[:2] + 0.5 * extents))
        footprint_bounds = np.vstack((center[:2] - 0.5 * footprint, center[:2] + 0.5 * footprint))
        if role is TargetRole.SURFACE and (
            np.any(footprint_bounds[0] < support_bounds[0])
            or np.any(footprint_bounds[1] > support_bounds[1])
        ):
            raise GroundingError(
                FailureCode.DESTINATION_TOO_SMALL,
                "visible destination does not contain the full held-object footprint",
                diagnostics={
                    "footprint_xy_m": footprint.tolist(),
                    "support_extents_xy_m": extents.tolist(),
                },
            )
        return GroundedDestination(
            role=role,
            center_m=center,
            normal=normal,
            tangent_axes=np.vstack((tangent0, tangent1)),
            extents_m=extents,
            footprint_bounds_xy_m=footprint_bounds,
            support_bounds_xy_m=support_bounds,
            source_camera=grounded.source_camera,
            uncertainty_m=grounded.uncertainty_m,
            diagnostics={
                "query": target.query,
                "mask_bbox_xyxy": list(grounded.mask_bbox_xyxy),
                "confidence": grounded.confidence,
                "point_count": grounded.point_count,
                "vertical_extent_m": float(abs(grounded.extents[2])),
            },
        )


__all__ = ["DestinationGrounder", "FreeRegionEstimator", "GroundedDestination"]
