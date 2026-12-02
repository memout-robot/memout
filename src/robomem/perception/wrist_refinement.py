"""Local metric grasp correction from the selected Franka wrist RGB-D view."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from itertools import product
from typing import Any, Protocol

import numpy as np

from ..core.skill import ArmName, FailureCode, SemanticTarget, TargetRole
from ..core.types import Observation
from .destination import GroundedDestination
from .grounding import GroundedTarget, GroundingError, MaskProposal, ground_target
from .rgbd import (
    camera_to_world_transform,
    estimate_geometry,
    lift_depth_to_world,
    world_to_camera_transform,
)
from .target_track import TargetTrack, TrackState


class RefinementPurpose(str, Enum):
    GRASP = "grasp"
    PLACE = "place"
    PRESS = "press"
    INSERT = "insert"


class LocalMaskBackend(Protocol):
    def segment_box(self, rgb: np.ndarray, box_xyxy: np.ndarray) -> MaskProposal: ...


@dataclass(frozen=True)
class WristRefinementConfig:
    max_translation_m: float = 0.03
    max_yaw_delta_deg: float = 15.0
    roi_padding_px: int = 8
    max_roi_fraction: float = 0.75
    max_precontact_roi_fraction: float = 0.95
    metric_gate_margin_m: float = 0.01
    alignment_tolerance_px: float = 12.0
    max_alignment_translation_m: float = 0.10
    alignment_target_x_fraction: float = 0.2
    alignment_target_y_fraction: float = 0.5
    min_depth_points: int = 3
    boundary_margin_px: int = 0
    max_place_translation_m: float = 0.04
    max_press_translation_m: float = 0.015
    max_insert_translation_m: float = 0.01

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_translation_m) or self.max_translation_m <= 0.0:
            raise ValueError("max_translation_m must be finite and positive")
        if not math.isfinite(self.max_yaw_delta_deg) or self.max_yaw_delta_deg <= 0.0:
            raise ValueError("max_yaw_delta_deg must be finite and positive")
        if self.roi_padding_px < 0:
            raise ValueError("roi_padding_px must be non-negative")
        if (
            not math.isfinite(self.max_roi_fraction)
            or not 0.0 < self.max_roi_fraction < 1.0
        ):
            raise ValueError("max_roi_fraction must be finite and in (0, 1)")
        if (
            not math.isfinite(self.max_precontact_roi_fraction)
            or not 0.0 < self.max_precontact_roi_fraction < 1.0
        ):
            raise ValueError(
                "max_precontact_roi_fraction must be finite and in (0, 1)"
            )
        if (
            not math.isfinite(self.metric_gate_margin_m)
            or self.metric_gate_margin_m <= 0.0
        ):
            raise ValueError("metric_gate_margin_m must be finite and positive")
        if (
            not math.isfinite(self.alignment_tolerance_px)
            or self.alignment_tolerance_px < 0.0
        ):
            raise ValueError("alignment_tolerance_px must be finite and non-negative")
        if (
            not math.isfinite(self.max_alignment_translation_m)
            or self.max_alignment_translation_m <= 0.0
        ):
            raise ValueError(
                "max_alignment_translation_m must be finite and positive"
            )
        for name, value in (
            ("alignment_target_x_fraction", self.alignment_target_x_fraction),
            ("alignment_target_y_fraction", self.alignment_target_y_fraction),
        ):
            if not math.isfinite(value) or not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be finite and in (0, 1)")
        if self.min_depth_points <= 0:
            raise ValueError("min_depth_points must be positive")
        if self.boundary_margin_px < 0:
            raise ValueError("boundary_margin_px must be non-negative")
        for name in (
            "max_place_translation_m",
            "max_press_translation_m",
            "max_insert_translation_m",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    def translation_limit(self, purpose: RefinementPurpose) -> float:
        purpose = RefinementPurpose(purpose)
        return {
            RefinementPurpose.GRASP: self.max_translation_m,
            RefinementPurpose.PLACE: self.max_place_translation_m,
            RefinementPurpose.PRESS: self.max_press_translation_m,
            RefinementPurpose.INSERT: self.max_insert_translation_m,
        }[purpose]


@dataclass(frozen=True)
class WristRefinement:
    grounded_target: GroundedTarget
    camera: str
    roi_bbox_xyxy: tuple[int, int, int, int]
    translation_m: np.ndarray
    yaw_delta_rad: float
    diagnostics: dict[str, Any] = field(default_factory=dict)
    purpose: RefinementPurpose = RefinementPurpose.GRASP
    grounded_destination: GroundedDestination | None = None

    def __post_init__(self) -> None:
        translation = np.asarray(self.translation_m, dtype=float)
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            raise ValueError("translation_m must contain three finite values")
        if not math.isfinite(float(self.yaw_delta_rad)):
            raise ValueError("yaw_delta_rad must be finite")
        value = translation.copy()
        value.setflags(write=False)
        object.__setattr__(self, "translation_m", value)
        purpose = RefinementPurpose(self.purpose)
        object.__setattr__(self, "purpose", purpose)
        if purpose is RefinementPurpose.GRASP and self.grounded_destination is not None:
            raise ValueError("grasp refinement must not contain a destination")
        if purpose is not RefinementPurpose.GRASP and self.grounded_destination is None:
            raise ValueError("destination refinement requires grounded_destination")


@dataclass(frozen=True)
class WristViewAlignment:
    camera: str
    translation_m: np.ndarray
    projected_center_px: tuple[float, float]
    desired_center_px: tuple[float, float]

    def __post_init__(self) -> None:
        translation = np.asarray(self.translation_m, dtype=float)
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            raise ValueError("translation_m must contain three finite values")
        value = translation.copy()
        value.setflags(write=False)
        object.__setattr__(self, "translation_m", value)


def project_world_points(
    points_world,
    intrinsics,
    extrinsics,
    extrinsics_convention: str = "world_to_camera",
) -> np.ndarray:
    """Project world XYZ to ``[column, row, optical_depth]``."""

    points = np.asarray(points_world, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, -1)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("points_world must have finite shape (N, 3)")
    intrinsic = np.asarray(intrinsics, dtype=float)
    if intrinsic.shape != (3, 3) or not np.all(np.isfinite(intrinsic)):
        raise ValueError("intrinsics must be a finite 3x3 matrix")
    if intrinsic[0, 0] == 0.0 or intrinsic[1, 1] == 0.0:
        raise ValueError("intrinsics focal lengths must be non-zero")
    camera_from_world = world_to_camera_transform(
        extrinsics, extrinsics_convention
    )
    homogeneous = np.column_stack((points, np.ones(len(points))))
    camera = (camera_from_world @ homogeneous.T).T
    scale = camera[:, 3]
    if np.any(~np.isfinite(scale)) or np.any(np.abs(scale) <= 1e-12):
        raise ValueError("projected homogeneous scale is invalid")
    camera_xyz = camera[:, :3] / scale[:, None]
    z = camera_xyz[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        col = intrinsic[0, 0] * camera_xyz[:, 0] / z + intrinsic[0, 2]
        row = intrinsic[1, 1] * camera_xyz[:, 1] / z + intrinsic[1, 2]
    return np.column_stack((col, row, z))


def symmetric_yaw_delta_rad(reference_yaw: float, measured_yaw: float) -> float:
    """Shortest yaw delta for an unoriented principal axis (period pi)."""

    if not math.isfinite(reference_yaw) or not math.isfinite(measured_yaw):
        raise ValueError("yaw values must be finite")
    return float((measured_yaw - reference_yaw + math.pi / 2.0) % math.pi - math.pi / 2.0)


def directed_yaw_delta_rad(reference_yaw: float, measured_yaw: float) -> float:
    """Shortest directed yaw delta with ordinary 2-pi periodicity."""

    if not math.isfinite(reference_yaw) or not math.isfinite(measured_yaw):
        raise ValueError("yaw values must be finite")
    value = float((measured_yaw - reference_yaw + math.pi) % (2.0 * math.pi) - math.pi)
    return math.pi if np.isclose(value, -math.pi) else value


def validate_correction(
    translation_m,
    yaw_delta_rad: float,
    config: WristRefinementConfig,
    *,
    purpose: RefinementPurpose = RefinementPurpose.GRASP,
) -> None:
    translation = np.asarray(translation_m, dtype=float)
    if translation.shape != (3,) or not np.all(np.isfinite(translation)):
        raise GroundingError(
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            "local translation must contain three finite values",
        )
    if not math.isfinite(float(yaw_delta_rad)):
        raise GroundingError(
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            "local yaw correction must be finite",
        )
    tolerance = 1e-12
    resolved_purpose = RefinementPurpose(purpose)
    limit = config.translation_limit(resolved_purpose)
    translation_norm = float(np.linalg.norm(translation))
    max_yaw = math.radians(config.max_yaw_delta_deg)
    diagnostics = {
        "purpose": resolved_purpose.value,
        "translation_m": translation.tolist(),
        "translation_norm_m": translation_norm,
        "translation_limit_m": float(limit),
        "yaw_delta_deg": math.degrees(float(yaw_delta_rad)),
        "yaw_limit_deg": float(config.max_yaw_delta_deg),
    }
    if translation_norm > limit + tolerance:
        raise GroundingError(
            FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
            "local translation exceeds the configured bound",
            diagnostics=diagnostics,
        )
    if abs(float(yaw_delta_rad)) > max_yaw + tolerance:
        raise GroundingError(
            FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
            "local yaw exceeds the configured bound",
            diagnostics=diagnostics,
        )


def _target_support_points(track: TargetTrack) -> np.ndarray:
    center = np.asarray(track.grounding.world_centroid, dtype=float)
    extents = np.asarray(track.grounding.extents, dtype=float)
    axes = np.asarray(track.grounding.principal_axes, dtype=float)
    if center.shape != (3,) or extents.shape != (3,) or axes.shape != (3, 3):
        raise GroundingError(
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            "locked target geometry is malformed",
        )
    nonzero_extents = extents[extents > 1e-9]
    scale_cap = (
        0.0
        if len(nonzero_extents) == 0
        else 0.25 * float(np.min(nonzero_extents))
    )
    uncertainty_padding = min(
        float(track.grounding.uncertainty_m),
        0.020,
        scale_cap,
    )
    half = 0.5 * np.maximum(extents, 0.0) + uncertainty_padding
    corners = [center + np.asarray(signs, dtype=float) * half @ axes for signs in product((-1, 1), repeat=3)]
    return np.vstack((center, np.asarray(corners)))


def _target_vertical_bounds(
    track: TargetTrack,
    *,
    margin_m: float,
) -> tuple[float, float]:
    """Return the locked oriented box's world-z interval.

    RGB-D geometry stores PCA axes as rows.  Projecting every oriented half
    extent onto world z preserves tall handles and tilted parts that are not
    represented by the small centroid-to-top-surface interval.
    """

    center = np.asarray(track.grounding.world_centroid, dtype=float)
    top = np.asarray(track.grounding.top_surface, dtype=float)
    extents = np.maximum(np.asarray(track.grounding.extents, dtype=float), 0.0)
    axes = np.asarray(track.grounding.principal_axes, dtype=float)
    if (
        center.shape != (3,)
        or top.shape != (3,)
        or extents.shape != (3,)
        or axes.shape != (3, 3)
        or not np.all(np.isfinite(center))
        or not np.all(np.isfinite(top))
        or not np.all(np.isfinite(extents))
        or not np.all(np.isfinite(axes))
        or not math.isfinite(float(margin_m))
        or margin_m < 0.0
    ):
        raise GroundingError(
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            "locked target geometry is malformed",
        )
    half_world_z = 0.5 * float(np.dot(np.abs(axes[:, 2]), extents))
    lower = min(float(center[2] - half_world_z), float(top[2])) - margin_m
    upper = max(float(center[2] + half_world_z), float(top[2])) + margin_m
    return lower, upper


def _destination_proxy(destination: GroundedDestination) -> TargetTrack:
    vertical_extent = 0.01
    if destination.role is TargetRole.PART:
        raw_vertical_extent = destination.diagnostics.get("vertical_extent_m", 0.01)
        try:
            candidate_vertical_extent = float(raw_vertical_extent)
        except (TypeError, ValueError):
            candidate_vertical_extent = 0.01
        if np.isfinite(candidate_vertical_extent) and candidate_vertical_extent > 0.0:
            vertical_extent = candidate_vertical_extent
    extents = np.r_[np.asarray(destination.extents_m, dtype=float), vertical_extent]
    axes = np.vstack((destination.tangent_axes, destination.normal))
    query = str(destination.diagnostics.get("query") or "visible destination")
    grounded = GroundedTarget(
        query=query,
        source_camera=destination.source_camera,
        mask_bbox_xyxy=(0, 0, 0, 0),
        world_centroid=destination.center_m,
        top_surface=destination.center_m,
        extents=extents,
        principal_axes=axes,
        confidence=float(destination.diagnostics.get("confidence", 1.0)),
        uncertainty_m=destination.uncertainty_m,
        point_count=max(1, int(destination.diagnostics.get("point_count", 1))),
    )
    return TargetTrack(
        track_id="precontact-destination",
        semantic_target=SemanticTarget(query),
        grounding=grounded,
        source_observation_id="precontact",
        source_observation_version=0,
        state=TrackState.ACQUIRED,
    )


def _components(mask: np.ndarray) -> list[np.ndarray]:
    visited = np.zeros(mask.shape, dtype=bool)
    height, width = mask.shape
    components: list[np.ndarray] = []
    for start_row, start_col in zip(*np.nonzero(mask)):
        if visited[start_row, start_col]:
            continue
        queue = deque([(int(start_row), int(start_col))])
        visited[start_row, start_col] = True
        pixels = []
        while queue:
            row, col = queue.popleft()
            pixels.append((row, col))
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = row + dr, col + dc
                if (
                    0 <= nr < height
                    and 0 <= nc < width
                    and mask[nr, nc]
                    and not visited[nr, nc]
                ):
                    visited[nr, nc] = True
                    queue.append((nr, nc))
        components.append(np.asarray(pixels, dtype=int))
    return components


def _axis_yaw(target: GroundedTarget) -> float | None:
    extents = np.asarray(target.extents, dtype=float)
    planar = np.sort(np.abs(extents[:2]))
    if planar[1] <= 1e-9 or planar[1] / max(planar[0], 1e-9) < 1.2:
        return None
    axis = np.asarray(target.principal_axes, dtype=float)[0]
    if np.linalg.norm(axis[:2]) <= 1e-9:
        return None
    return math.atan2(float(axis[1]), float(axis[0]))


class WristRGBDRefiner:
    def __init__(
        self,
        backend: LocalMaskBackend,
        config: WristRefinementConfig | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or WristRefinementConfig()

    @staticmethod
    def _retain_transport_locked_destination(
        destination: GroundedDestination,
        track: TargetTrack,
        active_wrist: str | None,
        local_exc: GroundingError,
        fallback_exc: GroundingError | None = None,
    ) -> WristRefinement:
        retained_destination = GroundedDestination(
            role=destination.role,
            center_m=destination.center_m,
            normal=destination.normal,
            tangent_axes=destination.tangent_axes,
            extents_m=destination.extents_m,
            footprint_bounds_xy_m=destination.footprint_bounds_xy_m,
            support_bounds_xy_m=destination.support_bounds_xy_m,
            source_camera=destination.source_camera,
            uncertainty_m=destination.uncertainty_m,
            diagnostics={
                **destination.diagnostics,
                "refinement_purpose": RefinementPurpose.PLACE.value,
                "transport_locked_destination_used": True,
            },
        )
        diagnostics = {
            "transport_locked_destination_used": True,
            "local_camera": active_wrist,
            "local_failure_code": local_exc.code.value,
            "local_failure_message": str(local_exc),
        }
        if fallback_exc is None:
            diagnostics["source_camera_fallback_unavailable"] = True
        else:
            diagnostics.update(
                {
                    "source_camera_fallback_failure_code": fallback_exc.code.value,
                    "source_camera_fallback_message": str(fallback_exc),
                }
            )
        return WristRefinement(
            grounded_target=track.grounding,
            camera=destination.source_camera,
            roi_bbox_xyxy=track.grounding.mask_bbox_xyxy,
            translation_m=np.zeros(3, dtype=float),
            yaw_delta_rad=0.0,
            diagnostics=diagnostics,
            purpose=RefinementPurpose.PLACE,
            grounded_destination=retained_destination,
        )

    def alignment(
        self,
        observation: Observation,
        track: TargetTrack | GroundedDestination,
        arm: ArmName,
    ) -> WristViewAlignment | None:
        destination_alignment = isinstance(track, GroundedDestination)
        if destination_alignment:
            track = _destination_proxy(track)
        if arm not in (ArmName.LEFT, ArmName.RIGHT):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                "wrist alignment requires one concrete arm",
            )
        camera = f"{arm.value}_wrist"
        calibration = observation.camera.get(camera)
        if not isinstance(calibration, dict) or not {
            "intrinsics",
            "extrinsics",
        }.issubset(calibration):
            raise GroundingError(
                FailureCode.MISSING_CALIBRATION,
                f"{camera} intrinsics/extrinsics are unavailable",
            )
        intrinsics = np.asarray(calibration["intrinsics"], dtype=float)
        convention = str(
            calibration.get("extrinsics_convention", "world_to_camera")
        )
        center = np.asarray(track.grounding.world_centroid, dtype=float)
        try:
            projected = project_world_points(
                center,
                intrinsics,
                calibration["extrinsics"],
                convention,
            )[0]
            camera_from_world = world_to_camera_transform(
                calibration["extrinsics"], convention
            )
            world_from_camera = camera_to_world_transform(
                calibration["extrinsics"], convention
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if not np.all(np.isfinite(projected)) or projected[2] <= 1e-6:
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                "locked target is behind the wrist camera",
            )
        view = observation.views.get(camera)
        if view is None or np.asarray(view).ndim < 2:
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                f"{camera}.rgb is unavailable",
            )
        height, width = np.asarray(view).shape[:2]
        alignment_center_px = np.asarray(projected[:2], dtype=float).copy()
        use_source_bbox = False
        if (
            not destination_alignment
            and track.grounding.source_camera == camera
        ):
            x1, y1, x2, y2 = track.grounding.mask_bbox_xyxy
            margin = self.config.boundary_margin_px
            use_source_bbox = bool(
                x1 <= margin
                or y1 <= margin
                or x2 >= width - 1 - margin
                or y2 >= height - 1 - margin
            )
            if use_source_bbox:
                # A clipped source-wrist mask biases its RGB-D centroid toward the
                # visible interior, so reprojecting that centroid can falsely look
                # centered.  The public mask bounds retain the true image-space
                # evidence needed for one bounded view-alignment move.
                alignment_center_px = np.array(
                    [0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=float
                )
        if destination_alignment:
            # A support surface must remain fully visible for local geometry;
            # unlike a grasp target, it need not be offset beside the gripper.
            x_fraction = 0.5
            y_fraction = 0.5
        else:
            x_fraction = self.config.alignment_target_x_fraction
            if arm is ArmName.RIGHT:
                x_fraction = 1.0 - x_fraction
            y_fraction = self.config.alignment_target_y_fraction
        desired = np.array(
            [
                x_fraction * width,
                y_fraction * height,
            ],
            dtype=float,
        )
        if float(np.linalg.norm(alignment_center_px - desired)) <= self.config.alignment_tolerance_px:
            return None
        homogeneous = camera_from_world @ np.r_[center, 1.0]
        if not np.isfinite(homogeneous[3]) or abs(float(homogeneous[3])) <= 1e-12:
            raise GroundingError(
                FailureCode.MISSING_CALIBRATION,
                "wrist alignment homogeneous scale is invalid",
            )
        camera_point = homogeneous[:3] / homogeneous[3]
        desired_camera_xy = np.array(
            [
                (desired[0] - intrinsics[0, 2])
                * camera_point[2]
                / intrinsics[0, 0],
                (desired[1] - intrinsics[1, 2])
                * camera_point[2]
                / intrinsics[1, 1],
            ]
        )
        observed_camera_xy = np.asarray(camera_point[:2], dtype=float)
        if use_source_bbox:
            observed_camera_xy = np.array(
                [
                    (alignment_center_px[0] - intrinsics[0, 2])
                    * camera_point[2]
                    / intrinsics[0, 0],
                    (alignment_center_px[1] - intrinsics[1, 2])
                    * camera_point[2]
                    / intrinsics[1, 1],
                ],
                dtype=float,
            )
        translation_camera = np.array(
            [
                observed_camera_xy[0] - desired_camera_xy[0],
                observed_camera_xy[1] - desired_camera_xy[1],
                0.0,
            ],
            dtype=float,
        )
        translation_world = world_from_camera[:3, :3] @ translation_camera
        norm = float(np.linalg.norm(translation_world))
        if norm > self.config.max_alignment_translation_m:
            translation_world *= self.config.max_alignment_translation_m / norm
        return WristViewAlignment(
            camera=camera,
            translation_m=translation_world,
            projected_center_px=(
                float(alignment_center_px[0]),
                float(alignment_center_px[1]),
            ),
            desired_center_px=(float(desired[0]), float(desired[1])),
        )

    def refine(
        self,
        observation: Observation,
        target: TargetTrack | GroundedDestination,
        arm: ArmName,
        *,
        purpose: RefinementPurpose = RefinementPurpose.GRASP,
        directed_yaw: bool | None = None,
    ) -> WristRefinement:
        purpose = RefinementPurpose(purpose)
        try:
            return self._refine_wrist(
                observation,
                target,
                arm,
                purpose=purpose,
                directed_yaw=directed_yaw,
            )
        except GroundingError as local_exc:
            destination = target if isinstance(target, GroundedDestination) else None
            recoverable = {
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
            }
            semantic_segment = getattr(self.backend, "segment", None)
            source_camera = None if destination is None else destination.source_camera
            active_wrist = (
                f"{arm.value}_wrist"
                if arm in (ArmName.LEFT, ArmName.RIGHT)
                else None
            )
            query = (
                ""
                if destination is None
                else str(destination.diagnostics.get("query") or "").strip()
            )
            if (
                purpose is RefinementPurpose.GRASP
                or destination is None
                or local_exc.code not in recoverable
            ):
                raise

            track = _destination_proxy(destination)
            locked_for_place = bool(
                purpose is RefinementPurpose.PLACE
                and destination.diagnostics.get("locked_by_successful_transport")
                is True
            )
            if (
                locked_for_place
                and local_exc.code is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS
            ):
                raise
            if (
                not callable(semantic_segment)
                or not query
                or not source_camera
                or source_camera == active_wrist
            ):
                if locked_for_place:
                    return self._retain_transport_locked_destination(
                        destination,
                        track,
                        active_wrist,
                        local_exc,
                    )
                raise
            reference_yaw = _axis_yaw(track.grounding)
            use_directed_yaw = (
                purpose is RefinementPurpose.INSERT
                if directed_yaw is None
                else bool(directed_yaw)
            )
            try:
                semantic_grounding = ground_target(
                    observation,
                    SemanticTarget(query),
                    self.backend,
                    source_camera,
                    reference_world_m=np.asarray(destination.center_m, dtype=float),
                )
                translation = np.asarray(
                    semantic_grounding.top_surface, dtype=float
                ) - np.asarray(destination.center_m, dtype=float)
                measured_yaw = _axis_yaw(semantic_grounding)
                yaw_delta = (
                    0.0
                    if reference_yaw is None or measured_yaw is None
                    else (
                        directed_yaw_delta_rad(reference_yaw, measured_yaw)
                        if use_directed_yaw
                        else symmetric_yaw_delta_rad(reference_yaw, measured_yaw)
                    )
                )
                validate_correction(
                    translation,
                    yaw_delta,
                    self.config,
                    purpose=purpose,
                )
            except GroundingError as fallback_exc:
                if locked_for_place:
                    if (
                        fallback_exc.code
                        is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS
                    ):
                        fallback_exc.diagnostics.update(
                            {
                                "local_failure_code": local_exc.code.value,
                                "local_failure_message": str(local_exc),
                            }
                        )
                        raise fallback_exc
                    return self._retain_transport_locked_destination(
                        destination,
                        track,
                        active_wrist,
                        local_exc,
                        fallback_exc,
                    )
                local_exc.diagnostics.update(
                    {
                        "source_camera_fallback_failure_code": fallback_exc.code.value,
                        "source_camera_fallback_message": str(fallback_exc),
                        "source_camera_fallback_diagnostics": fallback_exc.diagnostics,
                    }
                )
                raise local_exc

            refined_destination = GroundedDestination(
                role=destination.role,
                center_m=destination.center_m + translation,
                normal=destination.normal,
                tangent_axes=destination.tangent_axes,
                extents_m=destination.extents_m,
                footprint_bounds_xy_m=(
                    destination.footprint_bounds_xy_m + translation[:2]
                ),
                support_bounds_xy_m=destination.support_bounds_xy_m,
                source_camera=semantic_grounding.source_camera,
                uncertainty_m=semantic_grounding.uncertainty_m,
                diagnostics={
                    **destination.diagnostics,
                    "refinement_purpose": purpose.value,
                    "source_camera_fallback_used": True,
                },
            )
            return WristRefinement(
                grounded_target=semantic_grounding,
                camera=semantic_grounding.source_camera,
                roi_bbox_xyxy=semantic_grounding.mask_bbox_xyxy,
                translation_m=translation,
                yaw_delta_rad=yaw_delta,
                diagnostics={
                    "source_camera_fallback_used": True,
                    "local_camera": active_wrist,
                    "local_failure_code": local_exc.code.value,
                    "local_failure_message": str(local_exc),
                    "translation_norm_m": float(np.linalg.norm(translation)),
                    "yaw_delta_deg": math.degrees(yaw_delta),
                },
                purpose=purpose,
                grounded_destination=refined_destination,
            )

    def _refine_wrist(
        self,
        observation: Observation,
        target: TargetTrack | GroundedDestination,
        arm: ArmName,
        *,
        purpose: RefinementPurpose = RefinementPurpose.GRASP,
        directed_yaw: bool | None = None,
    ) -> WristRefinement:
        purpose = RefinementPurpose(purpose)
        destination = target if isinstance(target, GroundedDestination) else None
        if purpose is RefinementPurpose.GRASP:
            if not isinstance(target, TargetTrack):
                raise GroundingError(
                    FailureCode.INVALID_REQUEST,
                    "grasp refinement requires a locked TargetTrack",
                )
            track = target
        else:
            if destination is None:
                raise GroundingError(
                    FailureCode.INVALID_REQUEST,
                    f"{purpose.value} refinement requires a GroundedDestination",
                )
            track = _destination_proxy(destination)
        if arm not in (ArmName.LEFT, ArmName.RIGHT):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                "wrist refinement requires one concrete arm",
            )
        camera = f"{arm.value}_wrist"
        if camera not in observation.views:
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                f"{camera}.rgb is unavailable",
            )
        if camera not in observation.depth:
            raise GroundingError(
                FailureCode.MISSING_DEPTH,
                f"{camera}.depth is unavailable",
            )
        calibration = observation.camera.get(camera)
        if not isinstance(calibration, dict) or not {
            "intrinsics",
            "extrinsics",
        }.issubset(calibration):
            raise GroundingError(
                FailureCode.MISSING_CALIBRATION,
                f"{camera} intrinsics/extrinsics are unavailable",
            )

        rgb = np.asarray(observation.views[camera])
        depth = np.asarray(observation.depth[camera])
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                f"{camera}.rgb has invalid shape",
            )
        if depth.shape[:2] != rgb.shape[:2]:
            raise GroundingError(
                FailureCode.MISSING_DEPTH,
                f"{camera}.depth shape does not match RGB",
            )
        convention = str(
            calibration.get("extrinsics_convention", "world_to_camera")
        )
        try:
            support = _target_support_points(track)
            projected = project_world_points(
                support,
                calibration["intrinsics"],
                calibration["extrinsics"],
                convention,
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if np.any(~np.isfinite(projected)) or np.any(projected[:, 2] <= 1e-6):
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                "locked target is behind or crosses the wrist camera plane",
            )
        height, width = rgb.shape[:2]
        col_min, row_min = np.min(projected[:, :2], axis=0)
        col_max, row_max = np.max(projected[:, :2], axis=0)
        if col_max < 0 or row_max < 0 or col_min >= width or row_min >= height:
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                "locked target projects outside the wrist image",
            )
        pad = self.config.roi_padding_px
        x1 = max(0, int(math.floor(col_min)) - pad)
        y1 = max(0, int(math.floor(row_min)) - pad)
        x2 = min(width - 1, int(math.ceil(col_max)) + pad)
        y2 = min(height - 1, int(math.ceil(row_max)) + pad)

        def cap_axis(
            start: int,
            end: int,
            center: float,
            image_size: int,
        ) -> tuple[int, int]:
            fraction = (
                self.config.max_roi_fraction
                if purpose is RefinementPurpose.GRASP
                else self.config.max_precontact_roi_fraction
            )
            max_span = max(3, int(math.floor(image_size * fraction)))
            if end - start + 1 <= max_span:
                return start, end
            bounded_start = int(math.floor(center - (max_span - 1) / 2.0))
            bounded_start = min(max(bounded_start, 0), image_size - max_span)
            return bounded_start, bounded_start + max_span - 1

        x1, x2 = cap_axis(x1, x2, float(projected[0, 0]), width)
        y1, y2 = cap_axis(y1, y2, float(projected[0, 1]), height)
        roi = (x1, y1, x2, y2)
        projected_center = projected[0, :2]
        if not (x1 <= projected_center[0] <= x2 and y1 <= projected_center[1] <= y2):
            raise GroundingError(
                FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
                "locked target center is outside the wrist ROI",
                diagnostics={
                    "camera": camera,
                    "projected_center_px": projected_center.tolist(),
                    "projected_support_px_depth": projected.tolist(),
                    "roi_bbox_xyxy": list(roi),
                    "image_size": [int(width), int(height)],
                },
            )

        box = np.asarray(roi, dtype=float)
        point_segmenter = getattr(self.backend, "segment_box_point", None)
        if callable(point_segmenter):
            proposal = point_segmenter(rgb, box, projected_center)
        else:
            proposal = self.backend.segment_box(rgb, box)
        mask = np.asarray(proposal.mask, dtype=bool)
        if mask.shape != (height, width) or not np.any(mask):
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local segmentation is empty or has the wrong shape",
            )
        allowed = np.zeros_like(mask)
        allowed[y1 : y2 + 1, x1 : x2 + 1] = True
        sam_escaped_pixels = int(np.count_nonzero(mask & ~allowed))
        # SAM is a proposal generator: its logits may extend beyond a prompt box.
        # Metric refinement is still strictly local because only the projected ROI
        # is admitted and the final geometry-gated component must not touch it.
        mask &= allowed
        if not np.any(mask):
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local segmentation has no pixels inside the projected ROI",
            )
        components = _components(mask)
        if not components:
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local segmentation contains no component",
            )

        def distance(component: np.ndarray) -> float:
            rows = component[:, 0].astype(float)
            cols = component[:, 1].astype(float)
            return float(
                np.min(
                    (cols - projected_center[0]) ** 2
                    + (rows - projected_center[1]) ** 2
                )
            )

        sam_component = min(components, key=distance)
        sam_mask = np.zeros_like(mask)
        sam_mask[sam_component[:, 0], sam_component[:, 1]] = True
        depth_scale_m = float(calibration.get("depth_scale_m", 0.001))
        depth_m = np.asarray(depth, dtype=float) * depth_scale_m
        valid_depth = (
            sam_mask
            & np.isfinite(depth_m)
            & (depth_m > 0.0)
            & (depth_m <= 10.0)
        )
        valid_rows, valid_cols = np.nonzero(valid_depth)
        try:
            candidate_points = lift_depth_to_world(
                depth,
                calibration["intrinsics"],
                calibration["extrinsics"],
                mask=valid_depth,
                depth_scale_m=depth_scale_m,
                extrinsics_convention=convention,
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if len(candidate_points) != len(valid_rows):
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local metric gate could not preserve pixel correspondence",
            )
        target_center = np.asarray(track.grounding.world_centroid, dtype=float)
        target_radius = (
            0.5 * float(np.max(np.asarray(track.grounding.extents, dtype=float)))
            + self.config.max_translation_m
        )
        gate_margin = self.config.metric_gate_margin_m
        gate_lower_z, gate_upper_z = _target_vertical_bounds(
            track,
            margin_m=gate_margin,
        )
        metric_keep = (
            np.linalg.norm(candidate_points[:, :2] - target_center[:2], axis=1)
            <= target_radius
        ) & (
            candidate_points[:, 2] >= gate_lower_z
        ) & (
            candidate_points[:, 2] <= gate_upper_z
        )
        metric_mask = np.zeros_like(mask)
        metric_mask[valid_rows[metric_keep], valid_cols[metric_keep]] = True
        metric_components = _components(metric_mask)
        metric_roi_fallback_used = False
        fallback_support_pixels = max(25, 8 * self.config.min_depth_points)
        if not metric_components and len(sam_component) >= fallback_support_pixels:
            # SAM can select a touching support instead of the already-confirmed
            # object.  Fall back to geometry only inside the same projected ROI;
            # identity remains guarded by the appearance confirmation upstream.
            roi_valid_depth = (
                allowed
                & np.isfinite(depth_m)
                & (depth_m > 0.0)
                & (depth_m <= 10.0)
            )
            fallback_rows, fallback_cols = np.nonzero(roi_valid_depth)
            try:
                fallback_points = lift_depth_to_world(
                    depth,
                    calibration["intrinsics"],
                    calibration["extrinsics"],
                    mask=roi_valid_depth,
                    depth_scale_m=depth_scale_m,
                    extrinsics_convention=convention,
                )
            except ValueError as exc:
                raise GroundingError(
                    FailureCode.MISSING_CALIBRATION, str(exc)
                ) from exc
            fallback_keep = (
                np.linalg.norm(
                    fallback_points[:, :2] - target_center[:2], axis=1
                )
                <= target_radius
            ) & (
                fallback_points[:, 2] >= gate_lower_z
            ) & (
                fallback_points[:, 2] <= gate_upper_z
            )
            metric_mask[fallback_rows[fallback_keep], fallback_cols[fallback_keep]] = True
            metric_components = _components(metric_mask)
            metric_roi_fallback_used = bool(metric_components)
        if not metric_components:
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local segmentation contains no pixels consistent with locked geometry",
                diagnostics={
                    "camera": camera,
                    "roi_bbox_xyxy": list(roi),
                    "projected_center_px": projected_center.tolist(),
                    "sam_component_pixels": int(len(sam_component)),
                    "metric_gated_pixels": 0,
                    "metric_gate_world_z_m": [gate_lower_z, gate_upper_z],
                    "candidate_world_bounds_m": (
                        None
                        if len(candidate_points) == 0
                        else [
                            np.min(candidate_points, axis=0).tolist(),
                            np.max(candidate_points, axis=0).tolist(),
                        ]
                    ),
                },
            )
        selected = min(metric_components, key=distance)
        rows, cols = selected[:, 0], selected[:, 1]
        margin = self.config.boundary_margin_px
        center_col = int(np.clip(round(projected_center[0]), 0, width - 1))
        center_row = int(np.clip(round(projected_center[1]), 0, height - 1))
        center_depth_m = float(depth[center_row, center_col]) * depth_scale_m
        touches_boundary = bool(
            np.min(cols) <= x1 + margin
            or np.max(cols) >= x2 - margin
            or np.min(rows) <= y1 + margin
            or np.max(rows) >= y2 - margin
        )
        expected_target_clipped = bool(
            np.min(projected[:, 0]) <= x1 + margin
            or np.max(projected[:, 0]) >= x2 - margin
            or np.min(projected[:, 1]) <= y1 + margin
            or np.max(projected[:, 1]) >= y2 - margin
        )
        selected_contains_center = bool(
            np.any((rows == center_row) & (cols == center_col))
        )
        projected_depth_interval = (
            float(np.min(projected[:, 2])) - gate_margin,
            float(np.max(projected[:, 2])) + gate_margin,
        )
        center_depth_consistent = bool(
            np.isfinite(center_depth_m)
            and projected_depth_interval[0]
            <= center_depth_m
            <= projected_depth_interval[1]
        )
        allow_expected_target_clip = bool(
            expected_target_clipped
            and selected_contains_center
            and center_depth_consistent
        )
        if touches_boundary and not allow_expected_target_clip:
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local component touches the projection ROI boundary",
                diagnostics={
                    "camera": camera,
                    "roi_bbox_xyxy": list(roi),
                    "projected_center_px": projected_center.tolist(),
                    "projected_center_depth_m": float(projected[0, 2]),
                    "observed_center_depth_m": center_depth_m,
                    "projected_depth_interval_m": list(projected_depth_interval),
                    "projected_support_px_depth": projected.tolist(),
                    "selected_mask_bbox_xyxy": [
                        int(np.min(cols)),
                        int(np.min(rows)),
                        int(np.max(cols)),
                        int(np.max(rows)),
                    ],
                    "selected_mask_pixels_rc": selected.tolist(),
                },
            )
        selected_mask = np.zeros_like(mask)
        selected_mask[rows, cols] = True
        try:
            points = lift_depth_to_world(
                depth,
                calibration["intrinsics"],
                calibration["extrinsics"],
                mask=selected_mask,
                depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
                extrinsics_convention=convention,
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if len(points) < self.config.min_depth_points:
            raise GroundingError(
                FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                "local component lacks enough valid depth",
                diagnostics={
                    "camera": camera,
                    "roi_bbox_xyxy": list(roi),
                    "selected_component_pixels": int(len(selected)),
                    "valid_world_points": int(len(points)),
                    "minimum_depth_points": int(self.config.min_depth_points),
                    "metric_gate_world_z_m": [gate_lower_z, gate_upper_z],
                },
            )
        geometry = estimate_geometry(points)
        if destination is None:
            translation = geometry.centroid - np.asarray(
                track.grounding.world_centroid, dtype=float
            )
        else:
            # Destination centers are contact anchors (the visible top/support
            # surface), not object centroids.  A low wrist view can move the
            # visible centroid by an entire part height while the contact
            # surface itself remains unchanged.
            translation = geometry.top_surface - np.asarray(
                destination.center_m, dtype=float
            )
        reference_yaw = _axis_yaw(track.grounding)
        measured_target = GroundedTarget(
            query=track.semantic_target.query,
            source_camera=camera,
            mask_bbox_xyxy=(
                int(np.min(cols)),
                int(np.min(rows)),
                int(np.max(cols)),
                int(np.max(rows)),
            ),
            world_centroid=geometry.centroid,
            top_surface=geometry.top_surface,
            extents=geometry.extents,
            principal_axes=geometry.principal_axes,
            confidence=float(proposal.confidence),
            uncertainty_m=geometry.uncertainty_m,
            point_count=geometry.point_count,
            mask_area_px=int(len(selected)),
            raw_point_count=int(len(points)),
        )
        measured_yaw = _axis_yaw(measured_target)
        use_directed_yaw = (
            purpose is RefinementPurpose.INSERT
            if directed_yaw is None
            else bool(directed_yaw)
        )
        yaw_delta = (
            0.0
            if reference_yaw is None or measured_yaw is None
            else (
                directed_yaw_delta_rad(reference_yaw, measured_yaw)
                if use_directed_yaw
                else symmetric_yaw_delta_rad(reference_yaw, measured_yaw)
            )
        )
        try:
            validate_correction(
                translation,
                yaw_delta,
                self.config,
                purpose=purpose,
            )
        except GroundingError as exc:
            exc.diagnostics.update(
                {
                    "camera": camera,
                    "roi_bbox_xyxy": list(roi),
                    "projected_center_px": projected_center.tolist(),
                    "selected_mask_bbox_xyxy": [
                        int(np.min(cols)),
                        int(np.min(rows)),
                        int(np.max(cols)),
                        int(np.max(rows)),
                    ],
                    "measured_centroid_m": geometry.centroid.tolist(),
                    "measured_contact_surface_m": geometry.top_surface.tolist(),
                    "reference_contact_surface_m": (
                        np.asarray(destination.center_m, dtype=float).tolist()
                        if destination is not None
                        else np.asarray(
                            track.grounding.world_centroid, dtype=float
                        ).tolist()
                    ),
                    "candidate_world_bounds_m": [
                        np.min(points, axis=0).tolist(),
                        np.max(points, axis=0).tolist(),
                    ],
                }
            )
            semantic_segment = getattr(self.backend, "segment", None)
            if destination is None or not callable(semantic_segment):
                raise
            query = str(destination.diagnostics.get("query") or "").strip()
            if not query:
                raise
            try:
                semantic_grounding = ground_target(
                    observation,
                    SemanticTarget(query),
                    self.backend,
                    camera,
                    reference_world_m=np.asarray(destination.center_m, dtype=float),
                )
                semantic_translation = np.asarray(
                    semantic_grounding.top_surface, dtype=float
                ) - np.asarray(destination.center_m, dtype=float)
                semantic_yaw = _axis_yaw(semantic_grounding)
                semantic_yaw_delta = (
                    0.0
                    if reference_yaw is None or semantic_yaw is None
                    else (
                        directed_yaw_delta_rad(reference_yaw, semantic_yaw)
                        if use_directed_yaw
                        else symmetric_yaw_delta_rad(reference_yaw, semantic_yaw)
                    )
                )
                validate_correction(
                    semantic_translation,
                    semantic_yaw_delta,
                    self.config,
                    purpose=purpose,
                )
            except GroundingError as fallback_exc:
                exc.diagnostics.update(
                    {
                        "semantic_fallback_failure_code": fallback_exc.code.value,
                        "semantic_fallback_message": str(fallback_exc),
                        "semantic_fallback_diagnostics": fallback_exc.diagnostics,
                    }
                )
                raise exc

            semantic_destination = GroundedDestination(
                role=destination.role,
                center_m=destination.center_m + semantic_translation,
                normal=destination.normal,
                tangent_axes=destination.tangent_axes,
                extents_m=destination.extents_m,
                footprint_bounds_xy_m=(
                    destination.footprint_bounds_xy_m + semantic_translation[:2]
                ),
                support_bounds_xy_m=destination.support_bounds_xy_m,
                source_camera=camera,
                uncertainty_m=semantic_grounding.uncertainty_m,
                diagnostics={
                    **destination.diagnostics,
                    "refinement_purpose": purpose.value,
                    "semantic_fallback_used": True,
                },
            )
            return WristRefinement(
                grounded_target=semantic_grounding,
                camera=camera,
                roi_bbox_xyxy=semantic_grounding.mask_bbox_xyxy,
                translation_m=semantic_translation,
                yaw_delta_rad=semantic_yaw_delta,
                diagnostics={
                    "projected_center_px": projected_center.tolist(),
                    "selected_component_pixels": semantic_grounding.point_count,
                    "semantic_fallback_used": True,
                    "local_failure_code": exc.code.value,
                    "local_selected_mask_bbox_xyxy": exc.diagnostics[
                        "selected_mask_bbox_xyxy"
                    ],
                    "translation_norm_m": float(
                        np.linalg.norm(semantic_translation)
                    ),
                    "yaw_delta_deg": math.degrees(semantic_yaw_delta),
                },
                purpose=purpose,
                grounded_destination=semantic_destination,
            )
        refined_destination = None
        if destination is not None:
            refined_destination = GroundedDestination(
                role=destination.role,
                center_m=destination.center_m + translation,
                normal=destination.normal,
                tangent_axes=destination.tangent_axes,
                extents_m=destination.extents_m,
                footprint_bounds_xy_m=(
                    destination.footprint_bounds_xy_m + translation[:2]
                ),
                support_bounds_xy_m=destination.support_bounds_xy_m,
                source_camera=camera,
                uncertainty_m=geometry.uncertainty_m,
                diagnostics={
                    **destination.diagnostics,
                    "refinement_purpose": purpose.value,
                },
            )
        return WristRefinement(
            grounded_target=measured_target,
            camera=camera,
            roi_bbox_xyxy=roi,
            translation_m=translation,
            yaw_delta_rad=yaw_delta,
            diagnostics={
                "projected_center_px": projected_center.tolist(),
                "selected_component_pixels": int(len(selected)),
                "sam_component_pixels": int(len(sam_component)),
                "sam_escaped_pixels": sam_escaped_pixels,
                "metric_gated_pixels": int(np.count_nonzero(metric_mask)),
                "metric_gate_world_z_m": [gate_lower_z, gate_upper_z],
                "projected_depth_interval_m": list(projected_depth_interval),
                "metric_roi_fallback_used": metric_roi_fallback_used,
                "expected_target_clipped_by_roi": expected_target_clipped,
                "expected_surface_clipped_by_roi": bool(
                    expected_target_clipped
                    and purpose is RefinementPurpose.PLACE
                    and destination is not None
                    and destination.role.value == "surface"
                ),
                "selected_mask_pixels_rc": selected.tolist(),
                "translation_norm_m": float(np.linalg.norm(translation)),
                "yaw_delta_deg": math.degrees(yaw_delta),
            },
            purpose=purpose,
            grounded_destination=refined_destination,
        )


__all__ = [
    "LocalMaskBackend",
    "RefinementPurpose",
    "WristRGBDRefiner",
    "WristRefinement",
    "WristRefinementConfig",
    "WristViewAlignment",
    "directed_yaw_delta_rad",
    "project_world_points",
    "symmetric_yaw_delta_rad",
    "validate_correction",
]
