"""Compose semantic masks with public RGB-D into world-frame targets."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Protocol

import numpy as np

from ..core.skill import FailureCode, SemanticTarget
from ..core.types import Observation
from .rgbd import estimate_geometry, lift_depth_to_world, project_world_to_pixel


@dataclass(frozen=True)
class MaskProposal:
    mask: np.ndarray
    confidence: float
    label: str = ""


class GroundingBackend(Protocol):
    def segment(self, query: str, rgb: np.ndarray) -> list[MaskProposal]: ...


class PointGroundingBackend(Protocol):
    """Segment the object under one caller-supplied pixel; no text detector."""

    def segment_point(self, rgb: np.ndarray, point_rc: tuple[int, int]) -> MaskProposal: ...


# A segment wider than this on both axes whose points nearly all lie within
# this height of its own plane is support surface, not an object.  Mats
# (8 cm, a few millimetres) stay objects; a table does not, even when depth
# noise or a neighbouring object leaks a few off-plane pixels into its mask.
SUPPORT_SURFACE_MIN_FOOTPRINT_M = 0.15
SUPPORT_SURFACE_PLANE_BAND_M = 0.012
SUPPORT_SURFACE_MAX_OFF_PLANE_FRACTION = 0.10


def _is_support_surface(points: np.ndarray) -> bool:
    point_array = np.asarray(points, dtype=float)
    point_array = point_array[np.all(np.isfinite(point_array), axis=1)]
    if len(point_array) < 20:
        return False
    footprint = np.ptp(point_array[:, :2], axis=0)
    if np.any(footprint < SUPPORT_SURFACE_MIN_FOOTPRINT_M):
        return False
    z = point_array[:, 2]
    plane_z = float(np.median(z[z <= np.quantile(z, 0.50)]))
    off_plane = np.abs(z - plane_z) > SUPPORT_SURFACE_PLANE_BAND_M
    return float(np.mean(off_plane)) < SUPPORT_SURFACE_MAX_OFF_PLANE_FRACTION


# A segment whose lowest point floats this far above the table around it is a
# part on top of an object (a lid's handle); the object is the smallest larger
# candidate that reaches down to within RESTING_BOTTOM_M of the table and is no
# wider than RESTING_MAX_WIDTH_M.
FLOATING_PART_M = 0.02
RESTING_BOTTOM_M = 0.025
RESTING_MAX_WIDTH_M = 0.25
SUPPORT_RING_PX = 6
PROTRUSION_BAND_M = 0.006
OUTLINE_AXIS_MIN_RATIO = 1.1
# Finger zones beside a grasped object, and the widest object a grasp spans.
FINGER_GAP_M = 0.008
FINGER_THICKNESS_M = 0.015
FINGER_WIDTH_M = 0.02
MAX_GRASP_WIDTH_M = 0.07
PROTRUSION_MAX_FRACTION = 0.5
SUPPORT_RING_MIN_PX = 30
# Covariance eigenvalue ratio under which an outline counts as square.
SQUARE_OUTLINE_VARIANCE_RATIO = 1.5
# A point mask with no heading may be one part of an object whose whole a
# larger SAM2 hypothesis covers (see _whole_with_heading).
WHOLE_OBJECT_MAX_AREA_RATIO = 2.5
WHOLE_OBJECT_MAX_SIDE_M = 0.15
WHOLE_OBJECT_TOP_BAND_M = 0.01


def _lift(obs: Observation, camera: str, calibration: dict[str, Any], mask: np.ndarray) -> np.ndarray:
    points = lift_depth_to_world(
        obs.depth[camera],
        calibration["intrinsics"],
        calibration["extrinsics"],
        mask=mask,
        depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
        extrinsics_convention=str(calibration.get("extrinsics_convention", "world_to_camera")),
    )
    points = np.asarray(points, dtype=float)
    return points[np.all(np.isfinite(points), axis=1)] if len(points) else points


def _local_support_z(obs, camera, calibration, mask: np.ndarray) -> float | None:
    rows, cols = mask.shape
    ys, xs = np.nonzero(mask)
    y1, y2, x1, x2 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    ring = np.zeros_like(mask)
    # A handle's own small box is ringed by the lid top; widen the ring until it
    # reaches past an object of a few times the segment's size onto the table.
    m = max(SUPPORT_RING_PX, int(1.5 * max(y2 - y1, x2 - x1)), SUPPORT_RING_MIN_PX)
    ring[max(0, y1 - m) : min(rows, y2 + m + 1), max(0, x1 - m) : min(cols, x2 + m + 1)] = True
    ring[max(0, y1 - 1) : min(rows, y2 + 2), max(0, x1 - 1) : min(cols, x2 + 2)] = False
    if not np.any(ring):
        return None
    try:
        points = _lift(obs, camera, calibration, ring)
    except (KeyError, ValueError):
        return None
    if len(points) == 0:
        return None
    # The ring may cross the object's own body; the table is its low mode.
    return float(np.quantile(points[:, 2], 0.1))


def _top_protrusion(points: np.ndarray, extents: np.ndarray):
    """A handle standing on an object's top: its xy and axes, or None.

    The points within PROTRUSION_BAND_M of the object's highest point form the
    grasp target when they cover much less than the object's footprint; a
    plain block's top face covers the whole outline and is left alone.
    """

    points = np.asarray(points, dtype=float)
    if len(points) < 30:
        return None
    z_top = float(np.quantile(points[:, 2], 0.995))
    top = points[points[:, 2] >= z_top - PROTRUSION_BAND_M]
    if len(top) < 8:
        return None
    body = float(np.max(np.abs(extents[:2])))
    spread = float(np.max(np.ptp(top[:, :2], axis=0)))
    if body <= 0.0 or spread > PROTRUSION_MAX_FRACTION * body:
        return None
    # the protrusion must actually stand above the rest of the top face
    below = points[(points[:, 2] < z_top - PROTRUSION_BAND_M) & (points[:, 2] >= z_top - 3 * PROTRUSION_BAND_M - 0.01)]
    if len(below) < len(top):
        return None
    return np.mean(top[:, :2], axis=0), _planar_axes(top)


def _closing_axes_with_clear_fingers(obs, camera, calibration, geometry):
    """Swap the grasp axes when the fingers' default path is blocked.

    The fingers close across the object's minor axis.  If something as tall
    as the object's upper half stands where a finger would come down on that
    axis (a battery seated next to another), but the major axis is clear,
    return axes that close across the major axis instead.  None keeps the
    default.
    """

    axes = np.asarray(geometry.principal_axes, dtype=float)
    if axes.shape != (3, 3):
        return None
    major = axes[0, :2]
    if np.linalg.norm(major) < 0.5:
        return None
    major = major / np.linalg.norm(major)
    minor = np.array([-major[1], major[0]])
    extents = np.abs(np.asarray(geometry.extents, dtype=float))
    half_major, half_minor = 0.5 * float(np.max(extents[:2])), 0.5 * float(np.min(extents[:2]))
    top_z = float(geometry.top_surface[2])
    threshold = top_z - 0.5 * float(extents[2])
    center = np.asarray(geometry.top_surface, dtype=float)[:2]
    try:
        cloud = _lift(obs, camera, calibration, np.ones(np.asarray(obs.depth[camera]).shape[:2], dtype=bool))
    except (KeyError, ValueError):
        return None
    if len(cloud) == 0:
        return None
    near = cloud[np.linalg.norm(cloud[:, :2] - center, axis=1) < 0.12]

    def blocked(closing: np.ndarray, half_along: float, lateral: np.ndarray) -> bool:
        for sign in (-1.0, 1.0):
            zone = center + sign * closing * (half_along + FINGER_GAP_M + 0.5 * FINGER_THICKNESS_M)
            rel = near[:, :2] - zone
            inside = (np.abs(rel @ closing) <= 0.5 * FINGER_THICKNESS_M) & (np.abs(rel @ lateral) <= 0.5 * FINGER_WIDTH_M)
            if np.any(near[inside, 2] > threshold):
                return True
        return False

    if not blocked(minor, half_minor, major):
        return None
    if half_major * 2 > MAX_GRASP_WIDTH_M or blocked(major, half_major, minor):
        return None
    # fingers' length now along the minor axis: they close across the major
    return np.array([[minor[0], minor[1], 0.0], [major[0], major[1], 0.0], [0.0, 0.0, 1.0]])


def _outline_axis_yaw(points: np.ndarray) -> float | None:
    xy = np.asarray(points, dtype=float)
    xy = xy[np.all(np.isfinite(xy), axis=1)][:, :2]
    if len(xy) < 10:
        return None
    centered = xy - xy.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered / len(centered))
    order = np.argsort(values)[::-1]
    major, minor = np.sqrt(max(values[order[0]], 0.0)), np.sqrt(max(values[order[1]], 1e-12))
    if major / minor < OUTLINE_AXIS_MIN_RATIO:
        return None
    axis = vectors[:, order[0]]
    return float(np.arctan2(axis[1], axis[0]))


def _tightest_rectangle_axis(centered_xy: np.ndarray) -> np.ndarray:
    """Direction of one side of the smallest-area bounding rectangle."""

    angles = np.deg2rad(np.arange(0.0, 90.0, 0.5))
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    along = centered_xy @ directions.T
    across = centered_xy @ np.stack([-directions[:, 1], directions[:, 0]], axis=1).T
    areas = np.ptp(along, axis=0) * np.ptp(across, axis=0)
    return directions[int(np.argmin(areas))]


def _planar_axes(points: np.ndarray) -> np.ndarray | None:
    """Principal tabletop axes of a point set, major first, then vertical."""

    xy = np.asarray(points, dtype=float)[:, :2]
    if len(xy) < 5:
        return None
    centered = xy - xy.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    major = vectors[:, int(np.argmax(values))]
    if float(values.max()) <= SQUARE_OUTLINE_VARIANCE_RATIO * max(float(values.min()), 1e-12):
        # A square's covariance is round, so its eigenvectors point anywhere:
        # a lid's square knob came out 11 degrees off its faces, the fingers
        # met two of its edges and the lid swung about them.  The faces are
        # where the tightest bounding rectangle lies.
        major = _tightest_rectangle_axis(centered)
    minor = np.array([-major[1], major[0]])
    return np.array([[major[0], major[1], 0.0], [minor[0], minor[1], 0.0], [0.0, 0.0, 1.0]])


def _whole_resting_object(obs, camera, calibration, backend, rgb, point_rc, mask, points):
    """Grow a floating part (a handle) to the whole object resting under it.

    Returns ``(mask, points, proposal)`` for the replacement or None.  Only
    candidates that contain the point, reach down to the table and are no
    wider than an object are considered, smallest first.
    """

    candidates_fn = getattr(backend, "segment_point_candidates", None)
    if candidates_fn is None:
        return None
    support_z = _local_support_z(obs, camera, calibration, mask)
    if support_z is None or float(np.min(points[:, 2])) <= support_z + FLOATING_PART_M:
        return None
    row, col = point_rc
    try:
        candidates = candidates_fn(rgb, (row, col))
    except Exception:  # noqa: BLE001 -- an optional refinement must not break grounding
        return None
    options = []
    for candidate in candidates:
        candidate_mask = np.asarray(candidate.mask, dtype=bool)
        if candidate_mask.shape != mask.shape:
            continue
        if np.count_nonzero(candidate_mask) <= np.count_nonzero(mask):
            continue
        # The body's mask may leave out the handle itself; it must still wrap
        # the pointed pixel within its bounding box.
        ys, xs = np.nonzero(candidate_mask)
        if not (ys.min() <= row <= ys.max() and xs.min() <= col <= xs.max()):
            continue
        options.append((int(np.count_nonzero(candidate_mask)), candidate, candidate_mask))
    for _, candidate, candidate_mask in sorted(options, key=lambda item: item[0]):
        try:
            candidate_points = _lift(obs, camera, calibration, candidate_mask)
        except (KeyError, ValueError):
            continue
        if len(candidate_points) < 20:
            continue
        width = float(np.max(np.ptp(candidate_points[:, :2], axis=0)))
        if width > RESTING_MAX_WIDTH_M:
            continue
        if float(np.quantile(candidate_points[:, 2], 0.02)) > support_z + RESTING_BOTTOM_M:
            continue
        return candidate_mask | mask, np.concatenate([candidate_points, points]), candidate
    return None


class GroundingError(RuntimeError):
    def __init__(
        self,
        code: FailureCode,
        message: str,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.diagnostics = dict(diagnostics or {})


@dataclass(frozen=True)
class GroundedTarget:
    query: str
    source_camera: str
    mask_bbox_xyxy: tuple[int, int, int, int]
    world_centroid: np.ndarray
    top_surface: np.ndarray
    extents: np.ndarray
    principal_axes: np.ndarray
    confidence: float
    uncertainty_m: float
    point_count: int
    mask_area_px: int | None = None
    raw_point_count: int | None = None
    # Directed heading of an asymmetric outline (see ``directed_heading_rad``).
    heading_rad: float | None = None
    # Axes the fingers should follow when they differ from the geometry's
    # (a lid's handle, or a crowded object closed across its length).
    grasp_axes: np.ndarray | None = None
    # Yaw of the long axis of the outline seen from above (period pi), or
    # None for an outline without one.
    axis_yaw_rad: float | None = None
    # Mean RGB over the mask, so a later sighting can be told apart from
    # something else at the same place (a gripper finger in a wrist view).
    mean_rgb: np.ndarray | None = None


def _mean_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    image = np.asarray(rgb)
    mask = np.asarray(mask, dtype=bool)
    if image.ndim != 3 or image.shape[:2] != mask.shape or not np.any(mask):
        return None
    return image[mask][:, :3].astype(float).mean(axis=0)


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.nonzero(mask)
    if rows.size == 0:
        raise GroundingError(FailureCode.TARGET_NOT_FOUND, "segmentation mask is empty")
    return int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())


def _select_proposal(
    proposals: list[MaskProposal], target: SemanticTarget
) -> tuple[MaskProposal, tuple[int, int, int, int]]:
    valid: list[tuple[MaskProposal, tuple[int, int, int, int]]] = []
    for item in proposals:
        mask = np.asarray(item.mask, dtype=bool)
        if np.any(mask):
            valid.append((item, _bbox(mask)))
    if not valid:
        raise GroundingError(FailureCode.TARGET_NOT_FOUND, f"no mask found for {target.query!r}")

    # Open-vocabulary detectors commonly emit both a tight instance detection
    # and a looser duplicate containing its support surface.  Do this
    # confidence-aware nested NMS before applying a spatial hint: otherwise the
    # extra support pixels can move the loose box a few pixels farther toward an
    # image edge and make it win selectors such as ``bottommost``.
    nested_duplicates: set[int] = set()
    for index, candidate in enumerate(valid):
        item, candidate_bbox = candidate
        candidate_area = int(np.count_nonzero(item.mask))
        x1, y1, x2, y2 = candidate_bbox
        for other_index, other in enumerate(valid):
            if other_index == index:
                continue
            other_item, other_bbox = other
            other_area = int(np.count_nonzero(other_item.mask))
            ox1, oy1, ox2, oy2 = other_bbox
            labels_compatible = (
                not str(item.label).strip()
                or not str(other_item.label).strip()
                or str(item.label).strip().lower() == str(other_item.label).strip().lower()
            )
            if (
                labels_compatible
                and other_area <= 0.80 * candidate_area
                and float(other_item.confidence) >= float(item.confidence) + 0.05
                and x1 <= ox1 <= ox2 <= x2
                and y1 <= oy1 <= oy2 <= y2
            ):
                nested_duplicates.add(index)
                break
    if len(nested_duplicates) < len(valid):
        valid = [item for index, item in enumerate(valid) if index not in nested_duplicates]

    if len(valid) > 2:
        instance_candidates = []
        for index, candidate in enumerate(valid):
            candidate_mask, candidate_bbox = candidate[0].mask, candidate[1]
            candidate_area = int(np.count_nonzero(candidate_mask))
            contained_smaller = 0
            for other_index, other in enumerate(valid):
                if other_index == index:
                    continue
                other_area = int(np.count_nonzero(other[0].mask))
                if other_area >= 0.75 * candidate_area:
                    continue
                ox1, oy1, ox2, oy2 = other[1]
                center_x = 0.5 * (ox1 + ox2)
                center_y = 0.5 * (oy1 + oy2)
                x1, y1, x2, y2 = candidate_bbox
                if x1 <= center_x <= x2 and y1 <= center_y <= y2:
                    contained_smaller += 1
            if contained_smaller < 2:
                instance_candidates.append(candidate)
        if instance_candidates:
            valid = instance_candidates
    if len(valid) == 1:
        return valid[0]

    hint = (target.spatial_hint or "").lower()
    ordinal_words = {
        "first": 0,
        "second": 1,
        "third": 2,
        "fourth": 3,
        "fifth": 4,
        "sixth": 5,
    }
    for word, index in ordinal_words.items():
        for direction, axis, reverse in (
            ("left", 0, False),
            ("right", 0, True),
            ("top", 1, False),
            ("bottom", 1, True),
        ):
            ordinal_direction = re.search(
                rf"\b{word}\b(?:\s+[\w'-]+){{0,5}}\s+from\s+the\s+{direction}\b",
                hint,
            )
            if ordinal_direction is None:
                continue
            ordered = sorted(
                valid,
                key=lambda item: (item[1][axis] + item[1][axis + 2]) / 2.0,
                reverse=reverse,
            )
            if index < len(ordered):
                return ordered[index]
    selectors = {
        "leftmost": lambda item: (item[1][0] + item[1][2]) / 2.0,
        "rightmost": lambda item: -(item[1][0] + item[1][2]) / 2.0,
        "topmost": lambda item: (item[1][1] + item[1][3]) / 2.0,
        "bottommost": lambda item: -(item[1][1] + item[1][3]) / 2.0,
        "largest": lambda item: -int(np.count_nonzero(item[0].mask)),
    }
    view_edge_aliases = {
        "leftmost": ("left of the view", "left of the image", "left of the frame"),
        "rightmost": ("right of the view", "right of the image", "right of the frame"),
        "topmost": ("top of the view", "top of the image", "top of the frame"),
        "bottommost": (
            "bottom of the view",
            "bottom of the image",
            "bottom of the frame",
            "bottom of the head view",
            "bottom of the current head view",
        ),
    }
    for selector, aliases in view_edge_aliases.items():
        if any(alias in hint for alias in aliases):
            return min(valid, key=selectors[selector])
    for token, key in selectors.items():
        if token in hint:
            return min(valid, key=key)
    if "highest confidence" in hint:
        return max(valid, key=lambda item: float(item[0].confidence))

    # A VLM can describe an instance's coarse location without emitting pixels.
    # Region anchors are deliberately image-relative so this stays independent of
    # camera resolution and benchmark geometry.
    region_anchors = (
        (("upper-left", "top-left"), (0.25, 0.25)),
        (("upper-right", "top-right"), (0.75, 0.25)),
        (("lower-left", "bottom-left"), (0.25, 0.75)),
        (("lower-right", "bottom-right"), (0.75, 0.75)),
        (("center-left", "middle-left"), (0.25, 0.50)),
        (("center-right", "middle-right"), (0.75, 0.50)),
        (("upper-center", "top-center", "top-middle"), (0.50, 0.25)),
        (("lower-center", "bottom-center", "bottom-middle"), (0.50, 0.75)),
        (("center", "middle"), (0.50, 0.50)),
    )
    normalized_hint = hint.replace("_", " ").replace("-", " ")
    for aliases, anchor in region_anchors:
        normalized_aliases = (alias.replace("-", " ") for alias in aliases)
        if not any(alias in normalized_hint for alias in normalized_aliases):
            continue

        def region_distance(item):
            mask_height, mask_width = np.asarray(item[0].mask).shape[:2]
            x1, y1, x2, y2 = item[1]
            center_x = (x1 + x2 + 1.0) / (2.0 * max(mask_width, 1))
            center_y = (y1 + y2 + 1.0) / (2.0 * max(mask_height, 1))
            return (center_x - anchor[0]) ** 2 + (center_y - anchor[1]) ** 2

        return min(valid, key=region_distance)
    raise GroundingError(
        FailureCode.AMBIGUOUS_TARGET,
        f"{len(valid)} masks match {target.query!r}; add a semantic spatial_hint",
    )


def _ground_point(
    obs: Observation,
    target: SemanticTarget,
    backend: Any,
    camera: str,
    rgb: np.ndarray,
    depth_shape: tuple[int, ...],
    calibration: dict[str, Any],
    *,
    reference_world_m: np.ndarray | None = None,
    reference_extents_m: np.ndarray | None = None,
) -> GroundedTarget:
    """Point-prompted grounding: the model names a pixel, SAM2 names the object.

    Failure attribution follows the single-attempt protocol.  A pixel that is
    outside the image, has no depth, or does not land on a segmentable object
    is the model's mistake (``POINT_OFF_OBJECT``); a mask that exists but fails
    the geometric quality gate is the harness's (handled by the caller).

    The model's pixel is only valid for the observation it was chosen in.  When
    the caller tracks an object it has already moved (``reference_world_m``,
    the expected current world position), that position is projected into
    this camera and the projection replaces the stale pixel.  Tracking failures
    are then the harness's, never the planner's.
    """

    assert target.point is not None
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    tracking = reference_world_m is not None
    if tracking:
        reference = np.asarray(reference_world_m, dtype=float)
        if reference.shape != (3,) or not np.all(np.isfinite(reference)):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                "reference_world_m must contain three finite values",
            )
        try:
            projected_row, projected_col, depth_m = project_world_to_pixel(
                reference,
                calibration["intrinsics"],
                calibration["extrinsics"],
                extrinsics_convention=str(
                    calibration.get("extrinsics_convention", "world_to_camera")
                ),
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if (
            not np.isfinite(projected_row)
            or depth_m <= 0.0
            or not (0 <= int(round(projected_row)) < height)
            or not (0 <= int(round(projected_col)) < width)
        ):
            raise GroundingError(
                FailureCode.TARGET_NOT_FOUND,
                f"expected object position projects outside the {camera} image",
                diagnostics={"reference_world_m": reference.tolist()},
            )
        row, col = int(round(projected_row)), int(round(projected_col))
        # The projected pixel often lands on the gripper that holds the
        # object.  A box sized from the object's known extents keeps SAM2 on
        # the object instead of the arm; the result must stay object-sized.
        extents = (
            np.asarray(reference_extents_m, dtype=float).reshape(-1)
            if reference_extents_m is not None
            else np.array([0.08, 0.08, 0.08])
        )
        if extents.shape[0] < 2 or not np.all(np.isfinite(extents)):
            extents = np.array([0.08, 0.08, 0.08])
        intrinsic = np.asarray(calibration["intrinsics"], dtype=float)
        focal = float(max(abs(intrinsic[0, 0]), abs(intrinsic[1, 1]), 1e-6))
        size_px = float(max(extents[:2].max(), 0.02)) * focal / float(depth_m)
        tracking_half_px = max(4.0, 0.75 * size_px)
        tracking_limit_px = max(12.0, 3.0 * size_px)
    else:
        row, col = int(target.point[0]), int(target.point[1])
    if not (0 <= row < height and 0 <= col < width):
        raise GroundingError(
            FailureCode.INVALID_REQUEST,
            f"point [{row},{col}] is outside the {height}x{width} {camera} image",
        )
    if depth_shape != (height, width):
        raise GroundingError(
            FailureCode.INVALID_REQUEST,
            f"{camera}.depth shape {depth_shape} does not match the RGB image",
        )
    off_object = FailureCode.TARGET_NOT_FOUND if tracking else FailureCode.POINT_OFF_OBJECT
    depth_value = float(np.asarray(obs.depth[camera])[row, col])
    if not np.isfinite(depth_value) or depth_value <= 0.0:
        raise GroundingError(
            off_object,
            f"point [{row},{col}] has no valid depth",
            diagnostics={"point": [row, col], "depth": depth_value},
        )
    segment_point = getattr(backend, "segment_point", None)
    if not callable(segment_point):
        raise GroundingError(
            FailureCode.INVALID_REQUEST,
            "grounding backend does not support point-prompted segmentation",
        )
    proposal = None
    if tracking:
        # Collect every segmentation hypothesis at the projected pixel and keep
        # the object-sized one: the arm holding the object and the mat under
        # it both contain the pixel but are several times too large.
        hypotheses: list[MaskProposal] = []
        segment_box_point = getattr(backend, "segment_box_point", None)
        if callable(segment_box_point):
            box = np.array(
                [
                    max(0.0, col - tracking_half_px),
                    max(0.0, row - tracking_half_px),
                    min(width - 1.0, col + tracking_half_px),
                    min(height - 1.0, row + tracking_half_px),
                ]
            )
            hypotheses.append(segment_box_point(rgb, box, np.array([float(col), float(row)])))
        segment_candidates = getattr(backend, "segment_point_candidates", None)
        if callable(segment_candidates):
            hypotheses.extend(segment_candidates(rgb, (row, col)))
        if not hypotheses:
            hypotheses.append(segment_point(rgb, (row, col)))
        scored: list[tuple[float, MaskProposal]] = []
        for item in hypotheses:
            candidate_mask = np.asarray(item.mask, dtype=bool)
            if candidate_mask.shape != (height, width) or not candidate_mask[row, col]:
                continue
            x1, y1, x2, y2 = _bbox(candidate_mask)
            longest = float(max(x2 - x1 + 1, y2 - y1 + 1))
            if longest > tracking_limit_px:
                continue
            scored.append((abs(longest - size_px), item))
        if not scored:
            raise GroundingError(
                FailureCode.TARGET_NOT_FOUND,
                "segment at the expected position is far larger than the tracked object",
                diagnostics={"point": [row, col], "limit_px": tracking_limit_px},
            )
        proposal = min(scored, key=lambda pair: pair[0])[1]
    if proposal is None:
        proposal = segment_point(rgb, (row, col))
        first = np.asarray(proposal.mask, dtype=bool)
        segment_candidates = getattr(backend, "segment_point_candidates", None)
        if (
            first.shape == (height, width)
            and not bool(first[row, col])
            and callable(segment_candidates)
        ):
            # The preferred mask can miss the prompt pixel on a plain face (a
            # lid's top in cover_blocks); another hypothesis that contains it
            # is still the object the planner pointed at.
            containing = [
                item
                for item in segment_candidates(rgb, (row, col))
                if np.asarray(item.mask, dtype=bool).shape == (height, width)
                and bool(np.asarray(item.mask, dtype=bool)[row, col])
            ]
            if containing:
                proposal = max(containing, key=lambda item: float(item.confidence))
    mask = np.asarray(proposal.mask, dtype=bool)
    if mask.shape != (height, width):
        raise GroundingError(
            FailureCode.INVALID_REQUEST,
            f"mask shape {mask.shape} does not match the {camera} image",
        )
    if not np.any(mask) or not bool(mask[row, col]):
        raise GroundingError(
            off_object,
            f"no segment contains point [{row},{col}]",
            diagnostics={"point": [row, col], "mask_area_px": int(np.count_nonzero(mask))},
        )
    try:
        points = lift_depth_to_world(
            obs.depth[camera],
            calibration["intrinsics"],
            calibration["extrinsics"],
            mask=mask,
            depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
            extrinsics_convention=str(
                calibration.get("extrinsics_convention", "world_to_camera")
            ),
        )
    except ValueError as exc:
        raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
    floor_z = None
    handle_axes = None
    if not tracking and len(points) > 0:
        whole = _whole_resting_object(obs, camera, calibration, backend, rgb, (row, col), mask, points)
        if whole is not None:
            # The grasp closes on the handle the planner pointed at, so its
            # axes, not the body's, orient the fingers.
            handle_axes = _planar_axes(points)
            mask, points, proposal = whole
        else:
            # No candidate reaches the table, but the segment still floats: it
            # is the visible top of something resting there (a handle on a
            # lid).  Keep its outline and extend its body down to the table,
            # which is what grasp and place heights depend on.
            support_z = _local_support_z(obs, camera, calibration, mask)
            if support_z is not None and float(np.min(points[:, 2])) > support_z + FLOATING_PART_M:
                floor_z = support_z
    if len(points) == 0:
        raise GroundingError(
            off_object,
            f"segment at point [{row},{col}] contains no valid depth pixels",
            diagnostics={"point": [row, col]},
        )
    if not tracking and _is_support_surface(points):
        # A wide, flat segment is the table (or a tray floor), not an object,
        # whatever few off-plane pixels it leaks: a grasp there is the
        # planner's mistake and a place there is a free region around the
        # pixel, which the caller builds from the plane.
        raise GroundingError(
            off_object,
            f"segment at point [{row},{col}] is a flat support surface",
            diagnostics={
                "point": [row, col],
                "mask_area_px": int(np.count_nonzero(mask)),
                "raw_point_count": int(len(points)),
            },
        )
    geometry = estimate_geometry(points)
    if geometry.point_count <= 0:
        raise GroundingError(
            off_object,
            f"segment at point [{row},{col}] is only the support surface",
            diagnostics={"point": [row, col], "raw_point_count": int(len(points))},
        )
    top_xy = np.asarray(geometry.top_surface, dtype=float)[:2]
    if not tracking and handle_axes is None:
        protrusion = _top_protrusion(points, np.asarray(geometry.extents, dtype=float))
        if protrusion is not None:
            top_xy, handle_axes = protrusion
    if not tracking and handle_axes is None:
        swapped = _closing_axes_with_clear_fingers(obs, camera, calibration, geometry)
        if swapped is not None:
            handle_axes = swapped
    extents = np.asarray(geometry.extents, dtype=float).copy()
    if floor_z is not None:
        extents[2] = max(float(abs(extents[2])), float(geometry.top_surface[2]) - floor_z)
    return GroundedTarget(
        query=target.label,
        source_camera=camera,
        mask_bbox_xyxy=_bbox(mask),
        world_centroid=np.r_[
            geometry.centroid[:2],
            # the median height leans toward whichever faces the camera sees
            # most; the middle of the body is its top less half its height
            float(geometry.top_surface[2]) - 0.5 * float(abs(extents[2])),
        ],
        top_surface=np.r_[top_xy, float(geometry.top_surface[2])],
        extents=extents,
        principal_axes=geometry.principal_axes,
        grasp_axes=handle_axes,
        axis_yaw_rad=_outline_axis_yaw(points),
        confidence=float(proposal.confidence),
        uncertainty_m=geometry.uncertainty_m,
        point_count=geometry.point_count,
        heading_rad=geometry.heading_rad,
        mask_area_px=int(np.count_nonzero(mask)),
        raw_point_count=int(len(points)),
        mean_rgb=_mean_rgb(rgb, mask),
    )


class _FixedPointBackend:
    """A point backend that answers with one chosen SAM2 hypothesis."""

    def __init__(self, backend: Any, proposal: MaskProposal) -> None:
        self._backend = backend
        self._proposal = proposal

    def segment_point(self, rgb, point_rc):
        return self._proposal

    def __getattr__(self, name):
        return getattr(self._backend, name)


def _whole_with_heading(
    obs: Observation,
    target: SemanticTarget,
    backend: Any,
    camera: str,
    rgb: np.ndarray,
    depth_shape: tuple[int, ...],
    calibration: dict[str, Any],
    grounded: GroundedTarget,
) -> GroundedTarget | None:
    """A larger SAM2 hypothesis that is the whole of a part-masked object.

    SAM2 prefers the smallest of its near-equal masks, which on a T-block can
    be one bar (0.69) against the whole T (0.74); a bar has no direction, so
    a rotate to that T's origin had nothing to match.  A hypothesis up to
    WHOLE_OBJECT_MAX_AREA_RATIO times larger, as tall, still object-sized and
    with a heading, is the object the planner pointed at.  A block on a mat
    is not taken for one: the mat is many times the block's area and lower.
    """

    candidates = getattr(backend, "segment_point_candidates", None)
    area = grounded.mask_area_px
    if not callable(candidates) or not area:
        return None
    row, col = int(target.point[0]), int(target.point[1])
    for item in sorted(candidates(rgb, (row, col)), key=lambda c: -float(c.confidence)):
        mask = np.asarray(item.mask, dtype=bool)
        if mask.shape != rgb.shape[:2] or not mask[row, col]:
            continue
        ratio = float(np.count_nonzero(mask)) / float(area)
        if not 1.2 <= ratio <= WHOLE_OBJECT_MAX_AREA_RATIO:
            continue
        try:
            whole = _ground_point(
                obs,
                target,
                _FixedPointBackend(backend, item),
                camera,
                rgb,
                depth_shape,
                calibration,
            )
        except GroundingError:
            continue
        if (
            whole.heading_rad is not None
            and float(np.max(np.abs(whole.extents[:2]))) <= WHOLE_OBJECT_MAX_SIDE_M
            and abs(float(whole.top_surface[2]) - float(grounded.top_surface[2])) <= WHOLE_OBJECT_TOP_BAND_M
        ):
            return whole
    return None


def ground_target(
    obs: Observation,
    target: SemanticTarget,
    backend: GroundingBackend,
    camera: str = "head",
    *,
    reference_world_m: np.ndarray | None = None,
    reference_ambiguity_margin_m: float = 0.02,
    reference_extents_m: np.ndarray | None = None,
) -> GroundedTarget:
    """Ground one target using only RGB, depth, and calibration in `obs`.

    When tracking an already grounded object, ``reference_world_m`` selects the
    same-category proposal closest to its expected public world position.  This
    deliberately supersedes an image-region hint, which becomes stale after the
    robot moves the object.
    """

    if camera not in obs.depth:
        raise GroundingError(FailureCode.MISSING_DEPTH, f"{camera}.depth is unavailable")
    calibration = obs.camera.get(camera)
    if not isinstance(calibration, dict) or not {
        "intrinsics",
        "extrinsics",
    }.issubset(calibration):
        raise GroundingError(
            FailureCode.MISSING_CALIBRATION,
            f"{camera} intrinsics/extrinsics are unavailable",
        )
    if camera not in obs.views:
        raise GroundingError(FailureCode.TARGET_NOT_FOUND, f"{camera}.rgb is unavailable")

    rgb = np.asarray(obs.views[camera])
    depth_shape = tuple(np.asarray(obs.depth[camera]).shape[:2])
    if target.point is not None:
        grounded = _ground_point(
            obs,
            target,
            backend,
            camera,
            rgb,
            depth_shape,
            calibration,
            reference_world_m=reference_world_m,
            reference_extents_m=reference_extents_m,
        )
        if reference_world_m is None and grounded.heading_rad is None:
            whole = _whole_with_heading(
                obs, target, backend, camera, rgb, depth_shape, calibration, grounded
            )
            if whole is not None:
                return whole
        return grounded
    semantic_query = " ".join(value for value in (target.query, target.part) if value)
    proposals = list(backend.segment(semantic_query, rgb))

    def proposal_geometry(item: MaskProposal):
        mask = np.asarray(item.mask, dtype=bool)
        if mask.shape != depth_shape:
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                f"mask shape {mask.shape} does not match {camera}.depth shape {depth_shape}",
            )
        try:
            points = lift_depth_to_world(
                obs.depth[camera],
                calibration["intrinsics"],
                calibration["extrinsics"],
                mask=mask,
                depth_scale_m=float(calibration.get("depth_scale_m", 0.001)),
                extrinsics_convention=str(
                    calibration.get("extrinsics_convention", "world_to_camera")
                ),
            )
        except ValueError as exc:
            raise GroundingError(FailureCode.MISSING_CALIBRATION, str(exc)) from exc
        if len(points) == 0:
            return None
        return _bbox(mask), estimate_geometry(points), int(np.count_nonzero(mask)), len(points)

    if reference_world_m is None:
        proposal, bbox = _select_proposal(proposals, target)
        result = proposal_geometry(proposal)
        if result is None:
            raise GroundingError(
                FailureCode.TARGET_NOT_FOUND,
                f"mask for {target.query!r} contains no valid depth pixels",
            )
        bbox, geometry, mask_area_px, raw_point_count = result
    else:
        reference = np.asarray(reference_world_m, dtype=float)
        if reference.shape != (3,) or not np.all(np.isfinite(reference)):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                "reference_world_m must contain three finite values",
            )
        if (
            not np.isfinite(reference_ambiguity_margin_m)
            or reference_ambiguity_margin_m < 0.0
        ):
            raise GroundingError(
                FailureCode.INVALID_REQUEST,
                "reference_ambiguity_margin_m must be finite and non-negative",
            )
        candidates = []
        for proposal in proposals:
            mask = np.asarray(proposal.mask, dtype=bool)
            if not np.any(mask):
                continue
            result = proposal_geometry(proposal)
            if result is not None:
                candidate_bbox, candidate_geometry, candidate_mask_area, candidate_raw_count = result
                candidates.append(
                    (
                        proposal,
                        candidate_bbox,
                        candidate_geometry,
                        candidate_mask_area,
                        candidate_raw_count,
                    )
                )
        if not candidates:
            raise GroundingError(
                FailureCode.TARGET_NOT_FOUND,
                f"no valid RGB-D mask found for {target.query!r}",
            )
        ranked = sorted(
            candidates,
            key=lambda item: float(np.linalg.norm(item[2].centroid - reference)),
        )
        if len(ranked) > 1:
            nearest_distance = float(np.linalg.norm(ranked[0][2].centroid - reference))
            second_distance = float(np.linalg.norm(ranked[1][2].centroid - reference))
            if second_distance - nearest_distance < reference_ambiguity_margin_m:
                raise GroundingError(
                    FailureCode.AMBIGUOUS_TARGET,
                    "same-category tracking candidates lack a unique world-position match",
                )
        proposal, bbox, geometry, mask_area_px, raw_point_count = ranked[0]
    return GroundedTarget(
        query=target.query,
        source_camera=camera,
        mask_bbox_xyxy=bbox,
        world_centroid=geometry.centroid,
        top_surface=geometry.top_surface,
        extents=geometry.extents,
        principal_axes=geometry.principal_axes,
        confidence=float(proposal.confidence),
        uncertainty_m=geometry.uncertainty_m,
        point_count=geometry.point_count,
        heading_rad=geometry.heading_rad,
        mask_area_px=mask_area_px,
        raw_point_count=raw_point_count,
        mean_rgb=_mean_rgb(rgb, np.asarray(proposal.mask, dtype=bool)),
    )


__all__ = [
    "GroundedTarget",
    "GroundingBackend",
    "GroundingError",
    "MaskProposal",
    "PointGroundingBackend",
    "ground_target",
]
