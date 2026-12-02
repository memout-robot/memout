"""Dependency-free RGB-D lifting and robust object geometry estimation.

RMBench's renderer publishes depth in millimetres and OpenCV extrinsics that
map world points into the camera frame.  Both conventions are explicit in the
API so another benchmark adapter cannot silently inherit the wrong units.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometryEstimate:
    centroid: np.ndarray
    top_surface: np.ndarray
    extents: np.ndarray
    principal_axes: np.ndarray
    uncertainty_m: float
    point_count: int
    # Direction of the dominant tabletop axis, pointing toward the long tail
    # of an asymmetric outline (the stem of a T); None for a symmetric one.
    heading_rad: float | None = None


@dataclass(frozen=True)
class PlaneEstimate:
    center: np.ndarray
    normal: np.ndarray
    tangent_axes: np.ndarray
    residual_m: float

    def __post_init__(self) -> None:
        values = {
            "center": (self.center, (3,)),
            "normal": (self.normal, (3,)),
            "tangent_axes": (self.tangent_axes, (2, 3)),
        }
        for name, (value, shape) in values.items():
            array = np.asarray(value, dtype=float)
            if array.shape != shape or not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must have finite shape {shape}")
            array = array.copy()
            array.setflags(write=False)
            object.__setattr__(self, name, array)
        if not np.isfinite(self.residual_m) or self.residual_m < 0.0:
            raise ValueError("residual_m must be finite and non-negative")


def _matrix(value, shape: tuple[int, int], name: str) -> np.ndarray:
    matrix = np.asarray(value, dtype=float)
    if matrix.shape != shape or not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} must be a finite {shape[0]}x{shape[1]} matrix")
    return matrix


def camera_to_world_transform(
    extrinsics,
    extrinsics_convention: str = "world_to_camera",
) -> np.ndarray:
    """Normalize either supported calibration convention to camera-to-world."""

    extrinsic = _matrix(extrinsics, (4, 4), "extrinsics")
    if extrinsics_convention == "camera_to_world":
        return extrinsic
    if extrinsics_convention == "world_to_camera":
        try:
            return np.linalg.inv(extrinsic)
        except np.linalg.LinAlgError as exc:
            raise ValueError("world_to_camera extrinsics must be invertible") from exc
    raise ValueError(
        "extrinsics_convention must be 'world_to_camera' or 'camera_to_world'"
    )


def world_to_camera_transform(
    extrinsics,
    extrinsics_convention: str = "world_to_camera",
) -> np.ndarray:
    """Normalize either supported calibration convention to world-to-camera."""

    extrinsic = _matrix(extrinsics, (4, 4), "extrinsics")
    if extrinsics_convention == "world_to_camera":
        return extrinsic
    if extrinsics_convention == "camera_to_world":
        try:
            return np.linalg.inv(extrinsic)
        except np.linalg.LinAlgError as exc:
            raise ValueError("camera_to_world extrinsics must be invertible") from exc
    raise ValueError(
        "extrinsics_convention must be 'world_to_camera' or 'camera_to_world'"
    )


def project_world_to_pixel(
    point_world_m,
    intrinsics,
    extrinsics,
    *,
    extrinsics_convention: str = "world_to_camera",
) -> tuple[float, float, float]:
    """Project one world point to (row, col, depth_m) in a calibrated camera.

    The inverse of ``lift_depth_to_world`` for a single point.  ``depth_m`` is
    the camera-frame z; a non-positive value means the point is behind the
    camera and the pixel is meaningless.
    """

    intrinsic = _matrix(intrinsics, (3, 3), "intrinsics")
    camera_from_world = world_to_camera_transform(extrinsics, extrinsics_convention)
    point = np.asarray(point_world_m, dtype=float).reshape(-1)
    if point.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError("point_world_m must contain three finite values")
    camera = camera_from_world @ np.r_[point, 1.0]
    if abs(camera[3]) <= 1e-12:
        raise ValueError("projection produced a degenerate homogeneous scale")
    x, y, z = camera[:3] / camera[3]
    if not np.isfinite(z) or z <= 0.0:
        return float("nan"), float("nan"), float(z)
    col = intrinsic[0, 0] * x / z + intrinsic[0, 2]
    row = intrinsic[1, 1] * y / z + intrinsic[1, 2]
    return float(row), float(col), float(z)


def lift_depth_to_world(
    depth,
    intrinsics,
    extrinsics,
    *,
    mask=None,
    depth_scale_m: float = 0.001,
    extrinsics_convention: str = "world_to_camera",
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Lift valid masked depth pixels into world XYZ coordinates in metres.

    `extrinsics_convention` must say whether the supplied 4x4 matrix maps
    world-to-camera (RMBench/OpenCV) or camera-to-world.
    """

    depth_array = np.asarray(depth, dtype=float)
    if depth_array.ndim == 3 and depth_array.shape[-1] == 1:
        depth_array = depth_array[..., 0]
    if depth_array.ndim != 2:
        raise ValueError("depth must have shape (H, W) or (H, W, 1)")
    intrinsic = _matrix(intrinsics, (3, 3), "intrinsics")
    world_from_camera = camera_to_world_transform(extrinsics, extrinsics_convention)
    if not np.isfinite(depth_scale_m) or depth_scale_m <= 0.0:
        raise ValueError("depth_scale_m must be finite and positive")
    if not np.isfinite(max_depth_m) or max_depth_m <= 0.0:
        raise ValueError("max_depth_m must be finite and positive")
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    if fx == 0.0 or fy == 0.0:
        raise ValueError("intrinsics focal lengths must be non-zero")

    valid = np.isfinite(depth_array) & (depth_array > 0.0)
    if mask is not None:
        mask_array = np.asarray(mask, dtype=bool)
        if mask_array.shape != depth_array.shape:
            raise ValueError("mask and depth must have the same image shape")
        valid &= mask_array
    z = depth_array * float(depth_scale_m)
    valid &= np.isfinite(z) & (z <= float(max_depth_m))
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        return np.empty((0, 3), dtype=float)

    z_valid = z[rows, cols]
    x = (cols.astype(float) - intrinsic[0, 2]) * z_valid / fx
    y = (rows.astype(float) - intrinsic[1, 2]) * z_valid / fy
    camera_points = np.column_stack((x, y, z_valid, np.ones_like(z_valid)))

    world = (world_from_camera @ camera_points.T).T
    homogeneous_scale = world[:, 3]
    finite_scale = np.isfinite(homogeneous_scale) & (np.abs(homogeneous_scale) > 1e-12)
    world = world[finite_scale]
    homogeneous_scale = homogeneous_scale[finite_scale]
    xyz = world[:, :3] / homogeneous_scale[:, None]
    return xyz[np.all(np.isfinite(xyz), axis=1)]


def depth_world_grid(
    depth,
    intrinsics,
    extrinsics,
    *,
    depth_scale_m: float = 0.001,
    extrinsics_convention: str = "world_to_camera",
    max_depth_m: float = 10.0,
) -> np.ndarray:
    """Lift a depth image while preserving pixel layout; invalid pixels are NaN."""

    depth_array = np.asarray(depth, dtype=float)
    if depth_array.ndim == 3 and depth_array.shape[-1] == 1:
        depth_array = depth_array[..., 0]
    if depth_array.ndim != 2:
        raise ValueError("depth must have shape (H, W) or (H, W, 1)")
    intrinsic = _matrix(intrinsics, (3, 3), "intrinsics")
    world_from_camera = camera_to_world_transform(extrinsics, extrinsics_convention)
    if not np.isfinite(depth_scale_m) or depth_scale_m <= 0.0:
        raise ValueError("depth_scale_m must be finite and positive")
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    if fx == 0.0 or fy == 0.0:
        raise ValueError("intrinsics focal lengths must be non-zero")
    z = depth_array * float(depth_scale_m)
    valid = (
        np.isfinite(depth_array)
        & (depth_array > 0.0)
        & np.isfinite(z)
        & (z <= float(max_depth_m))
    )
    rows, cols = np.indices(depth_array.shape)
    x = (cols.astype(float) - intrinsic[0, 2]) * z / fx
    y = (rows.astype(float) - intrinsic[1, 2]) * z / fy
    camera = np.stack((x, y, z, np.ones_like(z)), axis=-1)
    world = camera @ world_from_camera.T
    scale = world[..., 3]
    valid &= np.isfinite(scale) & (np.abs(scale) > 1e-12)
    xyz = world[..., :3] / scale[..., None]
    valid &= np.all(np.isfinite(xyz), axis=-1)
    xyz = xyz.astype(float, copy=True)
    xyz[~valid] = np.nan
    return xyz


def fit_plane(points) -> PlaneEstimate:
    """Fit a public-point-cloud plane and return an upward-oriented frame."""

    values = np.asarray(points, dtype=float)
    if values.ndim != 2 or values.shape[1:] != (3,):
        raise ValueError("points must have shape (N, 3)")
    values = values[np.all(np.isfinite(values), axis=1)]
    if len(values) < 3:
        raise ValueError("at least three finite points are required to fit a plane")
    center = np.median(values, axis=0)
    _, _, vh = np.linalg.svd(values - center, full_matrices=False)
    normal = vh[-1]
    if normal[2] < 0.0:
        normal = -normal
    normal /= np.linalg.norm(normal)
    tangent0 = vh[0] - normal * float(np.dot(vh[0], normal))
    tangent0 /= np.linalg.norm(tangent0)
    tangent1 = np.cross(normal, tangent0)
    tangent1 /= np.linalg.norm(tangent1)
    residual = float(np.median(np.abs((values - center) @ normal)))
    return PlaneEstimate(center, normal, np.vstack((tangent0, tangent1)), residual)


def _robust_inliers(points: np.ndarray) -> np.ndarray:
    if len(points) < 4:
        return points
    center = np.median(points, axis=0)
    distances = np.linalg.norm(points - center, axis=1)
    median_distance = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median_distance)))
    if mad <= 1e-12:
        return points
    threshold = median_distance + 4.4478 * mad
    selected = points[distances <= threshold]
    return selected if len(selected) >= 3 else points


def _remove_support_plane(points: np.ndarray) -> np.ndarray:
    """Drop dominant low horizontal support pixels leaked by a semantic mask.

    SAM masks around tabletop objects can include a large patch of the table.
    In world coordinates that appears as a very tight lower-z mode followed by
    a clear upper tail from the object.  The quantile gate avoids altering thin
    objects or ordinary non-planar point clouds that lack that signature.
    """

    if len(points) < 20:
        return points
    z = points[:, 2]
    lower_half = z[z <= np.quantile(z, 0.50)]
    plane_z = float(np.median(lower_half))
    plane = np.abs(z - plane_z) <= 0.002
    upper = z >= plane_z + 0.006
    if np.count_nonzero(plane) < 0.50 * len(points) or np.count_nonzero(upper) < 3:
        return points

    # A tabletop leak has a much larger two-dimensional footprint than the
    # object above it.  Requiring both a large absolute plane and expansion on
    # both axes avoids stripping an object's legitimate base/raised-top shape.
    plane_extent = np.ptp(points[plane, :2], axis=0)
    upper_extent = np.ptp(points[upper, :2], axis=0)
    if np.any(plane_extent < 0.15) or np.any(plane_extent - upper_extent < 0.05):
        return points
    return points[upper]


# Inliers this far below an object's robust top height still belong to its
# top face.
TOP_FACE_BAND_M = 0.008
TOP_NOISE_M = 0.003

HEADING_MIN_AXIS_RATIO = 1.2
HEADING_MIN_WIDTH_RATIO = 1.3


def directed_heading_rad(points) -> float | None:
    """Heading of an asymmetric tabletop outline, toward its narrow end.

    The dominant planar axis comes from the xy covariance.  The outline is
    split at its median along that axis; the half that spreads less across
    the axis is the narrow end (a T-block's stem) and the heading points at
    it.  A block or a plain bar has two equal halves and no heading.  Width
    is far steadier than the skewness of the points: side faces seen from an
    oblique camera add points but do not change which half is wider.
    """

    xy = np.asarray(points, dtype=float)
    xy = xy[np.all(np.isfinite(xy), axis=1)][:, :2]
    if len(xy) < 10:
        return None
    centered = xy - xy.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    major, minor = np.sqrt(max(values[order[0]], 0.0)), np.sqrt(max(values[order[1]], 0.0))
    if major <= 1e-9 or major / max(minor, 1e-9) < HEADING_MIN_AXIS_RATIO:
        return None
    axis = vectors[:, order[0]]
    along = centered @ axis
    across = centered @ vectors[:, order[1]]
    split = float(np.median(along))
    low, high = across[along <= split], across[along > split]
    if len(low) < 5 or len(high) < 5:
        return None
    width_low, width_high = float(np.std(low)), float(np.std(high))
    narrow, wide = min(width_low, width_high), max(width_low, width_high)
    if narrow <= 1e-9 or wide / narrow < HEADING_MIN_WIDTH_RATIO:
        return None
    if width_low < width_high:
        axis = -axis
    return float(np.arctan2(axis[1], axis[0]))


def yaw_delta_rad(reference_rad: float, current_rad: float) -> float:
    """Signed shortest rotation about vertical from ``current`` to ``reference``."""

    return float((reference_rad - current_rad + np.pi) % (2.0 * np.pi) - np.pi)


def estimate_geometry(points) -> GeometryEstimate:
    """Estimate robust, actor-ID-free geometry from world-frame surface points."""

    point_array = np.asarray(points, dtype=float)
    if point_array.ndim != 2 or point_array.shape[1:] != (3,):
        raise ValueError("points must have shape (N, 3)")
    point_array = point_array[np.all(np.isfinite(point_array), axis=1)]
    if len(point_array) == 0:
        raise ValueError("cannot estimate geometry from zero finite points")
    without_support = _remove_support_plane(point_array)
    inliers = _robust_inliers(without_support)

    lower = np.min(inliers, axis=0)
    upper = np.max(inliers, axis=0)
    extents = upper - lower

    centroid = np.median(inliers, axis=0)
    top_cutoff = float(np.quantile(inliers[:, 2], 0.75))
    top_z = float(np.median(inliers[inliers[:, 2] >= top_cutoff][:, 2]))
    # A tall object seen obliquely shows more side face than top face, and the
    # top quartile then sits on the side, centimetres below the real top (a
    # 10 cm box read 2.5 cm low).  The 95th percentile, less a little noise,
    # is a floor for the top; for a short block both agree.
    top_z = max(top_z, float(np.quantile(inliers[:, 2], 0.95)) - TOP_NOISE_M)
    # The top face is every inlier within a thin band under the robust top
    # height.  Its mean lands within a few millimetres of a tabletop object's
    # centre (T-blocks: 0.2-0.4 cm against 0.9-1.1 cm for the silhouette
    # bounds, which include whatever side faces the camera sees).  The band
    # matters: the highest quartile alone is a depth-noise-ordered subset
    # that leans toward the far, noisier side of the face.
    top_points = inliers[inliers[:, 2] >= top_z - TOP_FACE_BAND_M]
    if len(top_points) >= 8:
        centroid[:2] = np.mean(top_points[:, :2], axis=0)
    else:
        centroid[:2] = 0.5 * (lower[:2] + upper[:2])
    top_surface = centroid.copy()
    top_surface[2] = top_z

    centered = inliers - np.mean(inliers, axis=0)
    if len(inliers) >= 2 and np.any(centered):
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        principal_axes = vh
    else:
        principal_axes = np.eye(3)
    residuals = np.linalg.norm(inliers - centroid, axis=1)
    uncertainty = float(np.median(residuals))
    return GeometryEstimate(
        centroid=centroid,
        top_surface=top_surface,
        extents=extents,
        principal_axes=principal_axes,
        uncertainty_m=uncertainty,
        point_count=len(inliers),
        heading_rad=directed_heading_rad(inliers),
    )


__all__ = [
    "GeometryEstimate",
    "PlaneEstimate",
    "camera_to_world_transform",
    "depth_world_grid",
    "estimate_geometry",
    "fit_plane",
    "lift_depth_to_world",
    "world_to_camera_transform",
]
