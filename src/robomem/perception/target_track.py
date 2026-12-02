"""Persistent target identity and benchmark-independent acquisition quality."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from ..core.skill import ArmName, FailureCode, SemanticTarget
from .grounding import GroundedTarget, GroundingError


class TrackState(str, Enum):
    ACQUIRED = "acquired"
    PREGRASP = "pregrasp"
    REFINED = "refined"
    CONTACT = "contact"
    LIFTED = "lifted"
    INVALID = "invalid"


def _finite_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    result = array.copy()
    result.setflags(write=False)
    return result


def _optional_array(
    value: Any | None, shape: tuple[int, ...], name: str
) -> np.ndarray | None:
    return None if value is None else _finite_array(value, shape, name)


def _validate_json_value(value: Any, path: str = "diagnostics") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} numbers must be finite")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, f"{path}[{index}]")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ValueError(f"{path} must contain only JSON-compatible values")


def _grounding_to_dict(target: GroundedTarget) -> dict[str, Any]:
    return {
        "query": target.query,
        "source_camera": target.source_camera,
        "mask_bbox_xyxy": list(target.mask_bbox_xyxy),
        "world_centroid": np.asarray(target.world_centroid).tolist(),
        "top_surface": np.asarray(target.top_surface).tolist(),
        "extents": np.asarray(target.extents).tolist(),
        "principal_axes": np.asarray(target.principal_axes).tolist(),
        "confidence": float(target.confidence),
        "uncertainty_m": float(target.uncertainty_m),
        "point_count": int(target.point_count),
        "mask_area_px": target.mask_area_px,
        "raw_point_count": target.raw_point_count,
        "heading_rad": target.heading_rad,
        "grasp_axes": None if target.grasp_axes is None else np.asarray(target.grasp_axes).tolist(),
        "axis_yaw_rad": target.axis_yaw_rad,
        "mean_rgb": None if target.mean_rgb is None else np.asarray(target.mean_rgb).tolist(),
    }


def _grounding_from_dict(raw: Mapping[str, Any]) -> GroundedTarget:
    return GroundedTarget(
        query=str(raw["query"]),
        source_camera=str(raw["source_camera"]),
        mask_bbox_xyxy=tuple(int(value) for value in raw["mask_bbox_xyxy"]),
        world_centroid=np.asarray(raw["world_centroid"], dtype=float),
        top_surface=np.asarray(raw["top_surface"], dtype=float),
        extents=np.asarray(raw["extents"], dtype=float),
        principal_axes=np.asarray(raw["principal_axes"], dtype=float),
        confidence=float(raw["confidence"]),
        uncertainty_m=float(raw["uncertainty_m"]),
        point_count=int(raw["point_count"]),
        mask_area_px=(
            None if raw.get("mask_area_px") is None else int(raw["mask_area_px"])
        ),
        raw_point_count=(
            None
            if raw.get("raw_point_count") is None
            else int(raw["raw_point_count"])
        ),
        axis_yaw_rad=None if raw.get("axis_yaw_rad") is None else float(raw["axis_yaw_rad"]),
        mean_rgb=None if raw.get("mean_rgb") is None else np.asarray(raw["mean_rgb"], dtype=float),
        grasp_axes=(
            None if raw.get("grasp_axes") is None else np.asarray(raw["grasp_axes"], dtype=float)
        ),
        heading_rad=(
            None if raw.get("heading_rad") is None else float(raw["heading_rad"])
        ),
    )


@dataclass(frozen=True)
class TargetTrack:
    track_id: str
    semantic_target: SemanticTarget
    grounding: GroundedTarget
    source_observation_id: str
    source_observation_version: int
    state: TrackState
    appearance_image_path: str | None = None
    active_arm: ArmName | None = None
    grasp_position_m: np.ndarray | None = None
    grasp_quaternion_xyzw: np.ndarray | None = None
    pregrasp_position_m: np.ndarray | None = None
    pregrasp_quaternion_xyzw: np.ndarray | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        track_id = str(self.track_id).strip()
        observation_id = str(self.source_observation_id).strip()
        if not track_id:
            raise ValueError("track_id must not be empty")
        if not observation_id:
            raise ValueError("source_observation_id must not be empty")
        if isinstance(self.source_observation_version, bool) or int(
            self.source_observation_version
        ) < 0:
            raise ValueError("source_observation_version must be a non-negative integer")
        if not isinstance(self.semantic_target, SemanticTarget):
            raise ValueError("semantic_target must be a SemanticTarget")
        if not isinstance(self.grounding, GroundedTarget):
            raise ValueError("grounding must be a GroundedTarget")

        state = TrackState(self.state)
        arm = None if self.active_arm is None else ArmName(self.active_arm)
        grasp_position = _optional_array(
            self.grasp_position_m, (3,), "grasp_position_m"
        )
        grasp_quaternion = _optional_array(
            self.grasp_quaternion_xyzw, (4,), "grasp_quaternion_xyzw"
        )
        pregrasp_position = _optional_array(
            self.pregrasp_position_m, (3,), "pregrasp_position_m"
        )
        pregrasp_quaternion = _optional_array(
            self.pregrasp_quaternion_xyzw, (4,), "pregrasp_quaternion_xyzw"
        )
        _validate_json_value(self.diagnostics)
        diagnostics = copy.deepcopy(dict(self.diagnostics))

        planned_states = {
            TrackState.PREGRASP,
            TrackState.REFINED,
            TrackState.CONTACT,
            TrackState.LIFTED,
        }
        complete_plan = all(
            value is not None
            for value in (
                grasp_position,
                grasp_quaternion,
                pregrasp_position,
                pregrasp_quaternion,
            )
        )
        if state in planned_states and (
            arm not in (ArmName.LEFT, ArmName.RIGHT) or not complete_plan
        ):
            raise ValueError(
                f"{state.value} track requires one concrete arm and a complete pose plan"
            )

        object.__setattr__(self, "track_id", track_id)
        object.__setattr__(self, "source_observation_id", observation_id)
        object.__setattr__(
            self, "source_observation_version", int(self.source_observation_version)
        )
        object.__setattr__(self, "state", state)
        object.__setattr__(self, "active_arm", arm)
        object.__setattr__(self, "grasp_position_m", grasp_position)
        object.__setattr__(self, "grasp_quaternion_xyzw", grasp_quaternion)
        object.__setattr__(self, "pregrasp_position_m", pregrasp_position)
        object.__setattr__(self, "pregrasp_quaternion_xyzw", pregrasp_quaternion)
        object.__setattr__(self, "diagnostics", diagnostics)

    def to_dict(self) -> dict[str, Any]:
        def array(value: np.ndarray | None) -> list[float] | None:
            return None if value is None else value.tolist()

        return {
            "track_id": self.track_id,
            "semantic_target": self.semantic_target.to_dict(),
            "grounding": _grounding_to_dict(self.grounding),
            "source_observation_id": self.source_observation_id,
            "source_observation_version": self.source_observation_version,
            "state": self.state.value,
            "appearance_image_path": self.appearance_image_path,
            "active_arm": None if self.active_arm is None else self.active_arm.value,
            "grasp_position_m": array(self.grasp_position_m),
            "grasp_quaternion_xyzw": array(self.grasp_quaternion_xyzw),
            "pregrasp_position_m": array(self.pregrasp_position_m),
            "pregrasp_quaternion_xyzw": array(self.pregrasp_quaternion_xyzw),
            "diagnostics": copy.deepcopy(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TargetTrack":
        if not isinstance(raw, Mapping):
            raise ValueError("target track must be an object")
        grounding = raw.get("grounding")
        if not isinstance(grounding, Mapping):
            raise ValueError("grounding must be an object")
        return cls(
            track_id=str(raw.get("track_id", "")),
            semantic_target=SemanticTarget.from_value(raw.get("semantic_target")),
            grounding=_grounding_from_dict(grounding),
            source_observation_id=str(raw.get("source_observation_id", "")),
            source_observation_version=int(raw.get("source_observation_version", -1)),
            state=TrackState(str(raw.get("state", ""))),
            appearance_image_path=(
                None
                if raw.get("appearance_image_path") is None
                else str(raw["appearance_image_path"])
            ),
            active_arm=(
                None if raw.get("active_arm") is None else ArmName(str(raw["active_arm"]))
            ),
            grasp_position_m=raw.get("grasp_position_m"),
            grasp_quaternion_xyzw=raw.get("grasp_quaternion_xyzw"),
            pregrasp_position_m=raw.get("pregrasp_position_m"),
            pregrasp_quaternion_xyzw=raw.get("pregrasp_quaternion_xyzw"),
            diagnostics=dict(raw.get("diagnostics") or {}),
        )

    def with_grasp_plan(
        self,
        *,
        arm: ArmName,
        grasp_position_m: Any,
        grasp_quaternion_xyzw: Any,
        pregrasp_position_m: Any,
        pregrasp_quaternion_xyzw: Any,
    ) -> "TargetTrack":
        return replace(
            self,
            state=TrackState.PREGRASP,
            active_arm=arm,
            grasp_position_m=grasp_position_m,
            grasp_quaternion_xyzw=grasp_quaternion_xyzw,
            pregrasp_position_m=pregrasp_position_m,
            pregrasp_quaternion_xyzw=pregrasp_quaternion_xyzw,
        )


class HeldObjectRegistry:
    """Transient per-arm held-object identity with immutable public snapshots."""

    def __init__(self) -> None:
        self._tracks: dict[ArmName, TargetTrack] = {}

    @staticmethod
    def _arm(arm: ArmName) -> ArmName:
        try:
            normalized = ArmName(arm)
        except (TypeError, ValueError) as exc:
            raise ValueError("held-object key must be one concrete arm") from exc
        if normalized not in (ArmName.LEFT, ArmName.RIGHT):
            raise ValueError("held-object key must be one concrete arm")
        return normalized

    @property
    def active_tracks(self) -> Mapping[ArmName, TargetTrack]:
        return MappingProxyType(dict(self._tracks))

    def get(self, arm: ArmName) -> TargetTrack | None:
        return self._tracks.get(self._arm(arm))

    def set(self, arm: ArmName, track: TargetTrack) -> None:
        concrete = self._arm(arm)
        if not isinstance(track, TargetTrack):
            raise TypeError("held object must be a TargetTrack")
        if track.active_arm is not concrete:
            raise ValueError("held track active_arm must match its registry arm")
        if track.state is not TrackState.LIFTED:
            raise ValueError("held track must have verified lifted state")
        self._tracks[concrete] = track

    def clear(self, arm: ArmName) -> TargetTrack | None:
        return self._tracks.pop(self._arm(arm), None)

    def reset(self) -> None:
        self._tracks.clear()

    def invalidate_stale(self, observation_id: str, observation_version: int) -> bool:
        changed = False
        for arm, track in tuple(self._tracks.items()):
            reason = None
            if track.source_observation_id != observation_id:
                reason = "episode identity changed"
            elif int(observation_version) < track.source_observation_version:
                reason = "observation version rewound"
            if reason is None or track.state is TrackState.INVALID:
                continue
            self._tracks[arm] = replace(
                track,
                state=TrackState.INVALID,
                diagnostics={**track.diagnostics, "invalidation_reason": reason},
            )
            changed = True
        return changed

    def to_dict(self) -> dict[str, dict[str, Any] | None]:
        return {
            arm.value: (
                None if self._tracks.get(arm) is None else self._tracks[arm].to_dict()
            )
            for arm in (ArmName.LEFT, ArmName.RIGHT)
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "HeldObjectRegistry":
        registry = cls()
        if raw is None:
            return registry
        if not isinstance(raw, Mapping):
            raise ValueError("active_tracks must be an object")
        unknown = set(raw) - {ArmName.LEFT.value, ArmName.RIGHT.value}
        if unknown:
            raise ValueError(f"unknown held-object arm keys: {sorted(unknown)}")
        for arm in (ArmName.LEFT, ArmName.RIGHT):
            saved = raw.get(arm.value)
            if saved is None:
                continue
            if not isinstance(saved, Mapping):
                raise ValueError(f"active_tracks.{arm.value} must be an object or null")
            track = TargetTrack.from_dict(saved)
            if track.active_arm is not arm or track.state not in (
                TrackState.LIFTED,
                TrackState.INVALID,
            ):
                raise ValueError(
                    f"active_tracks.{arm.value} must be lifted/invalid for that arm"
                )
            registry._tracks[arm] = track
        return registry


@dataclass(frozen=True)
class GroundingQualityConfig:
    max_mask_fraction: float = 0.85
    max_uncertainty_m: float = 0.08
    max_support_spill_fraction: float = 0.90

    def __post_init__(self) -> None:
        if not (0.0 < self.max_mask_fraction < 1.0):
            raise ValueError("max_mask_fraction must be between zero and one")
        if not math.isfinite(self.max_uncertainty_m) or self.max_uncertainty_m <= 0.0:
            raise ValueError("max_uncertainty_m must be finite and positive")
        if not (0.0 <= self.max_support_spill_fraction < 1.0):
            raise ValueError(
                "max_support_spill_fraction must be at least zero and less than one"
            )


def assess_global_grounding(
    target: GroundedTarget,
    image_shape: tuple[int, ...],
    config: GroundingQualityConfig | None = None,
) -> GroundedTarget:
    """Accept a finite, local RGB-D target or raise a stable quality failure."""

    settings = config or GroundingQualityConfig()

    def reject(message: str) -> None:
        raise GroundingError(FailureCode.GLOBAL_GROUNDING_LOW_QUALITY, message)

    if len(image_shape) < 2:
        reject("image shape must include height and width")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        reject("image dimensions must be positive")
    try:
        x1, y1, x2, y2 = (int(value) for value in target.mask_bbox_xyxy)
    except (TypeError, ValueError):
        reject("mask bounding box must contain four integers")
        raise AssertionError("unreachable")
    if x1 < 0 or y1 < 0 or x2 < x1 or y2 < y1 or x2 >= width or y2 >= height:
        reject("mask bounding box is empty or outside the image")
    box_area = (x2 - x1 + 1) * (y2 - y1 + 1)
    mask_area = box_area if target.mask_area_px is None else int(target.mask_area_px)
    if mask_area <= 0 or mask_area > height * width:
        reject("mask area is empty or exceeds the image")
    if mask_area / float(height * width) > settings.max_mask_fraction:
        reject("mask covers too much of the image")

    arrays = {
        "world_centroid": (target.world_centroid, (3,)),
        "top_surface": (target.top_surface, (3,)),
        "extents": (target.extents, (3,)),
        "principal_axes": (target.principal_axes, (3, 3)),
    }
    for name, (value, shape) in arrays.items():
        array = np.asarray(value, dtype=float)
        if array.shape != shape or not np.all(np.isfinite(array)):
            reject(f"{name} must have finite shape {shape}")
    if np.any(np.asarray(target.extents, dtype=float) < 0.0):
        reject("extents must be non-negative")
    if (
        not math.isfinite(float(target.uncertainty_m))
        or float(target.uncertainty_m) < 0.0
        or float(target.uncertainty_m) > settings.max_uncertainty_m
    ):
        reject("geometric uncertainty exceeds the configured maximum")
    if target.point_count <= 0:
        reject("grounding contains no retained depth points")
    if target.raw_point_count is not None:
        raw_count = int(target.raw_point_count)
        if raw_count < target.point_count or raw_count <= 0:
            reject("raw point count is inconsistent")
        spill_fraction = 1.0 - target.point_count / float(raw_count)
        if spill_fraction > settings.max_support_spill_fraction:
            reject("support-plane spill dominates the grounded target")
    return target


__all__ = [
    "GroundingQualityConfig",
    "HeldObjectRegistry",
    "TargetTrack",
    "TrackState",
    "assess_global_grounding",
]
