"""Normalize the public XPolicyLab observation without importing RMBench."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..core.types import Observation


CAMERA_NAMES = {
    "cam_head": "head",
    "cam_left_wrist": "left_wrist",
    "cam_right_wrist": "right_wrist",
    "cam_third_view": "third_view",
}
GROUNDING_VIEWS = ("head", "left_wrist", "right_wrist")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _shape(value: Any) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError):
        return ()


def _homogeneous_extrinsics(value: Any) -> np.ndarray:
    """Normalize SAPIEN's OpenCV ``[R|t]`` matrix to homogeneous form."""

    matrix = np.asarray(value).copy()
    if matrix.shape == (3, 4):
        matrix = np.vstack(
            [matrix, np.array([0.0, 0.0, 0.0, 1.0], dtype=matrix.dtype)]
        )
    return matrix


def _state_arm(source: Mapping[str, Any], side: str, warnings: list[str]) -> dict[str, Any]:
    arm: dict[str, Any] = {}
    keys = {
        "joint_state": f"{side}_arm_joint_state",
        "gripper": f"{side}_ee_joint_state",
        "ee_pose": f"{side}_ee_pose",
    }
    for canonical, key in keys.items():
        if key not in source:
            warnings.append(f"{side}.{canonical} missing")
            continue
        value = np.asarray(source[key])
        if canonical == "gripper":
            if value.size == 0:
                warnings.append(f"{side}.gripper empty")
                continue
            arm[canonical] = float(value.reshape(-1)[0])
        else:
            copied = value.copy()
            if canonical == "ee_pose" and copied.size == 7:
                flat = copied.reshape(-1)
                copied = np.r_[flat[:3], flat[4:7], flat[3]]
            arm[canonical] = copied

    tcp_key = f"{side}_tcp_pose"
    if tcp_key in source:
        tcp_pose = np.asarray(source[tcp_key]).copy()
        if tcp_pose.size == 7:
            flat = tcp_pose.reshape(-1)
            tcp_pose = np.r_[flat[:3], flat[4:7], flat[3]]
        arm["tcp_pose"] = tcp_pose
    elif "ee_pose" in arm:
        arm["tcp_pose"] = arm["ee_pose"].copy()
        warnings.append(f"{side}.tcp_pose missing; using ee_pose")
    else:
        warnings.append(f"{side}.tcp_pose missing")
    return arm


def normalize_xpolicy_observation(
    raw: Mapping[str, Any],
    episode_id: str,
    step: int,
) -> Observation:
    """Map XPolicyLab's public wire dictionary into a canonical observation."""
    warnings: list[str] = []
    vision = _mapping(raw.get("vision"))
    views: dict[str, Any] = {}
    depth: dict[str, Any] = {}
    camera: dict[str, Any] = {}

    for source_name, canonical_name in CAMERA_NAMES.items():
        if source_name not in vision:
            if canonical_name in GROUNDING_VIEWS:
                warnings.append(f"{canonical_name}.rgb missing")
            continue
        source = _mapping(vision[source_name])
        if "color" in source:
            rgb = np.asarray(source["color"])
            views[canonical_name] = rgb
        else:
            warnings.append(f"{canonical_name}.rgb missing")
            rgb = None

        if "depth" in source:
            depth[canonical_name] = np.asarray(source["depth"])
        elif canonical_name in GROUNDING_VIEWS:
            warnings.append(f"{canonical_name}.depth missing")

        calibration: dict[str, Any] = {}
        if "intrinsic_matrix" in source:
            calibration["intrinsics"] = np.asarray(source["intrinsic_matrix"]).copy()
        elif canonical_name in GROUNDING_VIEWS:
            warnings.append(f"{canonical_name}.intrinsics missing")
        if "extrinsics_matrix" in source:
            calibration["extrinsics"] = _homogeneous_extrinsics(
                source["extrinsics_matrix"]
            )
        elif canonical_name in GROUNDING_VIEWS:
            warnings.append(f"{canonical_name}.extrinsics missing")
        if "shape" in source:
            calibration["declared_shape"] = _shape(source["shape"])
        camera[canonical_name] = calibration

        if rgb is not None:
            rgb_shape = tuple(rgb.shape[:2])
            declared = calibration.get("declared_shape")
            if declared and declared != rgb_shape:
                warnings.append(
                    f"{canonical_name}.declared shape {declared} != rgb shape {rgb_shape}"
                )
            if canonical_name in depth:
                depth_shape = tuple(depth[canonical_name].shape[:2])
                if depth_shape != rgb_shape:
                    warnings.append(
                        f"{canonical_name}.depth shape {depth_shape} != rgb shape {rgb_shape}"
                    )

    raw_state = _mapping(raw.get("state"))
    state = {
        "left": _state_arm(raw_state, "left", warnings),
        "right": _state_arm(raw_state, "right", warnings),
    }
    additional = _mapping(raw.get("additional_info"))
    source_step = additional.get("observation_step")
    if source_step is not None and int(source_step) != int(step):
        warnings.append(f"source observation step {int(source_step)} != requested step {int(step)}")

    instruction = raw.get("instruction")
    if not instruction:
        instructions = raw.get("instructions")
        if isinstance(instructions, list) and instructions:
            instruction = instructions[0]

    primary_rgb = views.get("head", views.get("third_view"))
    return Observation(
        t=float(step),
        episode_id=str(episode_id),
        rgb=primary_rgb,
        wrist=views.get("left_wrist"),
        state=state,
        lang=None if instruction is None else str(instruction),
        meta={
            "source": "xpolicylab",
            "data_format_version": raw.get("data_format_version"),
            "env_idx": raw.get("env_idx"),
            "frequency": additional.get("frequency"),
            "warnings": warnings,
        },
        views=views,
        depth=depth,
        camera=camera,
    )


def validate_dual_franka_observation(obs: Observation) -> list[str]:
    """Return grounding/control-critical errors without mutating the observation."""
    errors: list[str] = []
    rgb = obs.views.get("head")
    if rgb is None:
        errors.append("head.rgb missing")
    if "head" not in obs.depth:
        errors.append("head.depth missing")
    calibration = obs.camera.get("head", {})
    if "intrinsics" not in calibration:
        errors.append("head.intrinsics missing")
    if "extrinsics" not in calibration:
        errors.append("head.extrinsics missing")
    if rgb is not None and "head" in obs.depth:
        rgb_shape = tuple(np.asarray(rgb).shape[:2])
        depth_shape = tuple(np.asarray(obs.depth["head"]).shape[:2])
        if depth_shape != rgb_shape:
            errors.append(f"head.depth shape {depth_shape} != rgb shape {rgb_shape}")
    if "intrinsics" in calibration and np.asarray(calibration["intrinsics"]).shape != (3, 3):
        errors.append("head.intrinsics must be 3x3")
    if "extrinsics" in calibration and np.asarray(calibration["extrinsics"]).shape != (4, 4):
        errors.append("head.extrinsics must be 4x4")

    state = obs.state if isinstance(obs.state, Mapping) else {}
    for side in ("left", "right"):
        arm = _mapping(state.get(side))
        for field in ("joint_state", "gripper", "tcp_pose"):
            if field not in arm:
                errors.append(f"{side}.{field} missing")
        if "joint_state" in arm and np.asarray(arm["joint_state"]).size != 7:
            errors.append(f"{side}.joint_state must contain 7 values")
        if "tcp_pose" in arm and np.asarray(arm["tcp_pose"]).size != 7:
            errors.append(f"{side}.tcp_pose must contain 7 values")
    return errors
