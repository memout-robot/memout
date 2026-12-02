"""Tool logic, independent of MCP.

Keeping the logic here means it is testable without the mcp package, without a
simulator and without hardware; server.py is only the binding.

Two rules hold throughout:

1. These tools are the deliberative channel. The control loop never calls them.
   A model reasoning over an image takes seconds; the loop needs an action every
   100 ms. So sensing is pull-based -- look when you decide to look -- and
   motion is non-blocking waypoint enqueueing, with interpolation left to the
   controller. Straight-line interpolation between waypoints means the waypoint
   sequence *is* the path, which is the point (docs/DESIGN.md 1.5).

2. Everything sensed carries a timestamp. By the time the model has finished
   reasoning about a frame, the robot has moved.

Rotations reuse core.action rather than being duplicated here.
"""

from __future__ import annotations

import base64
import time
from typing import Any

import numpy as np

from ..core.action import parse_gripper, quat_from_rpy_deg, quat_mul, quat_rotate

# Safety clamps, enforced here rather than trusted from the model. A model that
# emits a two-metre jump must not be able to execute one. Same values as
# core/action.py's defaults.
MAX_STEP_M = 0.15
MAX_ROT_DEG = 45.0

# Image budget. Frames are the dominant token cost, so tools downscale by
# default and the caller opts into more.
DEFAULT_MAX_SIDE = 512
JPEG_QUALITY = 80


# --------------------------------------------------------------------------
# encoding
# --------------------------------------------------------------------------

def encode_image(img: np.ndarray, max_side: int = DEFAULT_MAX_SIDE,
                 quality: int = JPEG_QUALITY) -> tuple[str, dict]:
    """RGB uint8 array -> (base64 JPEG, metadata).

    The RGB to BGR conversion is explicit because cv.imencode assumes BGR.
    Backends are required to hand over RGB, so this is the only place the
    convention is applied.
    """
    import cv2 as cv

    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    out = img
    if scale < 1.0:
        out = cv.resize(img, (int(w * scale), int(h * scale)), interpolation=cv.INTER_AREA)
    ok, buf = cv.imencode(".jpg", cv.cvtColor(out, cv.COLOR_RGB2BGR),
                          [int(cv.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    data = buf.tobytes()
    return base64.b64encode(data).decode(), {
        "width": out.shape[1], "height": out.shape[0],
        "original_width": w, "original_height": h,
        "bytes": len(data),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return [round(float(x), 6) for x in value.ravel()]
    if isinstance(value, (np.floating, np.integer)):
        return round(float(value), 6)
    return value


# --------------------------------------------------------------------------
# sensing
# --------------------------------------------------------------------------

def list_cameras(backend) -> dict:
    return {"cameras": backend.list_cameras()}


def get_image(backend, camera: str, max_side: int = DEFAULT_MAX_SIDE) -> dict:
    img, ts = backend.get_image(camera)
    b64, meta = encode_image(img, max_side=max_side)
    return {"camera": camera, "image_base64": b64, "timestamp": ts,
            "age_s": round(time.time() - ts, 4), **meta}


def get_image_at(backend, camera: str, t: float,
                 max_side: int = DEFAULT_MAX_SIDE) -> dict:
    """Look back at a moment. This is the on-demand lookback that lets a model
    locate a time from memory and then actually see it.

    `timestamp` is the frame's real time, which is not the requested one;
    timestamp_gap_s says how far off it landed.
    """
    img, actual = backend.get_image_at(camera, t)
    b64, meta = encode_image(img, max_side=max_side)
    return {"camera": camera, "image_base64": b64, "timestamp": actual,
            "requested": t, "timestamp_gap_s": round(abs(actual - t), 4), **meta}


def get_depth_at_pixel(backend, camera: str, x: int, y: int) -> dict:
    """Depth in metres at one pixel. Backends return metres, never device units."""
    depth, ts = backend.get_depth(camera)
    h, w = depth.shape[:2]
    if not (0 <= x < w and 0 <= y < h):
        raise ValueError(f"pixel ({x},{y}) outside {w}x{h}")
    return {"camera": camera, "x": x, "y": y,
            "depth_m": round(float(depth[y, x]), 4), "timestamp": ts}


def pixel_to_3d(backend, camera: str, x: int, y: int) -> dict:
    """Lift a pixel to a 3D point in the robot base frame.

    This is the primary channel for spatial intent. A language model can point
    at a thing in an image; it cannot know that a point sits at x=0.412 m in an
    arbitrary base frame, because nothing in the image says so. Depth plus
    calibration answers that exactly, so the model is never asked to guess it.

    Available wherever the camera is calibrated, which in practice means
    simulation today: the real controller has no intrinsics or hand-eye
    extrinsics yet.
    """
    model = backend.camera_model(camera)
    d = get_depth_at_pixel(backend, camera, x, y)
    point = model.pixel_to_base(x, y, d["depth_m"])
    return {"camera": camera, "x": x, "y": y, "depth_m": d["depth_m"],
            "point_base_m": _jsonable(point), "timestamp": d["timestamp"]}


def get_robot_state(backend) -> dict:
    return {k: _jsonable(v) for k, v in backend.get_state().items()}


# --------------------------------------------------------------------------
# motion
# --------------------------------------------------------------------------

def _clamp(target_pos: np.ndarray, cur_pos: np.ndarray) -> tuple[np.ndarray, dict]:
    delta = target_pos - cur_pos
    dist = float(np.linalg.norm(delta))
    if dist <= MAX_STEP_M:
        return target_pos, {}
    return cur_pos + delta * (MAX_STEP_M / dist), {"clamped_from_m": round(dist, 4)}


def move_to(backend, arm_pos_m: list[float] | None = None,
            d_pos_cm: list[float] | None = None,
            arm_rpy_deg: list[float] | None = None,
            d_rpy_deg: list[float] | None = None,
            gripper: str | float = "keep",
            frame: str = "base") -> dict:
    """Enqueue one waypoint and return immediately.

    Supply either an absolute target (arm_pos_m) or a delta (d_pos_cm).
    Rotations are roll/pitch/yaw degrees, ZYX, converted to the xyzw quaternion
    the controller wants, because quaternions are close to ungeneratable by a
    language model.

    Does not wait. Poll get_motion_status().
    """
    if (arm_pos_m is None) == (d_pos_cm is None):
        raise ValueError("supply exactly one of arm_pos_m or d_pos_cm")
    if frame not in ("base", "ee"):
        raise ValueError(f"frame must be 'base' or 'ee', got {frame!r}")

    state = backend.get_state()
    cur_pos = np.asarray(state["arm_pos"], dtype=float)
    cur_quat = np.asarray(state["arm_quat"], dtype=float)

    if arm_pos_m is not None:
        target_pos = np.asarray(arm_pos_m, dtype=float)
        target_quat = quat_from_rpy_deg(arm_rpy_deg) if arm_rpy_deg is not None else cur_quat
    else:
        d_pos = np.asarray(d_pos_cm, dtype=float) / 100.0
        d_quat = quat_from_rpy_deg(d_rpy_deg or [0.0, 0.0, 0.0])
        if frame == "base":
            target_pos = cur_pos + d_pos
            target_quat = quat_mul(d_quat, cur_quat)
        else:
            target_pos = cur_pos + quat_rotate(cur_quat, d_pos)
            target_quat = quat_mul(cur_quat, d_quat)

    target_pos, clamp_info = _clamp(target_pos, cur_pos)
    gripper_pos = (float(state["gripper_pos"]) if gripper == "keep"
                   else parse_gripper(gripper))

    handle = backend.enqueue_waypoint({
        "arm_pos": target_pos, "arm_quat": target_quat, "gripper_pos": gripper_pos,
    })
    return {"handle": handle, "arm_pos_m": _jsonable(target_pos),
            "gripper_pos": round(gripper_pos, 4), **clamp_info}


def set_gripper(backend, value: str | float) -> dict:
    state = backend.get_state()
    return move_to(backend, arm_pos_m=list(np.asarray(state["arm_pos"], float)),
                   gripper=value)


def get_motion_status(backend) -> dict:
    return {k: _jsonable(v) for k, v in backend.motion_status().items()}


def stop(backend) -> dict:
    backend.stop()
    return {"stopped": True}
