"""Action spaces the model may emit, and their conversion to controller commands.

The robot controller (repos/robot-controller) consumes one dict per control tick:

    {"arm_pos": (3,) meters, "arm_quat": (4,) xyzw, "gripper_pos": float,
     "base_pose": (3,)}

That is a poor output format for a language model -- quaternions in particular
are close to ungeneratable. So the model emits poses in a friendlier space and
this module converts.

Conventions, fixed here and referenced by the prompt text:
  - Frame: robot base frame. x forward, y left, z up.
  - Rotation on the wire: roll/pitch/yaw in degrees, ZYX order
    (R = Rz(yaw) @ Ry(pitch) @ Rx(roll)).
  - Quaternions internally and on the controller: xyzw.
  - gripper_pos is normalized closedness: 0.0 fully open, 1.0 fully closed
    (confirmed against robot-controller a5_arm.py:226).
  - Translations on the wire are in centimeters for the relative space and
    meters for the absolute space, because that is how each reads naturally.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 1.0


# --------------------------------------------------------------------------
# quaternion helpers (xyzw, no scipy dependency)
# --------------------------------------------------------------------------

def quat_from_rpy_deg(rpy_deg) -> np.ndarray:
    """ZYX roll-pitch-yaw in degrees -> xyzw quaternion."""
    r, p, y = (np.asarray(rpy_deg, dtype=float) * np.pi / 180.0) / 2.0
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ])


def rpy_deg_from_quat(quat) -> np.ndarray:
    """xyzw quaternion -> ZYX roll-pitch-yaw in degrees."""
    x, y, z, w = np.asarray(quat, dtype=float)
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw]) * 180.0 / np.pi


def quat_mul(q1, q2) -> np.ndarray:
    """Hamilton product in xyzw. Applies q2 first, then q1."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=float)
    x2, y2, z2, w2 = np.asarray(q2, dtype=float)
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_rotate(quat, vec) -> np.ndarray:
    """Rotate a vector by an xyzw quaternion."""
    q = np.asarray(quat, dtype=float)
    v = np.asarray(vec, dtype=float)
    qv, w = q[:3], q[3]
    return v + 2.0 * np.cross(qv, np.cross(qv, v) + w * v)


def quat_normalize(quat) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    n = np.linalg.norm(q)
    if n == 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return q / n


# --------------------------------------------------------------------------
# action
# --------------------------------------------------------------------------

@dataclass
class Action:
    """One absolute target pose, ready for the controller."""

    arm_pos: np.ndarray                 # (3,) meters, base frame
    arm_quat: np.ndarray                # (4,) xyzw
    gripper_pos: float                  # 0 open .. 1 closed
    base_pose: np.ndarray | None = None  # (3,) held at current pose when None
    meta: dict | None = None

    def to_controller(self) -> dict:
        out = {
            "arm_pos": np.asarray(self.arm_pos, dtype=np.float32),
            "arm_quat": quat_normalize(self.arm_quat).astype(np.float32),
            "gripper_pos": np.float32(self.gripper_pos),
        }
        if self.base_pose is not None:
            out["base_pose"] = np.asarray(self.base_pose, dtype=np.float32)
        return out


def parse_gripper(value: Any) -> float:
    """Accept "open" / "close" / "closed" or a 0..1 number."""
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "open":
            return GRIPPER_OPEN
        if v in ("close", "closed"):
            return GRIPPER_CLOSED
        raise ValueError(f"unknown gripper value: {value!r}")
    return float(np.clip(float(value), 0.0, 1.0))


def extract_json(text: str) -> dict:
    """Pull one JSON object out of a model reply, tolerating code fences and prose."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start >= 0:                       # take the outermost balanced object
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[start:i + 1])
    raise ValueError(f"no JSON object in model output: {text[:200]!r}")


# --------------------------------------------------------------------------
# action spaces
# --------------------------------------------------------------------------

class ActionSpace(ABC):
    """Defines what the model emits and how it becomes an Action.

    max_step_m / max_rot_deg clamp every command. This is a safety limit on real
    hardware, not a modelling choice: a model that emits a 2 m jump must not be
    able to execute one.
    """

    name: str = ""

    def __init__(self, max_step_m: float = 0.15, max_rot_deg: float = 45.0) -> None:
        self.max_step_m = max_step_m
        self.max_rot_deg = max_rot_deg

    @abstractmethod
    def schema(self) -> dict:
        """JSON schema of the model's output."""

    @abstractmethod
    def describe(self) -> str:
        """Prompt text explaining the space to the model."""

    @abstractmethod
    def parse(self, raw: str | dict, obs: dict) -> Action:
        """Model output plus current observation -> absolute Action."""

    def _clamp(self, target_pos: np.ndarray, target_quat: np.ndarray,
               cur_pos: np.ndarray, cur_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        info: dict = {}
        delta = target_pos - cur_pos
        dist = float(np.linalg.norm(delta))
        if dist > self.max_step_m:
            target_pos = cur_pos + delta * (self.max_step_m / dist)
            info["clamped_translation_m"] = dist
        rot = float(np.max(np.abs(rpy_deg_from_quat(quat_mul(
            target_quat, quat_conj(cur_quat))))))
        if rot > self.max_rot_deg:
            info["clamped_rotation_deg"] = rot
            # Conservative: hold current orientation rather than interpolate a
            # rotation the model probably did not mean.
            target_quat = cur_quat
        return target_pos, target_quat, info


def quat_conj(quat) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    return np.array([-q[0], -q[1], -q[2], q[3]])


class AbsolutePose(ActionSpace):
    """Model emits a target pose in the base frame."""

    name = "absolute"

    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "arm_pos_m": {"type": "array", "items": {"type": "number"},
                              "minItems": 3, "maxItems": 3},
                "arm_rpy_deg": {"type": "array", "items": {"type": "number"},
                                "minItems": 3, "maxItems": 3},
                "gripper": {"description": "'open', 'close', or 0..1"},
            },
            "required": ["arm_pos_m", "arm_rpy_deg", "gripper"],
        }

    def describe(self) -> str:
        return (
            "Emit the target end-effector pose in the robot base frame "
            "(x forward, y left, z up, metres), as JSON:\n"
            '{"arm_pos_m": [x, y, z], "arm_rpy_deg": [roll, pitch, yaw], '
            '"gripper": "open" | "close" | 0.0-1.0}\n'
            f"Moves are limited to {self.max_step_m:.2f} m and "
            f"{self.max_rot_deg:.0f} deg per command."
        )

    def parse(self, raw: str | dict, obs: dict) -> Action:
        d = raw if isinstance(raw, dict) else extract_json(raw)
        cur_pos = np.asarray(obs["arm_pos"], dtype=float)
        cur_quat = np.asarray(obs["arm_quat"], dtype=float)
        pos = np.asarray(d["arm_pos_m"], dtype=float)
        quat = quat_from_rpy_deg(d["arm_rpy_deg"])
        pos, quat, info = self._clamp(pos, quat, cur_pos, cur_quat)
        return Action(pos, quat, parse_gripper(d["gripper"]), meta=info or None)


class RelativePose(ActionSpace):
    """Model emits a pose delta.

    frame="base" applies the delta along base axes, which is what a model
    reasoning about "move left" actually means. frame="ee" applies it in the
    current end-effector frame.
    """

    name = "relative"

    def __init__(self, frame: str = "base", **kwargs) -> None:
        super().__init__(**kwargs)
        if frame not in ("base", "ee"):
            raise ValueError(f"frame must be 'base' or 'ee', got {frame!r}")
        self.frame = frame

    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "d_pos_cm": {"type": "array", "items": {"type": "number"},
                             "minItems": 3, "maxItems": 3},
                "d_rpy_deg": {"type": "array", "items": {"type": "number"},
                              "minItems": 3, "maxItems": 3},
                "gripper": {"description": "'open', 'close', or 0..1"},
            },
            "required": ["d_pos_cm", "gripper"],
        }

    def describe(self) -> str:
        axes = ("base frame (x forward, y left, z up)" if self.frame == "base"
                else "current end-effector frame")
        return (
            f"Emit a movement relative to the current pose, in the {axes}, as JSON:\n"
            '{"d_pos_cm": [dx, dy, dz], "d_rpy_deg": [droll, dpitch, dyaw], '
            '"gripper": "open" | "close" | 0.0-1.0}\n'
            "Translations are centimetres, rotations degrees. d_rpy_deg may be "
            "omitted to hold the current orientation. Moves are limited to "
            f"{100 * self.max_step_m:.0f} cm and {self.max_rot_deg:.0f} deg per command."
        )

    def parse(self, raw: str | dict, obs: dict) -> Action:
        d = raw if isinstance(raw, dict) else extract_json(raw)
        cur_pos = np.asarray(obs["arm_pos"], dtype=float)
        cur_quat = quat_normalize(obs["arm_quat"])

        d_pos = np.asarray(d["d_pos_cm"], dtype=float) / 100.0
        d_quat = quat_from_rpy_deg(d.get("d_rpy_deg", [0.0, 0.0, 0.0]))

        if self.frame == "base":
            pos = cur_pos + d_pos
            quat = quat_mul(d_quat, cur_quat)
        else:
            pos = cur_pos + quat_rotate(cur_quat, d_pos)
            quat = quat_mul(cur_quat, d_quat)

        pos, quat, info = self._clamp(pos, quat, cur_pos, cur_quat)
        return Action(pos, quat, parse_gripper(d["gripper"]), meta=info or None)


_SPACES = {"absolute": AbsolutePose, "relative": RelativePose}


def build_action_space(name: str = "relative", **kwargs: Any) -> ActionSpace:
    if name not in _SPACES:
        raise KeyError(f"unknown action space: {name!r}; available: {sorted(_SPACES)}")
    return _SPACES[name](**kwargs)
