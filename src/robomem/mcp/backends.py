"""Backends the MCP tools run against.

A backend returns values that are already correct: RGB frames, depth in metres,
real timestamps. Tools never see raw device units. That rule exists because the
three bugs found in the first version of this layer -- a tuple mistaken for an
array, raw uint16 depth reported as metres, and frames that are None before the
first capture -- were all hardware truths that had drifted away from the code
that owned them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass
class CameraModel:
    """Pinhole intrinsics plus the camera-to-base transform.

    Convention: OpenCV camera axes, x right, y down, z forward, and
    `cam_to_base` is a 4x4 homogeneous matrix. A simulator supplies both for
    free; a real robot needs hand-eye calibration first.
    """

    fx: float
    fy: float
    cx: float
    cy: float
    cam_to_base: np.ndarray            # (4, 4)

    def pixel_to_base(self, x: float, y: float, depth_m: float) -> np.ndarray:
        """Lift a pixel plus its depth into a 3D point in the base frame."""
        p_cam = np.array([
            (x - self.cx) / self.fx * depth_m,
            (y - self.cy) / self.fy * depth_m,
            depth_m,
            1.0,
        ])
        return (np.asarray(self.cam_to_base, dtype=float) @ p_cam)[:3]


class RobotBackend(Protocol):
    """What the tool layer needs. Deliberately small."""

    def list_cameras(self) -> list[str]: ...

    def get_image(self, camera: str) -> tuple[np.ndarray, float]:
        """(HxWx3 uint8 RGB, timestamp)."""

    def get_image_at(self, camera: str, t: float) -> tuple[np.ndarray, float]:
        """The frame nearest `t`, and its actual time.

        Exact in simulation, nearest-in-ring-buffer on hardware. The gap between
        requested and actual is what tells the caller how stale the view is.
        """

    def get_depth(self, camera: str) -> tuple[np.ndarray, float]:
        """(HxW depth in METRES, timestamp)."""

    def camera_model(self, camera: str) -> CameraModel:
        """Raise NotImplementedError when the camera is uncalibrated."""

    def get_state(self) -> dict[str, Any]:
        """arm_pos, arm_quat (xyzw), gripper_pos, timestamp."""

    def enqueue_waypoint(self, action: dict[str, Any]) -> str:
        """Non-blocking. Returns a handle."""

    def motion_status(self) -> dict[str, Any]: ...

    def stop(self) -> None: ...


class FakeBackend:
    """Deterministic stand-in with a real camera model, so the geometry in the
    tool layer is exercised without a simulator or a robot.
    """

    def __init__(self, cameras: tuple[str, ...] = ("base", "wrist"),
                 height: int = 256, width: int = 256,
                 calibrated: tuple[str, ...] = ("base",),
                 ready: bool = True) -> None:
        self._cameras = list(cameras)
        self.height, self.width = height, width
        self._calibrated = set(calibrated)
        self.ready = ready
        self._queue: list[dict[str, Any]] = []
        self._handles = 0
        self._t = 1000.0
        self._state = {
            "arm_pos": np.array([0.4, 0.0, 0.3]),
            "arm_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            "gripper_pos": 0.0,
        }

    def list_cameras(self) -> list[str]:
        return list(self._cameras)

    def _synth(self, camera: str) -> np.ndarray:
        if camera not in self._cameras:
            raise KeyError(f"unknown camera {camera!r}; have {self._cameras}")
        if not self.ready:
            raise RuntimeError(f"camera {camera!r} has produced no frame yet")
        img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        img[:, :, self._cameras.index(camera) % 3] = 128
        return img

    def get_image(self, camera: str) -> tuple[np.ndarray, float]:
        return self._synth(camera), self._t

    def get_image_at(self, camera: str, t: float) -> tuple[np.ndarray, float]:
        # Quantized to 30 fps, like a real ring buffer, so the gap is non-zero.
        return self._synth(camera), round(t * 30.0) / 30.0

    def get_depth(self, camera: str) -> tuple[np.ndarray, float]:
        self._synth(camera)                       # same validation
        return np.full((self.height, self.width), 0.5, dtype=np.float32), self._t

    def camera_model(self, camera: str) -> CameraModel:
        if camera not in self._calibrated:
            raise NotImplementedError(f"camera {camera!r} is not calibrated")
        # Identity pose, so base coordinates equal camera coordinates.
        return CameraModel(fx=128.0, fy=128.0, cx=128.0, cy=128.0,
                           cam_to_base=np.eye(4))

    def get_state(self) -> dict[str, Any]:
        return {**{k: v.copy() if isinstance(v, np.ndarray) else v
                   for k, v in self._state.items()},
                "timestamp": self._t}

    def enqueue_waypoint(self, action: dict[str, Any]) -> str:
        self._handles += 1
        handle = f"wp_{self._handles:06d}"
        self._queue.append({"handle": handle, **action})
        self._state["arm_pos"] = np.asarray(action["arm_pos"], dtype=float)
        self._state["arm_quat"] = np.asarray(action["arm_quat"], dtype=float)
        self._state["gripper_pos"] = float(action["gripper_pos"])
        return handle

    def motion_status(self) -> dict[str, Any]:
        return {"queued": len(self._queue), "is_moving": False,
                "last_handle": self._queue[-1]["handle"] if self._queue else None}

    def stop(self) -> None:
        self._queue.clear()


class SimBackend:
    """ManiSkill 3 / SAPIEN, which is what RoboMME runs on.

    Not implemented: mani_skill is not installed anywhere on this machine, and
    the last time this layer was written against an API that could not be run,
    three of the guesses were wrong. It stays a stub until the environment is
    installed and each call can be checked.

    What it needs to supply, and where ManiSkill has it:
      frames and depth   obs["sensor_data"][cam]["rgb"] / ["depth"]
      camera model       obs["sensor_param"][cam]["intrinsic_cv"] and
                         ["cam2world_gl"] / ["extrinsic_cv"]
      state              the Panda agent's end-effector pose
      waypoints          control_mode "pd_ee_pose" or "pd_ee_delta_pose",
                         which run IK per step and do no path planning, so the
                         waypoint sequence is the path (docs/DESIGN.md 1.5)

    Do NOT drive it through EndeffectorDemonstrationWrapper: that instantiates
    PandaArmMotionPlanningSolver, which would choose the path itself and put
    the planner ceiling back in the loop.
    """

    def __init__(self, env: Any, **kwargs: Any) -> None:
        raise NotImplementedError("TODO: install mani_skill, then write this against a live env")


class RealBackend:
    """The real robot, reached through repos/robot-controller.

    Not implemented, and blocked on two things rather than on effort:

    1. The controller has no waypoint queue yet; an MCP move_to must feed that
       queue, never call env.step() directly, since the 10 Hz control loop owns
       stepping.
    2. There is no camera calibration in that repo -- no intrinsics, no
       hand-eye extrinsics -- so camera_model() cannot be answered and
       pixel_to_3d stays unavailable on hardware. Relative pose deltas, anchored
       on the current pose, are the only channel that needs no calibration.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("TODO: needs a waypoint queue and hand-eye calibration")
