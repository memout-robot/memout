"""Dual-Franka execution profile and backward-compatible skill constructor."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from ..core.skill import ArmName
from .base import GripperBackend, MotionBackend, TargetTracker
from .manipulation import ManipulationSkillMachine, SUPPORTED


# RMBench Franka EE actions use wxyz on the wire; PoseTarget stores xyzw.
# These are generic top-down tool profiles for the dual-Panda embodiment.
TOP_DOWN_QUATERNION_XYZW = {
    ArmName.LEFT: np.array([0.353564, -0.61239, -0.353524, -0.61239]),
    ArmName.RIGHT: np.array([0.61239, -0.353524, -0.61239, -0.353523]),
}


class FrankaExecutionBackend:
    """Robot-specific dependencies, limits, and tool profiles.

    It never receives a benchmark task name.  The manipulation machine owns
    semantic phase transitions while this object supplies only embodiment
    execution facts.
    """

    def __init__(
        self,
        motion: MotionBackend,
        gripper: GripperBackend,
        *,
        max_chunk_steps: int = 8,
        max_phase_replans: int = 12,
        max_cartesian_step_m: float = 0.05,
        close_settle_steps: int = 40,
        free_space_single_command: bool = False,
        pregrasp_clearance_m: float = 0.10,
        approach_clearance_m: float = 0.02,
        tool_contact_offset_m: float = 0.12,
        top_down_tilt_rad: float = 0.10,
        lift_distance_m: float = 0.10,
        attachment_tolerance_m: float = 0.04,
        minimum_lift_progress_m: float = 0.01,
        place_containment_tolerance_m: float = 0.005,
        place_center_tolerance_m: float | None = None,
        top_down_quaternions_xyzw: Mapping[ArmName, np.ndarray] | None = None,
        press_clearance_m: float = 0.05,
        press_depth_m: float = 0.02,
        minimum_press_depth_m: float = 0.004,
    ) -> None:
        self.motion = motion
        self.gripper = gripper
        self.max_chunk_steps = max_chunk_steps
        self.max_phase_replans = max_phase_replans
        self.max_cartesian_step_m = max_cartesian_step_m
        self.close_settle_steps = close_settle_steps
        self.free_space_single_command = free_space_single_command
        self.pregrasp_clearance_m = pregrasp_clearance_m
        self.approach_clearance_m = approach_clearance_m
        self.tool_contact_offset_m = tool_contact_offset_m
        self.top_down_tilt_rad = top_down_tilt_rad
        self.lift_distance_m = lift_distance_m
        self.attachment_tolerance_m = attachment_tolerance_m
        self.minimum_lift_progress_m = minimum_lift_progress_m
        self.place_containment_tolerance_m = place_containment_tolerance_m
        self.place_center_tolerance_m = place_center_tolerance_m
        self.press_clearance_m = press_clearance_m
        self.press_depth_m = press_depth_m
        self.minimum_press_depth_m = minimum_press_depth_m
        profiles = top_down_quaternions_xyzw or TOP_DOWN_QUATERNION_XYZW
        self.top_down_quaternions_xyzw = {
            arm: np.asarray(value, dtype=float).copy() for arm, value in profiles.items()
        }
        if set(self.top_down_quaternions_xyzw) != {ArmName.LEFT, ArmName.RIGHT}:
            raise ValueError("Franka top-down profiles must define left and right arms")


class FrankaSkillMachine(ManipulationSkillMachine):
    """Compatibility constructor for existing RMBench bootstrap/config callers."""

    def __init__(
        self,
        motion: MotionBackend,
        gripper: GripperBackend,
        tracker: TargetTracker,
        **execution_settings,
    ) -> None:
        super().__init__(
            FrankaExecutionBackend(motion, gripper, **execution_settings),
            tracker,
        )


__all__ = [
    "FrankaExecutionBackend",
    "FrankaSkillMachine",
    "SUPPORTED",
    "TOP_DOWN_QUATERNION_XYZW",
]
