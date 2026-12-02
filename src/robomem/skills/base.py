"""Canonical short-horizon robot skill execution types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.skill import ArmName, FailureCode, SemanticTarget, SkillRequest, SkillResult
from ..core.types import Observation
from ..perception.grounding import GroundedTarget
from ..perception.destination import GroundedDestination
from ..perception.target_track import TargetTrack
from ..perception.wrist_refinement import RefinementPurpose, WristRefinement
from ..policy.target_confirmation import TargetConfirmation


@dataclass(frozen=True)
class PoseTarget:
    """An absolute pose in a named frame, with quaternion order explicitly xyzw."""

    position_m: np.ndarray
    quaternion_xyzw: np.ndarray
    frame: str = "world"

    def __post_init__(self) -> None:
        position = np.asarray(self.position_m, dtype=float)
        quaternion = np.asarray(self.quaternion_xyzw, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("position_m must contain three finite values")
        if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
            raise ValueError("quaternion_xyzw must contain four finite values")
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1e-12:
            raise ValueError("quaternion_xyzw must have non-zero norm")
        if not self.frame:
            raise ValueError("pose frame must be named")
        object.__setattr__(self, "position_m", position.copy())
        object.__setattr__(self, "quaternion_xyzw", quaternion / norm)


@dataclass(frozen=True)
class ArmCommand:
    pose: PoseTarget
    gripper: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.gripper):
            raise ValueError("gripper command must be finite")


@dataclass(frozen=True)
class ActionStep:
    commands: dict[ArmName, ArmCommand]


@dataclass(frozen=True)
class ActionChunk:
    steps: tuple[ActionStep, ...]
    phase: str
    cost: float = 0.0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("an action chunk must contain at least one step")
        if not self.phase:
            raise ValueError("an action chunk must name its phase")
        if not np.isfinite(self.cost):
            raise ValueError("action chunk cost must be finite")


class MotionBackend(Protocol):
    def plan_pose(
        self,
        arm: ArmName,
        target_pose: PoseTarget,
        current_state: dict,
    ) -> ActionChunk | FailureCode: ...


class GripperBackend(Protocol):
    """Embodiment-specific conversion and observable finger-state semantics."""

    def open_command(self, arm: ArmName) -> float: ...

    def close_command(self, arm: ArmName) -> float: ...

    def object_between_fingers(
        self,
        arm: ArmName,
        before_state: dict,
        after_state: dict,
    ) -> bool | None: ...


class TargetTracker(Protocol):
    def locate(
        self,
        observation: Observation,
        semantic_target: SemanticTarget,
        *,
        reference_world_m: np.ndarray | None = None,
        camera: str | None = None,
    ) -> GroundedTarget | None: ...


@runtime_checkable
class ExecutionBackend(Protocol):
    """Embodiment execution profile consumed by the generic skill machine.

    The backend owns robot-specific motion/gripper implementations, safety
    bounds, and tool orientation profiles.  It deliberately has no task-name
    input: benchmark semantics remain above the execution boundary.
    """

    motion: MotionBackend
    gripper: GripperBackend
    max_chunk_steps: int
    max_phase_replans: int
    max_cartesian_step_m: float
    close_settle_steps: int
    pregrasp_clearance_m: float
    approach_clearance_m: float
    tool_contact_offset_m: float
    top_down_tilt_rad: float
    lift_distance_m: float
    attachment_tolerance_m: float
    minimum_lift_progress_m: float
    place_containment_tolerance_m: float
    top_down_quaternions_xyzw: dict[ArmName, np.ndarray]


@dataclass(frozen=True, init=False)
class PrecontactRefinementRequest:
    purpose: RefinementPurpose
    target: TargetTrack | GroundedDestination
    arm: ArmName
    active_wrist_camera: str
    observation_id: str
    observation_version: int
    allow_view_alignment: bool = True

    def __init__(
        self,
        target: TargetTrack | GroundedDestination | None = None,
        arm: ArmName = ArmName.AUTO,
        active_wrist_camera: str = "",
        observation_id: str = "",
        observation_version: int = -1,
        allow_view_alignment: bool = True,
        *,
        purpose: RefinementPurpose = RefinementPurpose.GRASP,
        track: TargetTrack | None = None,
    ) -> None:
        if target is not None and track is not None:
            raise ValueError("provide target or track, not both")
        value = track if target is None else target
        purpose = RefinementPurpose(purpose)
        if purpose is RefinementPurpose.GRASP and not isinstance(value, TargetTrack):
            raise ValueError("grasp refinement requires a TargetTrack")
        if purpose is not RefinementPurpose.GRASP and not isinstance(
            value, GroundedDestination
        ):
            raise ValueError(f"{purpose.value} refinement requires GroundedDestination")
        object.__setattr__(self, "purpose", purpose)
        object.__setattr__(self, "target", value)
        object.__setattr__(self, "arm", arm)
        object.__setattr__(self, "active_wrist_camera", active_wrist_camera)
        object.__setattr__(self, "observation_id", observation_id)
        object.__setattr__(self, "observation_version", observation_version)
        object.__setattr__(self, "allow_view_alignment", allow_view_alignment)
        if self.arm not in (ArmName.LEFT, ArmName.RIGHT):
            raise ValueError("precontact refinement requires one concrete arm")
        expected_camera = f"{self.arm.value}_wrist"
        if self.active_wrist_camera != expected_camera:
            raise ValueError(f"active_wrist_camera must be {expected_camera!r}")
        if not str(self.observation_id).strip():
            raise ValueError("observation_id must not be empty")
        if isinstance(self.observation_version, bool) or self.observation_version < 0:
            raise ValueError("observation_version must be a non-negative integer")
        if not isinstance(self.allow_view_alignment, bool):
            raise ValueError("allow_view_alignment must be boolean")

    @property
    def track(self) -> TargetTrack | None:
        return self.target if isinstance(self.target, TargetTrack) else None


@dataclass(frozen=True)
class PrecontactRefinementFeedback:
    confirmation: TargetConfirmation | None = None
    refinement: WristRefinement | None = None
    failure_code: FailureCode | None = None
    message: str = ""
    purpose: RefinementPurpose = RefinementPurpose.GRASP

    def __post_init__(self) -> None:
        purpose = RefinementPurpose(self.purpose)
        object.__setattr__(self, "purpose", purpose)
        if self.failure_code is None:
            if purpose is RefinementPurpose.GRASP and (
                self.confirmation is None
                or not self.confirmation.target_confirmed
                or self.confirmation.reacquire
            ):
                raise ValueError("accepted grasp feedback requires confirmed target identity")
            if self.refinement is None:
                raise ValueError("accepted feedback requires local metric refinement")
            if self.refinement.purpose is not purpose:
                raise ValueError("feedback purpose must match its refinement")
        elif self.refinement is not None:
            raise ValueError("failed refinement feedback must not contain a refined pose")


PregraspRefinementRequest = PrecontactRefinementRequest
PregraspRefinementFeedback = PrecontactRefinementFeedback


class SkillMachine(ABC):
    @abstractmethod
    def start(
        self,
        request: SkillRequest,
        target: GroundedTarget | TargetTrack | None,
        observation: Observation,
    ) -> ActionChunk | SkillResult: ...

    @abstractmethod
    def advance(
        self, observation: Observation
    ) -> ActionChunk | PregraspRefinementRequest | SkillResult: ...


@runtime_checkable
class RefinableSkillMachine(Protocol):
    @property
    def active_track(self) -> TargetTrack | None: ...

    def apply_pregrasp_refinement(
        self,
        feedback: PregraspRefinementFeedback,
        observation: Observation,
    ) -> ActionChunk | SkillResult: ...


__all__ = [
    "ActionChunk",
    "ActionStep",
    "ArmCommand",
    "ExecutionBackend",
    "GripperBackend",
    "MotionBackend",
    "PoseTarget",
    "PrecontactRefinementFeedback",
    "PrecontactRefinementRequest",
    "PregraspRefinementFeedback",
    "PregraspRefinementRequest",
    "RefinableSkillMachine",
    "SkillMachine",
    "TargetTracker",
]
