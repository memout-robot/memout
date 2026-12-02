"""Benchmark-independent short-horizon manipulation state machine."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core.action import quat_conj, quat_mul, quat_normalize, quat_rotate
from ..core.skill import (
    ArmName,
    FailureCode,
    SemanticTarget,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
)
from ..core.types import Observation
from ..perception.grounding import GroundedTarget
from ..perception.destination import GroundedDestination
from ..perception.target_track import TargetTrack, TrackState
from ..perception.wrist_refinement import RefinementPurpose
from .base import (
    ActionChunk,
    ActionStep,
    ArmCommand,
    ExecutionBackend,
    GripperBackend,
    MotionBackend,
    PoseTarget,
    PregraspRefinementFeedback,
    PregraspRefinementRequest,
    PrecontactRefinementFeedback,
    PrecontactRefinementRequest,
    SkillMachine,
    TargetTracker,
)
from .request_validation import (
    ManipulationLimits,
    TargetRole,
    role_for_request,
    validate_manipulation_request,
)


SUPPORTED = frozenset(
    {
        SkillName.OBSERVE,
        SkillName.REACH,
        SkillName.GRASP,
        SkillName.LIFT,
        SkillName.TRANSPORT,
        SkillName.PLACE,
        SkillName.PRESS,
        SkillName.ROTATE,
        SkillName.RELEASE,
        SkillName.DONE,
    }
)


@dataclass(frozen=True)
class ManipulationTarget:
    held_track: TargetTrack | None
    destination: GroundedDestination
    retreat_position_m: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.held_track is not None and not isinstance(self.held_track, TargetTrack):
            raise TypeError("held_track must be a TargetTrack or None")
        if not isinstance(self.destination, GroundedDestination):
            raise TypeError("destination must be a GroundedDestination")
        if self.retreat_position_m is not None:
            value = np.asarray(self.retreat_position_m, dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError("retreat_position_m must be a finite 3-vector")
            object.__setattr__(self, "retreat_position_m", value.copy())


# A placed object this far from a free patch the planner merely pointed at is
# close enough; precision matters where an object is being put back.
PLACE_LOOSE_CENTRE_TOLERANCE_M = 0.03

# Objects taller than this stay lifted over their grasp point after a grasp
# instead of being carried back to the rest position.
TALL_OBJECT_M = 0.07

# A transit carries the object at most this far above its pre-place hover.
TRANSIT_EXTRA_M = 0.05
PLACE_TOP_CLEARANCE_M = 0.15
MIN_PLACE_CLEARANCE_M = 0.03
TRANSIT_DROP_M = 0.03
PLACE_MIN_OBSERVED_HEIGHT_FRACTION = 0.3
RETREAT_MIN_LIFT_M = 0.04
PRESS_MIN_HOVER_M = 0.03

# Objects shorter than this let a stalled approach close proportionally
# farther above its goal (see _approach_stall_tolerance).
FLAT_OBJECT_HEIGHT_M = 0.03
# A footprint this close to square can be closed across either pair of
# sides; when the wrist cannot reach one yaw the other is tried.
NEAR_SQUARE_RATIO = 1.35
# A verified grasp's object rises at least this fraction of the lift.
LIFT_FOLLOW_FRACTION = 0.6
# How far a cover over an object may sit from the object's centre.
ENCLOSE_CENTRE_TOLERANCE_M = 0.015
# Largest mean-RGB distance between the grasped object and its post-lift
# sighting: a held object measured 29, a finger mistaken for a vial 169.
LIFT_APPEARANCE_MAX_RGB_GAP = 90.0
NEAR_SQUARE_MAX_SIDE_M = 0.07

# A place whose hover lies farther than this from the destination travels
# there as a transport does (lift, one leg, hover) before correcting.
PLACE_TRANSIT_THRESHOLD_M = 0.06

# Phases that move through free space between known poses; nothing is touched
# on the way, so the leg can be one planner command.
FREE_SPACE_PHASES = frozenset(
    {
        "pre_grasp",
        "grasp_success_retreat",
        "grasp_failure_retreat",
        "retreat_lift",
        "retreat_transit",
        "safe_lift",
        "transit",
        "pre_place",
        "rotate_transit",
    }
)

class ManipulationSkillMachine(SkillMachine):
    def __init__(
        self,
        execution: ExecutionBackend,
        tracker: TargetTracker,
        *,
        precontact_refinement: bool = True,
    ) -> None:
        # When False the machine never hands control back to the runtime for
        # wrist-camera alignment or local correction: a locked global grasp
        # plan goes straight to approach, and place descends straight from the
        # pre-place pose.  Measured wrist corrections were sub-centimetre
        # (see docs/superpowers/specs/2026-10-09-rmbench-single-attempt-protocol-design.md).
        self.precontact_refinement = bool(precontact_refinement)
        self.execution = execution
        self.motion = execution.motion
        self.gripper = execution.gripper
        self.tracker = tracker
        self._tracker_checks_origin = callable(getattr(tracker, "origin_vacated", None))
        self.max_chunk_steps = int(execution.max_chunk_steps)
        self.max_phase_replans = int(execution.max_phase_replans)
        self.max_cartesian_step_m = float(execution.max_cartesian_step_m)
        self.close_settle_steps = int(execution.close_settle_steps)
        # Send free-space legs (to the pre-grasp hover, retreats, transits)
        # to their goal in one command instead of 4 cm hops.  Each hop costs
        # one of the evaluator's steps, and an environment-side planner solves
        # a whole leg better than many tiny problems from awkward poses.
        self.free_space_single_command = bool(
            getattr(execution, "free_space_single_command", False)
        )
        self.pregrasp_clearance_m = float(execution.pregrasp_clearance_m)
        self.approach_clearance_m = float(execution.approach_clearance_m)
        self.tool_contact_offset_m = float(execution.tool_contact_offset_m)
        self.top_down_tilt_rad = float(execution.top_down_tilt_rad)
        self.lift_distance_m = float(execution.lift_distance_m)
        self.attachment_tolerance_m = float(execution.attachment_tolerance_m)
        self.minimum_lift_progress_m = float(execution.minimum_lift_progress_m)
        # A placed object seen farther than this from a region or surface
        # destination's centre is not where the planner asked; the place fails
        # as uncontained so the harness picks it up and puts it down again.
        # None disables the check.
        place_center = getattr(execution, "place_center_tolerance_m", None)
        self.place_center_tolerance_m = None if place_center is None else float(place_center)
        self.place_containment_tolerance_m = float(
            execution.place_containment_tolerance_m
        )
        # Press profile: hover height above the button top, how far below the
        # observed top to push, and the minimum travel that counts as a press.
        self.press_clearance_m = float(getattr(execution, "press_clearance_m", 0.05))
        self.press_depth_m = float(getattr(execution, "press_depth_m", 0.02))
        self.minimum_press_depth_m = float(
            getattr(execution, "minimum_press_depth_m", 0.004)
        )
        # Closed fingertips may reach this much further than the nominal tool
        # offset; a stall higher than that is a planner failure, not contact.
        self.max_fingertip_extension_m = float(
            getattr(execution, "max_fingertip_extension_m", 0.08)
        )
        # The modelled contact assumes the fingertips clear the support.  For an
        # object shorter than the fingers they touch the support first and the
        # approach stalls this close to its goal with the jaws already around
        # the object; a stall farther away is a rejected goal.
        self.approach_stall_tolerance_m = float(
            getattr(execution, "approach_stall_tolerance_m", 0.008)
        )
        # The lift after a release must get this close to its clearance goal
        # before the arm moves sideways.
        self.retreat_lift_tolerance_m = float(
            getattr(execution, "retreat_lift_tolerance_m", 0.02)
        )
        # A wrist rotation keeps the end effector in place; the controller may
        # drift this much while turning.
        self.rotate_position_tolerance_m = float(
            getattr(execution, "rotate_position_tolerance_m", 0.01)
        )
        # A press descends in short vertical increments: a single deep goal
        # makes the planner sweep the arm and the fingertips skid off the cap.
        self.press_step_m = float(getattr(execution, "press_step_m", 0.03))
        try:
            tracker_parameters = inspect.signature(self.tracker.locate).parameters.values()
            self._tracker_accepts_reference = any(
                parameter.name == "reference_world_m"
                or parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in tracker_parameters
            )
        except (TypeError, ValueError):
            self._tracker_accepts_reference = False
        try:
            tracker_parameters = inspect.signature(self.tracker.locate).parameters.values()
            self._tracker_accepts_extents = any(
                parameter.name == "reference_extents_m"
                or parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in tracker_parameters
            )
        except (TypeError, ValueError):
            self._tracker_accepts_extents = False
        try:
            tracker_parameters = inspect.signature(self.tracker.locate).parameters.values()
            self._tracker_accepts_camera = any(
                parameter.name == "camera"
                or parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in tracker_parameters
            )
        except (TypeError, ValueError):
            self._tracker_accepts_camera = False
        finite_nonnegative = (
            self.pregrasp_clearance_m,
            self.approach_clearance_m,
            self.top_down_tilt_rad,
            self.place_containment_tolerance_m,
        )
        finite_positive = (
            self.max_cartesian_step_m,
            self.tool_contact_offset_m,
            self.lift_distance_m,
            self.attachment_tolerance_m,
            self.minimum_lift_progress_m,
        )
        if (
            self.max_chunk_steps < 1
            or self.max_phase_replans < 1
            or self.close_settle_steps < 1
            or not all(np.isfinite(value) and value >= 0.0 for value in finite_nonnegative)
            or not all(np.isfinite(value) and value > 0.0 for value in finite_positive)
            or self.top_down_tilt_rad >= np.pi / 4.0
            or self.minimum_lift_progress_m > self.lift_distance_m
        ):
            raise ValueError("execution limits must be finite and physically valid")
        self.request: SkillRequest | None = None
        self.target: GroundedTarget | None = None
        self._active_track: TargetTrack | None = None
        self.arm: ArmName | None = None
        self.phase: str | None = None
        self._before_close: Observation | None = None
        self._lift_start_target: GroundedTarget | None = None
        self._lift_start_pose: np.ndarray | None = None
        self._lift_start_quaternion: np.ndarray | None = None
        self._lift_goal_m: np.ndarray | None = None
        self._grasp_start_pose: PoseTarget | None = None
        self._pending_grasp_failure: SkillResult | None = None
        self._pending_grasp_success: SkillResult | None = None
        self._close_steps_remaining = 0
        self._refinement_requested = False
        self._refinement_applied = False
        self._alignment_applied = False
        self._held_track: TargetTrack | None = None
        self._destination: GroundedDestination | None = None
        self._tcp_to_object_offset_m = np.zeros(3, dtype=float)
        self._open_steps_remaining = 0
        self._phase_replans = 0
        self._approach_last_position_m: np.ndarray | None = None
        self._previous_descent_z_m: float | None = None
        self._press_pre_m: np.ndarray | None = None
        self._press_contact_m: np.ndarray | None = None
        self._press_goal_m: np.ndarray | None = None
        self._press_orientation: np.ndarray | None = None
        self._press_last_z: float | None = None
        self._press_depth_reached_m = 0.0
        self._press_stall_z: float | None = None
        self._press_start_m: np.ndarray | None = None
        self._press_start_quaternion: np.ndarray | None = None
        self._rotate_goal_quaternion: np.ndarray | None = None
        self._rotate_position_m: np.ndarray | None = None
        self._rotate_delta_rad = 0.0
        self._retreat_lift_goal_m: np.ndarray | None = None
        self._retreat_release_z = 0.0
        # Set once this skill has opened the gripper: from then on the arm is
        # no longer holding anything, whatever the held-track bookkeeping says.
        self._released = False

    @property
    def active_track(self) -> TargetTrack | None:
        return self._active_track

    @staticmethod
    def _state(observation: Observation) -> dict:
        if not isinstance(observation.state, dict):
            raise ValueError("dual-arm state is unavailable")
        return observation.state

    @staticmethod
    def _arm_state(state: dict, arm: ArmName) -> dict:
        arm_state = state.get(arm.value)
        if not isinstance(arm_state, dict):
            raise ValueError(f"{arm.value} arm state is unavailable")
        pose = np.asarray(arm_state.get("ee_pose", arm_state.get("tcp_pose")), dtype=float)
        if pose.shape != (7,) or not np.all(np.isfinite(pose)):
            raise ValueError(f"{arm.value}.ee_pose must be finite xyz+xyzw")
        return arm_state

    @classmethod
    def _pose(cls, state: dict, arm: ArmName) -> PoseTarget:
        arm_state = cls._arm_state(state, arm)
        raw_pose = arm_state.get("ee_pose")
        if raw_pose is None:
            raw_pose = arm_state["tcp_pose"]
        pose = np.asarray(raw_pose, dtype=float)
        return PoseTarget(pose[:3], pose[3:], frame="world")

    def _result(
        self,
        status: SkillStatus,
        *,
        failure: FailureCode | None = None,
        effects: dict[str, Any] | None = None,
        message: str = "",
    ) -> SkillResult:
        assert self.request is not None
        return SkillResult(
            status=status,
            skill=self.request.skill,
            arm=self.arm or self.request.arm,
            observed_effects=effects or {},
            failure_code=failure,
            message=message,
        )

    def _holding(self, arm: ArmName) -> bool:
        """Whether ``arm`` carries a verified object right now.

        While holding, every plan must command the gripper closed.  Echoing
        the measured width instead, as a bare plan does, takes the clamping
        force off: the object then slides under a wrist roll even though the
        wrist itself reaches its goal.
        """

        if self._released:
            # After the release the retreat must not close the fingers again:
            # they would catch the object just set down and drag it along.
            return False
        if self._held_track is not None and self._held_track.active_arm is arm:
            return True
        return (
            self._active_track is not None
            and self._active_track.state is TrackState.LIFTED
            and self._active_track.active_arm is arm
        )

    def _held_command(self, state: dict, arm: ArmName) -> ArmCommand:
        arm_state = self._arm_state(state, arm)
        return ArmCommand(self._pose(state, arm), float(arm_state.get("gripper", 0.0)))

    def _bound_chunk(
        self,
        raw: ActionChunk,
        state: dict,
        active: ArmName,
        phase: str,
    ) -> ActionChunk:
        steps = raw.steps[: self.max_chunk_steps]
        previous = {
            arm: self._pose(state, arm).position_m.copy()
            for arm in (ArmName.LEFT, ArmName.RIGHT)
        }
        idle = ArmName.LEFT if active is ArmName.RIGHT else ArmName.RIGHT
        idle_command = self._held_command(state, idle)
        bounded = []
        for raw_step in steps:
            commands: dict[ArmName, ArmCommand] = {idle: idle_command}
            requested = raw_step.commands.get(active, self._held_command(state, active))
            delta = requested.pose.position_m - previous[active]
            distance = float(np.linalg.norm(delta))
            if distance > self.max_cartesian_step_m:
                delta *= self.max_cartesian_step_m / distance
            position = previous[active] + delta
            commands[active] = ArmCommand(
                PoseTarget(position, requested.pose.quaternion_xyzw, requested.pose.frame),
                float(np.clip(requested.gripper, 0.0, 1.0)),
            )
            previous[active] = position
            bounded.append(ActionStep(commands=commands))
        return ActionChunk(tuple(bounded), phase=phase, cost=raw.cost, meta=dict(raw.meta))

    def _plan_one(
        self,
        arm: ArmName,
        position: np.ndarray,
        state: dict,
        phase: str,
        quaternion_xyzw: np.ndarray | None = None,
        gripper_command: float | None = None,
    ) -> ActionChunk | FailureCode:
        current_pose = self._pose(state, arm)
        quaternion = (
            current_pose.quaternion_xyzw
            if quaternion_xyzw is None
            else np.asarray(quaternion_xyzw, dtype=float)
        )
        target_pose = PoseTarget(position, quaternion, frame="world")
        raw = self.motion.plan_pose(arm, target_pose, state)
        if isinstance(raw, FailureCode):
            return raw
        bounded = self._bound_chunk(raw, state, arm, phase)
        if gripper_command is None and self._holding(arm):
            gripper_command = self.gripper.close_command(arm)
        if gripper_command is None:
            return bounded
        steps = []
        for step in bounded.steps:
            commands = dict(step.commands)
            active = commands[arm]
            commands[arm] = ArmCommand(active.pose, float(gripper_command))
            steps.append(ActionStep(commands))
        return ActionChunk(tuple(steps), bounded.phase, bounded.cost, dict(bounded.meta))

    def _plan_toward(
        self,
        arm: ArmName,
        final_position: np.ndarray,
        state: dict,
        phase: str,
        quaternion_xyzw: np.ndarray | None = None,
        gripper_command: float | None = None,
    ) -> ActionChunk | FailureCode:
        """Plan one bounded segment toward a farther Cartesian phase goal."""

        if self.free_space_single_command and phase in FREE_SPACE_PHASES:
            return self._plan_free_leg(
                arm, final_position, state, phase,
                quaternion_xyzw=quaternion_xyzw, gripper_command=gripper_command,
            )
        current = self._pose(state, arm).position_m
        final = np.asarray(final_position, dtype=float)
        delta = final - current
        distance = float(np.linalg.norm(delta))
        horizon = self.max_cartesian_step_m * self.max_chunk_steps
        if distance > horizon:
            # Stay just inside planners that compute their step count with ceil().
            segment = np.nextafter(horizon, 0.0)
            final = current + delta * (segment / distance)
        return self._plan_one(
            arm,
            final,
            state,
            phase,
            quaternion_xyzw=quaternion_xyzw,
            gripper_command=gripper_command,
        )

    def _plan_free_leg(
        self,
        arm: ArmName,
        final_position: np.ndarray,
        state: dict,
        phase: str,
        quaternion_xyzw: np.ndarray | None = None,
        gripper_command: float | None = None,
    ) -> ActionChunk | FailureCode:
        """One command to the goal: the environment's planner does the path."""

        current_pose = self._pose(state, arm)
        quaternion = (
            current_pose.quaternion_xyzw
            if quaternion_xyzw is None
            else np.asarray(quaternion_xyzw, dtype=float)
        )
        raw = self.motion.plan_pose(
            arm, PoseTarget(np.asarray(final_position, dtype=float), quaternion, frame="world"), state
        )
        if isinstance(raw, FailureCode):
            return raw
        idle = ArmName.LEFT if arm is ArmName.RIGHT else ArmName.RIGHT
        idle_command = self._held_command(state, idle)
        held = self._held_command(state, arm)
        if gripper_command is None and self._holding(arm):
            gripper_command = self.gripper.close_command(arm)
        gripper = float(held.gripper) if gripper_command is None else float(gripper_command)
        steps = []
        for raw_step in raw.steps[: self.max_chunk_steps]:
            requested = raw_step.commands.get(arm, held)
            steps.append(
                ActionStep(
                    {idle: idle_command, arm: ArmCommand(requested.pose, float(np.clip(gripper, 0.0, 1.0)))}
                )
            )
        if not steps:
            return FailureCode.PLANNING_FAILED
        return ActionChunk(tuple(steps), phase=phase, cost=raw.cost, meta=dict(raw.meta))

    def _at_position(
        self,
        state: dict,
        arm: ArmName,
        position: np.ndarray,
        tolerance_m: float | None = None,
    ) -> bool:
        if tolerance_m is None:
            # Physics controllers normally settle with a small non-zero pose
            # residual.  Tie completion to the execution resolution while
            # retaining a conservative 2 mm floor for real Franka state.
            tolerance_m = max(0.002, 0.05 * self.max_cartesian_step_m)
        return bool(
            np.linalg.norm(self._pose(state, arm).position_m - position)
            <= tolerance_m
        )

    def _at_pose(
        self,
        state: dict,
        arm: ArmName,
        position: np.ndarray,
        quaternion_xyzw: np.ndarray,
        *,
        position_tolerance_m: float | None = None,
        orientation_tolerance_rad: float = np.deg2rad(5.0),
    ) -> bool:
        if not self._at_position(state, arm, position, position_tolerance_m):
            return False
        current = self._pose(state, arm).quaternion_xyzw
        target = quat_normalize(np.asarray(quaternion_xyzw, dtype=float))
        # Unit quaternions q and -q encode the same physical orientation.
        similarity = float(np.clip(abs(np.dot(current, target)), 0.0, 1.0))
        angular_error = 2.0 * float(np.arccos(similarity))
        return angular_error <= float(orientation_tolerance_rad)

    def _at_place_contact(
        self,
        state: dict,
        arm: ArmName,
        position: np.ndarray,
    ) -> bool:
        """Require a geometrically safe planar pose after one contact descent."""

        current = self._pose(state, arm).position_m
        controller_tolerance_m = max(0.002, 0.05 * self.max_cartesian_step_m)
        if self._held_track is None or self._destination is None:
            planar_tolerance_m = np.full(2, controller_tolerance_m)
        else:
            support_extent_m = np.ptp(
                self._destination.support_bounds_xy_m, axis=0
            )
            object_extent_m = np.asarray(
                self._held_track.grounding.extents[:2], dtype=float
            )
            if self._destination.role is TargetRole.PART:
                # PART placement accepts either footprint relation.  In the
                # common cover-on-block case the held object is larger, so its
                # excess half-width is the safe centering slack.
                center_slack_m = np.maximum(
                    0.0,
                    0.5 * np.abs(support_extent_m - object_extent_m),
                )
            else:
                center_slack_m = np.maximum(
                    0.0, 0.5 * (support_extent_m - object_extent_m)
                )
            # Reserve the same safety band used by post-release containment and
            # cap contact compliance independently of unusually large supports.
            planar_tolerance_m = np.maximum(
                controller_tolerance_m,
                np.minimum(
                    0.015,
                    np.maximum(
                        0.0,
                        center_slack_m - self.place_containment_tolerance_m,
                    ),
                ),
            )
        return bool(
            np.all(
                np.abs(current[:2] - np.asarray(position, dtype=float)[:2])
                <= planar_tolerance_m
            )
        )

    def _place_vertical_contact_tolerance_m(self) -> float:
        object_height_m = (
            0.0
            if self._held_track is None
            else float(abs(self._held_track.grounding.extents[2]))
        )
        return max(
            0.002,
            min(0.015, 0.5 * object_height_m),
        )

    def _top_down_orientation(self, arm: ArmName, target: GroundedTarget) -> np.ndarray:
        """Align the finger length with the target's dominant tabletop axis.

        RGB-D PCA has an arbitrary axis sign, and a parallel-jaw gripper is
        symmetric under a 180-degree yaw.  Choose the equivalent sign nearest
        the arm's known-reachable RMBench top-down orientation.
        """

        base = np.asarray(self.execution.top_down_quaternions_xyzw[arm], dtype=float)
        grasp_axes = getattr(target, "grasp_axes", None)
        axes = np.asarray(target.principal_axes if grasp_axes is None else grasp_axes, dtype=float)
        if axes.shape != (3, 3) or not np.all(np.isfinite(axes)):
            return base.copy()
        horizontal = None
        for axis in axes:
            candidate = np.asarray(axis[:2], dtype=float)
            norm = float(np.linalg.norm(candidate))
            if norm >= 0.5:
                horizontal = candidate / norm
                break
        if horizontal is None:
            return base.copy()
        if getattr(self, "_grasp_quarter_turn", False):
            horizontal = np.array([-horizontal[1], horizontal[0]])

        base_finger_axis = quat_rotate(base, np.array([0.0, 0.0, 1.0]))[:2]
        base_norm = float(np.linalg.norm(base_finger_axis))
        if base_norm <= 1e-9:
            return base.copy()
        base_finger_axis /= base_norm
        if float(np.dot(base_finger_axis, horizontal)) < 0.0:
            horizontal = -horizontal
        cross = base_finger_axis[0] * horizontal[1] - base_finger_axis[1] * horizontal[0]
        dot = float(np.clip(np.dot(base_finger_axis, horizontal), -1.0, 1.0))
        yaw = float(np.arctan2(cross, dot))
        yaw_quaternion = np.array([0.0, 0.0, np.sin(yaw / 2.0), np.cos(yaw / 2.0)])
        aligned = quat_normalize(quat_mul(yaw_quaternion, base))
        half_tilt = -0.5 * self.top_down_tilt_rad
        local_tilt = np.array([0.0, np.sin(half_tilt), 0.0, np.cos(half_tilt)])
        return quat_normalize(quat_mul(aligned, local_tilt))

    def _looks_like_lift_target(self, candidate: GroundedTarget) -> bool:
        """Reject a post-lift sighting whose colour is not the grasped object's.

        A wrist view of a missed tiny object shows the fingers right where the
        object should be (a black finger was taken for a 1 cm vial).
        """

        reference = getattr(self._lift_start_target, "mean_rgb", None)
        seen = getattr(candidate, "mean_rgb", None)
        if reference is None or seen is None:
            return True
        gap = float(np.linalg.norm(np.asarray(seen, float) - np.asarray(reference, float)))
        return gap <= LIFT_APPEARANCE_MAX_RGB_GAP

    @staticmethod
    def _near_square(target: GroundedTarget | None) -> bool:
        if target is None:
            return False
        if getattr(target, "grasp_axes", None) is not None:
            # a handle or a crowded object fixes the closing direction
            return False
        sides = np.sort(np.abs(np.asarray(target.extents, dtype=float)[:2]))
        if not np.all(np.isfinite(sides)) or sides[0] <= 1e-6:
            return False
        return bool(sides[1] <= NEAR_SQUARE_MAX_SIDE_M and sides[1] / sides[0] <= NEAR_SQUARE_RATIO)

    def _grasp_position(
        self,
        target: GroundedTarget,
        orientation_xyzw: np.ndarray,
        clearance_m: float,
        semantic_part: str | None = None,
    ) -> np.ndarray:
        anchor = np.asarray(target.top_surface, dtype=float).copy()
        normalized_part = " ".join(str(semantic_part or "").lower().split())
        raised_part = (
            "top handle" in normalized_part
            or "raised handle" in normalized_part
            or "top knob" in normalized_part
            or normalized_part == "knob"
        )
        center = np.asarray(target.world_centroid, dtype=float)
        if raised_part:
            top_gap_m = float(anchor[2] - center[2])
            if top_gap_m >= 0.006:
                # A wrist view often resolves a small raised handle that contributed
                # too few pixels to the global top estimate.  Parallel jaws should
                # close around the protrusion's side, halfway between its base proxy
                # (the robust object-surface median) and its visible top.
                anchor[2] = 0.5 * float(center[2] + anchor[2])
            elif "wrist" in str(target.source_camera).lower():
                # A top-facing RGB-D view can densely sample the lid roof while only
                # sparsely seeing its sides, collapsing the surface median onto the
                # top even though the vertical extent remains valid.  Move the jaw
                # center slightly below that roof instead of closing above it.
                vertical_extent_m = float(abs(target.extents[2]))
                anchor[2] -= min(0.015, 0.125 * vertical_extent_m)
        approach_axis = quat_rotate(orientation_xyzw, np.array([1.0, 0.0, 0.0]))
        return anchor - approach_axis * (
            self.tool_contact_offset_m + float(clearance_m)
        )

    def _select_and_plan(
        self,
        requested_arm: ArmName,
        position: np.ndarray,
        state: dict,
        phase: str,
        top_down: bool = False,
        grounded_target: GroundedTarget | None = None,
        top_down_clearance_m: float | None = None,
        semantic_part: str | None = None,
    ) -> ActionChunk | SkillResult:
        candidates = (
            (ArmName.LEFT, ArmName.RIGHT)
            if requested_arm is ArmName.AUTO
            else (requested_arm,)
        )
        if any(arm not in (ArmName.LEFT, ArmName.RIGHT) for arm in candidates):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="this skill requires one concrete arm",
            )
        plans: list[tuple[ArmName, ActionChunk]] = []
        failures: list[FailureCode] = []
        for arm in candidates:
            orientation = (
                self._top_down_orientation(arm, grounded_target)
                if top_down and grounded_target is not None
                else None
            )
            candidate_position = position
            if (
                orientation is not None
                and grounded_target is not None
                and top_down_clearance_m is not None
            ):
                candidate_position = self._grasp_position(
                    grounded_target,
                    orientation,
                    top_down_clearance_m,
                    semantic_part,
                )
            planner = self._plan_toward if top_down else self._plan_one
            planned = planner(
                arm,
                candidate_position,
                state,
                phase,
                quaternion_xyzw=orientation,
                gripper_command=(
                    self.gripper.open_command(arm) if top_down else None
                ),
            )
            if isinstance(planned, FailureCode):
                failures.append(planned)
            else:
                plans.append((arm, planned))
        if not plans:
            self.arm = requested_arm
            failure = (
                FailureCode.UNREACHABLE_TARGET
                if requested_arm is ArmName.AUTO
                else failures[0]
            )
            return self._result(SkillStatus.FAILED, failure=failure, message="no reachable plan")
        self.arm, chosen = min(plans, key=lambda item: item[1].cost)
        self.phase = phase
        return chosen

    def _hold_chunk(
        self,
        observation: Observation,
        arm: ArmName,
        phase: str,
        gripper: float | None = None,
    ) -> ActionChunk:
        state = self._state(observation)
        commands = {
            side: self._held_command(state, side) for side in (ArmName.LEFT, ArmName.RIGHT)
        }
        if gripper is not None:
            commands[arm] = ArmCommand(commands[arm].pose, float(np.clip(gripper, 0.0, 1.0)))
        self.phase = phase
        return ActionChunk((ActionStep(commands),), phase=phase)

    def _begin_grasp_failure_retreat(
        self,
        result: SkillResult,
        state: dict,
    ) -> ActionChunk | SkillResult:
        """Clear a failed grasp and restore its public start pose before reporting."""

        if self._active_track is not None:
            self._active_track = replace(
                self._active_track,
                state=TrackState.INVALID,
            )
        if self.arm not in (ArmName.LEFT, ArmName.RIGHT) or self._grasp_start_pose is None:
            return result
        self._pending_grasp_failure = result
        self._phase_replans = 0
        planned = self._plan_toward(
            self.arm,
            self._grasp_start_pose.position_m,
            state,
            "grasp_failure_retreat",
            quaternion_xyzw=self._grasp_start_pose.quaternion_xyzw,
            gripper_command=self.gripper.open_command(self.arm),
        )
        if isinstance(planned, FailureCode):
            self._pending_grasp_failure = None
            return replace(
                result,
                observed_effects={
                    **result.observed_effects,
                    "failure_retreat_code": planned.value,
                },
            )
        self.phase = "grasp_failure_retreat"
        return planned

    def _advance_grasp_failure_retreat(
        self,
        state: dict,
    ) -> ActionChunk | SkillResult:
        assert self.arm in (ArmName.LEFT, ArmName.RIGHT)
        assert self._grasp_start_pose is not None
        assert self._pending_grasp_failure is not None
        if self._at_position(state, self.arm, self._grasp_start_pose.position_m):
            result = self._pending_grasp_failure
            self._pending_grasp_failure = None
            return result
        if self._phase_replans >= self.max_phase_replans:
            result = replace(
                self._pending_grasp_failure,
                observed_effects={
                    **self._pending_grasp_failure.observed_effects,
                    "failure_retreat_code": FailureCode.EXECUTION_TIMEOUT.value,
                },
            )
            self._pending_grasp_failure = None
            return result
        self._phase_replans += 1
        planned = self._plan_toward(
            self.arm,
            self._grasp_start_pose.position_m,
            state,
            "grasp_failure_retreat",
            quaternion_xyzw=self._grasp_start_pose.quaternion_xyzw,
            gripper_command=self.gripper.open_command(self.arm),
        )
        if isinstance(planned, FailureCode):
            result = replace(
                self._pending_grasp_failure,
                observed_effects={
                    **self._pending_grasp_failure.observed_effects,
                    "failure_retreat_code": planned.value,
                },
            )
            self._pending_grasp_failure = None
            return result
        return planned

    def _success_retreat_position(self, state: dict) -> np.ndarray:
        """Pre-skill xy, but never below the height the object was lifted to.

        Embodiments whose rest pose sits close to the table (ALOHA) would
        otherwise carry a freshly lifted object back down, undoing the lift
        the skill just verified.
        """

        assert self.arm is not None and self._grasp_start_pose is not None
        current = self._pose(state, self.arm).position_m
        height = 0.0 if self.target is None else float(abs(np.asarray(self.target.extents, dtype=float)[2]))
        if not self.precontact_refinement and height > TALL_OBJECT_M:
            # A tall object (a lid) carried back to the rest position hangs so
            # high and so far out that the arm cannot reach the next place
            # from there; it waits lifted over where it was taken from.
            return np.asarray(current, dtype=float).copy()
        target = np.asarray(self._grasp_start_pose.position_m, dtype=float).copy()
        floor = float(current[2])
        if self._lift_goal_m is not None:
            floor = max(floor, float(self._lift_goal_m[2]))
        target[2] = max(target[2], floor)
        return target

    # ------------------------------------------------------------------
    # press: hover above the pointed-at button, push down, lift off
    # ------------------------------------------------------------------

    # A press pushes straight down.  The embodiment's closed fingertips may
    # extend well past the nominal tool offset (ALOHA: about 6 cm), so the
    # height of first contact is measured, not modelled: descend until the arm
    # stalls, then push on from there and count the travel the button gives.
    PRESS_QUATERNION_XYZW = np.array([0.0, 0.70710678, 0.0, 0.70710678])

    # ------------------------------------------------------------------
    # rotate: turn the held object about vertical without moving it
    # ------------------------------------------------------------------

    def _start_rotate(self, state: dict) -> ActionChunk | SkillResult:
        """Turn the wrist by ``yaw_delta_rad`` about world vertical, in place.

        The held object hangs on the tool axis, so a world-z rotation of the
        end-effector orientation turns the object by the same angle without
        translating it.  The harness supplies the delta from the headings of
        the held object and of the reference; the machine only executes it.
        """

        arm = self.request.arm
        if arm is ArmName.AUTO and self._active_track is not None:
            arm = self._active_track.active_arm or ArmName.AUTO
        if arm not in (ArmName.LEFT, ArmName.RIGHT):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="rotate needs the arm that holds the object",
            )
        self.arm = arm
        try:
            delta = float(self.request.parameters["yaw_delta_rad"])
        except (KeyError, TypeError, ValueError):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="rotate needs yaw_delta_rad",
            )
        if not np.isfinite(delta):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="yaw_delta_rad must be finite",
            )
        pose = self._pose(state, arm)
        half = 0.5 * delta
        yaw_quaternion = np.array([0.0, 0.0, np.sin(half), np.cos(half)])
        self._rotate_goal_quaternion = quat_normalize(
            quat_mul(yaw_quaternion, pose.quaternion_xyzw)
        )
        position = np.asarray(pose.position_m, dtype=float).copy()
        # The arm rests folded at the table edge after a grasp, where a large
        # wrist roll makes the planner swing the whole arm and stop short.
        # Above the grasp point, where the tool hangs vertically over the
        # table, the same roll is one wrist motion and lands exactly.
        grasp_position = (
            None if self._active_track is None else self._active_track.grasp_position_m
        )
        if grasp_position is not None:
            position[:2] = np.asarray(grasp_position, dtype=float)[:2]
        self._rotate_position_m = position
        self._rotate_delta_rad = delta
        self._phase_replans = 0
        if abs(delta) < np.deg2rad(1.0):
            self.phase = "rotate"
            return self._rotate_result()
        if self._at_position(state, arm, position, self.rotate_position_tolerance_m):
            self.phase = "rotate"
            return self._plan_rotate(state)
        self.phase = "rotate_transit"
        return self._plan_rotate_transit(state)

    def _plan_rotate_transit(self, state: dict) -> ActionChunk | SkillResult:
        assert self.arm is not None and self._rotate_position_m is not None
        planned = self._plan_toward(self.arm, self._rotate_position_m, state, "rotate_transit")
        if isinstance(planned, FailureCode):
            return self._result(
                SkillStatus.FAILED,
                failure=planned,
                message="the planner rejected the move above the grasp point before rotating",
            )
        return planned

    def _plan_rotate(self, state: dict) -> ActionChunk | SkillResult:
        assert self.arm is not None
        assert self._rotate_position_m is not None
        assert self._rotate_goal_quaternion is not None
        planned = self._plan_one(
            self.arm,
            self._rotate_position_m,
            state,
            "rotate",
            quaternion_xyzw=self._rotate_goal_quaternion,
        )
        if isinstance(planned, FailureCode):
            return self._result(
                SkillStatus.FAILED,
                failure=planned,
                message="the planner rejected the rotated wrist pose",
            )
        return planned

    def _rotate_result(self) -> SkillResult:
        effects: dict[str, Any] = {
            "rotated": True,
            "yaw_delta_rad": float(self._rotate_delta_rad),
        }
        heading = self.request.parameters.get("heading_rad")
        if heading is not None:
            effects["heading_rad"] = float(heading)
        return self._result(SkillStatus.SUCCEEDED, effects=effects)

    def _advance_rotate(self, state: dict) -> ActionChunk | SkillResult:
        assert self.arm is not None
        assert self._rotate_position_m is not None
        assert self._rotate_goal_quaternion is not None
        if self.phase == "rotate_transit":
            if not self._at_position(
                state, self.arm, self._rotate_position_m, self.rotate_position_tolerance_m
            ):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="the arm did not get back above the grasp point to rotate",
                    )
                self._phase_replans += 1
                return self._plan_rotate_transit(state)
            self._phase_replans = 0
            self.phase = "rotate"
            return self._plan_rotate(state)
        if self._at_pose(
            state,
            self.arm,
            self._rotate_position_m,
            self._rotate_goal_quaternion,
            position_tolerance_m=self.rotate_position_tolerance_m,
        ):
            return self._rotate_result()
        if self._phase_replans >= self.max_phase_replans:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.EXECUTION_TIMEOUT,
                message="the wrist did not reach the rotated pose",
            )
        self._phase_replans += 1
        return self._plan_rotate(state)

    def _place_centre_tolerance_m(self) -> float | None:
        """How far a placed object may sit from the asked-for centre.

        The configured tolerance applies where precision is the point: a
        spot an object was picked up from.  A free patch the planner chose
        as a temporary spot gets the loose bound, and the harness may pass a
        looser bound for the last allowed re-place so a near miss stands
        rather than ending the episode.
        """

        override = self.request.parameters.get("place_center_tolerance_m")
        if override is not None:
            return float(override)
        if self.place_center_tolerance_m is None:
            return None
        restored = self._destination is not None and (
            self._destination.diagnostics.get("origin_restored") is not None
            or self._destination.diagnostics.get("origin_matched") is not None
        )
        if restored or (
            self._destination is not None
            and self._destination.role in (TargetRole.SURFACE, TargetRole.PART)
        ):
            return self.place_center_tolerance_m
        if self._destination is not None and self._destination.diagnostics.get("enclosing"):
            # A cover off centre by more than this comes down on the edge of
            # what it covers (lids 2.5-2.8 cm off failed in cover_blocks).
            return max(self.place_center_tolerance_m, ENCLOSE_CENTRE_TOLERANCE_M)
        return max(self.place_center_tolerance_m, PLACE_LOOSE_CENTRE_TOLERANCE_M)

    def _place_clearance(self) -> float:
        """Clearance of the held object's bottom over its destination at the hover.

        A 10 cm lid hovering a full pre-grasp clearance over the table puts
        the wrist above ALOHA's workspace in front; the hover keeps the
        object's top at most PLACE_TOP_CLEARANCE_M above the destination.
        """

        if self.precontact_refinement or self._held_track is None:
            return self.pregrasp_clearance_m
        height = float(abs(np.asarray(self._held_track.grounding.extents, dtype=float)[2]))
        return min(self.pregrasp_clearance_m, max(MIN_PLACE_CLEARANCE_M, PLACE_TOP_CLEARANCE_M - height))

    def _transit_height(self, current_z: float) -> float:
        """Carry height: no higher than a little above the pre-place hover.

        A tall object lifted from its grasp and carried back to the rest
        position ends up 35 cm over the table, where a far destination is out
        of the arm's workspace; the transit comes down to the hover height
        plus TRANSIT_EXTRA_M on the way.
        """

        if self.precontact_refinement:
            return float(current_z)  # the legacy refinement pipeline keeps its height
        hover_z = float(self._preplace_position(self._place_clearance())[2])
        return min(float(current_z), hover_z + TRANSIT_EXTRA_M)

    def _approach_stall_tolerance(self) -> float:
        """How far above its goal a stalled approach may close.

        The fingertips stop on the table before the modelled contact for an
        object shorter than FLAT_OBJECT_HEIGHT_M: a 1 cm matchbox stalled
        2.3 cm short with the fingers already around it.
        """

        height = 0.0
        if self.target is not None:
            height = float(abs(np.asarray(self.target.extents, dtype=float)[2]))
        return self.approach_stall_tolerance_m + max(0.0, FLAT_OBJECT_HEIGHT_M - height)

    def _start_press(self, state: dict) -> ActionChunk | SkillResult:
        assert self.request is not None
        if self.target is None:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.TARGET_NOT_FOUND,
                message="grounded target is required",
            )
        orientation = self.PRESS_QUATERNION_XYZW.copy()
        # Hover above any plausible first contact, fingertip allowance included,
        # so the descent itself discovers where the button really is.
        hover = self._grasp_position(
            self.target,
            orientation,
            self.press_clearance_m + self.max_fingertip_extension_m,
        )
        candidates = (
            (ArmName.LEFT, ArmName.RIGHT)
            if self.request.arm is ArmName.AUTO
            else (self.request.arm,)
        )
        if any(arm not in (ArmName.LEFT, ArmName.RIGHT) for arm in candidates):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="press requires one concrete arm",
            )
        plans = []
        for arm in candidates:
            planned = self._plan_toward(
                arm, hover, state, "pre_press",
                quaternion_xyzw=orientation,
                gripper_command=self.gripper.close_command(arm),
            )
            if not isinstance(planned, FailureCode):
                plans.append((arm, planned))
        if not plans:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.UNREACHABLE_TARGET,
                message="no reachable press hover",
            )
        self.arm, chosen = min(plans, key=lambda item: item[1].cost)
        self._press_orientation = orientation
        start_pose = self._pose(state, self.arm)
        self._press_start_m = start_pose.position_m.copy()
        self._press_start_quaternion = np.asarray(start_pose.quaternion_xyzw, dtype=float).copy()
        self._press_pre_m = hover
        self._press_contact_m = self._grasp_position(self.target, orientation, 0.0)
        # Deep enough to reach fingertips longer than the nominal tool offset.
        self._press_goal_m = self._grasp_position(
            self.target, orientation, -(self.press_depth_m + 0.10)
        )
        self._phase_replans = 0
        self.phase = "pre_press"
        return chosen

    def _press_plan(self, goal: np.ndarray, state: dict, phase: str):
        assert self.arm is not None and self._press_orientation is not None
        target = np.asarray(goal, dtype=float).copy()
        orientation = self._press_orientation
        closed = self.gripper.close_command(self.arm)
        if phase in ("press_descend", "press_push"):
            current = self._pose(state, self.arm).position_m
            # Descend straight down from where the arm is, one short step at a time.
            target[:2] = current[:2]
            target[2] = max(float(goal[2]), float(current[2]) - self.press_step_m)
            return self._plan_toward(
                self.arm, target, state, phase,
                quaternion_xyzw=orientation, gripper_command=closed,
            )
        if phase == "press_retreat" and self._press_start_quaternion is not None:
            # The vertical press orientation is often unreachable at the rest
            # position; go back with the orientation the arm started in.
            orientation = self._press_start_quaternion
        # Free-space legs (hover, lift-off, retreat) go to the goal in one
        # command.  Chopping them into short hops makes an environment-side
        # planner solve many tiny problems from awkward intermediate
        # configurations, where it repeatedly stalls short of the goal.
        raw = self.motion.plan_pose(
            self.arm, PoseTarget(target, orientation, frame="world"), state
        )
        if isinstance(raw, FailureCode):
            return raw
        idle = ArmName.LEFT if self.arm is ArmName.RIGHT else ArmName.RIGHT
        idle_command = self._held_command(state, idle)
        steps = []
        for raw_step in raw.steps[: self.max_chunk_steps]:
            requested = raw_step.commands.get(self.arm, self._held_command(state, self.arm))
            steps.append(
                ActionStep(
                    {
                        idle: idle_command,
                        self.arm: ArmCommand(requested.pose, float(np.clip(closed, 0.0, 1.0))),
                    }
                )
            )
        return ActionChunk(tuple(steps), phase=phase, cost=raw.cost, meta=dict(raw.meta))

    def _advance_press(self, state: dict) -> ActionChunk | SkillResult:
        assert self.arm in (ArmName.LEFT, ArmName.RIGHT)
        assert self._press_pre_m is not None and self._press_goal_m is not None
        assert self._press_contact_m is not None
        current = self._pose(state, self.arm).position_m
        current_z = float(current[2])
        if self.phase == "pre_press":
            if not self._at_position(state, self.arm, self._press_pre_m):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="pre-press hover did not converge within the replan limit",
                    )
                self._phase_replans += 1
                if self._phase_replans > 1:
                    # A hover the arm does not reach is often above its
                    # workspace close to its base; come down 3 cm per retry,
                    # never closer than 3 cm over the modelled contact.
                    floor = float(self._press_contact_m[2]) + PRESS_MIN_HOVER_M
                    self._press_pre_m = np.array(
                        [self._press_pre_m[0], self._press_pre_m[1],
                         max(floor, float(self._press_pre_m[2]) - TRANSIT_DROP_M)]
                    )
                planned = self._press_plan(self._press_pre_m, state, "pre_press")
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            self._phase_replans = 0
            self._press_last_z = current_z
            planned = self._press_plan(self._press_goal_m, state, "press_descend")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = "press_descend"
            return planned
        assert self._press_last_z is not None
        progress = float(self._press_last_z - current_z)
        self._press_last_z = current_z
        if self.phase == "press_descend":
            modelled_depth = float(self._press_contact_m[2] - current_z)
            if progress >= 0.001:
                self._press_far_stalls = 0
            if progress < 0.001:
                if (
                    modelled_depth < -self.max_fingertip_extension_m
                    and self._press_far_stalls < 1
                ):
                    # The observation can trail the last command by a chunk:
                    # a single reading without progress far above the button
                    # is checked again before it counts as a stall.
                    self._press_far_stalls += 1
                    planned = self._press_plan(self._press_goal_m, state, "press_descend")
                    if isinstance(planned, FailureCode):
                        return self._result(SkillStatus.FAILED, failure=planned)
                    return planned
                if modelled_depth < -self.max_fingertip_extension_m:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        effects={"pressed": False, "stall_height_m": current_z},
                        message="the end effector stopped far above the button",
                    )
                # The arm stalled on the button: the cap has already travelled
                # under the descent.  One more push measures any give that is
                # left, then the arm lifts off so the button can reset.
                self._press_stall_z = current_z
                self._phase_replans = 0
                push_goal = np.array([current[0], current[1], current_z - self.press_depth_m])
                planned = self._press_plan(push_goal, state, "press_push")
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                self.phase = "press_push"
                return planned
            if self._at_position(state, self.arm, self._press_goal_m):
                # No resistance all the way down: nothing was there to press.
                return self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.CONTACT_NOT_ESTABLISHED,
                    effects={"pressed": False, "press_depth_m": max(modelled_depth, 0.0)},
                    message="the end effector met no resistance where the button was expected",
                )
            if self._phase_replans >= self.max_phase_replans:
                return self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.EXECUTION_TIMEOUT,
                    message="press descent did not converge within the replan limit",
                )
            self._phase_replans += 1
            planned = self._press_plan(self._press_goal_m, state, "press_descend")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            return planned
        if self.phase == "press_push":
            assert self._press_stall_z is not None
            travel = float(self._press_stall_z - current_z)
            if (
                travel >= self.minimum_press_depth_m
                or progress < 0.001
                or self._phase_replans >= self.max_phase_replans
            ):
                self._press_depth_reached_m = max(travel, 0.0)
                self._phase_replans = 0
                planned = self._press_plan(self._press_pre_m, state, "press_release")
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                self.phase = "press_release"
                return planned
            self._phase_replans += 1
            push_goal = np.array([current[0], current[1], self._press_stall_z - self.press_depth_m])
            planned = self._press_plan(push_goal, state, "press_push")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            return planned
        if self.phase == "press_release":
            if self._at_position(state, self.arm, self._press_pre_m) or (
                self._phase_replans >= self.max_phase_replans
            ):
                # Lifted off: now clear the workspace for the other arm by
                # returning to where this arm was before the skill.
                assert self._press_start_m is not None
                self._phase_replans = 0
                planned = self._press_plan(self._press_start_m, state, "press_retreat")
                if isinstance(planned, FailureCode):
                    return self._press_result(state)
                self.phase = "press_retreat"
                return planned
            self._phase_replans += 1
            planned = self._press_plan(self._press_pre_m, state, "press_release")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            return planned
        assert self.phase == "press_retreat"
        assert self._press_start_m is not None
        if self._at_position(state, self.arm, self._press_start_m) or (
            self._phase_replans >= self.max_phase_replans
        ):
            return self._press_result(state)
        self._phase_replans += 1
        planned = self._press_plan(self._press_start_m, state, "press_retreat")
        if isinstance(planned, FailureCode):
            return self._press_result(state)
        return planned

    def _press_result(self, state: dict) -> SkillResult:
        assert self.arm is not None and self._press_pre_m is not None
        return self._result(
            SkillStatus.SUCCEEDED,
            effects={
                "pressed": True,
                "press_depth_m": self._press_depth_reached_m,
                "contact_height_m": self._press_stall_z,
                "retreated": (
                    self._press_start_m is not None
                    and self._at_position(state, self.arm, self._press_start_m)
                ),
            },
        )

    def _begin_grasp_success_retreat(
        self,
        result: SkillResult,
        state: dict,
    ) -> ActionChunk | SkillResult:
        """Restore the pre-skill arm pose while preserving the verified grasp."""

        if self.arm not in (ArmName.LEFT, ArmName.RIGHT) or self._grasp_start_pose is None:
            return result
        self._pending_grasp_success = result
        self._phase_replans = 0
        retreat_quaternion = (
            self._active_track.grasp_quaternion_xyzw
            if self._active_track is not None
            and self._active_track.grasp_quaternion_xyzw is not None
            else self._grasp_start_pose.quaternion_xyzw
        )
        planned = self._plan_toward(
            self.arm,
            self._success_retreat_position(state),
            state,
            "grasp_success_retreat",
            quaternion_xyzw=retreat_quaternion,
        )
        if isinstance(planned, FailureCode):
            self._pending_grasp_success = None
            return replace(
                result,
                observed_effects={
                    **result.observed_effects,
                    "success_retreat_code": planned.value,
                },
            )
        self.phase = "grasp_success_retreat"
        return planned

    def _advance_grasp_success_retreat(
        self,
        state: dict,
    ) -> ActionChunk | SkillResult:
        assert self.arm in (ArmName.LEFT, ArmName.RIGHT)
        assert self._grasp_start_pose is not None
        assert self._pending_grasp_success is not None
        if self._at_position(state, self.arm, self._success_retreat_position(state)):
            result = self._pending_grasp_success
            self._pending_grasp_success = None
            return result
        if self._phase_replans >= self.max_phase_replans:
            result = replace(
                self._pending_grasp_success,
                observed_effects={
                    **self._pending_grasp_success.observed_effects,
                    "success_retreat_code": FailureCode.EXECUTION_TIMEOUT.value,
                },
            )
            self._pending_grasp_success = None
            return result
        self._phase_replans += 1
        retreat_quaternion = (
            self._active_track.grasp_quaternion_xyzw
            if self._active_track is not None
            and self._active_track.grasp_quaternion_xyzw is not None
            else self._grasp_start_pose.quaternion_xyzw
        )
        planned = self._plan_toward(
            self.arm,
            self._success_retreat_position(state),
            state,
            "grasp_success_retreat",
            quaternion_xyzw=retreat_quaternion,
        )
        if isinstance(planned, FailureCode):
            result = replace(
                self._pending_grasp_success,
                observed_effects={
                    **self._pending_grasp_success.observed_effects,
                    "success_retreat_code": planned.value,
                },
            )
            self._pending_grasp_success = None
            return result
        return planned

    def _next_close_chunk(self, observation: Observation) -> ActionChunk:
        state = self._state(observation)
        commands = {
            side: self._held_command(state, side)
            for side in (ArmName.LEFT, ArmName.RIGHT)
        }
        assert self.arm is not None
        commands[self.arm] = ArmCommand(
            commands[self.arm].pose,
            float(np.clip(self.gripper.close_command(self.arm), 0.0, 1.0)),
        )
        count = min(self.max_chunk_steps, self._close_steps_remaining)
        self._close_steps_remaining -= count
        self.phase = "close"
        return ActionChunk(
            tuple(ActionStep(commands=dict(commands)) for _ in range(count)),
            phase="close",
        )

    def _next_open_chunk(self, observation: Observation) -> ActionChunk:
        state = self._state(observation)
        commands = {
            side: self._held_command(state, side)
            for side in (ArmName.LEFT, ArmName.RIGHT)
        }
        assert self.arm is not None
        commands[self.arm] = ArmCommand(
            commands[self.arm].pose,
            float(np.clip(self.gripper.open_command(self.arm), 0.0, 1.0)),
        )
        count = min(self.max_chunk_steps, self._open_steps_remaining)
        self._open_steps_remaining -= count
        self.phase = "open_settle"
        return ActionChunk(
            tuple(ActionStep(commands=dict(commands)) for _ in range(count)),
            phase="open_settle",
        )

    def _validate_held_destination(
        self, target: ManipulationTarget, state: dict
    ) -> SkillResult | None:
        held = target.held_track
        if held is None or held.state is not TrackState.LIFTED:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.OBJECT_NOT_ATTACHED,
                message="the selected arm has no verified held object",
            )
        if held.active_arm not in (ArmName.LEFT, ArmName.RIGHT):
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.OBJECT_NOT_ATTACHED,
                message="held object lacks a concrete active arm",
            )
        if self.request.arm in (ArmName.LEFT, ArmName.RIGHT) and self.request.arm is not held.active_arm:
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="requested arm does not hold this object",
            )
        self.arm = held.active_arm
        support_extent = np.ptp(target.destination.support_bounds_xy_m, axis=0)
        footprint = np.asarray(held.grounding.extents[:2], dtype=float)
        if (
            target.destination.role is not TargetRole.PART
            and np.any(footprint > support_extent + 1e-9)
        ):
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.DESTINATION_TOO_SMALL,
                message="destination cannot contain the held-object footprint",
            )
        contact = self.gripper.object_between_fingers(self.arm, state, state)
        if contact is False:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.OBJECT_SLIPPED,
                effects={"object_attached": False},
            )
        self._held_track = held
        self._destination = target.destination
        raw_offset = held.diagnostics.get("tcp_to_object_offset_m")
        if raw_offset is None:
            self._tcp_to_object_offset_m = np.array(
                [0.0, 0.0, -self.tool_contact_offset_m], dtype=float
            )
        else:
            offset = np.asarray(raw_offset, dtype=float)
            if offset.shape != (3,) or not np.all(np.isfinite(offset)):
                return self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.INVALID_REQUEST,
                    message="held-object TCP offset must be finite xyz",
                )
            self._tcp_to_object_offset_m = self._held_offset_for_current_wrist(
                offset, held, state
            )
        return None

    def _held_offset_for_current_wrist(
        self, offset: np.ndarray, held: TargetTrack, state: dict
    ) -> np.ndarray:
        """Re-express the grip offset for the wrist's orientation now.

        The object hangs from the fingertips, 12 cm below the commanded point,
        so it turns with the wrist: an approach that stalled 8 degrees off its
        orientation, and a retreat that then reached it, carried a lid 1.7 cm
        sideways; a half-turn rotate puts an off-centre battery on the other
        side of the fingers.  The offset was measured at the lift's start, in
        that orientation; it is rotated by how far the wrist has turned since.
        """

        raw = held.diagnostics.get("hold_quaternion_xyzw")
        if raw is None or self.arm not in (ArmName.LEFT, ArmName.RIGHT):
            return offset.copy()
        hold = np.asarray(raw, dtype=float)
        if hold.shape != (4,) or not np.all(np.isfinite(hold)):
            return offset.copy()
        now = np.asarray(self._pose(state, self.arm).quaternion_xyzw, dtype=float)
        turn = quat_normalize(quat_mul(now, quat_conj(quat_normalize(hold))))
        return np.asarray(quat_rotate(turn, offset), dtype=float)

    def _preplace_position(self, clearance_m: float) -> np.ndarray:
        assert self._destination is not None and self._held_track is not None
        position = self._destination.center_m.copy()
        # The verified object centroid is not necessarily centered under the
        # tool.  Preserve the observed rigid grasp transform so the object,
        # rather than merely the TCP, is centered over the destination.  In z,
        # place the object's lower face above the support by ``clearance_m``;
        # a fixed tool offset otherwise commands small objects into the plane.
        position[:2] -= self._tcp_to_object_offset_m[:2]
        object_half_height_m = 0.5 * float(
            abs(self._held_track.grounding.extents[2])
        )
        position[2] += (
            object_half_height_m
            + float(clearance_m)
            - self._tcp_to_object_offset_m[2]
        )
        return position

    def _start_transport_or_place(
        self,
        target: GroundedTarget | TargetTrack | ManipulationTarget | None,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        if not isinstance(target, ManipulationTarget):
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.OBJECT_NOT_ATTACHED,
                message="transport/place require held-object and destination geometry",
            )
        state = self._state(observation)
        invalid = self._validate_held_destination(target, state)
        if invalid is not None:
            return invalid
        assert self.arm is not None and self._destination is not None
        current = self._pose(state, self.arm).position_m
        preplace_xy = self._preplace_position(self._place_clearance())[:2]
        far = (
            not self.precontact_refinement
            and float(np.linalg.norm(current[:2] - preplace_xy)) > PLACE_TRANSIT_THRESHOLD_M
        )
        if self.request.skill is SkillName.TRANSPORT or far:
            # A place that starts away from its destination travels like a
            # transport: lift, one free-space leg, then the pre-place hover.
            # Correcting across the gap in bounded hops re-plans an arching
            # path every step and climbs along its start instead.
            required_safe_z = float(
                self._preplace_position(self._place_clearance())[2]
            )
            if current[2] < required_safe_z - 1e-6:
                position = np.array([current[0], current[1], required_safe_z])
                phase = "safe_lift"
                planner = self._plan_toward
            else:
                preplace = self._preplace_position(self._place_clearance())
                position = np.array([preplace[0], preplace[1], self._transit_height(current[2])])
                phase = "transit"
                planner = self._plan_toward
        else:
            position = self._preplace_position(self._place_clearance())
            phase = "pre_place"
            planner = self._plan_one
        planned = planner(self.arm, position, state, phase)
        if isinstance(planned, FailureCode):
            return self._result(SkillStatus.FAILED, failure=planned)
        self.phase = phase
        return planned

    def _default_arm(self, requested: ArmName, state: dict) -> ArmName:
        if requested in (ArmName.LEFT, ArmName.RIGHT):
            return requested
        if requested is ArmName.BOTH:
            raise ValueError("this skill requires one arm")
        closeness = {
            arm: float(self._arm_state(state, arm).get("gripper", 0.0))
            for arm in (ArmName.LEFT, ArmName.RIGHT)
        }
        return max(closeness, key=closeness.get)

    def start(
        self,
        request: SkillRequest,
        target: GroundedTarget | TargetTrack | ManipulationTarget | None,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        self.request = request
        self._active_track = target if isinstance(target, TargetTrack) else None
        self.target = target.grounding if isinstance(target, TargetTrack) else target
        self.arm = None
        self.phase = None
        self._before_close = None
        self._lift_start_target = None
        self._lift_start_pose = None
        self._lift_start_quaternion = None
        self._lift_goal_m = None
        self._grasp_start_pose = None
        self._pending_grasp_failure = None
        self._pending_grasp_success = None
        self._close_steps_remaining = 0
        self._refinement_requested = False
        self._refinement_applied = False
        self._alignment_applied = False
        self._held_track = None
        self._destination = None
        self._retreat_position_m = None
        self._open_steps_remaining = 0
        self._phase_replans = 0
        self._previous_descent_z_m = None
        self._press_pre_m = None
        self._press_contact_m = None
        self._press_goal_m = None
        self._press_orientation = None
        self._press_last_z = None
        self._press_depth_reached_m = 0.0
        self._press_stall_z = None
        self._press_far_stalls = 0
        self._press_start_m = None
        self._press_start_quaternion = None
        self._rotate_goal_quaternion = None
        self._rotate_position_m = None
        self._rotate_delta_rad = 0.0
        self._retreat_lift_goal_m = None
        self._released = False
        self._grasp_quarter_turn = False
        if request.skill not in SUPPORTED:
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message=f"skill {request.skill.value!r} is not implemented",
            )
        if request.skill is SkillName.DONE:
            return self._result(SkillStatus.SUCCEEDED, effects={"done": True})
        if request.skill in (SkillName.TRANSPORT, SkillName.PLACE):
            if isinstance(target, ManipulationTarget):
                self._retreat_position_m = target.retreat_position_m
            try:
                return self._start_transport_or_place(target, observation)
            except (ValueError, TypeError) as exc:
                return self._result(
                    SkillStatus.REJECTED,
                    failure=FailureCode.INVALID_REQUEST,
                    message=str(exc),
                )

        try:
            state = self._state(observation)
            if request.skill is SkillName.PRESS:
                return self._start_press(state)
            if request.skill is SkillName.ROTATE:
                return self._start_rotate(state)
            if request.skill in (SkillName.REACH, SkillName.GRASP):
                if self.target is None:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.TARGET_NOT_FOUND,
                        message="grounded target is required",
                    )
                clearance = (
                    self.pregrasp_clearance_m
                    if request.skill is SkillName.GRASP
                    else self.approach_clearance_m
                )
                tool_offset = (
                    self.tool_contact_offset_m
                    if request.skill is SkillName.GRASP
                    else 0.0
                )
                position = self.target.top_surface + np.array(
                    [0.0, 0.0, tool_offset + clearance]
                )
                phase = "pre_grasp" if request.skill is SkillName.GRASP else "reach"
                planned = self._select_and_plan(
                    request.arm,
                    position,
                    state,
                    phase,
                    top_down=request.skill is SkillName.GRASP,
                    grounded_target=self.target,
                    top_down_clearance_m=(
                        self.pregrasp_clearance_m
                        if request.skill is SkillName.GRASP
                        else None
                    ),
                    semantic_part=(
                        None if request.target is None else request.target.part
                    ),
                )
                if request.skill is SkillName.GRASP and isinstance(planned, ActionChunk):
                    assert self.arm in (ArmName.LEFT, ArmName.RIGHT)
                    self._grasp_start_pose = self._pose(state, self.arm)
                if (
                    request.skill is SkillName.GRASP
                    and self._active_track is not None
                    and isinstance(planned, ActionChunk)
                ):
                    assert self.arm in (ArmName.LEFT, ArmName.RIGHT)
                    orientation = self._top_down_orientation(self.arm, self.target)
                    self._active_track = self._active_track.with_grasp_plan(
                        arm=self.arm,
                        grasp_position_m=self._grasp_position(
                            self.target,
                            orientation,
                            self.approach_clearance_m,
                            self._active_track.semantic_target.part,
                        ),
                        grasp_quaternion_xyzw=orientation,
                        pregrasp_position_m=self._grasp_position(
                            self.target,
                            orientation,
                            self.pregrasp_clearance_m,
                            self._active_track.semantic_target.part,
                        ),
                        pregrasp_quaternion_xyzw=orientation,
                    )
                return planned

            self.arm = self._default_arm(request.arm, state)
            if request.skill is SkillName.OBSERVE:
                return self._hold_chunk(observation, self.arm, "observe")
            if request.skill is SkillName.RELEASE:
                return self._hold_chunk(
                    observation,
                    self.arm,
                    "release",
                    self.gripper.open_command(self.arm),
                )
            if request.skill is SkillName.LIFT:
                distance = float(request.parameters.get("distance_m", self.lift_distance_m))
                position = self._pose(state, self.arm).position_m + np.array([0.0, 0.0, distance])
                planned = self._plan_one(self.arm, position, state, "lift")
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                self.phase = "lift"
                return planned
        except (ValueError, TypeError) as exc:
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message=str(exc),
            )
        return self._result(SkillStatus.REJECTED, failure=FailureCode.INVALID_REQUEST)

    def _advance_transport(self, observation: Observation, state: dict):
        assert self.arm is not None and self._destination is not None
        if self.phase == "safe_lift":
            current = self._pose(state, self.arm).position_m
            safe_goal = np.array(
                [
                    current[0],
                    current[1],
                    self._preplace_position(self._place_clearance())[2],
                ]
            )
            if not self._at_position(state, self.arm, safe_goal):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="transport safe lift did not converge within the replan limit",
                    )
                self._phase_replans += 1
                planned = self._plan_toward(
                    self.arm,
                    safe_goal,
                    state,
                    "safe_lift",
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            self._phase_replans = 0
            preplace = self._preplace_position(self._place_clearance())
            position = np.array(
                [preplace[0], preplace[1], self._transit_height(current[2])]
            )
            planned = self._plan_toward(self.arm, position, state, "transit")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = "transit"
            self._phase_replans = 0
            return planned
        if self.phase == "transit":
            current = self._pose(state, self.arm).position_m
            preplace = self._preplace_position(self._place_clearance())
            transit_z = self._transit_height(current[2])
            if not self.precontact_refinement and self._phase_replans > 0:
                # A goal the arm does not move toward is often above its
                # workspace there (ALOHA tops out near 1.05 m in front); come
                # down a little on each retry, never below the hover.
                transit_z = max(float(preplace[2]), transit_z - TRANSIT_DROP_M * self._phase_replans)
            transit_goal = np.array([preplace[0], preplace[1], transit_z])
            if not self._at_position(state, self.arm, transit_goal):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="transport did not reach its transit goal within the replan limit",
                    )
                self._phase_replans += 1
                planned = self._plan_toward(
                    self.arm,
                    transit_goal,
                    state,
                    "transit",
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            if self.request.skill is SkillName.PLACE:
                planned = self._plan_one(
                    self.arm, self._preplace_position(self._place_clearance()), state, "pre_place"
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                self.phase = "pre_place"
                self._phase_replans = 0
                return planned
            planned = self._plan_toward(
                self.arm,
                self._preplace_position(self._place_clearance()),
                state,
                "preplace",
            )
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = "preplace"
            return planned
        return self._result(
            SkillStatus.SUCCEEDED,
            effects={
                "object_transported": True,
                "object_attached": True,
                "destination_center_m": self._destination.center_m.tolist(),
            },
        )

    def _verify_place(self, observation: Observation, state: dict) -> SkillResult:
        assert self.arm is not None
        assert self._held_track is not None and self._destination is not None
        base_kwargs = {}
        held_height = float(abs(np.asarray(self._held_track.grounding.extents, dtype=float)[2]))
        if self._tracker_accepts_reference:
            reference = np.asarray(self._destination.center_m, dtype=float).copy()
            if not self.precontact_refinement:
                # Look for the object's middle, not the support it stands on:
                # a 10 cm lid's projected support point lands on bare table.
                reference[2] += 0.5 * held_height
            base_kwargs["reference_world_m"] = reference
        if self._tracker_accepts_extents:
            base_kwargs["reference_extents_m"] = self._held_track.grounding.extents
        cameras: tuple[str | None, ...] = (
            ("head", f"{self.arm.value}_wrist")
            if self._tracker_accepts_camera
            else (None,)
        )
        candidates = []
        for camera in cameras:
            kwargs = dict(base_kwargs)
            if camera is not None:
                kwargs["camera"] = camera
            candidate = self.tracker.locate(
                observation,
                self._held_track.semantic_target,
                **kwargs,
            )
            if candidate is not None:
                if (
                    not self.precontact_refinement
                    and held_height > 0.0
                    # only a table-level destination has a support height to compare with
                    and self._destination.role is TargetRole.REGION
                    and float(candidate.top_surface[2]) - float(self._destination.center_m[2])
                    < PLACE_MIN_OBSERVED_HEIGHT_FRACTION * held_height
                ):
                    # nothing stands there as tall as the object: a flat patch
                    # of table is not the object just placed
                    continue
                candidates.append(candidate)
        observed = (
            min(
                candidates,
                key=lambda item: float(
                    np.linalg.norm(item.world_centroid - self._destination.center_m)
                ),
            )
            if candidates
            else None
        )
        if observed is None:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.PLACE_NOT_CONTAINED,
                # verification runs after the fingers opened and withdrew
                effects={"object_placed": False, "place_contained": False, "released_from_tcp": True},
                message="placed object is not visible in public observations",
            )
        # Containment is a post-release observable effect.  Use the fresh public
        # observation rather than stale held geometry, which may be inflated by
        # support pixels when an object is reacquired on a contrasting surface.
        half = 0.5 * np.asarray(observed.extents[:2], dtype=float)
        bounds = np.vstack(
            (observed.world_centroid[:2] - half, observed.world_centroid[:2] + half)
        )
        held_within_destination = bool(
            np.all(
                bounds[0]
                >= self._destination.support_bounds_xy_m[0]
                - self.place_containment_tolerance_m
            )
            and np.all(
                bounds[1]
                <= self._destination.support_bounds_xy_m[1]
                + self.place_containment_tolerance_m
            )
        )
        destination_part_within_held = bool(
            np.all(
                self._destination.support_bounds_xy_m[0]
                >= bounds[0] - self.place_containment_tolerance_m
            )
            and np.all(
                self._destination.support_bounds_xy_m[1]
                <= bounds[1] + self.place_containment_tolerance_m
            )
        )
        if self._destination.role is TargetRole.PART:
            contained = held_within_destination or destination_part_within_held
            placement_relation = (
                "held_within_destination"
                if held_within_destination
                else (
                    "destination_part_within_held"
                    if destination_part_within_held
                    else "uncontained"
                )
            )
        else:
            contained = held_within_destination
            placement_relation = "held_within_destination"
        place_error_m = float(
            np.linalg.norm(observed.world_centroid[:2] - self._destination.center_m[:2])
        )
        centre_tolerance = self._place_centre_tolerance_m()
        pointed_spot = bool(self._destination.diagnostics.get("pointed_spot_on_surface"))
        if (
            (self._destination.role in (TargetRole.REGION, TargetRole.PART) or pointed_spot)
            and centre_tolerance is not None
            and not contained
            and place_error_m <= centre_tolerance
        ):
            # (A pointed spot on a merged surface keeps that segment's bounds,
            # which say nothing about the spot; its centre is what counts.)
            # A free patch near the table edge: the observed outline, inflated
            # by the side faces the camera sees, can spill past the visible
            # support while the object sits where it was asked.  A part (a
            # battery slot's channel) is narrower than what rests across it;
            # neither contains the other, but the centres agree.
            contained = True
            placement_relation = (
                "centred_in_region"
                if self._destination.role is TargetRole.REGION
                else ("centred_on_pointed_spot" if pointed_spot else "centred_on_part")
            )
        if (
            contained
            and centre_tolerance is not None
            and self._destination.role in (TargetRole.REGION, TargetRole.SURFACE)
            and place_error_m > centre_tolerance
            # a hand-over set-down is a parking spot; its exact centre is immaterial
            and self.request.parameters.get("handoff_anchor_xy_m") is None
        ):
            contained = False
            placement_relation = "off_centre"
        tcp = self._pose(state, self.arm).position_m
        released = bool(
            np.linalg.norm(tcp - observed.world_centroid)
            >= 0.5 * self.pregrasp_clearance_m
        )
        effects = {
            "object_placed": contained and released,
            "place_contained": contained,
            "placement_relation": placement_relation,
            "released_from_tcp": released,
            "observed_object_center_m": observed.world_centroid.tolist(),
            "observed_object_extents_m": observed.extents.tolist(),
            "containment_tolerance_m": self.place_containment_tolerance_m,
            "place_error_m": place_error_m,
            "place_center_tolerance_m": centre_tolerance,
            "destination_support_bounds_xy_m": self._destination.support_bounds_xy_m.tolist(),
        }
        if not contained:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.PLACE_NOT_CONTAINED,
                effects=effects,
            )
        if not released:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.UNVERIFIED_EFFECT,
                effects=effects,
                message="object still follows the retreated TCP",
            )
        return self._result(SkillStatus.SUCCEEDED, effects=effects)

    def _advance_place(self, observation: Observation, state: dict):
        assert self.arm is not None
        assert self._destination is not None and self._held_track is not None
        if self.phase == "pre_place" and not self.precontact_refinement:
            # No wrist refinement: converge on the pre-place pose with the
            # global destination geometry, then descend.
            self.phase = "place_correction"
            self._phase_replans = 0
        if self.phase == "pre_place":
            self.phase = "await_place_refinement"
            return PrecontactRefinementRequest(
                purpose=RefinementPurpose.PLACE,
                target=self._destination,
                arm=self.arm,
                active_wrist_camera=f"{self.arm.value}_wrist",
                observation_id=observation.episode_id,
                observation_version=int(observation.t),
                allow_view_alignment=not self._alignment_applied,
            )
        if self.phase == "place_view_alignment":
            self.phase = "await_place_refinement"
            return PrecontactRefinementRequest(
                purpose=RefinementPurpose.PLACE,
                target=self._destination,
                arm=self.arm,
                active_wrist_camera=f"{self.arm.value}_wrist",
                observation_id=observation.episode_id,
                observation_version=int(observation.t),
                allow_view_alignment=False,
            )
        if self.phase == "await_place_refinement":
            raise RuntimeError("pre-place refinement feedback is required")
        if self.phase == "place_correction":
            correction_goal = self._preplace_position(self._place_clearance())
            if not self._at_position(state, self.arm, correction_goal):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="pre-place correction did not converge within the replan limit",
                    )
                self._phase_replans += 1
                planned = self._plan_toward(
                    self.arm,
                    correction_goal,
                    state,
                    "place_correction",
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            self._phase_replans = 0
            planned = self._plan_toward(
                self.arm,
                self._preplace_position(self.approach_clearance_m),
                state,
                "descend",
            )
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = "descend"
            self._previous_descent_z_m = float(
                self._pose(state, self.arm).position_m[2]
            )
            return planned
        if self.phase == "descend":
            descend_goal = self._preplace_position(self.approach_clearance_m)
            if not self._at_place_contact(state, self.arm, descend_goal):
                current = self._pose(state, self.arm).position_m
                return self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.EXECUTION_TIMEOUT,
                    message=(
                        "place contact has unsafe planar residual; refusing repeated "
                        "downward commands"
                    ),
                    effects={
                        "object_attached": True,
                        "current_tcp_position_m": current.tolist(),
                        "place_contact_goal_m": descend_goal.tolist(),
                        "place_contact_error_m": (current - descend_goal).tolist(),
                    },
                )
            current = self._pose(state, self.arm).position_m
            vertical_error_m = abs(float(current[2] - descend_goal[2]))
            previous_z = self._previous_descent_z_m
            downward_progress_m = (
                float("inf")
                if previous_z is None
                else float(previous_z - current[2])
            )
            if (
                vertical_error_m > self._place_vertical_contact_tolerance_m()
                and downward_progress_m > 0.001
            ):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="place descent did not reach contact within the replan limit",
                        effects={
                            "object_attached": True,
                            "current_tcp_position_m": current.tolist(),
                            "place_contact_goal_m": descend_goal.tolist(),
                            "place_contact_error_m": (current - descend_goal).tolist(),
                        },
                    )
                self._phase_replans += 1
                self._previous_descent_z_m = float(current[2])
                planned = self._plan_toward(
                    self.arm,
                    descend_goal,
                    state,
                    "descend",
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            self._open_steps_remaining = self.close_settle_steps
            self._released = True
            return self._next_open_chunk(observation)
        if self.phase == "open_settle":
            if self._open_steps_remaining > 0:
                return self._next_open_chunk(observation)
            current = self._pose(state, self.arm).position_m
            retreat = current + np.array([0.0, 0.0, self.pregrasp_clearance_m])
            phase = (
                "retreat_lift"
                if self._retreat_position_m is not None
                else "retreat"
            )
            self._retreat_lift_goal_m = retreat
            self._retreat_release_z = float(current[2])
            self._phase_replans = 0
            planned = self._plan_toward(self.arm, retreat, state, phase)
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = phase
            return planned
        if self.phase == "retreat_lift":
            assert self._retreat_position_m is not None
            assert self._retreat_lift_goal_m is not None
            # Clear the object fully before moving sideways: open fingers at
            # the release height straddle it and would sweep it along.
            if not self._at_position(
                state, self.arm, self._retreat_lift_goal_m, self.retreat_lift_tolerance_m
            ):
                if self._phase_replans >= self.max_phase_replans:
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="the arm did not lift clear of the placed object",
                    )
                self._phase_replans += 1
                if not self.precontact_refinement and self._phase_replans > 1:
                    # The full clearance can lie above the workspace (a lid
                    # released at 0.98 m); come down 3 cm per retry, keeping
                    # at least RETREAT_MIN_LIFT_M over the release height.
                    release_z = float(self._retreat_release_z)
                    lowered = max(
                        release_z + RETREAT_MIN_LIFT_M,
                        release_z + self.pregrasp_clearance_m - TRANSIT_DROP_M * (self._phase_replans - 1),
                    )
                    self._retreat_lift_goal_m = np.r_[self._retreat_lift_goal_m[:2], lowered]
                planned = self._plan_toward(
                    self.arm, self._retreat_lift_goal_m, state, "retreat_lift"
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            current = self._pose(state, self.arm).position_m
            retreat_goal = np.array(
                [
                    self._retreat_position_m[0],
                    self._retreat_position_m[1],
                    max(float(current[2]), float(self._retreat_position_m[2])),
                ]
            )
            planned = self._plan_toward(
                self.arm, retreat_goal, state, "retreat_transit"
            )
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self.phase = "retreat_transit"
            self._phase_replans = 0
            return planned
        if self.phase == "retreat_transit":
            assert self._retreat_position_m is not None
            current = self._pose(state, self.arm).position_m
            retreat_goal = np.array(
                [
                    self._retreat_position_m[0],
                    self._retreat_position_m[1],
                    max(float(current[2]), float(self._retreat_position_m[2])),
                ]
            )
            if not self._at_position(state, self.arm, retreat_goal):
                if self._phase_replans >= self.max_phase_replans:
                    if not self.precontact_refinement:
                        # The object is already down and the fingers clear of
                        # it; an arm that cannot get all the way home does not
                        # undo the place, so judge the place as it stands.
                        return self._verify_place(observation, state)
                    return self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.EXECUTION_TIMEOUT,
                        message="place retreat did not reach its source within the replan limit",
                    )
                self._phase_replans += 1
                planned = self._plan_toward(
                    self.arm, retreat_goal, state, "retreat_transit"
                )
                if isinstance(planned, FailureCode):
                    return self._result(SkillStatus.FAILED, failure=planned)
                return planned
            return self._verify_place(observation, state)
        assert self.phase == "retreat"
        return self._verify_place(observation, state)

    def advance(
        self, observation: Observation
    ) -> ActionChunk | PregraspRefinementRequest | SkillResult:
        if self.request is None or self.phase is None or self.arm is None:
            raise RuntimeError("no running skill")
        state = self._state(observation)

        if (
            self.request.skill is SkillName.GRASP
            and self.phase == "grasp_failure_retreat"
        ):
            return self._advance_grasp_failure_retreat(state)
        if (
            self.request.skill is SkillName.GRASP
            and self.phase == "grasp_success_retreat"
        ):
            return self._advance_grasp_success_retreat(state)

        if self.request.skill is SkillName.TRANSPORT:
            return self._advance_transport(observation, state)
        if self.request.skill is SkillName.PLACE:
            if self.phase in ("safe_lift", "transit"):
                return self._advance_transport(observation, state)
            return self._advance_place(observation, state)
        if self.request.skill is SkillName.PRESS:
            return self._advance_press(state)
        if self.request.skill is SkillName.ROTATE:
            return self._advance_rotate(state)

        if self.request.skill in (SkillName.OBSERVE, SkillName.RELEASE, SkillName.REACH):
            effects = {"observed": True} if self.request.skill is SkillName.OBSERVE else {}
            if self.request.skill is SkillName.RELEASE:
                effects["gripper_open_commanded"] = True
            return self._result(SkillStatus.SUCCEEDED, effects=effects)
        if self.request.skill is SkillName.LIFT:
            return self._result(SkillStatus.SUCCEEDED, effects={"lift_commanded": True})

        assert self.request.skill is SkillName.GRASP
        assert self.target is not None and self.request.target is not None
        if self.phase == "pre_grasp":
            if self._active_track is not None:
                assert self._active_track.pregrasp_position_m is not None
                assert self._active_track.pregrasp_quaternion_xyzw is not None
                if not self._at_position(
                    state,
                    self.arm,
                    self._active_track.pregrasp_position_m,
                ):
                    if (
                        self._phase_replans >= self.max_phase_replans
                        and not self._grasp_quarter_turn
                        and self._near_square(self.target)
                    ):
                        # The wrist could not reach this yaw; a near-square
                        # object closes as well across its other sides.
                        self._grasp_quarter_turn = True
                        self._phase_replans = 0
                        orientation = self._top_down_orientation(self.arm, self.target)
                        part = self._active_track.semantic_target.part
                        self._active_track = self._active_track.with_grasp_plan(
                            arm=self.arm,
                            grasp_position_m=self._grasp_position(
                                self.target, orientation, self.approach_clearance_m, part
                            ),
                            grasp_quaternion_xyzw=orientation,
                            pregrasp_position_m=self._grasp_position(
                                self.target, orientation, self.pregrasp_clearance_m, part
                            ),
                            pregrasp_quaternion_xyzw=orientation,
                        )
                    if self._phase_replans >= self.max_phase_replans:
                        # Leave the way the arm came: an arm parked over the
                        # object hides it from the retry's grounding and
                        # blocks the other arm.
                        return self._begin_grasp_failure_retreat(
                            self._result(
                                SkillStatus.FAILED,
                                failure=FailureCode.EXECUTION_TIMEOUT,
                                message="pregrasp did not converge within the replan limit",
                            ),
                            state,
                        )
                    self._phase_replans += 1
                    planned = self._plan_toward(
                        self.arm,
                        self._active_track.pregrasp_position_m,
                        state,
                        "pre_grasp",
                        quaternion_xyzw=self._active_track.pregrasp_quaternion_xyzw,
                        gripper_command=self.gripper.open_command(self.arm),
                    )
                    if isinstance(planned, FailureCode):
                        return self._begin_grasp_failure_retreat(
                            self._result(SkillStatus.FAILED, failure=planned), state
                        )
                    return planned
                if self._refinement_requested:
                    raise RuntimeError("pregrasp refinement feedback is required")
                self._phase_replans = 0
                if not self.precontact_refinement:
                    assert self._active_track.grasp_position_m is not None
                    assert self._active_track.grasp_quaternion_xyzw is not None
                    planned = self._plan_one(
                        self.arm,
                        self._active_track.grasp_position_m,
                        state,
                        "approach",
                        quaternion_xyzw=self._active_track.grasp_quaternion_xyzw,
                        gripper_command=self.gripper.open_command(self.arm),
                    )
                    if isinstance(planned, FailureCode):
                        return self._result(SkillStatus.FAILED, failure=planned)
                    self._approach_last_position_m = None
                    self.phase = "approach"
                    return planned
                self._refinement_requested = True
                self.phase = "await_refinement"
                return PregraspRefinementRequest(
                    track=self._active_track,
                    arm=self.arm,
                    active_wrist_camera=f"{self.arm.value}_wrist",
                    observation_id=observation.episode_id,
                    observation_version=int(observation.t),
                    allow_view_alignment=not self._alignment_applied,
                )
            orientation = self._top_down_orientation(self.arm, self.target)
            position = self._grasp_position(
                self.target,
                orientation,
                self.approach_clearance_m,
                self.request.target.part,
            )
            planned = self._plan_one(
                self.arm,
                position,
                state,
                "approach",
                quaternion_xyzw=orientation,
                gripper_command=self.gripper.open_command(self.arm),
            )
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self._phase_replans = 0
            self._approach_last_position_m = None
            self.phase = "approach"
            return planned

        if self.phase == "await_refinement":
            raise RuntimeError("pregrasp refinement feedback is required")

        if self.phase == "view_alignment":
            self._refinement_requested = True
            self.phase = "await_refinement"
            return PregraspRefinementRequest(
                track=self._active_track,
                arm=self.arm,
                active_wrist_camera=f"{self.arm.value}_wrist",
                observation_id=observation.episode_id,
                observation_version=int(observation.t),
                allow_view_alignment=False,
            )

        if self.phase == "correction":
            assert self._active_track is not None
            assert self._active_track.grasp_position_m is not None
            assert self._active_track.grasp_quaternion_xyzw is not None
            planned = self._plan_one(
                self.arm,
                self._active_track.grasp_position_m,
                state,
                "approach",
                quaternion_xyzw=self._active_track.grasp_quaternion_xyzw,
                gripper_command=self.gripper.open_command(self.arm),
            )
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self._phase_replans = 0
            self._approach_last_position_m = None
            self.phase = "approach"
            return planned

        if self.phase == "approach":
            if self._active_track is not None:
                assert self._active_track.grasp_position_m is not None
                assert self._active_track.grasp_quaternion_xyzw is not None
                approach_position = self._active_track.grasp_position_m
                approach_quaternion = self._active_track.grasp_quaternion_xyzw
            else:
                approach_quaternion = self._top_down_orientation(self.arm, self.target)
                approach_position = self._grasp_position(
                    self.target,
                    approach_quaternion,
                    self.approach_clearance_m,
                    self.request.target.part,
                )
            current_position = self._pose(state, self.arm).position_m
            stalled = (
                self._approach_last_position_m is not None
                and float(np.linalg.norm(current_position - self._approach_last_position_m))
                < 0.001
            )
            self._approach_last_position_m = np.asarray(current_position, dtype=float).copy()
            reached = self._at_pose(
                state, self.arm, approach_position, approach_quaternion
            ) or (
                stalled
                and self._at_pose(
                    state,
                    self.arm,
                    approach_position,
                    approach_quaternion,
                    position_tolerance_m=self._approach_stall_tolerance(),
                )
            )
            if not reached:
                if self._phase_replans >= self.max_phase_replans:
                    return self._begin_grasp_failure_retreat(
                        self._result(
                            SkillStatus.FAILED,
                            failure=FailureCode.EXECUTION_TIMEOUT,
                            message=(
                                "grasp approach did not converge; the execution "
                                "backend may have rejected the EE goal"
                            ),
                        ),
                        state,
                    )
                self._phase_replans += 1
                planned = self._plan_toward(
                    self.arm,
                    approach_position,
                    state,
                    "approach",
                    quaternion_xyzw=approach_quaternion,
                    gripper_command=self.gripper.open_command(self.arm),
                )
                if isinstance(planned, FailureCode):
                    return self._begin_grasp_failure_retreat(
                        self._result(SkillStatus.FAILED, failure=planned),
                        state,
                    )
                return planned
            self._phase_replans = 0
            self._before_close = observation
            self._close_steps_remaining = self.close_settle_steps
            return self._next_close_chunk(observation)

        if self.phase == "close":
            assert self._before_close is not None
            if self._close_steps_remaining > 0:
                return self._next_close_chunk(observation)
            held = self.gripper.object_between_fingers(
                self.arm,
                self._state(self._before_close),
                state,
            )
            if held is False:
                return self._begin_grasp_failure_retreat(
                    self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.GRASP_NOT_ESTABLISHED,
                        effects={"object_attached": False},
                        message=(
                            "finger closure is not consistent with an object in the gripper"
                        ),
                    ),
                    state,
                )
            # The closed gripper often occludes the object in the head camera.
            # Keep the public RGB-D grounding from the start of this grasp as the
            # visual-motion baseline, then reacquire once after the verification lift.
            self._lift_start_target = self.target
            if self._active_track is not None:
                self._active_track = replace(
                    self._active_track,
                    state=TrackState.CONTACT,
                )
            self._lift_start_pose = self._pose(state, self.arm).position_m.copy()
            self._lift_start_quaternion = np.asarray(
                self._pose(state, self.arm).quaternion_xyzw, dtype=float
            ).copy()
            self._lift_goal_m = self._lift_start_pose + np.array(
                [0.0, 0.0, self.lift_distance_m]
            )
            planned = self._plan_toward(self.arm, self._lift_goal_m, state, "lift")
            if isinstance(planned, FailureCode):
                return self._result(SkillStatus.FAILED, failure=planned)
            self._phase_replans = 0
            self.phase = "lift"
            return planned

        assert self.phase == "lift"
        # A planner may deliver only part of the commanded lift (a short arm
        # near its reach limit, a segmented Cartesian path).  Keep lifting
        # toward the goal before verifying, so the verified lift height does
        # not depend on how much of one command the embodiment happened to
        # execute.
        assert self._lift_goal_m is not None
        if (
            not self._at_position(state, self.arm, self._lift_goal_m)
            and self._phase_replans < self.max_phase_replans
            and float(self._lift_goal_m[2] - self._pose(state, self.arm).position_m[2])
            > self.minimum_lift_progress_m
        ):
            self._phase_replans += 1
            planned = self._plan_toward(self.arm, self._lift_goal_m, state, "lift")
            if not isinstance(planned, FailureCode):
                return planned
        still_held = self.gripper.object_between_fingers(
            self.arm,
            self._state(self._before_close),
            state,
        )
        if still_held is False:
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.OBJECT_SLIPPED,
                    effects={"object_attached": False},
                ),
                state,
            )
        if self._lift_start_target is None:
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.UNVERIFIED_EFFECT,
                    message="a public target baseline is required before lift",
                ),
                state,
            )
        assert self._lift_start_pose is not None
        tcp_delta = self._pose(state, self.arm).position_m - self._lift_start_pose
        observed_upward_lift = float(tcp_delta[2])
        required_lift_progress = max(
            self.minimum_lift_progress_m,
            0.25 * self.lift_distance_m,
        )
        if observed_upward_lift < required_lift_progress:
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.UNVERIFIED_EFFECT,
                    effects={
                        "object_attached": False,
                        "observed_upward_lift_m": observed_upward_lift,
                        "required_lift_progress_m": required_lift_progress,
                        "tcp_motion_m": tcp_delta.tolist(),
                    },
                    message="the end effector did not make enough observed lift progress",
                ),
                state,
            )
        expected_target_position = self._lift_start_target.world_centroid + tcp_delta
        if self._tracker_accepts_camera:
            tracker_kwargs = {}
            if self._tracker_accepts_reference:
                tracker_kwargs["reference_world_m"] = expected_target_position
            if self._tracker_accepts_extents:
                tracker_kwargs["reference_extents_m"] = self._lift_start_target.extents
            candidates = []
            for camera in (f"{self.arm.value}_wrist", "head"):
                candidate = self.tracker.locate(
                    observation,
                    self.request.target,
                    camera=camera,
                    **tracker_kwargs,
                )
                if candidate is not None and self._looks_like_lift_target(candidate):
                    candidates.append(candidate)
            final_target = (
                min(
                    candidates,
                    key=lambda item: float(
                        np.linalg.norm(
                            item.world_centroid - expected_target_position
                        )
                    ),
                )
                if candidates
                else None
            )
        elif self._tracker_accepts_reference:
            final_target = self.tracker.locate(
                observation,
                self.request.target,
                reference_world_m=expected_target_position,
            )
        else:
            final_target = self.tracker.locate(observation, self.request.target)
        if final_target is not None:
            object_delta = final_target.world_centroid - self._lift_start_target.world_centroid
            candidate_evidence = {
                "verification_expected_world_centroid_m": expected_target_position.tolist(),
                "verification_candidate_world_centroid_m": final_target.world_centroid.tolist(),
                "verification_candidate_camera": final_target.source_camera,
                "verification_candidate_bbox_xyxy": list(final_target.mask_bbox_xyxy),
                "verification_candidate_confidence": final_target.confidence,
                "verification_candidate_point_count": final_target.point_count,
            }
            reference_error = float(
                np.linalg.norm(final_target.world_centroid - expected_target_position)
            )
            start_error = float(
                np.linalg.norm(
                    final_target.world_centroid - self._lift_start_target.world_centroid
                )
            )
        else:
            object_delta = None
            candidate_evidence = {
                "verification_expected_world_centroid_m": expected_target_position.tolist(),
            }
            reference_error = float("inf")
            start_error = float("inf")
        verification_mode = "candidate_followed_tcp"
        if reference_error > self.attachment_tolerance_m:
            effects = {
                "object_attached": False,
                "candidate_identity_consistent": start_error
                <= self.attachment_tolerance_m,
                "candidate_reference_error_m": reference_error,
                "target_motion_m": None if object_delta is None else object_delta.tolist(),
                "tcp_motion_m": tcp_delta.tolist(),
                **candidate_evidence,
            }
            if start_error <= self.attachment_tolerance_m:
                return self._begin_grasp_failure_retreat(
                    self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.OBJECT_SLIPPED,
                        effects=effects,
                        message="the same public target remained near its pre-lift position",
                    ),
                    state,
                )
            # A held object is often hidden by its own gripper in every camera.
            # The public fact that survives occlusion is whether the object is
            # still where it was: if its origin is vacated the lift carried it.
            vacated = None
            if self._tracker_checks_origin:
                vacated = self.tracker.origin_vacated(
                    observation,
                    self.request.target,
                    reference_world_m=self._lift_start_target.world_centroid,
                    reference_extents_m=self._lift_start_target.extents,
                    tolerance_m=self.attachment_tolerance_m,
                )
            if vacated is False:
                return self._begin_grasp_failure_retreat(
                    self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.OBJECT_SLIPPED,
                        effects={**effects, "origin_vacated": False},
                        message="the target remained at its pre-lift position",
                    ),
                    state,
                )
            if vacated is not True:
                return self._begin_grasp_failure_retreat(
                    self._result(
                        SkillStatus.FAILED,
                        failure=FailureCode.UNVERIFIED_EFFECT,
                        effects=effects,
                        message=(
                            "a fresh public target observation is required after lift"
                            if final_target is None
                            else "the post-lift semantic candidate is near neither the "
                            "expected nor original target position"
                        ),
                    ),
                    state,
                )
            verification_mode = "origin_vacated"
            object_delta = tcp_delta.copy()
            reference_error = None
            candidate_evidence = {**candidate_evidence, "origin_vacated": True}
        assert object_delta is not None
        moved_enough = np.linalg.norm(object_delta) >= 0.5 * np.linalg.norm(tcp_delta)
        if verification_mode == "candidate_followed_tcp" and float(tcp_delta[2]) > 0.02:
            # An object held by one edge pivots: it rises a fraction of the
            # lift and swings sideways (a lid rose 5 cm of 10 and fell back
            # once the arm moved off).  A held object rises with the fingers.
            moved_enough = moved_enough and float(object_delta[2]) >= LIFT_FOLLOW_FRACTION * float(tcp_delta[2])
        if not moved_enough:
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.OBJECT_SLIPPED,
                    effects={
                        "object_attached": False,
                        "candidate_identity_consistent": True,
                        "candidate_reference_error_m": reference_error,
                        "target_motion_m": object_delta.tolist(),
                        "tcp_motion_m": tcp_delta.tolist(),
                        **candidate_evidence,
                    },
                    message="target did not move with the lifting TCP",
                ),
                state,
            )
        if self._active_track is not None:
            diagnostics = dict(self._active_track.diagnostics)
            tcp_to_object_offset = (
                self._lift_start_target.world_centroid
                - self._lift_start_pose
            )
            diagnostics["tcp_to_object_offset_m"] = tcp_to_object_offset.tolist()
            if self._lift_start_quaternion is not None:
                # The offset holds for this wrist orientation only; see
                # _held_offset_for_current_wrist.
                diagnostics["hold_quaternion_xyzw"] = self._lift_start_quaternion.tolist()
            diagnostics["lift_verification"] = {
                "mode": verification_mode,
                "camera": None if final_target is None else final_target.source_camera,
                "reference_error_m": reference_error,
                "target_motion_m": object_delta.tolist(),
                "tcp_motion_m": tcp_delta.tolist(),
            }
            self._active_track = replace(
                self._active_track,
                state=TrackState.LIFTED,
                diagnostics=diagnostics,
            )
        return self._begin_grasp_success_retreat(
            self._result(
                SkillStatus.SUCCEEDED,
                effects={
                    "object_attached": True,
                    "verified_from_public_observation": True,
                    "verification_mode": verification_mode,
                    "gripper_contact_observed": still_held is True,
                    "candidate_identity_consistent": True,
                    "candidate_reference_error_m": reference_error,
                    "target_motion_m": object_delta.tolist(),
                    "tcp_motion_m": tcp_delta.tolist(),
                    **candidate_evidence,
                },
            ),
            state,
        )

    def apply_pregrasp_alignment(
        self,
        translation_m: np.ndarray,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        if (
            self.request is None
            or self.request.skill is not SkillName.GRASP
            or self.phase != "await_refinement"
            or self.arm not in (ArmName.LEFT, ArmName.RIGHT)
            or self._active_track is None
            or self._alignment_applied
        ):
            if self.request is None:
                raise RuntimeError("no running grasp")
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pregrasp view alignment is not currently expected",
            )
        translation = np.asarray(translation_m, dtype=float)
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pregrasp alignment translation must be finite xyz",
            )
        state = self._state(observation)
        current_pose = self._pose(state, self.arm)
        planned = self._plan_one(
            self.arm,
            current_pose.position_m + translation,
            state,
            "view_alignment",
            quaternion_xyzw=current_pose.quaternion_xyzw,
        )
        if isinstance(planned, FailureCode):
            return self._result(SkillStatus.FAILED, failure=planned)
        self._alignment_applied = True
        self._refinement_requested = False
        self.phase = "view_alignment"
        return planned

    def apply_precontact_alignment(
        self,
        translation_m: np.ndarray,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        if self.request is not None and self.request.skill is SkillName.GRASP:
            return self.apply_pregrasp_alignment(translation_m, observation)
        if (
            self.request is None
            or self.request.skill is not SkillName.PLACE
            or self.phase != "await_place_refinement"
            or self.arm not in (ArmName.LEFT, ArmName.RIGHT)
            or self._alignment_applied
        ):
            if self.request is None:
                raise RuntimeError("no running precontact skill")
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pre-place view alignment is not currently expected",
            )
        translation = np.asarray(translation_m, dtype=float)
        if translation.shape != (3,) or not np.all(np.isfinite(translation)):
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="precontact alignment translation must be finite xyz",
            )
        state = self._state(observation)
        current_pose = self._pose(state, self.arm)
        planned = self._plan_one(
            self.arm,
            current_pose.position_m + translation,
            state,
            "view_alignment",
            quaternion_xyzw=current_pose.quaternion_xyzw,
        )
        if isinstance(planned, FailureCode):
            return self._result(SkillStatus.FAILED, failure=planned)
        self._alignment_applied = True
        self.phase = "place_view_alignment"
        return planned

    def apply_pregrasp_refinement(
        self,
        feedback: PregraspRefinementFeedback,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        if (
            self.request is None
            or self.request.skill is not SkillName.GRASP
            or self.phase != "await_refinement"
            or self.arm not in (ArmName.LEFT, ArmName.RIGHT)
            or self._active_track is None
        ):
            if self.request is None:
                raise RuntimeError("no running grasp")
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pregrasp refinement is not currently expected",
            )
        if self._refinement_applied:
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pregrasp refinement feedback was already applied",
            )
        self._refinement_applied = True

        failure = feedback.failure_code
        if failure in {
            FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
        }:
            assert self._active_track.grasp_position_m is not None
            assert self._active_track.grasp_quaternion_xyzw is not None
            diagnostics = dict(self._active_track.diagnostics)
            diagnostics["pregrasp_refinement_fallback"] = {
                "failure_code": failure.value,
                "message": feedback.message,
                "used_locked_pose": True,
            }
            self._active_track = replace(
                self._active_track,
                diagnostics=diagnostics,
            )
            state = self._state(observation)
            planned = self._plan_one(
                self.arm,
                self._active_track.grasp_position_m,
                state,
                "approach",
                quaternion_xyzw=self._active_track.grasp_quaternion_xyzw,
                gripper_command=self.gripper.open_command(self.arm),
            )
            if isinstance(planned, FailureCode):
                return self._begin_grasp_failure_retreat(
                    self._result(SkillStatus.FAILED, failure=planned),
                    state,
                )
            self._approach_last_position_m = None
            self.phase = "approach"
            return planned

        if not feedback.confirmation.target_confirmed or feedback.confirmation.reacquire:
            failure = failure or FailureCode.TARGET_IDENTITY_REJECTED
        if failure is not None:
            diagnostics = dict(self._active_track.diagnostics)
            diagnostics["pregrasp_confirmation"] = {
                "target_confirmed": feedback.confirmation.target_confirmed,
                "reacquire": feedback.confirmation.reacquire,
                "reason": feedback.confirmation.reason,
                "failure_code": failure.value,
            }
            self._active_track = replace(
                self._active_track,
                state=TrackState.INVALID,
                diagnostics=diagnostics,
            )
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=failure,
                    effects={"pregrasp_confirmed": False, "reacquire": True},
                    message=feedback.message or feedback.confirmation.reason,
                ),
                self._state(observation),
            )

        refinement = feedback.refinement
        assert refinement is not None
        expected_camera = f"{self.arm.value}_wrist"
        if (
            refinement.camera != expected_camera
            or refinement.grounded_target.source_camera != expected_camera
        ):
            self._active_track = replace(
                self._active_track,
                state=TrackState.INVALID,
                diagnostics={
                    **self._active_track.diagnostics,
                    "pregrasp_failure": "refinement came from the inactive wrist",
                },
            )
            return self._begin_grasp_failure_retreat(
                self._result(
                    SkillStatus.FAILED,
                    failure=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                    message="refinement must come from the selected arm's wrist",
                ),
                self._state(observation),
            )

        assert self._active_track.grasp_position_m is not None
        assert self._active_track.pregrasp_position_m is not None
        assert self._active_track.grasp_quaternion_xyzw is not None
        assert self._active_track.pregrasp_quaternion_xyzw is not None
        translation = np.asarray(refinement.translation_m, dtype=float)
        half_yaw = 0.5 * float(refinement.yaw_delta_rad)
        yaw_quaternion = np.array([0.0, 0.0, np.sin(half_yaw), np.cos(half_yaw)])
        grasp_quaternion = quat_normalize(
            quat_mul(yaw_quaternion, self._active_track.grasp_quaternion_xyzw)
        )
        pregrasp_quaternion = quat_normalize(
            quat_mul(yaw_quaternion, self._active_track.pregrasp_quaternion_xyzw)
        )
        semantic = self._active_track.semantic_target
        if feedback.confirmation.grasp_part is not None:
            semantic = SemanticTarget(
                query=semantic.query,
                part=feedback.confirmation.grasp_part,
                spatial_hint=semantic.spatial_hint,
            )
        diagnostics = dict(self._active_track.diagnostics)
        diagnostics["pregrasp_confirmation"] = {
            "target_confirmed": True,
            "reacquire": False,
            "reason": feedback.confirmation.reason,
            "grasp_part": feedback.confirmation.grasp_part,
        }
        diagnostics["wrist_refinement"] = {
            "camera": refinement.camera,
            "translation_m": translation.tolist(),
            "yaw_delta_rad": float(refinement.yaw_delta_rad),
            **refinement.diagnostics,
        }
        # Wrist refinement corrects the locked object's pose.  Its local SAM
        # component can include a touching support surface, so do not let a
        # transient local mask redefine the object's physical footprint.
        refined_grounding = replace(
            refinement.grounded_target,
            extents=np.asarray(self._active_track.grounding.extents, dtype=float).copy(),
        )
        grasp_position = self._grasp_position(
            refined_grounding,
            grasp_quaternion,
            self.approach_clearance_m,
            semantic.part,
        )
        pregrasp_position = self._grasp_position(
            refined_grounding,
            pregrasp_quaternion,
            self.pregrasp_clearance_m,
            semantic.part,
        )
        approach_axis = quat_rotate(grasp_quaternion, np.array([1.0, 0.0, 0.0]))
        diagnostics["semantic_grasp_anchor_m"] = (
            grasp_position
            + approach_axis
            * (self.tool_contact_offset_m + self.approach_clearance_m)
        ).tolist()
        self._active_track = replace(
            self._active_track,
            semantic_target=semantic,
            grounding=refined_grounding,
            state=TrackState.REFINED,
            grasp_position_m=grasp_position,
            grasp_quaternion_xyzw=grasp_quaternion,
            pregrasp_position_m=pregrasp_position,
            pregrasp_quaternion_xyzw=pregrasp_quaternion,
            diagnostics=diagnostics,
        )
        self.target = refined_grounding
        state = self._state(observation)
        planned = self._plan_one(
            self.arm,
            self._active_track.pregrasp_position_m,
            state,
            "correction",
            quaternion_xyzw=self._active_track.pregrasp_quaternion_xyzw,
        )
        if isinstance(planned, FailureCode):
            self._active_track = replace(self._active_track, state=TrackState.INVALID)
            return self._begin_grasp_failure_retreat(
                self._result(SkillStatus.FAILED, failure=planned),
                state,
            )
        self.phase = "correction"
        return planned

    def apply_precontact_refinement(
        self,
        feedback: PrecontactRefinementFeedback,
        observation: Observation,
    ) -> ActionChunk | SkillResult:
        if feedback.purpose is RefinementPurpose.GRASP:
            return self.apply_pregrasp_refinement(feedback, observation)
        if (
            self.request is None
            or self.request.skill is not SkillName.PLACE
            or self.phase != "await_place_refinement"
            or self.arm not in (ArmName.LEFT, ArmName.RIGHT)
        ):
            if self.request is None:
                raise RuntimeError("no running precontact skill")
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="pre-place refinement is not currently expected",
            )
        if feedback.purpose is not RefinementPurpose.PLACE:
            return self._result(
                SkillStatus.REJECTED,
                failure=FailureCode.INVALID_REQUEST,
                message="place requires place-purpose refinement",
            )
        if feedback.failure_code is not None:
            return self._result(
                SkillStatus.FAILED,
                failure=feedback.failure_code,
                message=feedback.message,
            )
        assert feedback.refinement is not None
        destination = feedback.refinement.grounded_destination
        if destination is None:
            return self._result(
                SkillStatus.FAILED,
                failure=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
                message="place refinement did not return destination geometry",
            )
        self._destination = destination
        state = self._state(observation)
        planned = self._plan_toward(
            self.arm,
            self._preplace_position(self._place_clearance()),
            state,
            "place_correction",
        )
        if isinstance(planned, FailureCode):
            return self._result(SkillStatus.FAILED, failure=planned)
        self.phase = "place_correction"
        self._phase_replans = 0
        return planned


__all__ = [
    "ManipulationLimits",
    "ManipulationTarget",
    "ManipulationSkillMachine",
    "SUPPORTED",
    "TargetRole",
    "role_for_request",
    "validate_manipulation_request",
]
