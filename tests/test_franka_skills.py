"""Deterministic dual-Franka skill-state-machine tests."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import (  # noqa: E402
    ArmName,
    FailureCode,
    SemanticTarget,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
)
from robomem.core.action import quat_rotate  # noqa: E402
from robomem.core.types import Observation  # noqa: E402
from robomem.perception.grounding import GroundedTarget  # noqa: E402
from robomem.perception.target_track import TargetTrack, TrackState  # noqa: E402
from robomem.perception.wrist_refinement import WristRefinement  # noqa: E402
from robomem.policy.target_confirmation import TargetConfirmation  # noqa: E402
from robomem.skills.base import (  # noqa: E402
    ActionChunk,
    ActionStep,
    ArmCommand,
    PoseTarget,
    PregraspRefinementFeedback,
    PregraspRefinementRequest,
)
from robomem.skills.franka import FrankaSkillMachine  # noqa: E402


IDENTITY_XYZW = np.array([0.0, 0.0, 0.0, 1.0])


def arm_state(position, gripper=0.0):
    pose = np.r_[np.asarray(position, dtype=float), IDENTITY_XYZW]
    return {
        "ee_pose": pose.copy(),
        "tcp_pose": pose.copy(),
        "gripper": float(gripper),
        "joint_state": np.zeros(7),
    }


def observation(left=(0.3, 0.2, 0.3), right=(0.3, -0.2, 0.3), *, grippers=(0.0, 0.0)):
    return Observation(
        t=0,
        episode_id="skill-test",
        state={
            "left": arm_state(left, grippers[0]),
            "right": arm_state(right, grippers[1]),
        },
    )


def target(z=0.05):
    return GroundedTarget(
        query="green block",
        source_camera="head",
        mask_bbox_xyxy=(10, 20, 30, 40),
        world_centroid=np.array([0.45, -0.1, z]),
        top_surface=np.array([0.45, -0.1, z + 0.04]),
        extents=np.array([0.04, 0.04, 0.04]),
        principal_axes=np.eye(3),
        confidence=0.9,
        uncertainty_m=0.003,
        point_count=100,
    )


def target_track(grounded=None):
    item = grounded or target()
    return TargetTrack(
        track_id="locked-green-block",
        semantic_target=SemanticTarget("green block", "body", "center-right"),
        grounding=item,
        source_observation_id="skill-test:0",
        source_observation_version=0,
        state=TrackState.ACQUIRED,
    )


class FakeMotionBackend:
    def __init__(self, costs=None, unreachable=()):
        self.costs = costs or {ArmName.LEFT: 2.0, ArmName.RIGHT: 1.0}
        self.unreachable = set(unreachable)
        self.calls = []

    def plan_pose(self, arm, target_pose, current_state):
        self.calls.append((arm, target_pose, current_state))
        if arm in self.unreachable:
            return FailureCode.UNREACHABLE_TARGET
        current = np.asarray(current_state[arm.value]["ee_pose"][:3], dtype=float)
        steps = []
        for fraction in np.linspace(0.25, 1.0, 4):
            position = current + fraction * (target_pose.position_m - current)
            steps.append(
                ActionStep(
                    commands={
                        arm: ArmCommand(
                            pose=PoseTarget(position, target_pose.quaternion_xyzw),
                            gripper=float(current_state[arm.value]["gripper"]),
                        )
                    }
                )
            )
        return ActionChunk(tuple(steps), phase="planner", cost=self.costs[arm])


class FakeGripper:
    def open_command(self, arm):
        return 0.0

    def close_command(self, arm):
        return 1.0

    def object_between_fingers(self, arm, before_state, after_state):
        value = float(after_state[arm.value]["gripper"])
        return 0.2 < value < 0.8


class UninstrumentedGripper(FakeGripper):
    def object_between_fingers(self, arm, before_state, after_state):
        return None


class RecordingGripper(FakeGripper):
    def __init__(self):
        self.close_calls = []

    def close_command(self, arm):
        self.close_calls.append(arm)
        return super().close_command(arm)


class SequenceTracker:
    def __init__(self, grounded):
        self.grounded = list(grounded)
        self.calls = 0
        self.references = []

    def locate(self, observation, semantic_target, *, reference_world_m=None):
        self.references.append(
            None
            if reference_world_m is None
            else np.asarray(reference_world_m, dtype=float).copy()
        )
        item = self.grounded[min(self.calls, len(self.grounded) - 1)]
        self.calls += 1
        return item


class LegacySequenceTracker:
    """Pre-reference tracker interface retained for injected adapters."""

    def __init__(self, grounded):
        self.grounded = list(grounded)
        self.calls = 0

    def locate(self, observation, semantic_target):
        item = self.grounded[min(self.calls, len(self.grounded) - 1)]
        self.calls += 1
        return item


class CameraSequenceTracker(SequenceTracker):
    def __init__(self, by_camera):
        super().__init__([])
        self.by_camera = {name: list(values) for name, values in by_camera.items()}
        self.camera_calls = []

    def locate(
        self,
        observation,
        semantic_target,
        *,
        reference_world_m=None,
        camera=None,
    ):
        self.camera_calls.append(camera)
        self.references.append(
            None
            if reference_world_m is None
            else np.asarray(reference_world_m, dtype=float).copy()
        )
        values = self.by_camera.get(camera, [])
        return values.pop(0) if values else None


def apply_chunk(obs, chunk, *, active_gripper=None):
    next_state = {
        side: {
            key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value
            for key, value in values.items()
        }
        for side, values in obs.state.items()
    }
    last = chunk.steps[-1]
    for arm, command in last.commands.items():
        pose = np.r_[command.pose.position_m, command.pose.quaternion_xyzw]
        next_state[arm.value]["ee_pose"] = pose.copy()
        next_state[arm.value]["tcp_pose"] = pose.copy()
        next_state[arm.value]["gripper"] = command.gripper
    if active_gripper is not None:
        next_state["right"]["gripper"] = active_gripper
    return Observation(t=obs.t + 1, episode_id=obs.episode_id, state=next_state)


def assert_bounded_and_idle_held(chunk, before, active, max_steps=8, max_delta=0.05):
    assert 1 <= len(chunk.steps) <= max_steps
    idle = ArmName.LEFT if active is ArmName.RIGHT else ArmName.RIGHT
    previous = {
        arm: np.asarray(before.state[arm.value]["ee_pose"][:3], dtype=float)
        for arm in (ArmName.LEFT, ArmName.RIGHT)
    }
    for step in chunk.steps:
        assert set(step.commands) == {ArmName.LEFT, ArmName.RIGHT}
        for arm, command in step.commands.items():
            delta = np.linalg.norm(command.pose.position_m - previous[arm])
            assert delta <= max_delta + 1e-9
            previous[arm] = command.pose.position_m
        assert np.array_equal(
            step.commands[idle].pose.position_m,
            np.asarray(before.state[idle.value]["ee_pose"][:3]),
        )


def move_track_to_refinement_request(machine, locked_track, obs):
    pregrasp = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "auto", "target": "green block"}
        ),
        locked_track,
        obs,
    )
    assert isinstance(pregrasp, ActionChunk) and pregrasp.phase == "pre_grasp"
    at_pregrasp = apply_chunk(obs, pregrasp)
    request = machine.advance(at_pregrasp)
    assert isinstance(request, PregraspRefinementRequest)
    return pregrasp, at_pregrasp, request


def accepted_feedback(machine, *, translation=(0.01, 0.0, 0.0), yaw=0.0):
    assert machine.active_track is not None
    current = machine.active_track.grounding
    translation = np.asarray(translation, dtype=float)
    refined = replace(
        current,
        source_camera=f"{machine.arm.value}_wrist",
        world_centroid=current.world_centroid + translation,
        top_surface=current.top_surface + translation,
    )
    return PregraspRefinementFeedback(
        confirmation=TargetConfirmation(
            target_confirmed=True,
            grasp_part="middle section",
            reacquire=False,
            reason="same object",
        ),
        refinement=WristRefinement(
            grounded_target=refined,
            camera=f"{machine.arm.value}_wrist",
            roi_bbox_xyxy=(20, 20, 40, 40),
            translation_m=translation,
            yaw_delta_rad=yaw,
            diagnostics={"accepted": True},
        ),
    )


def test_tracked_grasp_locks_a_complete_plan_then_pauses_once_at_pregrasp():
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()]), close_settle_steps=1
    )
    obs = observation()
    pregrasp, at_pregrasp, request = move_track_to_refinement_request(
        machine, target_track(), obs
    )

    assert machine.arm is ArmName.RIGHT
    assert machine.active_track is request.track
    assert request.arm is ArmName.RIGHT
    assert request.active_wrist_camera == "right_wrist"
    assert request.observation_id == "skill-test"
    assert request.observation_version == 1
    assert machine.active_track.state is TrackState.PREGRASP
    assert np.allclose(
        pregrasp.steps[-1].commands[ArmName.RIGHT].pose.position_m,
        machine.active_track.pregrasp_position_m,
    )
    assert machine.active_track.grasp_position_m is not None
    assert gripper.close_calls == []
    with pytest.raises(RuntimeError, match="feedback"):
        machine.advance(at_pregrasp)
    assert gripper.close_calls == []


@pytest.mark.parametrize(
    "feedback",
    [
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(False, None, True, "not visible"),
            failure_code=FailureCode.TARGET_NOT_VISIBLE_IN_WRIST,
            message="not visible",
        ),
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(True, "body", False, "match"),
            failure_code=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            message="ambiguous",
        ),
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(True, "body", False, "match"),
            failure_code=FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
            message="correction is not trustworthy",
        ),
    ],
)
def test_unavailable_wrist_refinement_uses_locked_grasp_pose(feedback):
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()]), close_settle_steps=1
    )
    _, at_pregrasp, _ = move_track_to_refinement_request(
        machine, target_track(), observation()
    )
    locked_grasp = machine.active_track.grasp_position_m.copy()

    outcome = machine.apply_pregrasp_refinement(feedback, at_pregrasp)

    assert isinstance(outcome, ActionChunk)
    assert outcome.phase == "approach"
    assert machine.active_track.state is TrackState.PREGRASP
    assert outcome.steps[-1].commands[ArmName.RIGHT].pose.position_m == pytest.approx(
        locked_grasp
    )
    assert gripper.close_calls == []
    at_approach = apply_chunk(at_pregrasp, outcome)
    closing = machine.advance(at_approach)
    assert isinstance(closing, ActionChunk)
    assert closing.phase == "close"
    assert gripper.close_calls == [ArmName.RIGHT]


@pytest.mark.parametrize(
    "feedback, expected",
    [
        (
            PregraspRefinementFeedback(
                confirmation=TargetConfirmation(False, None, True, "wrong object"),
                failure_code=FailureCode.TARGET_IDENTITY_REJECTED,
                message="semantic mismatch",
            ),
            FailureCode.TARGET_IDENTITY_REJECTED,
        ),
    ],
)
def test_identity_rejection_retreats_without_closing(feedback, expected):
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()])
    )
    obs = observation()
    start_position = obs.state["right"]["tcp_pose"][:3].copy()
    _, at_pregrasp, _ = move_track_to_refinement_request(
        machine, target_track(), obs
    )
    outcome = machine.apply_pregrasp_refinement(feedback, at_pregrasp)
    assert isinstance(outcome, ActionChunk)
    assert outcome.phase == "grasp_failure_retreat"
    assert machine.active_track.state is TrackState.INVALID
    obs = at_pregrasp
    while isinstance(outcome, ActionChunk):
        obs = apply_chunk(obs, outcome)
        outcome = machine.advance(obs)

    assert isinstance(outcome, SkillResult)
    assert outcome.status is SkillStatus.FAILED
    assert outcome.failure_code is expected
    assert machine.active_track.state is TrackState.INVALID
    assert obs.state["right"]["tcp_pose"][:3] == pytest.approx(start_position)
    assert gripper.close_calls == []


def test_accepted_refinement_corrects_at_clearance_before_approach_and_closing():
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()]), close_settle_steps=1
    )
    obs = observation()
    _, at_pregrasp, _ = move_track_to_refinement_request(
        machine, target_track(), obs
    )
    locked_pregrasp = machine.active_track.pregrasp_position_m.copy()
    locked_grasp = machine.active_track.grasp_position_m.copy()

    correction = machine.apply_pregrasp_refinement(
        accepted_feedback(machine, translation=(0.01, 0.0, 0.0)),
        at_pregrasp,
    )
    assert isinstance(correction, ActionChunk) and correction.phase == "correction"
    assert_bounded_and_idle_held(correction, at_pregrasp, ArmName.RIGHT)
    assert np.allclose(
        correction.steps[-1].commands[ArmName.RIGHT].pose.position_m,
        locked_pregrasp + np.array([0.01, 0.0, 0.0]),
    )
    assert machine.active_track.state is TrackState.REFINED
    assert machine.active_track.semantic_target.part == "middle section"
    assert gripper.close_calls == []

    after_correction = apply_chunk(at_pregrasp, correction)
    approach = machine.advance(after_correction)
    assert isinstance(approach, ActionChunk) and approach.phase == "approach"
    assert np.allclose(
        approach.steps[-1].commands[ArmName.RIGHT].pose.position_m,
        locked_grasp + np.array([0.01, 0.0, 0.0]),
    )
    assert gripper.close_calls == []
    after_approach = apply_chunk(after_correction, approach)
    close = machine.advance(after_approach)
    assert close.phase == "close"
    assert gripper.close_calls == [ArmName.RIGHT]
    duplicate = machine.apply_pregrasp_refinement(
        accepted_feedback(machine, translation=(0.0, 0.0, 0.0)),
        after_approach,
    )
    assert duplicate.status is SkillStatus.REJECTED
    assert duplicate.failure_code is FailureCode.INVALID_REQUEST


def test_raised_top_handle_recomputes_grasp_at_midheight_from_wrist_geometry():
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()]), close_settle_steps=1
    )
    lid = replace(
        target(),
        query="tan lid",
        top_surface=target().world_centroid + np.array([0.0, 0.0, 0.002]),
    )
    _, at_pregrasp, _ = move_track_to_refinement_request(
        machine,
        TargetTrack(
            track_id="locked-lid",
            semantic_target=SemanticTarget("tan lid", "top handle", "leftmost"),
            grounding=lid,
            source_observation_id="skill-test:0",
            source_observation_version=0,
            state=TrackState.ACQUIRED,
        ),
        observation(),
    )
    refined = replace(
        lid,
        source_camera="right_wrist",
        world_centroid=lid.world_centroid + np.array([0.002, 0.003, 0.0]),
        top_surface=lid.world_centroid + np.array([0.002, 0.003, 0.026]),
    )

    machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(
                True, "top handle", False, "same raised handle"
            ),
            refinement=WristRefinement(
                grounded_target=refined,
                camera="right_wrist",
                roi_bbox_xyxy=(10, 20, 30, 40),
                translation_m=np.array([0.002, 0.003, 0.0]),
                yaw_delta_rad=0.0,
            ),
        ),
        at_pregrasp,
    )

    grasp_position = machine.active_track.grasp_position_m
    orientation = machine.active_track.grasp_quaternion_xyzw
    approach_axis = quat_rotate(orientation, np.array([1.0, 0.0, 0.0]))
    contact_anchor = grasp_position + approach_axis * (
        machine.tool_contact_offset_m + machine.approach_clearance_m
    )
    assert contact_anchor[:2] == pytest.approx(refined.top_surface[:2])
    assert contact_anchor[2] == pytest.approx(
        0.5 * (refined.world_centroid[2] + refined.top_surface[2])
    )


def test_raised_handle_uses_extent_when_dense_top_collapses_centroid_to_surface():
    machine = FrankaSkillMachine(
        FakeMotionBackend(), FakeGripper(), SequenceTracker([]), close_settle_steps=1
    )
    lid = replace(
        target(),
        query="tan lid",
        source_camera="right_wrist",
        world_centroid=np.array([0.0, -0.1, 0.861]),
        top_surface=np.array([0.0, -0.1, 0.862]),
        extents=np.array([0.12, 0.10, 0.12]),
    )
    orientation = machine._top_down_orientation(ArmName.RIGHT, lid)

    grasp_position = machine._grasp_position(
        lid,
        orientation,
        clearance_m=0.0,
        semantic_part="top handle",
    )
    approach_axis = quat_rotate(orientation, np.array([1.0, 0.0, 0.0]))
    contact_anchor = grasp_position + approach_axis * machine.tool_contact_offset_m

    assert contact_anchor[2] == pytest.approx(0.847)


def test_tracked_grasp_allows_one_safe_view_alignment_before_refinement():
    gripper = RecordingGripper()
    machine = FrankaSkillMachine(
        FakeMotionBackend(), gripper, SequenceTracker([target()])
    )
    obs = observation()
    _, at_pregrasp, request = move_track_to_refinement_request(
        machine, target_track(), obs
    )
    assert request.allow_view_alignment is True
    locked_pregrasp = machine.active_track.pregrasp_position_m.copy()

    alignment = machine.apply_pregrasp_alignment(
        np.array([0.0, 0.03, 0.0]),
        at_pregrasp,
    )

    assert isinstance(alignment, ActionChunk)
    assert alignment.phase == "view_alignment"
    assert np.allclose(
        alignment.steps[-1].commands[ArmName.RIGHT].pose.position_m,
        locked_pregrasp + np.array([0.0, 0.03, 0.0]),
    )
    assert gripper.close_calls == []
    after_alignment = apply_chunk(at_pregrasp, alignment)
    second_request = machine.advance(after_alignment)
    assert isinstance(second_request, PregraspRefinementRequest)
    assert second_request.allow_view_alignment is False
    assert machine.active_track.pregrasp_position_m.tolist() == pytest.approx(
        locked_pregrasp.tolist()
    )


def test_refined_grasp_verifies_active_wrist_before_head_fallback():
    initial = target()
    moved = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]),
        source_camera="head",
    )
    tracker = CameraSequenceTracker({"right_wrist": [None], "head": [moved]})
    machine = FrankaSkillMachine(
        FakeMotionBackend(), UninstrumentedGripper(), tracker, close_settle_steps=1
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict({"skill": "grasp", "target": "green block"}),
        target_track(initial),
        obs,
    )
    feedback_applied = False
    while not isinstance(output, SkillResult):
        if isinstance(output, PregraspRefinementRequest):
            output = machine.apply_pregrasp_refinement(
                accepted_feedback(machine, translation=(0.0, 0.0, 0.0)), obs
            )
            feedback_applied = True
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert feedback_applied is True
    assert output.status is SkillStatus.SUCCEEDED
    assert machine.active_track.state is TrackState.LIFTED
    assert tracker.camera_calls == ["right_wrist", "head"]
    assert output.observed_effects["verification_candidate_camera"] == "head"


def test_top_down_grasp_has_bounded_phases_holds_idle_arm_and_verifies_attachment():
    initial_target = target()
    moved_target = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial_target.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = FrankaSkillMachine(
        motion=FakeMotionBackend(),
        gripper=FakeGripper(),
        tracker=SequenceTracker([moved_target]),
        close_settle_steps=9,
    )
    request = SkillRequest.from_dict(
        {
            "skill": "grasp",
            "arm": "auto",
            "target": "green block",
            "constraints": {"approach": "top"},
        }
    )

    obs = observation()
    outputs = [machine.start(request, initial_target, obs)]
    assert machine.arm is ArmName.RIGHT
    pregrasp_command = outputs[0].steps[-1].commands[ArmName.RIGHT]
    approach_axis = quat_rotate(
        pregrasp_command.pose.quaternion_xyzw, np.array([1.0, 0.0, 0.0])
    )
    finger_length_axis = quat_rotate(
        pregrasp_command.pose.quaternion_xyzw, np.array([0.0, 0.0, 1.0])
    )
    assert np.isclose(approach_axis[2], -np.cos(0.10), atol=1e-4)
    assert np.isclose(np.linalg.norm(approach_axis[:2]), np.sin(0.10), atol=1e-4)
    assert np.isclose(
        abs(np.dot(finger_length_axis[:2], [1.0, 0.0]))
        / np.linalg.norm(finger_length_axis[:2]),
        1.0,
        atol=1e-4,
    )
    assert np.allclose(
        pregrasp_command.pose.position_m + 0.22 * approach_axis,
        initial_target.top_surface,
        atol=1e-4,
    )

    phases = []
    while isinstance(outputs[-1], ActionChunk):
        chunk = outputs[-1]
        phases.append(chunk.phase)
        if chunk.phase == "approach":
            command = chunk.steps[-1].commands[ArmName.RIGHT]
            approach_axis = quat_rotate(
                command.pose.quaternion_xyzw, np.array([1.0, 0.0, 0.0])
            )
            assert np.allclose(
                command.pose.position_m + 0.14 * approach_axis,
                initial_target.top_surface,
                atol=1e-4,
            )
        assert_bounded_and_idle_held(chunk, obs, ArmName.RIGHT)
        obs = apply_chunk(obs, chunk)
        if chunk.phase == "close":
            obs.state["right"]["gripper"] = 0.5
        outputs.append(machine.advance(obs))

    assert phases == [
        "pre_grasp",
        "approach",
        "close",
        "close",
        "lift",
        "grasp_success_retreat",
    ]
    result = outputs[-1]
    assert isinstance(result, SkillResult)
    assert result.status is SkillStatus.SUCCEEDED
    assert result.observed_effects["object_attached"] is True
    assert result.observed_effects["verified_from_public_observation"] is True


def test_auto_selects_reachable_lower_cost_arm():
    backend = FakeMotionBackend(costs={ArmName.LEFT: 0.5, ArmName.RIGHT: 3.0})
    machine = FrankaSkillMachine(backend, FakeGripper(), SequenceTracker([target()]))
    chunk = machine.start(
        SkillRequest.from_dict({"skill": "reach", "arm": "auto", "target": "block"}),
        target(),
        observation(),
    )
    assert isinstance(chunk, ActionChunk)
    assert machine.arm is ArmName.LEFT
    assert [call[0] for call in backend.calls] == [ArmName.LEFT, ArmName.RIGHT]


def test_action_commands_use_ee_pose_frame_when_raw_tcp_pose_differs():
    obs = observation()
    obs.state["left"]["tcp_pose"][:3] = [9.0, 8.0, 7.0]
    obs.state["right"]["tcp_pose"][:3] = [-9.0, -8.0, -7.0]
    machine = FrankaSkillMachine(
        FakeMotionBackend(), FakeGripper(), SequenceTracker([target()])
    )

    chunk = machine.start(
        SkillRequest.from_dict({"skill": "observe", "arm": "right"}), None, obs
    )

    assert isinstance(chunk, ActionChunk)
    assert np.array_equal(
        chunk.steps[0].commands[ArmName.LEFT].pose.position_m,
        obs.state["left"]["ee_pose"][:3],
    )
    assert np.array_equal(
        chunk.steps[0].commands[ArmName.RIGHT].pose.position_m,
        obs.state["right"]["ee_pose"][:3],
    )


def test_no_reachable_arm_returns_structured_failure():
    backend = FakeMotionBackend(unreachable=(ArmName.LEFT, ArmName.RIGHT))
    machine = FrankaSkillMachine(backend, FakeGripper(), SequenceTracker([target()]))
    outcome = machine.start(
        SkillRequest.from_dict({"skill": "grasp", "arm": "auto", "target": "block"}),
        target(),
        observation(),
    )
    assert isinstance(outcome, SkillResult)
    assert outcome.status is SkillStatus.FAILED
    assert outcome.failure_code is FailureCode.UNREACHABLE_TARGET


def test_invalid_execution_limits_are_rejected_at_construction():
    invalid = {
        "max_phase_replans": 0,
        "max_cartesian_step_m": np.nan,
        "pregrasp_clearance_m": -0.01,
        "approach_clearance_m": np.inf,
        "tool_contact_offset_m": 0.0,
        "top_down_tilt_rad": np.pi / 4.0,
        "lift_distance_m": -0.1,
        "attachment_tolerance_m": 0.0,
        "minimum_lift_progress_m": np.nan,
        "place_containment_tolerance_m": -0.001,
    }
    for name, value in invalid.items():
        try:
            FrankaSkillMachine(
                FakeMotionBackend(),
                FakeGripper(),
                SequenceTracker([target()]),
                **{name: value},
            )
        except ValueError:
            continue
        raise AssertionError(f"invalid {name}={value!r} was accepted")

    try:
        FrankaSkillMachine(
            FakeMotionBackend(),
            FakeGripper(),
            SequenceTracker([target()]),
            lift_distance_m=0.01,
            minimum_lift_progress_m=0.02,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("minimum lift progress greater than commanded lift was accepted")


def run_grasp_until_result(*, after_close_gripper, moved_target, evaluator_success=True):
    initial_target = target()
    tracker = SequenceTracker([moved_target])
    machine = FrankaSkillMachine(
        FakeMotionBackend(), FakeGripper(), tracker, close_settle_steps=1
    )
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    obs = observation()
    output = machine.start(request, initial_target, obs)
    while isinstance(output, ActionChunk):
        phase = output.phase
        obs = apply_chunk(obs, output)
        obs.meta["evaluator_success"] = evaluator_success
        if phase == "close":
            obs.state["right"]["gripper"] = after_close_gripper
        output = machine.advance(obs)
    return output


def test_uninstrumented_gripper_uses_public_target_motion_to_verify_attachment():
    initial_target = target()
    moved_target = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial_target.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    tracker = SequenceTracker([moved_target])
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        UninstrumentedGripper(),
        tracker,
        close_settle_steps=1,
    )
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    obs = observation()
    output = machine.start(request, initial_target, obs)
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert phases == [
        "pre_grasp",
        "approach",
        "close",
        "lift",
        "grasp_success_retreat",
    ]
    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["object_attached"] is True
    assert output.observed_effects["verified_from_public_observation"] is True
    assert output.observed_effects["gripper_contact_observed"] is False
    assert np.allclose(
        output.observed_effects["verification_expected_world_centroid_m"],
        initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
    )
    assert np.allclose(
        output.observed_effects["verification_candidate_world_centroid_m"],
        moved_target.world_centroid,
    )
    assert np.allclose(
        tracker.references[-1],
        initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
    )


def test_successful_grasp_retreats_to_skill_start_while_holding_object():
    initial_target = target()
    moved_target = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial_target.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        UninstrumentedGripper(),
        SequenceTracker([moved_target]),
        close_settle_steps=1,
    )
    obs = observation()
    start_position = obs.state["right"]["ee_pose"][:3].copy()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "green block"}
        ),
        initial_target,
        obs,
    )
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        output_gripper = output.steps[-1].commands[ArmName.RIGHT].gripper
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert phases[-1] == "grasp_success_retreat"
    assert output_gripper == 1.0
    final_position = obs.state["right"]["ee_pose"][:3]
    # Back to the pre-skill xy, but a held object is never carried below the
    # height the verified lift reached.
    assert np.allclose(final_position[:2], start_position[:2])
    assert final_position[2] >= start_position[2]
    assert final_position[2] >= machine.lift_distance_m + 0.02
    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["object_attached"] is True


def test_zero_observed_lift_cannot_verify_an_uninstrumented_grasp():
    initial_target = target()
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        UninstrumentedGripper(),
        SequenceTracker([initial_target]),
        close_settle_steps=1,
    )
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    obs = observation()
    output = machine.start(request, initial_target, obs)
    while isinstance(output, ActionChunk):
        if output.phase != "lift":
            obs = apply_chunk(obs, output)
        else:
            obs = Observation(
                t=obs.t + 1,
                episode_id=obs.episode_id,
                state=obs.state,
            )
        output = machine.advance(obs)

    assert output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.UNVERIFIED_EFFECT
    assert output.observed_effects["tcp_motion_m"] == [0.0, 0.0, 0.0]


def run_grasp_with_observed_tcp_delta(delta):
    initial_target = target()
    delta = np.asarray(delta, dtype=float)
    moved_target = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + delta,
        top_surface=initial_target.top_surface + delta,
    )
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        UninstrumentedGripper(),
        SequenceTracker([moved_target]),
        close_settle_steps=1,
    )
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    obs = observation()
    output = machine.start(request, initial_target, obs)
    while isinstance(output, ActionChunk):
        if output.phase != "lift":
            obs = apply_chunk(obs, output)
        else:
            next_state = {
                side: {
                    key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value
                    for key, value in values.items()
                }
                for side, values in obs.state.items()
            }
            next_state["right"]["ee_pose"][:3] += delta
            next_state["right"]["tcp_pose"][:3] += delta
            obs = Observation(t=obs.t + 1, episode_id=obs.episode_id, state=next_state)
        output = machine.advance(obs)
    return output


def test_sideways_or_downward_motion_cannot_count_as_lift_progress():
    for delta in ([0.03, 0.0, 0.0], [0.0, 0.0, -0.03]):
        output = run_grasp_with_observed_tcp_delta(delta)
        assert output.status is SkillStatus.FAILED
        assert output.failure_code is FailureCode.UNVERIFIED_EFFECT
        assert output.observed_effects["observed_upward_lift_m"] <= 0.0


def test_legacy_two_argument_tracker_remains_compatible():
    initial_target = target()
    moved_target = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial_target.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        UninstrumentedGripper(),
        LegacySequenceTracker([moved_target]),
        close_settle_steps=1,
    )
    request = SkillRequest.from_dict({"skill": "grasp", "target": "green block"})
    obs = observation()
    output = machine.start(request, initial_target, obs)
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["verified_from_public_observation"] is True


def test_failed_finger_closure_is_grasp_not_established():
    result = run_grasp_until_result(after_close_gripper=1.0, moved_target=target())
    assert result.failure_code is FailureCode.GRASP_NOT_ESTABLISHED
    assert result.status is SkillStatus.FAILED


def test_object_that_does_not_follow_tcp_is_slipped_even_if_evaluator_says_success():
    result = run_grasp_until_result(
        after_close_gripper=0.5,
        moved_target=target(),
        evaluator_success=True,
    )
    assert result.failure_code is FailureCode.OBJECT_SLIPPED
    assert result.status is SkillStatus.FAILED


def test_an_object_that_rises_only_part_of_the_lift_is_slipped():
    # held by one edge: the object pivots up half the lift and swings 4 cm sideways
    initial_target = target()
    pivoting = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.04, 0.0, 0.05]),
        top_surface=initial_target.top_surface + np.array([0.04, 0.0, 0.05]),
    )
    machine = FrankaSkillMachine(
        FakeMotionBackend(), UninstrumentedGripper(), SequenceTracker([pivoting]),
        close_settle_steps=1, attachment_tolerance_m=0.08,
    )
    obs = observation()
    output = machine.start(SkillRequest.from_dict({"skill": "grasp", "target": "green block"}), initial_target, obs)
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.OBJECT_SLIPPED


def test_failed_grasp_retreats_to_skill_start_before_reporting_failure():
    initial_target = target()
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        FakeGripper(),
        SequenceTracker([initial_target]),
        close_settle_steps=1,
    )
    request = SkillRequest.from_dict(
        {"skill": "grasp", "arm": "right", "target": "green block"}
    )
    obs = observation()
    start_position = obs.state["right"]["ee_pose"][:3].copy()
    output = machine.start(request, target_track(initial_target), obs)
    phases = []
    while not isinstance(output, SkillResult):
        if isinstance(output, PregraspRefinementRequest):
            output = machine.apply_pregrasp_refinement(
                accepted_feedback(machine, translation=(0.0, 0.0, 0.0)), obs
            )
            continue
        phases.append(output.phase)
        obs = apply_chunk(
            obs,
            output,
            active_gripper=0.5 if output.phase == "close" else None,
        )
        output = machine.advance(obs)

    assert phases[-1] == "grasp_failure_retreat"
    assert np.allclose(obs.state["right"]["ee_pose"][:3], start_position)
    assert output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.OBJECT_SLIPPED
    assert machine.active_track.state is TrackState.INVALID


def test_grasp_pregrasp_opens_a_previously_closed_gripper():
    machine = FrankaSkillMachine(
        FakeMotionBackend(),
        FakeGripper(),
        SequenceTracker([target()]),
        close_settle_steps=1,
    )
    obs = observation(grippers=(0.0, 1.0))

    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "green block"}
        ),
        target(),
        obs,
    )

    assert isinstance(output, ActionChunk)
    assert output.phase == "pre_grasp"
    assert all(
        step.commands[ArmName.RIGHT].gripper == 0.0 for step in output.steps
    )


def test_far_same_category_reidentification_is_unverified_not_object_slipped():
    initial_target = target()
    wrong_instance = replace(
        initial_target,
        world_centroid=initial_target.world_centroid + np.array([0.25, -0.10, 0.30]),
        top_surface=initial_target.top_surface + np.array([0.25, -0.10, 0.30]),
    )

    result = run_grasp_until_result(
        after_close_gripper=0.5,
        moved_target=wrong_instance,
    )

    assert result.failure_code is FailureCode.UNVERIFIED_EFFECT
    assert result.status is SkillStatus.FAILED
    assert result.observed_effects["candidate_identity_consistent"] is False
    assert result.observed_effects["verification_candidate_camera"] == "head"


def test_missing_fresh_target_tracking_is_unverified_effect():
    result = run_grasp_until_result(after_close_gripper=0.5, moved_target=None)
    assert result.failure_code is FailureCode.UNVERIFIED_EFFECT


def test_observe_release_and_done_have_deterministic_boundaries():
    for skill in ("observe", "release"):
        machine = FrankaSkillMachine(FakeMotionBackend(), FakeGripper(), SequenceTracker([target()]))
        obs = observation(grippers=(0.5, 0.5))
        chunk = machine.start(SkillRequest.from_dict({"skill": skill, "arm": "right"}), None, obs)
        assert isinstance(chunk, ActionChunk) and chunk.phase == skill
        outcome = machine.advance(apply_chunk(obs, chunk))
        assert outcome.status is SkillStatus.SUCCEEDED

    machine = FrankaSkillMachine(FakeMotionBackend(), FakeGripper(), SequenceTracker([target()]))
    done = machine.start(SkillRequest.from_dict({"skill": "done"}), None, observation())
    assert isinstance(done, SkillResult)
    assert done.status is SkillStatus.SUCCEEDED and done.skill is SkillName.DONE


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"franka_skills: {len(tests)} tests passed")
