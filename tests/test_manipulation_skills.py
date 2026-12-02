"""Benchmark-independent manipulation-machine architecture tests."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.skill import (  # noqa: E402
    ArmName,
    FailureCode,
    SemanticTarget,
    SkillRequest,
    SkillResult,
)
from robomem.core.types import Observation  # noqa: E402
from robomem.perception.grounding import GroundedTarget  # noqa: E402
from robomem.perception.destination import GroundedDestination  # noqa: E402
from robomem.perception.target_track import TargetTrack, TrackState  # noqa: E402
from robomem.perception.wrist_refinement import WristRefinement  # noqa: E402
from robomem.perception.wrist_refinement import RefinementPurpose  # noqa: E402
from robomem.policy.target_confirmation import TargetConfirmation  # noqa: E402
from robomem.skills.base import (  # noqa: E402
    ActionChunk,
    ActionStep,
    ArmCommand,
    PoseTarget,
    PregraspRefinementFeedback,
    PregraspRefinementRequest,
    PrecontactRefinementFeedback,
    PrecontactRefinementRequest,
)


IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def architecture_api():
    try:
        from robomem.skills.base import ExecutionBackend
        from robomem.skills.franka import FrankaExecutionBackend, FrankaSkillMachine
        from robomem.skills.manipulation import ManipulationSkillMachine
    except ImportError as exc:
        pytest.fail(f"generic manipulation architecture is missing: {exc}")
    return ExecutionBackend, FrankaExecutionBackend, FrankaSkillMachine, ManipulationSkillMachine


def arm_state(position, gripper=0.0):
    pose = np.r_[np.asarray(position, dtype=float), IDENTITY]
    return {"ee_pose": pose.copy(), "tcp_pose": pose.copy(), "gripper": gripper}


def observation():
    return Observation(
        t=0,
        episode_id="generic-machine",
        state={
            "left": arm_state([0.3, 0.2, 0.3]),
            "right": arm_state([0.3, -0.2, 0.3]),
        },
    )


def target():
    return GroundedTarget(
        query="green block",
        source_camera="head",
        mask_bbox_xyxy=(10, 20, 30, 40),
        world_centroid=np.array([0.45, -0.1, 0.05]),
        top_surface=np.array([0.45, -0.1, 0.09]),
        extents=np.array([0.04, 0.04, 0.04]),
        principal_axes=np.eye(3),
        confidence=0.9,
        uncertainty_m=0.003,
        point_count=100,
    )


def track(item):
    return TargetTrack(
        track_id="green-block",
        semantic_target=SemanticTarget("green block"),
        grounding=item,
        source_observation_id="generic-machine:0",
        source_observation_version=0,
        state=TrackState.ACQUIRED,
    )


def held_track(item=None, arm=ArmName.RIGHT):
    value = track(item or target()).with_grasp_plan(
        arm=arm,
        grasp_position_m=[0.45, -0.1, 0.07],
        grasp_quaternion_xyzw=IDENTITY,
        pregrasp_position_m=[0.45, -0.1, 0.17],
        pregrasp_quaternion_xyzw=IDENTITY,
    )
    return TargetTrack.from_dict({**value.to_dict(), "state": "lifted"})


def destination(
    center=(0.10, -0.05, 0.05),
    support_half=(0.10, 0.10),
    role="surface",
):
    center = np.asarray(center, dtype=float)
    half = np.asarray(support_half, dtype=float)
    return GroundedDestination(
        role=role,
        center_m=center,
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=2.0 * half,
        footprint_bounds_xy_m=np.vstack((center[:2] - 0.03, center[:2] + 0.03)),
        support_bounds_xy_m=np.vstack((center[:2] - half, center[:2] + half)),
        source_camera="head",
        uncertainty_m=0.003,
        diagnostics={"query": "green mat"},
    )


class Motion:
    def plan_pose(self, arm, target_pose, current_state):
        start = np.asarray(current_state[arm.value]["ee_pose"][:3], dtype=float)
        steps = tuple(
            ActionStep(
                {
                    arm: ArmCommand(
                        PoseTarget(start + f * (target_pose.position_m - start), target_pose.quaternion_xyzw),
                        float(current_state[arm.value]["gripper"]),
                    )
                }
            )
            for f in (0.5, 1.0)
        )
        return ActionChunk(steps, phase="fake-plan", cost=1.0 if arm is ArmName.RIGHT else 2.0)


class SegmentLimitedMotion:
    """Mirror the live adapter's finite per-chunk planning horizon."""

    def __init__(self, max_distance_m):
        self.max_distance_m = float(max_distance_m)

    def plan_pose(self, arm, target_pose, current_state):
        start = np.asarray(current_state[arm.value]["ee_pose"][:3], dtype=float)
        delta = target_pose.position_m - start
        distance = float(np.linalg.norm(delta))
        if distance > self.max_distance_m + 1e-9:
            return FailureCode.UNREACHABLE_TARGET
        steps = max(1, int(np.ceil(distance / 0.04)))
        return ActionChunk(
            tuple(
                ActionStep(
                    {
                        arm: ArmCommand(
                            PoseTarget(
                                start + fraction * delta,
                                target_pose.quaternion_xyzw,
                            ),
                            float(current_state[arm.value]["gripper"]),
                        )
                    }
                )
                for fraction in np.linspace(1.0 / steps, 1.0, steps)
            ),
            phase="segment-limited",
            cost=distance,
        )


class ImmobileMotion:
    def plan_pose(self, arm, target_pose, current_state):
        current = np.asarray(current_state[arm.value]["ee_pose"], dtype=float)
        return ActionChunk(
            (
                ActionStep(
                    {
                        arm: ArmCommand(
                            PoseTarget(current[:3], current[3:]),
                            float(current_state[arm.value]["gripper"]),
                        )
                    }
                ),
            ),
            phase="immobile",
        )


class ContactLimitedMotion(Motion):
    """Stop downward motion at a simulated object/support contact height."""

    def __init__(self, floor_z, contact_offset_xy=(0.0, 0.0)):
        self.floor_z = float(floor_z)
        self.contact_offset_xy = np.asarray(contact_offset_xy, dtype=float)

    def plan_pose(self, arm, target_pose, current_state):
        position = np.asarray(target_pose.position_m, dtype=float).copy()
        if position[2] <= self.floor_z:
            position[:2] += self.contact_offset_xy
        position[2] = max(position[2], self.floor_z)
        return super().plan_pose(
            arm,
            PoseTarget(position, target_pose.quaternion_xyzw, target_pose.frame),
            current_state,
        )


class Gripper:
    def open_command(self, arm):
        return 0.0

    def close_command(self, arm):
        return 1.0

    def object_between_fingers(self, arm, before_state, after_state):
        return 0.2 < float(after_state[arm.value]["gripper"]) < 0.8


class Tracker:
    def __init__(self, values):
        self.values = list(values)

    def locate(self, observation, semantic_target, **kwargs):
        return self.values.pop(0) if self.values else None


class CameraTracker:
    def __init__(self, values):
        self.values = dict(values)
        self.calls = []

    def locate(self, observation, semantic_target, *, camera=None, **kwargs):
        self.calls.append(camera)
        return self.values.get(camera)


class TaskFreeExecutionBackend:
    """Fake embodiment backend with no benchmark or task-name dependency."""

    def __init__(self):
        self.motion = Motion()
        self.gripper = Gripper()
        self.max_chunk_steps = 8
        self.max_phase_replans = 12
        self.max_cartesian_step_m = 0.05
        self.close_settle_steps = 1
        self.pregrasp_clearance_m = 0.10
        self.approach_clearance_m = 0.02
        self.tool_contact_offset_m = 0.12
        self.top_down_tilt_rad = 0.10
        self.lift_distance_m = 0.10
        self.attachment_tolerance_m = 0.04
        self.minimum_lift_progress_m = 0.01
        self.place_containment_tolerance_m = 0.005
        self.top_down_quaternions_xyzw = {
            ArmName.LEFT: np.array([0.353564, -0.61239, -0.353524, -0.61239]),
            ArmName.RIGHT: np.array([0.61239, -0.353524, -0.61239, -0.353523]),
        }


def apply_chunk(obs, chunk):
    state = {
        side: {
            key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value
            for key, value in values.items()
        }
        for side, values in obs.state.items()
    }
    for arm, command in chunk.steps[-1].commands.items():
        pose = np.r_[command.pose.position_m, command.pose.quaternion_xyzw]
        state[arm.value]["ee_pose"] = pose.copy()
        state[arm.value]["tcp_pose"] = pose.copy()
        state[arm.value]["gripper"] = command.gripper
    if chunk.phase == "close":
        state["right"]["gripper"] = 0.5
    return Observation(t=obs.t + 1, episode_id=obs.episode_id, state=state)


def apply_chunk_with_residual(obs, chunk, residual_m=0.001):
    """Apply a chunk while mirroring small real-controller pose residuals."""

    updated = apply_chunk(obs, chunk)
    if chunk.phase == "transit":
        arm = ArmName.RIGHT
        updated.state[arm.value]["ee_pose"][0] += residual_m
        updated.state[arm.value]["tcp_pose"][0] += residual_m
    return updated


def serialize(output):
    if isinstance(output, ActionChunk):
        return (
            "chunk",
            output.phase,
            [
                {
                    arm.value: (
                        command.pose.position_m.tolist(),
                        command.pose.quaternion_xyzw.tolist(),
                        command.gripper,
                    )
                    for arm, command in step.commands.items()
                }
                for step in output.steps
            ],
        )
    if isinstance(output, PregraspRefinementRequest):
        return (
            "refinement",
            output.arm.value,
            output.active_wrist_camera,
            output.allow_view_alignment,
        )
    assert isinstance(output, SkillResult)
    return (
        "result",
        output.status.value,
        output.skill.value,
        output.arm.value,
        output.failure_code.value if output.failure_code else None,
        output.observed_effects,
    )


def run_tracked_grasp(machine, verification_bias=None):
    initial = target()
    bias = np.zeros(3) if verification_bias is None else np.asarray(verification_bias)
    moved = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]) + bias,
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]) + bias,
    )
    machine.tracker.values[:] = [moved]
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict({"skill": "grasp", "target": "green block"}),
        track(initial),
        obs,
    )
    trace = []
    while True:
        trace.append(serialize(output))
        if isinstance(output, SkillResult):
            return trace
        if isinstance(output, PregraspRefinementRequest):
            grounding = machine.active_track.grounding
            wrist_grounding = replace(
                grounding, source_camera=f"{machine.arm.value}_wrist"
            )
            output = machine.apply_pregrasp_refinement(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(True, "body", False, "same"),
                    refinement=WristRefinement(
                        grounded_target=wrist_grounding,
                        camera=f"{machine.arm.value}_wrist",
                        roi_bbox_xyxy=(10, 20, 30, 40),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)


@pytest.mark.parametrize(
    "request_data,target_required",
    [
        ({"skill": "observe", "arm": "right"}, False),
        ({"skill": "reach", "target": "green block"}, True),
        ({"skill": "lift", "arm": "right"}, False),
        ({"skill": "release", "arm": "right"}, False),
        ({"skill": "done"}, False),
    ],
)
def test_task_free_execution_backend_runs_generic_skill_boundaries(request_data, target_required):
    ExecutionBackend, _, _, ManipulationSkillMachine = architecture_api()
    backend = TaskFreeExecutionBackend()
    assert isinstance(backend, ExecutionBackend)
    machine = ManipulationSkillMachine(backend, Tracker([target()]))
    output = machine.start(
        SkillRequest.from_dict(request_data), target() if target_required else None, observation()
    )
    if isinstance(output, ActionChunk):
        output = machine.advance(apply_chunk(observation(), output))
    assert isinstance(output, SkillResult)


def test_legacy_constructor_and_generic_machine_have_golden_grasp_parity():
    _, FrankaExecutionBackend, FrankaSkillMachine, ManipulationSkillMachine = architecture_api()
    legacy = FrankaSkillMachine(Motion(), Gripper(), Tracker([]), close_settle_steps=1)
    generic = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1), Tracker([])
    )

    assert run_tracked_grasp(legacy) == run_tracked_grasp(generic)
    assert legacy.arm is generic.arm is ArmName.RIGHT
    assert legacy.active_track.state is generic.active_track.state is TrackState.LIFTED
    assert np.asarray(
        legacy.active_track.diagnostics["tcp_to_object_offset_m"]
    ).shape == (3,)
    assert legacy.active_track.diagnostics["tcp_to_object_offset_m"] == pytest.approx(
        generic.active_track.diagnostics["tcp_to_object_offset_m"]
    )


def test_grasp_transform_uses_locked_pre_lift_geometry_not_noisy_verification():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            Motion(),
            Gripper(),
            close_settle_steps=1,
            attachment_tolerance_m=0.08,
        ),
        Tracker([]),
    )

    trace = run_tracked_grasp(machine, verification_bias=[0.02, -0.01, 0.0])

    expected = (
        machine._lift_start_target.world_centroid
        - machine._lift_start_pose
    )
    assert machine.active_track.diagnostics[
        "tcp_to_object_offset_m"
    ] == pytest.approx(expected)
    success_retreat = next(
        item
        for item in trace
        if item[0] == "chunk" and item[1] == "grasp_success_retreat"
    )
    final_quaternion = success_retreat[2][-1][machine.arm.value][1]
    assert final_quaternion == pytest.approx(
        machine.active_track.grasp_quaternion_xyzw
    )


def test_grasp_verification_selects_nearest_candidate_across_public_cameras():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    initial = target()
    expected = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]),
        source_camera="head",
    )
    wrong_wrist = replace(
        expected,
        world_centroid=expected.world_centroid + np.array([0.15, 0.10, 0.0]),
        top_surface=expected.top_surface + np.array([0.15, 0.10, 0.0]),
        source_camera="right_wrist",
    )
    tracker = CameraTracker({"right_wrist": wrong_wrist, "head": expected})
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        tracker,
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict({"skill": "grasp", "target": "green block"}),
        track(initial),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PregraspRefinementRequest):
            output = machine.apply_pregrasp_refinement(
                PregraspRefinementFeedback(
                    confirmation=TargetConfirmation(True, "body", False, "same"),
                    refinement=WristRefinement(
                        grounded_target=replace(
                            machine.active_track.grounding,
                            source_camera="right_wrist",
                        ),
                        camera="right_wrist",
                        roi_bbox_xyxy=(10, 20, 30, 40),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert tracker.calls == ["right_wrist", "head"]
    assert output.status.value == "succeeded"
    assert output.observed_effects["verification_candidate_camera"] == "head"


def manipulation_target_type():
    from robomem.skills import manipulation as module

    value = getattr(module, "ManipulationTarget", None)
    if value is None:
        pytest.fail("ManipulationTarget is missing")
    return value


def held_observation():
    obs = observation()
    obs.state["right"]["gripper"] = 0.5
    return obs


def test_transport_uses_safe_lift_transit_and_preplace_without_release():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1), Tracker([])
    )
    obs = held_observation()
    obs.state["right"]["ee_pose"][2] = 0.20
    obs.state["right"]["tcp_pose"][2] = 0.20
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "transport", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    assert isinstance(output, ActionChunk)
    safe_lift_position = output.steps[-1].commands[ArmName.RIGHT].pose.position_m
    assert safe_lift_position[2] == pytest.approx(0.29)
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        assert output.steps[-1].commands[ArmName.RIGHT].gripper == 1.0  # the close command, not the measured 0.5: keep clamping while carrying
        assert output.steps[-1].commands[ArmName.LEFT].gripper == 0.0
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    semantic_phases = [
        phase
        for index, phase in enumerate(phases)
        if index == 0 or phase != phases[index - 1]
    ]
    assert semantic_phases == ["safe_lift", "transit", "preplace"]
    assert output.status.value == "succeeded"
    assert output.observed_effects["object_transported"] is True
    assert "transport_source_position_m" not in output.observed_effects
    assert "transport_source_position_m" not in output.private


def test_transport_safe_lift_clears_the_destination_with_the_held_object_bottom():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    tall = replace(target(), extents=np.array([0.12, 0.12, 0.10]))
    held = replace(
        held_track(tall),
        diagnostics={"tcp_to_object_offset_m": [0.0, 0.0, -0.16]},
    )
    goal = destination(center=(-0.20, -0.18, 0.78), role="part")
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            SegmentLimitedMotion(max_distance_m=0.32),
            Gripper(),
            max_chunk_steps=1,
            max_cartesian_step_m=0.05,
            close_settle_steps=1,
        ),
        Tracker([]),
    )
    obs = held_observation()
    obs.state["right"]["ee_pose"][2] = 0.90
    obs.state["right"]["tcp_pose"][2] = 0.90

    output = machine.start(
        SkillRequest.from_dict(
            {
                "skill": "transport",
                "arm": "right",
                "target": "blue block",
                "constraints": {"target_role": "part"},
            }
        ),
        ManipulationTarget(held, goal),
        obs,
    )

    safe_lift_chunks = 0
    while isinstance(output, ActionChunk) and output.phase == "safe_lift":
        safe_lift_chunks += 1
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert safe_lift_chunks > 1
    assert isinstance(output, ActionChunk)
    assert output.phase == "transit"
    safe_tcp_z = obs.state["right"]["tcp_pose"][2]
    assert safe_tcp_z == pytest.approx(1.09)
    held_bottom_z = safe_tcp_z - 0.16 - 0.5 * tall.extents[2]
    assert held_bottom_z == pytest.approx(
        goal.center_m[2] + machine.pregrasp_clearance_m
    )


def test_transport_does_not_accumulate_lift_when_already_above_safe_height():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1), Tracker([])
    )
    obs = held_observation()
    obs.state["right"]["ee_pose"][2] = 0.60
    obs.state["right"]["tcp_pose"][2] = 0.60

    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "transport", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )

    assert isinstance(output, ActionChunk)
    assert output.phase == "transit"
    assert output.steps[-1].commands[ArmName.RIGHT].pose.position_m[2] == pytest.approx(
        0.60
    )


def test_transport_splits_a_valid_long_lateral_move_across_bounded_chunks():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    execution = FrankaExecutionBackend(
        SegmentLimitedMotion(max_distance_m=0.32),
        Gripper(),
        max_chunk_steps=8,
        max_cartesian_step_m=0.04,
        close_settle_steps=1,
    )
    machine = ManipulationSkillMachine(execution, Tracker([]))
    obs = held_observation()
    far_destination = destination(center=(-0.05, 0.10, 0.05))
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "transport", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), far_destination),
        obs,
    )
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        assert len(output.steps) <= 8
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert phases == ["transit", "transit", "preplace"]
    assert output.status.value == "succeeded"


def test_transport_accepts_small_controller_residual_at_segment_goal():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    execution = FrankaExecutionBackend(
        SegmentLimitedMotion(max_distance_m=0.32),
        Gripper(),
        max_chunk_steps=8,
        max_cartesian_step_m=0.04,
        close_settle_steps=1,
    )
    machine = ManipulationSkillMachine(execution, Tracker([]))
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "transport", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(
            held_track(), destination(center=(-0.05, 0.10, 0.05))
        ),
        obs,
    )

    phases = []
    for _ in range(20):
        if not isinstance(output, ActionChunk):
            break
        phases.append(output.phase)
        obs = apply_chunk_with_residual(obs, output)
        output = machine.advance(obs)

    assert not isinstance(output, ActionChunk), "transport repeated residual corrections"
    assert output.status.value == "succeeded"
    assert phases == ["transit", "transit", "preplace"]


def test_grasp_splits_a_long_pregrasp_move_before_requesting_refinement():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    execution = FrankaExecutionBackend(
        SegmentLimitedMotion(max_distance_m=0.32),
        Gripper(),
        max_chunk_steps=8,
        max_cartesian_step_m=0.04,
        close_settle_steps=1,
    )
    far = replace(
        target(),
        world_centroid=np.array([-0.10, 0.10, 0.05]),
        top_surface=np.array([-0.10, 0.10, 0.09]),
    )
    machine = ManipulationSkillMachine(execution, Tracker([]))
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(far),
        obs,
    )
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert phases == ["pre_grasp", "pre_grasp"]
    assert isinstance(output, PrecontactRefinementRequest)


def test_grasp_stops_after_a_finite_number_of_pregrasp_replans():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            ImmobileMotion(),
            Gripper(),
            max_phase_replans=3,
            close_settle_steps=1,
        ),
        Tracker([]),
    )
    obs = observation()
    elongated = replace(target(), extents=np.array([0.06, 0.03, 0.04]))  # no second closing direction
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(elongated),
        obs,
    )
    emitted = 0
    phases = []
    while isinstance(output, ActionChunk):
        emitted += len(output.steps)
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.failure_code is FailureCode.EXECUTION_TIMEOUT
    assert phases.count("pre_grasp") == 4 and phases[-1] == "grasp_failure_retreat"
    assert emitted == 5  # four pre-grasp attempts, then one retreat step back to the start


def test_a_stalled_pregrasp_over_a_near_square_object_tries_the_quarter_turn():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(ImmobileMotion(), Gripper(), max_phase_replans=3, close_settle_steps=1),
        Tracker([]),
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict({"skill": "grasp", "arm": "right", "target": "red block"}),
        track(target()),
        obs,
    )
    first = machine._active_track.pregrasp_quaternion_xyzw.copy()
    phases = []
    while isinstance(output, ActionChunk):
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert output.failure_code is FailureCode.EXECUTION_TIMEOUT
    assert phases.count("pre_grasp") == 7  # four at the first yaw, three more a quarter turn round
    turned = machine._active_track.pregrasp_quaternion_xyzw
    assert abs(float(np.dot(first, turned))) == pytest.approx(np.cos(np.pi / 4), abs=1e-6)


def test_grasp_does_not_close_until_locked_approach_pose_is_reached():
    """Catch closing the gripper after RMBench rejects an EE plan."""

    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            Motion(),
            Gripper(),
            max_phase_replans=2,
            close_settle_steps=1,
        ),
        Tracker([]),
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(target()),
        obs,
    )
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, PrecontactRefinementRequest)

    approach = machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            failure_code=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            message="wrist mask was ambiguous",
        ),
        obs,
    )
    assert isinstance(approach, ActionChunk)
    assert approach.phase == "approach"

    # Simulate RMBench/CuRobo rejecting the requested pose: time advances but
    # the public TCP pose remains at the pre-grasp location.
    stalled = Observation(t=obs.t + 1, episode_id=obs.episode_id, state=obs.state)
    retry = machine.advance(stalled)

    assert isinstance(retry, ActionChunk)
    assert retry.phase == "approach"
    assert all(
        command.gripper == pytest.approx(0.0)
        for command in retry.steps[-1].commands.values()
    )


def test_grasp_does_not_close_at_right_position_with_wrong_ee_orientation():
    """Catch translation-only approach acceptance before finger closure."""

    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(target()),
        obs,
    )
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    approach = machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            failure_code=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
        ),
        obs,
    )
    assert isinstance(approach, ActionChunk)
    reached = apply_chunk(obs, approach)
    reached.state["right"]["ee_pose"][3:] = np.array([0.0, 0.0, 0.0, 1.0])
    reached.state["right"]["tcp_pose"][3:] = np.array([0.0, 0.0, 0.0, 1.0])

    retry = machine.advance(reached)

    assert isinstance(retry, ActionChunk)
    assert retry.phase == "approach"


def test_approach_retry_budget_is_independent_of_pregrasp_replans():
    """Catch a long pregrasp move consuming the entire approach retry budget."""

    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            Motion(),
            Gripper(),
            max_phase_replans=1,
            max_chunk_steps=8,
            max_cartesian_step_m=0.04,
            close_settle_steps=1,
        ),
        Tracker([]),
    )
    target_requiring_one_pregrasp_replan = replace(
        target(),
        world_centroid=np.array([0.25, -0.15, 0.15]),
        top_surface=np.array([0.25, -0.15, 0.19]),
    )
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(target_requiring_one_pregrasp_replan),
        obs,
    )
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, PrecontactRefinementRequest)

    approach = machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            failure_code=FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
        ),
        obs,
    )
    assert isinstance(approach, ActionChunk)
    stalled = Observation(t=obs.t + 1, episode_id=obs.episode_id, state=obs.state)

    retry = machine.advance(stalled)

    assert isinstance(retry, ActionChunk)
    assert retry.phase == "approach"


def test_wrist_refinement_updates_pose_without_inflating_locked_object_size():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    initial = target()
    obs = observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "red block"}
        ),
        track(initial),
        obs,
    )
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    request = output
    assert isinstance(request, PrecontactRefinementRequest)
    inflated = replace(
        initial,
        source_camera="right_wrist",
        world_centroid=initial.world_centroid + np.array([0.002, 0.0, 0.0]),
        top_surface=initial.top_surface + np.array([0.002, 0.0, 0.0]),
        extents=np.array([0.12, 0.14, 0.04]),
    )

    machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(True, "body", False, "same"),
            refinement=WristRefinement(
                grounded_target=inflated,
                camera="right_wrist",
                roi_bbox_xyxy=(10, 20, 30, 40),
                translation_m=np.array([0.002, 0.0, 0.0]),
                yaw_delta_rad=0.0,
            ),
        ),
        obs,
    )

    assert machine.active_track.grounding.world_centroid == pytest.approx(
        inflated.world_centroid
    )
    assert machine.active_track.grounding.extents == pytest.approx(initial.extents)


def test_rejected_pregrasp_identity_retreats_before_reporting_failure():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    obs = observation()
    start_position = obs.state["right"]["tcp_pose"][:3].copy()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "white pen"}
        ),
        track(target()),
        obs,
    )
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, PregraspRefinementRequest)
    assert not np.allclose(obs.state["right"]["tcp_pose"][:3], start_position)

    output = machine.apply_pregrasp_refinement(
        PregraspRefinementFeedback(
            confirmation=TargetConfirmation(
                False,
                None,
                True,
                "wrist target is the wrong object",
            ),
            failure_code=FailureCode.TARGET_IDENTITY_REJECTED,
            message="wrist target is the wrong object",
        ),
        obs,
    )

    assert isinstance(output, ActionChunk)
    assert output.phase == "grasp_failure_retreat"
    assert machine.active_track.state is TrackState.INVALID
    while isinstance(output, ActionChunk):
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status.value == "failed"
    assert output.failure_code is FailureCode.TARGET_IDENTITY_REJECTED
    assert obs.state["right"]["tcp_pose"][:3] == pytest.approx(start_position)


def test_place_refines_descends_opens_retreats_and_verifies_public_containment():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    final_object = replace(
        target(),
        world_centroid=destination().center_m.copy(),
        top_surface=destination().center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([final_object]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    phases = []
    refinement_count = 0
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            refinement_count += 1
            assert output.purpose is RefinementPurpose.PLACE
            refined = output.target
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=final_object,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=refined,
                    ),
                ),
                obs,
            )
            continue
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert refinement_count == 1
    semantic_phases = [
        phase
        for index, phase in enumerate(phases)
        if index == 0 or phase != phases[index - 1]
    ]
    assert semantic_phases == [
        "pre_place",
        "place_correction",
        "descend",
        "open_settle",
        "retreat",
    ]
    assert output.status.value == "succeeded"
    assert output.observed_effects["object_placed"] is True
    assert output.observed_effects["place_contained"] is True
    assert output.observed_effects["released_from_tcp"] is True


def test_place_retreats_to_the_episode_park_position_after_release():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    final_object = replace(
        target(),
        world_centroid=destination().center_m.copy(),
        top_surface=destination().center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([final_object]),
    )
    obs = held_observation()
    source = np.array([0.31, -0.24, 0.33])
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(
            held_track(), destination(), retreat_position_m=source
        ),
        obs,
    )
    phases = []
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=final_object,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=output.target,
                    ),
                ),
                obs,
            )
            continue
        phases.append(output.phase)
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    semantic_phases = [
        phase
        for index, phase in enumerate(phases)
        if index == 0 or phase != phases[index - 1]
    ]
    assert semantic_phases[-2:] == ["retreat_lift", "retreat_transit"]
    final_tcp = obs.state["right"]["tcp_pose"][:3]
    assert final_tcp[:2] == pytest.approx(source[:2])
    assert final_tcp[2] >= source[2]
    assert output.status.value == "succeeded"


def test_place_compensates_for_the_verified_object_offset_in_the_gripper():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    tcp_to_object = np.array([0.015, -0.010, -0.12])
    held = replace(
        held_track(),
        diagnostics={"tcp_to_object_offset_m": tcp_to_object.tolist()},
    )
    goal = destination()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    obs = held_observation()
    desired_tcp_xy = goal.center_m[:2] - tcp_to_object[:2]
    obs.state["right"]["ee_pose"][:2] = desired_tcp_xy
    obs.state["right"]["tcp_pose"][:2] = desired_tcp_xy

    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held, goal),
        obs,
    )

    assert isinstance(output, ActionChunk)
    commanded = output.steps[-1].commands[ArmName.RIGHT].pose.position_m
    assert commanded[:2] == pytest.approx(goal.center_m[:2] - tcp_to_object[:2])
    assert commanded[2] == pytest.approx(
        goal.center_m[2]
        + 0.5 * held.grounding.extents[2]
        + machine.pregrasp_clearance_m
        - tcp_to_object[2]
    )


def test_place_turns_the_grip_offset_with_the_wrist_since_the_lift():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    tcp_to_object = np.array([0.015, -0.010, -0.12])
    held = replace(
        held_track(),
        diagnostics={
            "tcp_to_object_offset_m": tcp_to_object.tolist(),
            "hold_quaternion_xyzw": IDENTITY.tolist(),
        },
    )
    goal = destination()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    obs = held_observation()
    # the wrist has made a half turn about vertical since the lift (a rotate)
    half_turn = np.array([0.0, 0.0, 1.0, 0.0])
    turned = np.array([-0.015, 0.010, -0.12])
    for key in ("ee_pose", "tcp_pose"):
        obs.state["right"][key][3:] = half_turn
        obs.state["right"][key][:2] = goal.center_m[:2] - turned[:2]

    output = machine.start(
        SkillRequest.from_dict({"skill": "place", "arm": "right", "target": "green mat"}),
        ManipulationTarget(held, goal),
        obs,
    )

    assert isinstance(output, ActionChunk)
    commanded = output.steps[-1].commands[ArmName.RIGHT].pose.position_m
    assert commanded[:2] == pytest.approx(goal.center_m[:2] - turned[:2])


def test_place_allows_exactly_one_calibrated_wrist_view_alignment():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    obs = apply_chunk(obs, output)
    request = machine.advance(obs)
    assert isinstance(request, PrecontactRefinementRequest)
    assert request.allow_view_alignment is True

    aligned = machine.apply_precontact_alignment(
        np.array([0.0, 0.03, 0.0]), obs
    )
    assert isinstance(aligned, ActionChunk)
    assert aligned.phase == "view_alignment"
    obs = apply_chunk(obs, aligned)
    second = machine.advance(obs)
    assert isinstance(second, PrecontactRefinementRequest)
    assert second.purpose is RefinementPurpose.PLACE
    assert second.allow_view_alignment is False


def test_place_converges_after_bounded_wrist_alignment_before_descending_or_opening():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    goal = destination()
    final_object = replace(
        target(),
        world_centroid=goal.center_m.copy(),
        top_surface=goal.center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            Motion(),
            Gripper(),
            close_settle_steps=1,
            max_chunk_steps=1,
            max_cartesian_step_m=0.02,
        ),
        Tracker([final_object]),
    )
    obs = held_observation()
    preplace = goal.center_m + np.array([0.0, 0.0, 0.24])
    obs.state["right"]["ee_pose"][:3] = preplace
    obs.state["right"]["tcp_pose"][:3] = preplace

    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), goal),
        obs,
    )
    obs = apply_chunk(obs, output)
    request = machine.advance(obs)
    assert isinstance(request, PrecontactRefinementRequest)

    alignment = machine.apply_precontact_alignment(
        np.array([0.0, 0.08, 0.0]), obs
    )
    obs = apply_chunk(obs, alignment)
    request = machine.advance(obs)
    assert isinstance(request, PrecontactRefinementRequest)
    correction = machine.apply_precontact_refinement(
        PrecontactRefinementFeedback(
            purpose=RefinementPurpose.PLACE,
            refinement=WristRefinement(
                grounded_target=final_object,
                camera="right_wrist",
                roi_bbox_xyxy=(40, 40, 60, 60),
                translation_m=np.zeros(3),
                yaw_delta_rad=0.0,
                purpose=RefinementPurpose.PLACE,
                grounded_destination=goal,
            ),
        ),
        obs,
    )
    assert correction.phase == "place_correction"
    obs = apply_chunk(obs, correction)

    # A bounded first correction leaves a residual.  It must not advance to
    # descent (and eventually release) until the pre-place pose has converged.
    correction = machine.advance(obs)
    assert isinstance(correction, ActionChunk)
    assert correction.phase == "place_correction"

    output = correction
    opened_at_goal = False
    descend_goal = goal.center_m + np.array([0.0, 0.0, 0.16])
    while not isinstance(output, SkillResult):
        if output.phase == "open_settle":
            assert obs.state["right"]["ee_pose"][:2] == pytest.approx(
                descend_goal[:2], abs=0.002
            )
            assert abs(obs.state["right"]["ee_pose"][2] - descend_goal[2]) <= 0.015
            opened_at_goal = True
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert opened_at_goal is True
    assert output.status.value == "succeeded"


def test_place_accepts_bounded_vertical_contact_residual_after_xy_converges():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    goal = destination()
    descend_goal_z = float(
        goal.center_m[2]
        + 0.5 * held_track().grounding.extents[2]
        + 0.02
        + 0.12
    )
    contact_floor_z = descend_goal_z + 0.014
    contact_offset_xy = np.array([0.001, 0.013])
    final_object = replace(
        target(),
        world_centroid=goal.center_m.copy(),
        top_surface=goal.center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            ContactLimitedMotion(contact_floor_z, contact_offset_xy),
            Gripper(),
            close_settle_steps=1,
        ),
        Tracker([final_object]),
    )
    obs = held_observation()
    preplace = goal.center_m + np.array([0.0, 0.0, 0.24])
    obs.state["right"]["ee_pose"][:3] = preplace
    obs.state["right"]["tcp_pose"][:3] = preplace
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        ),
        ManipulationTarget(held_track(), goal),
        obs,
    )
    opened_at_contact = False
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=final_object,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=goal,
                    ),
                ),
                obs,
            )
            continue
        if output.phase == "open_settle":
            assert obs.state["right"]["ee_pose"][:2] == pytest.approx(
                goal.center_m[:2] + contact_offset_xy
            )
            assert obs.state["right"]["ee_pose"][2] == pytest.approx(contact_floor_z)
            opened_at_contact = True
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)
    assert opened_at_contact is True
    assert output.status.value == "succeeded"


def test_transport_and_place_report_missing_attachment_and_small_destination():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper()), Tracker([])
    )
    request = SkillRequest.from_dict(
        {"skill": "transport", "arm": "right", "target": "mat"}
    )
    missing = machine.start(
        request,
        ManipulationTarget(None, destination()),
        held_observation(),
    )
    assert missing.failure_code is FailureCode.OBJECT_NOT_ATTACHED

    tiny = destination(support_half=(0.005, 0.005))
    too_small = machine.start(
        request,
        ManipulationTarget(held_track(), tiny),
        held_observation(),
    )
    assert too_small.failure_code is FailureCode.DESTINATION_TOO_SMALL

    enclosing_part = destination(support_half=(0.005, 0.005), role="part")
    accepted = machine.start(
        request,
        ManipulationTarget(held_track(), enclosing_part),
        held_observation(),
    )
    assert isinstance(accepted, ActionChunk)


def test_part_place_verifies_that_a_larger_held_cover_encloses_the_target():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    goal = destination(support_half=(0.02, 0.02), role="part")
    cover = replace(
        target(),
        query="tan lid",
        world_centroid=goal.center_m + np.array([0.0, 0.0, 0.04]),
        top_surface=goal.center_m + np.array([0.0, 0.0, 0.06]),
        extents=np.array([0.08, 0.08, 0.04]),
    )
    held = held_track(cover)
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([cover]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "blue block"}
        ),
        ManipulationTarget(held, goal),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=cover,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=goal,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status.value == "succeeded"
    assert output.observed_effects["place_contained"] is True
    assert output.observed_effects["placement_relation"] == "destination_part_within_held"


def test_part_place_accepts_planar_contact_offset_while_cover_encloses_target():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    goal = destination(support_half=(0.02, 0.02), role="part")
    cover = replace(
        target(),
        query="tan lid",
        world_centroid=goal.center_m + np.array([0.0, 0.0, 0.04]),
        top_surface=goal.center_m + np.array([0.0, 0.0, 0.06]),
        extents=np.array([0.12, 0.12, 0.04]),
    )
    held = held_track(cover)
    descend_goal_z = float(
        goal.center_m[2]
        + 0.5 * held.grounding.extents[2]
        + 0.02
        + 0.12
    )
    contact_offset_xy = np.array([0.002, 0.010])
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(
            ContactLimitedMotion(descend_goal_z + 0.014, contact_offset_xy),
            Gripper(),
            close_settle_steps=1,
        ),
        Tracker([cover]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "blue block"}
        ),
        ManipulationTarget(held, goal),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=cover,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=goal,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status.value == "succeeded"
    assert output.observed_effects["placement_relation"] == "destination_part_within_held"


def test_place_propagates_refinement_failure_before_descent():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper()), Tracker([])
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    obs = apply_chunk(obs, output)
    request = machine.advance(obs)
    assert isinstance(request, PrecontactRefinementRequest)
    result = machine.apply_precontact_refinement(
        PrecontactRefinementFeedback(
            purpose=RefinementPurpose.PLACE,
            failure_code=FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS,
            message="too far",
        ),
        obs,
    )
    assert result.failure_code is FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS


def test_place_fails_when_observed_object_is_not_contained():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    outside = replace(
        target(),
        world_centroid=np.array([0.5, 0.5, 0.05]),
        top_surface=np.array([0.5, 0.5, 0.07]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([outside]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=target(),
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=output.target,
                    ),
                ),
                obs,
            )
        else:
            obs = apply_chunk(obs, output)
            output = machine.advance(obs)
    assert output.failure_code is FailureCode.PLACE_NOT_CONTAINED


def test_place_verification_uses_the_nearest_public_camera_candidate():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    distractor = replace(
        target(),
        world_centroid=np.array([0.5, 0.5, 0.05]),
        top_surface=np.array([0.5, 0.5, 0.07]),
    )
    placed = replace(
        target(),
        source_camera="right_wrist",
        world_centroid=destination().center_m.copy(),
        top_surface=destination().center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([distractor, placed]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "mat"}
        ),
        ManipulationTarget(held_track(), destination()),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=placed,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=output.target,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status.value == "succeeded"
    assert output.observed_effects["observed_object_center_m"] == pytest.approx(
        destination().center_m
    )


def test_place_containment_uses_fresh_observed_not_inflated_held_footprint():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = architecture_api()
    ManipulationTarget = manipulation_target_type()
    goal = destination(support_half=(0.04, 0.04))
    inflated = replace(
        held_track(),
        grounding=replace(
            held_track().grounding,
            extents=np.array([0.078, 0.078, 0.04]),
        ),
    )
    observed = replace(
        target(),
        world_centroid=goal.center_m + np.array([0.022, 0.0, 0.0]),
        top_surface=goal.center_m + np.array([0.022, 0.0, 0.02]),
        extents=np.array([0.04, 0.04, 0.04]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(Motion(), Gripper(), close_settle_steps=1),
        Tracker([observed]),
    )
    obs = held_observation()
    output = machine.start(
        SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "mat"}
        ),
        ManipulationTarget(inflated, goal),
        obs,
    )
    while not isinstance(output, SkillResult):
        if isinstance(output, PrecontactRefinementRequest):
            output = machine.apply_precontact_refinement(
                PrecontactRefinementFeedback(
                    purpose=RefinementPurpose.PLACE,
                    refinement=WristRefinement(
                        grounded_target=observed,
                        camera="right_wrist",
                        roi_bbox_xyxy=(40, 40, 60, 60),
                        translation_m=np.zeros(3),
                        yaw_delta_rad=0.0,
                        purpose=RefinementPurpose.PLACE,
                        grounded_destination=output.target,
                    ),
                ),
                obs,
            )
            continue
        obs = apply_chunk(obs, output)
        output = machine.advance(obs)

    assert output.status.value == "succeeded"
    assert output.observed_effects["place_contained"] is True
    assert output.observed_effects["containment_tolerance_m"] == pytest.approx(0.005)


def test_post_lift_sighting_must_match_the_grasped_objects_colour():
    _, _, _, ManipulationSkillMachine = architecture_api()
    machine = ManipulationSkillMachine.__new__(ManipulationSkillMachine)
    machine._lift_start_target = replace(target(), mean_rgb=np.array([210.0, 200.0, 190.0]))
    vial = replace(target(), source_camera="left_wrist", mean_rgb=np.array([190.0, 185.0, 170.0]))
    finger = replace(target(), source_camera="left_wrist", mean_rgb=np.array([30.0, 30.0, 32.0]))
    assert machine._looks_like_lift_target(vial)
    assert not machine._looks_like_lift_target(finger)
    # without a colour on either side the check cannot tell and stays out of the way
    assert machine._looks_like_lift_target(replace(finger, mean_rgb=None))
    machine._lift_start_target = target()
    assert machine._looks_like_lift_target(finger)


def test_target_track_round_trips_the_mean_colour():
    item = replace(target(), mean_rgb=np.array([1.0, 2.0, 3.0]))
    restored = TargetTrack.from_dict(track(item).to_dict())
    assert np.allclose(restored.grounding.mean_rgb, [1.0, 2.0, 3.0])
