"""Lifecycle and memory-isolation tests for the RMBench policy runtime."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.model import Model, ModelResponse  # noqa: E402
from robomem.core.budget import Budget  # noqa: E402
from robomem.core.skill import (  # noqa: E402
    ArmName,
    CanonicalEvent,
    FailureCode,
    SemanticTarget,
    SkillName,
    SkillRequest,
    SkillResult,
    SkillStatus,
)
from robomem.core.types import Observation  # noqa: E402
from robomem.integrations.rmbench_runtime import RMBenchPolicyRuntime  # noqa: E402
from robomem.integrations.rmbench_bootstrap import build_runtime  # noqa: E402
from robomem.memory.episode_history import EpisodeHistory  # noqa: E402
from robomem.perception.grounding import GroundedTarget, GroundingError, MaskProposal  # noqa: E402
from robomem.perception.destination import GroundedDestination  # noqa: E402
from robomem.perception.target_track import (  # noqa: E402
    GroundingQualityConfig,
    TargetTrack,
    TrackState,
)
from robomem.perception.wrist_refinement import (  # noqa: E402
    RefinementPurpose,
    WristRefinement,
    WristRefinementConfig,
    WristViewAlignment,
)
from robomem.policy.target_confirmation import confirm_target  # noqa: E402
from robomem.skills.base import (  # noqa: E402
    ActionChunk,
    ActionStep,
    ArmCommand,
    PoseTarget,
    PregraspRefinementFeedback,
    PregraspRefinementRequest,
    PrecontactRefinementRequest,
)


IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


class SequenceModel(Model):
    name = "runtime-sequence"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, tools=None, **kwargs):
        self.calls.append(copy.deepcopy(messages))
        return ModelResponse(
            text=self.replies.pop(0),
            tokens_in=100,
            tokens_out=20,
            latency_s=0.1,
            cost_usd=0.01,
        )


class FakeGrounder:
    def __init__(self, fail=None):
        self.fail = fail
        self.calls = []

    def segment(self, query, rgb):
        self.calls.append(query)
        if self.fail is not None:
            raise GroundingError(self.fail, "synthetic grounding failure")
        return [MaskProposal(mask=np.ones(rgb.shape[:2], dtype=bool), confidence=0.9)]


class TinyGrounder(FakeGrounder):
    def segment(self, query, rgb):
        self.calls.append(query)
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[2:6, 3:7] = True
        return [MaskProposal(mask=mask, confidence=0.93, label="green block")]


class FakeSkillMachine:
    def __init__(self):
        self.request = None
        self.advanced = 0

    @staticmethod
    def chunk(phase):
        left = ArmCommand(PoseTarget(np.array([0.3, 0.2, 0.3]), IDENTITY), 0.0)
        right = ArmCommand(PoseTarget(np.array([0.3, -0.2, 0.3]), IDENTITY), 0.0)
        step = ActionStep({ArmName.LEFT: left, ArmName.RIGHT: right})
        return ActionChunk((step, step), phase=phase)

    def start(self, request, target, observation):
        self.request = request
        if request.skill is SkillName.DONE:
            return SkillResult(SkillStatus.SUCCEEDED, request.skill, request.arm, {"done": True})
        return self.chunk(request.skill.value)

    def advance(self, observation):
        self.advanced += 1
        return SkillResult(
            SkillStatus.SUCCEEDED,
            self.request.skill,
            ArmName.RIGHT,
            {"completed": True},
        )


class MachineFactory:
    def __init__(self):
        self.instances = []

    def __call__(self):
        machine = FakeSkillMachine()
        self.instances.append(machine)
        return machine


class RefiningFakeMachine:
    def __init__(self):
        self.request = None
        self._active_track = None
        self.phase = None
        self.feedback_calls = []
        self.alignment_calls = []

    @property
    def active_track(self):
        return self._active_track

    @staticmethod
    def chunk(phase):
        left = ArmCommand(PoseTarget(np.array([0.3, 0.2, 0.3]), IDENTITY), 0.0)
        right = ArmCommand(PoseTarget(np.array([0.3, -0.2, 0.3]), IDENTITY), 0.0)
        return ActionChunk((ActionStep({ArmName.LEFT: left, ArmName.RIGHT: right}),), phase)

    def start(self, request, target, observation):
        self.request = request
        if request.skill is SkillName.DONE:
            return SkillResult(SkillStatus.SUCCEEDED, request.skill, request.arm, {"done": True})
        assert isinstance(target, TargetTrack)
        self._active_track = target.with_grasp_plan(
            arm=ArmName.RIGHT,
            grasp_position_m=[0.0, 0.0, 1.0],
            grasp_quaternion_xyzw=IDENTITY,
            pregrasp_position_m=[0.0, 0.0, 1.1],
            pregrasp_quaternion_xyzw=IDENTITY,
        )
        self.phase = "pre_grasp"
        return self.chunk("pre_grasp")

    def advance(self, observation):
        if self.phase == "pre_grasp":
            self.phase = "await_refinement"
            return PregraspRefinementRequest(
                track=self._active_track,
                arm=ArmName.RIGHT,
                active_wrist_camera="right_wrist",
                observation_id=observation.episode_id,
                observation_version=int(observation.t),
            )
        if self.phase == "view_alignment":
            self.phase = "await_refinement"
            return PregraspRefinementRequest(
                track=self._active_track,
                arm=ArmName.RIGHT,
                active_wrist_camera="right_wrist",
                observation_id=observation.episode_id,
                observation_version=int(observation.t),
                allow_view_alignment=False,
            )
        if self.phase == "correction":
            self.phase = "complete"
            return SkillResult(
                SkillStatus.SUCCEEDED,
                self.request.skill,
                ArmName.RIGHT,
                {"completed": True},
            )
        raise RuntimeError(f"unexpected fake-machine phase {self.phase}")

    def apply_pregrasp_alignment(self, translation_m, observation):
        self.alignment_calls.append(np.asarray(translation_m, dtype=float))
        self.phase = "view_alignment"
        return self.chunk("view_alignment")

    def apply_pregrasp_refinement(self, feedback, observation):
        self.feedback_calls.append(feedback)
        if feedback.failure_code is not None or not feedback.confirmation.target_confirmed:
            self._active_track = TargetTrack.from_dict(
                {**self._active_track.to_dict(), "state": "invalid"}
            )
            return SkillResult(
                SkillStatus.FAILED,
                self.request.skill,
                ArmName.RIGHT,
                {"reacquire": True},
                failure_code=feedback.failure_code
                or FailureCode.TARGET_IDENTITY_REJECTED,
                message=feedback.message,
            )
        refinement = feedback.refinement
        self._active_track = TargetTrack.from_dict(
            {
                **self._active_track.to_dict(),
                "grounding": {
                    **self._active_track.to_dict()["grounding"],
                    "source_camera": refinement.camera,
                    "world_centroid": refinement.grounded_target.world_centroid.tolist(),
                    "top_surface": refinement.grounded_target.top_surface.tolist(),
                },
                "state": "refined",
            }
        )
        self.phase = "correction"
        return self.chunk("correction")


class RefiningFactory:
    def __init__(self):
        self.instances = []

    def __call__(self):
        machine = RefiningFakeMachine()
        self.instances.append(machine)
        return machine


class FakeWristRefiner:
    def __init__(self):
        self.calls = []

    def alignment(self, observation, track, arm):
        return None

    def refine(self, observation, track, arm):
        self.calls.append((observation.episode_id, track.track_id, arm))
        shifted = GroundedTarget(
            **{
                **{
                    "query": track.grounding.query,
                    "source_camera": f"{arm.value}_wrist",
                    "mask_bbox_xyxy": (3, 2, 6, 5),
                    "world_centroid": track.grounding.world_centroid
                    + np.array([0.01, 0.0, 0.0]),
                    "top_surface": track.grounding.top_surface
                    + np.array([0.01, 0.0, 0.0]),
                    "extents": track.grounding.extents,
                    "principal_axes": track.grounding.principal_axes,
                    "confidence": 0.99,
                    "uncertainty_m": track.grounding.uncertainty_m,
                    "point_count": track.grounding.point_count,
                    "mask_area_px": 16,
                    "raw_point_count": track.grounding.raw_point_count,
                }
            }
        )
        return WristRefinement(
            grounded_target=shifted,
            camera=f"{arm.value}_wrist",
            roi_bbox_xyxy=(2, 1, 7, 6),
            translation_m=np.array([0.01, 0.0, 0.0]),
            yaw_delta_rad=0.0,
            diagnostics={
                "projected_center_px": [5.0, 4.0],
                "selected_mask_pixels_rc": [
                    [row, col] for row in range(2, 6) for col in range(3, 7)
                ],
            },
        )


class AligningFakeWristRefiner(FakeWristRefiner):
    def __init__(self):
        super().__init__()
        self.alignment_calls = []

    def alignment(self, observation, track, arm):
        self.alignment_calls.append((observation.t, track.track_id, arm))
        return WristViewAlignment(
            camera=f"{arm.value}_wrist",
            translation_m=np.array([0.0, 0.03, 0.0]),
            projected_center_px=(5.0, 7.0),
            desired_center_px=(5.0, 4.0),
        )


class RebaselineRecordingRefiner(AligningFakeWristRefiner):
    def __init__(self):
        super().__init__()
        self.refinement_tracks = []

    def refine(self, observation, track, arm):
        self.refinement_tracks.append(track)
        return super().refine(observation, track, arm)


class DiagnosticFailureWristRefiner:
    def refine(self, observation, track, arm):
        raise GroundingError(
            FailureCode.LOCAL_REFINEMENT_AMBIGUOUS,
            "synthetic boundary failure",
            diagnostics={
                "camera": f"{arm.value}_wrist",
                "roi_bbox_xyxy": [1, 1, 8, 6],
                "projected_center_px": [4.0, 3.0],
                "selected_mask_pixels_rc": [[1, 3], [1, 4], [2, 4]],
            },
        )


class DestinationAligningWristRefiner:
    def __init__(self):
        self.alignment_targets = []
        self.refine_calls = []

    def alignment(self, observation, target, arm):
        self.alignment_targets.append(target)
        return WristViewAlignment(
            camera=f"{arm.value}_wrist",
            translation_m=np.array([0.0, 0.03, 0.0]),
            projected_center_px=(157.0, 247.0),
            desired_center_px=(64.0, 120.0),
        )

    def refine(self, *args, **kwargs):
        self.refine_calls.append((args, kwargs))
        raise AssertionError("refinement must wait for the aligned observation")


class PlaceAlignmentMachine:
    active_track = None

    def __init__(self):
        self.calls = []

    def apply_precontact_alignment(self, translation_m, observation):
        self.calls.append(np.asarray(translation_m, dtype=float))
        return FakeSkillMachine.chunk("view_alignment")


class CountingDestinationGrounder:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def ground(self, observation, target, role, footprint):
        self.calls.append((target, role, np.asarray(footprint).copy()))
        return self.value


def observation(step=0):
    rgb = np.full((8, 10, 3), 20 + step, dtype=np.uint8)
    depth = np.full((8, 10), 1000.0)
    state = {
        "left": {
            "tcp_pose": np.r_[[0.3, 0.2, 0.3], IDENTITY],
            "gripper": 0.0,
            "joint_state": np.zeros(7),
        },
        "right": {
            "tcp_pose": np.r_[[0.3, -0.2, 0.3], IDENTITY],
            "gripper": 0.0,
            "joint_state": np.zeros(7),
        },
    }
    return Observation(
        t=step,
        episode_id="episode-1",
        lang="pick up the remembered green block",
        state=state,
        views={"head": rgb, "left_wrist": rgb + 1, "right_wrist": rgb + 2},
        depth={"head": depth},
        camera={
            "head": {
                "intrinsics": np.array([[100.0, 0, 5], [0, 100.0, 4], [0, 0, 1]]),
                "extrinsics": np.eye(4),
                "depth_scale_m": 0.001,
            }
        },
    )


def runtime(
    directory,
    model,
    *,
    mode="symbolic_memory",
    grounder=None,
    factory=None,
    **kwargs,
):
    return RMBenchPolicyRuntime(
        model=model,
        history=EpisodeHistory(mode),
        grounder=grounder or FakeGrounder(),
        skill_machine_factory=factory or MachineFactory(),
        capabilities={"grasp": {}, "observe": {}, "done": {}},
        run_dir=directory,
        **kwargs,
    )


def test_bootstrap_exposes_franka_execution_parameters():
    class Placeholder:
        def locate(self, observation, semantic_target):
            return None

    with tempfile.TemporaryDirectory() as directory:
        agent = build_runtime(
            {
                "run_root": directory,
                "model_instance": SequenceModel([]),
                "grounder_instance": FakeGrounder(),
                "motion_instance": Placeholder(),
                "gripper_instance": Placeholder(),
                "tracker_instance": Placeholder(),
                "max_chunk_steps": 7,
                "max_phase_replans": 9,
                "max_cartesian_step_m": 0.03,
                "close_settle_steps": 31,
                "pregrasp_clearance_m": 0.11,
                "approach_clearance_m": 0.025,
                "tool_contact_offset_m": 0.13,
                "top_down_tilt_rad": 0.12,
                "lift_distance_m": 0.09,
                "attachment_tolerance_m": 0.035,
                "minimum_lift_progress_m": 0.015,
                "place_containment_tolerance_m": 0.006,
            }
        )
        machine = agent.skill_machine_factory()

    assert machine.max_chunk_steps == 7
    assert machine.max_phase_replans == 9
    assert machine.max_cartesian_step_m == 0.03
    assert machine.close_settle_steps == 31
    assert machine.pregrasp_clearance_m == 0.11
    assert machine.approach_clearance_m == 0.025
    assert machine.tool_contact_offset_m == 0.13
    assert machine.top_down_tilt_rad == 0.12
    assert machine.lift_distance_m == 0.09
    assert machine.attachment_tolerance_m == 0.035
    assert machine.minimum_lift_progress_m == 0.015
    assert machine.place_containment_tolerance_m == 0.006


def test_bootstrap_advertises_transport_and_place_with_destination_grounding():
    from robomem.integrations.rmbench_bootstrap import CAPABILITIES

    assert CAPABILITIES["transport"]["target"] == "required"
    assert CAPABILITIES["place"]["target"] == "required"


def test_bootstrap_rejects_invalid_tracking_ambiguity_margin():
    class Placeholder:
        pass

    with tempfile.TemporaryDirectory() as directory:
        try:
            build_runtime(
                {
                    "run_root": directory,
                    "model_instance": SequenceModel([]),
                    "grounder_instance": FakeGrounder(),
                    "motion_instance": Placeholder(),
                    "gripper_instance": Placeholder(),
                    "reference_ambiguity_margin_m": -0.01,
                }
            )
        except ValueError as exc:
            assert "reference_ambiguity_margin_m" in str(exc)
        else:
            raise AssertionError("negative reference ambiguity margin was accepted")


def drain_chunk(agent, obs):
    first = agent.get_action()
    second = agent.get_action()
    assert isinstance(first, ActionStep) and isinstance(second, ActionStep)
    agent.update_obs(obs)


def memory_bounds(blocks):
    start = next(i for i, block in enumerate(blocks) if block.get("text") == "BEGIN_MEMORY")
    end = next(i for i, block in enumerate(blocks) if block.get("text") == "END_MEMORY")
    return start, end


def without_memory(messages):
    normalized = copy.deepcopy(messages)
    blocks = normalized[1]["content"]
    start, end = memory_bounds(blocks)
    blocks[start + 1 : end] = [{"type": "text", "text": "<MEMORY_SLOT>"}]
    return normalized


def seed_history(history):
    request = SkillRequest.from_dict({"skill": "grasp", "arm": "right", "target": "OLD_RED_TARGET"})
    result = SkillResult(
        SkillStatus.SUCCEEDED,
        SkillName.GRASP,
        ArmName.RIGHT,
        {"OLD_ACTION_RESULT": True},
    )
    history.record(
        CanonicalEvent.from_result(0, request, result),
        np.full((8, 10, 3), 77, dtype=np.uint8),
    )


def test_lifecycle_queues_short_chunks_and_calls_model_only_at_skill_boundaries():
    model = SequenceModel(
        [
            '{"skill":"grasp","arm":"auto","target":"green block"}',
            '{"skill":"done"}',
        ]
    )
    factory = MachineFactory()
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model, factory=factory)
        agent.prepare_case("observe_and_pickup", "episode-1")
        agent.update_obs(observation(0))
        first = agent.get_action()
        second = agent.get_action()
        assert isinstance(first, ActionStep) and isinstance(second, ActionStep)
        assert len(model.calls) == 1
        agent.update_obs(observation(1))
        assert agent.get_action() is None
        assert len(model.calls) == 2
        assert len(factory.instances) == 2
        assert agent.history.read().meta["event_count"] == 2
        assert agent.summary["skills_completed"] == 2
        assert agent.summary["actions_emitted"] == 2
        summary = agent.trial_end(success=True, info={"score": 1})
        assert summary["evaluator_success"] is True
        assert json.loads((agent.episode_dir / "summary.json").read_text())["score"] == 1


def test_schema_correction_retry_is_preserved_by_runtime_artifacts():
    model = SequenceModel(["not json", '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model)
        agent.prepare_case("observe_and_pickup", "episode-1")
        agent.update_obs(observation())
        assert agent.get_action() is None
        assert len(model.calls) == 2
        request_files = sorted((agent.episode_dir / "decisions" / "0000").glob("request_*.json"))
        assert len(request_files) >= 2
        correction = json.loads(request_files[-1].read_text())
        assert "schema" in str(correction).lower()


def test_grounding_failure_becomes_one_event_and_one_decision_of_feedback():
    model = SequenceModel(
        [
            '{"skill":"grasp","target":"missing block"}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            model,
            grounder=FakeGrounder(FailureCode.TARGET_NOT_FOUND),
        )
        agent.prepare_case("observe_and_pickup", "episode-1")
        agent.update_obs(observation())
        assert agent.get_action() is None
        assert agent.history.read().meta["event_count"] == 2
        second_prompt = str(model.calls[1])
        assert "TARGET_NOT_FOUND" in second_prompt
        assert second_prompt.count("synthetic grounding failure") == 1


def test_all_memory_modes_are_identical_outside_the_explicit_slot():
    requests = {}
    with tempfile.TemporaryDirectory() as directory:
        for mode in ("no_memory", "symbolic_memory", "symbolic_visual_memory"):
            model = SequenceModel(['{"skill":"done"}'])
            agent = runtime(Path(directory) / mode, model, mode=mode)
            seed_history(agent.history)
            agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
            # prepare_case(reset) intentionally clears memory, so seed the same event afterward.
            seed_history(agent.history)
            agent.update_obs(observation())
            assert agent.get_action() is None
            requests[mode] = model.calls[0]
        normalized = [without_memory(requests[mode]) for mode in requests]
        assert normalized[0] == normalized[1] == normalized[2]
        no_memory_text = str(requests["no_memory"])
        assert "OLD_RED_TARGET" not in no_memory_text
        assert "OLD_ACTION_RESULT" not in no_memory_text
        assert "OLD_RED_TARGET" in str(requests["symbolic_memory"])


def test_immediate_feedback_is_present_for_exactly_the_next_decision():
    model = SequenceModel(
        [
            '{"skill":"observe","arm":"right"}',
            '{"skill":"observe","arm":"right"}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model, mode="no_memory")
        agent.prepare_case("observe_and_pickup", "episode-1")
        agent.update_obs(observation(0))
        drain_chunk(agent, observation(1))
        drain_chunk(agent, observation(2))
        assert agent.get_action() is None
        first, second, third = (str(call) for call in model.calls)
        assert '"IMMEDIATE_RESULT":null' in first
        assert second.count('"completed":true') == 1
        assert third.count('"completed":true') == 1
        assert third.count('"decision":0') == 0


def test_private_observation_metadata_never_reaches_model_or_memory():
    model = SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model)
        agent.prepare_case("observe_and_pickup", "episode-1")
        obs = observation()
        obs.meta.update(
            {
                "actor_id": "PRIVATE_ACTOR_91",
                "task_stage": "PRIVATE_STAGE_3",
                "evaluator_success": True,
            }
        )
        agent.update_obs(obs)
        assert agent.get_action() is None
        rendered = str(model.calls)
        assert "PRIVATE_ACTOR_91" not in rendered
        assert "PRIVATE_STAGE_3" not in rendered
        assert "evaluator_success" not in rendered
        assert "PRIVATE_ACTOR_91" not in (agent.history.read().text or "")


def test_existing_episode_directory_restores_completed_canonical_memory():
    with tempfile.TemporaryDirectory() as directory:
        first_model = SequenceModel(
            [
                '{"skill":"observe","arm":"right"}',
                '{"skill":"grasp","target":"green block"}',
            ]
        )
        first = runtime(directory, first_model)
        first.prepare_case("observe_and_pickup", "episode-1")
        first.update_obs(observation(0))
        drain_chunk(first, observation(1))
        assert isinstance(first.get_action(), ActionStep)
        assert first.history.read().meta["event_count"] == 1

        resumed = runtime(directory, SequenceModel(['{"skill":"done"}']))
        resumed.prepare_case("observe_and_pickup", "episode-1", resume=True)
        assert resumed.history.read().meta["event_count"] == 1
        assert "observe" in resumed.history.read().text
        assert resumed.summary["skills_completed"] == 1


def refinement_runtime(directory, model, *, factory=None, refiner=None, budget=None):
    return runtime(
        directory,
        model,
        grounder=TinyGrounder(),
        factory=factory or RefiningFactory(),
        confirmation_policy=confirm_target,
        wrist_refiner=refiner or FakeWristRefiner(),
        grounding_quality=GroundingQualityConfig(),
        budget=budget,
    )


def test_refinement_subdecision_uses_one_confirmation_and_wrist_call_without_memory_event():
    model = SequenceModel(
        [
            '{"skill":"grasp","arm":"auto","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
        ]
    )
    factory = RefiningFactory()
    refiner = FakeWristRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(
            directory, model, factory=factory, refiner=refiner
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        first = observation(0)
        first.meta["actor_id"] = "PRIVATE_ACTOR_991"
        agent.update_obs(first)
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert isinstance(agent.get_action(), ActionStep)

        assert len(model.calls) == 2
        assert agent.summary["latency_s"] == pytest.approx(0.2)
        assert len(refiner.calls) == 1
        assert refiner.calls[0][2] is ArmName.RIGHT
        assert len(factory.instances) == 1
        assert len(factory.instances[0].feedback_calls) == 1
        assert agent.history.read().meta["event_count"] == 0
        assert agent.active_track.state is TrackState.REFINED
        assert "PRIVATE_ACTOR_991" not in str(model.calls[1])

        decision_dir = agent.episode_dir / "decisions" / "0000"
        assert (decision_dir / "grounding.json").exists()
        assert (decision_dir / "track.json").exists()
        refinement_dir = decision_dir / "refinement"
        for relative in (
            "request.json",
            "response.json",
            "projection.json",
            "mask.png",
            "geometry.json",
            "correction.json",
        ):
            assert (refinement_dir / relative).exists(), relative
        request_artifact = json.loads((refinement_dir / "request.json").read_text())
        correction_artifact = json.loads((refinement_dir / "correction.json").read_text())
        assert request_artifact["purpose"] == "grasp"
        assert correction_artifact["purpose"] == "grasp"
        appearance = agent.episode_dir / agent.active_track.appearance_image_path
        assert appearance.exists()
        assert appearance.parent.name == agent.active_track.track_id


def test_pregrasp_confirmation_receives_the_same_visual_memory_payload():
    model = SequenceModel(
        [
            '{"skill":"grasp","arm":"auto","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            model,
            mode="symbolic_visual_memory",
            grounder=TinyGrounder(),
            factory=RefiningFactory(),
            confirmation_policy=confirm_target,
            wrist_refiner=FakeWristRefiner(),
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.history.record(
            CanonicalEvent(
                decision=0,
                skill=SkillName.OBSERVE,
                arm=ArmName.RIGHT,
                target=None,
                parameters={},
                status=SkillStatus.SUCCEEDED,
                effects={"observed": True},
                record="remember the original shelf target",
            ),
            np.full((8, 30, 3), 77, dtype=np.uint8),
        )
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert isinstance(agent.get_action(), ActionStep)

        confirmation_request = str(model.calls[1])
        assert "ORIGINAL_MEMORY_IMAGE" in confirmation_request
        assert confirmation_request.count("data:image/png;base64,") == 4
        assert (
            agent.episode_dir
            / "decisions"
            / "0000"
            / "refinement"
            / "original_memory.png"
        ).exists()


def test_runtime_aligns_wrist_once_before_confirmation_and_refinement():
    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
        ]
    )
    factory = RefiningFactory()
    refiner = AligningFakeWristRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(
            directory,
            model,
            factory=factory,
            refiner=refiner,
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)

        agent.update_obs(observation(1))
        assert isinstance(agent.get_action(), ActionStep)
        assert len(model.calls) == 1
        assert len(factory.instances[0].alignment_calls) == 1
        assert len(refiner.calls) == 0

        agent.update_obs(observation(2))
        assert isinstance(agent.get_action(), ActionStep)
        assert len(model.calls) == 2
        assert len(refiner.calls) == 1
        alignment_artifact = (
            agent.episode_dir
            / "decisions"
            / "0000"
            / "refinement"
            / "alignment.json"
        )
        assert json.loads(alignment_artifact.read_text())["translation_m"] == [
            0.0,
            0.03,
            0.0,
        ]


def test_runtime_rebaselines_wrist_grounding_after_view_alignment():
    class TwoViewGrounder(TinyGrounder):
        def segment(self, query, rgb):
            self.calls.append(query)
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            if len(self.calls) == 1:
                mask[2:6, 3:7] = True
            else:
                mask[2:6, 4:8] = True
            return [MaskProposal(mask=mask, confidence=0.93, label="green block")]

    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
        ]
    )
    grounder = TwoViewGrounder()
    refiner = RebaselineRecordingRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            model,
            grounder=grounder,
            factory=RefiningFactory(),
            confirmation_policy=confirm_target,
            wrist_refiner=refiner,
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)

        agent.update_obs(observation(1))
        assert agent.get_action().commands

        aligned = observation(2)
        aligned.depth["right_wrist"] = np.full((8, 10), 1000.0)
        aligned.camera["right_wrist"] = copy.deepcopy(aligned.camera["head"])
        agent.update_obs(aligned)
        assert isinstance(agent.get_action(), ActionStep)

        assert len(grounder.calls) == 2
        assert len(refiner.refinement_tracks) == 1
        rebased = refiner.refinement_tracks[0]
        assert rebased.grounding.source_camera == "right_wrist"
        assert rebased.grounding.mask_bbox_xyxy == (4, 2, 7, 5)
        artifact = (
            agent.episode_dir
            / "decisions"
            / "0000"
            / "refinement"
            / "rebaseline.json"
        )
        assert json.loads(artifact.read_text())["source_camera"] == "right_wrist"


def test_runtime_rejects_post_alignment_rebaseline_beyond_total_correction_limit():
    class FarWristGrounder(TinyGrounder):
        def segment(self, query, rgb):
            self.calls.append(query)
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            if len(self.calls) == 1:
                mask[2:6, 3:7] = True
            else:
                mask[1:3, 8:10] = True
            return [MaskProposal(mask=mask, confidence=0.93, label="green block")]

    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
        ]
    )
    grounder = FarWristGrounder()
    refiner = RebaselineRecordingRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            model,
            grounder=grounder,
            factory=RefiningFactory(),
            confirmation_policy=confirm_target,
            wrist_refiner=refiner,
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        original = agent.active_track.grounding

        agent.update_obs(observation(1))
        assert agent.get_action().commands

        aligned = observation(2)
        aligned.depth["right_wrist"] = np.full((8, 10), 1000.0)
        aligned.camera["right_wrist"] = copy.deepcopy(aligned.camera["head"])
        aligned.camera["right_wrist"]["intrinsics"] = np.array(
            [[10.0, 0, 5], [0, 10.0, 4], [0, 0, 1]]
        )
        agent.update_obs(aligned)
        assert isinstance(agent.get_action(), ActionStep)

        assert len(refiner.refinement_tracks) == 1
        assert refiner.refinement_tracks[0].grounding.world_centroid == pytest.approx(
            original.world_centroid
        )
        artifact = json.loads(
            (
                agent.episode_dir
                / "decisions"
                / "0000"
                / "refinement"
                / "rebaseline.json"
            ).read_text()
        )
        assert artifact["failure_code"] == FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS.value


def test_runtime_rejects_cumulative_rebaseline_and_local_correction_over_limit():
    class TwoCentimeterRebaselineGrounder(TinyGrounder):
        def segment(self, query, rgb):
            self.calls.append(query)
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            if len(self.calls) == 1:
                mask[2:6, 3:7] = True
            else:
                mask[2:6, 5:9] = True
            return [MaskProposal(mask=mask, confidence=0.93, label="green block")]

    class TwoCentimeterLocalRefiner(RebaselineRecordingRefiner):
        config = WristRefinementConfig(max_translation_m=0.03)

        def refine(self, observation, track, arm):
            self.refinement_tracks.append(track)
            translation = np.array([0.02, 0.0, 0.0])
            shifted = GroundedTarget(
                **{
                    **track.grounding.__dict__,
                    "source_camera": f"{arm.value}_wrist",
                    "world_centroid": track.grounding.world_centroid + translation,
                    "top_surface": track.grounding.top_surface + translation,
                }
            )
            return WristRefinement(
                grounded_target=shifted,
                camera=f"{arm.value}_wrist",
                roi_bbox_xyxy=(2, 1, 7, 6),
                translation_m=translation,
                yaw_delta_rad=0.0,
            )

    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
            '{"skill":"done"}',
        ]
    )
    refiner = TwoCentimeterLocalRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            model,
            grounder=TwoCentimeterRebaselineGrounder(),
            factory=RefiningFactory(),
            confirmation_policy=confirm_target,
            wrist_refiner=refiner,
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        original_center = agent.active_track.grounding.world_centroid.copy()

        agent.update_obs(observation(1))
        assert agent.get_action().commands

        aligned = observation(2)
        aligned.depth["right_wrist"] = np.full((8, 10), 1000.0)
        aligned.camera["right_wrist"] = copy.deepcopy(aligned.camera["head"])
        agent.update_obs(aligned)
        assert agent.get_action() is None

        assert len(refiner.refinement_tracks) == 1
        rebased_center = refiner.refinement_tracks[0].grounding.world_centroid
        assert np.linalg.norm(rebased_center - original_center) == pytest.approx(0.02)
        artifact = json.loads(
            (
                agent.episode_dir
                / "decisions"
                / "0000"
                / "refinement"
                / "correction.json"
            ).read_text()
        )
        assert artifact["failure_code"] == FailureCode.LOCAL_CORRECTION_OUT_OF_BOUNDS.value
        assert artifact["diagnostics"]["translation_norm_m"] == pytest.approx(0.04)


def test_runtime_aligns_a_place_destination_before_local_refinement():
    refiner = DestinationAligningWristRefiner()
    machine = PlaceAlignmentMachine()
    destination = GroundedDestination(
        role="surface",
        center_m=np.array([0.0, 0.0, 1.0]),
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=np.array([0.08, 0.08]),
        footprint_bounds_xy_m=np.array([[-0.02, -0.02], [0.02, 0.02]]),
        support_bounds_xy_m=np.array([[-0.04, -0.04], [0.04, 0.04]]),
        source_camera="head",
        uncertainty_m=0.005,
        diagnostics={"query": "green mat"},
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            SequenceModel([]),
            wrist_refiner=refiner,
            grounding_quality=GroundingQualityConfig(),
            confirmation_policy=confirm_target,
        )
        agent.prepare_case("place_block_mat", "episode-1", resume=False)
        agent.update_obs(observation(1))
        agent._machine = machine
        agent._request = SkillRequest.from_dict(
            {"skill": "place", "arm": "right", "target": "green mat"}
        )
        interaction = PrecontactRefinementRequest(
            purpose=RefinementPurpose.PLACE,
            target=destination,
            arm=ArmName.RIGHT,
            active_wrist_camera="right_wrist",
            observation_id="episode-1",
            observation_version=1,
            allow_view_alignment=True,
        )

        output = agent._handle_refinement_request(interaction)

        assert isinstance(output, ActionChunk)
        assert output.phase == "view_alignment"
        assert len(machine.calls) == 1
        assert np.allclose(machine.calls[0], [0.0, 0.03, 0.0])
        assert refiner.alignment_targets == [destination]
        assert refiner.refine_calls == []


def test_refinement_failure_preserves_fresh_images_projection_and_mask():
    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":true,"grasp_part":"body",'
            '"reacquire":false,"reason":"same target"}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(
            directory,
            model,
            refiner=DiagnosticFailureWristRefiner(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert agent.get_action() is None

        refinement_dir = agent.episode_dir / "decisions" / "0000" / "refinement"
        for name in (
            "original_target.png",
            "current_candidate.png",
            "current_head.png",
            "active_right_wrist.png",
            "projection.json",
            "mask.png",
            "correction.json",
        ):
            assert (refinement_dir / name).exists(), name
        projection = json.loads((refinement_dir / "projection.json").read_text())
        assert projection == {
            "camera": "right_wrist",
            "roi_bbox_xyxy": [1, 1, 8, 6],
            "projected_center_px": [4.0, 3.0],
        }
        correction = json.loads((refinement_dir / "correction.json").read_text())
        assert correction["failure_code"] == "LOCAL_REFINEMENT_AMBIGUOUS"
        assert correction["diagnostics"]["selected_mask_pixels_rc"] == [
            [1, 3],
            [1, 4],
            [2, 4],
        ]


def test_rejected_confirmation_completes_one_grasp_event_and_never_refines():
    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            '{"target_confirmed":false,"grasp_part":null,'
            '"reacquire":true,"reason":"different object"}',
            '{"skill":"done"}',
        ]
    )
    refiner = FakeWristRefiner()
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(directory, model, refiner=refiner)
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert agent.get_action() is None

        assert refiner.calls == []
        grasp_events = [
            item["event"] for item in agent._events if item["event"]["skill"] == "grasp"
        ]
        assert len(grasp_events) == 1
        assert grasp_events[0]["failure_code"] == "TARGET_IDENTITY_REJECTED"
        assert agent.history.read().meta["event_count"] == 2
        assert "confirmation" not in [item["event"]["skill"] for item in agent._events]


def test_active_track_round_trips_and_invalidates_on_scene_identity_or_rewind():
    for changed in (Observation(**{**observation(6).__dict__, "episode_id": "other"}), observation(0)):
        model = SequenceModel(['{"skill":"grasp","target":"green block"}'])
        with tempfile.TemporaryDirectory() as directory:
            first = refinement_runtime(directory, model)
            first.prepare_case("observe_and_pickup", "episode-1", resume=False)
            first.update_obs(observation(5))
            assert isinstance(first.get_action(), ActionStep)
            saved_id = first.active_track.track_id
            state = json.loads((first.episode_dir / "runtime_state.json").read_text())
            assert state["active_track"]["track_id"] == saved_id

            resumed = refinement_runtime(directory, SequenceModel([]))
            resumed.prepare_case("observe_and_pickup", "episode-1", resume=True)
            assert resumed.active_track.track_id == saved_id
            resumed.update_obs(changed)
            assert resumed.active_track.state is TrackState.INVALID


def runtime_lifted_track(arm, track_id, *, source_version=0):
    grounded = GroundedTarget(
        query=f"{track_id} block",
        source_camera="head",
        mask_bbox_xyxy=(2, 2, 5, 5),
        world_centroid=np.array([0.1, 0.0, 1.0]),
        top_surface=np.array([0.1, 0.0, 1.02]),
        extents=np.array([0.04, 0.04, 0.04]),
        principal_axes=np.eye(3),
        confidence=0.9,
        uncertainty_m=0.01,
        point_count=16,
    )
    acquired = TargetTrack(
        track_id=track_id,
        semantic_target=SemanticTarget(f"{track_id} block"),
        grounding=grounded,
        source_observation_id="episode-1",
        source_observation_version=source_version,
        state=TrackState.ACQUIRED,
        appearance_image_path=f"tracks/{track_id}/appearance.png",
    )
    planned = acquired.with_grasp_plan(
        arm=arm,
        grasp_position_m=[0.1, 0.0, 1.0],
        grasp_quaternion_xyzw=IDENTITY,
        pregrasp_position_m=[0.1, 0.0, 1.1],
        pregrasp_quaternion_xyzw=IDENTITY,
    )
    return TargetTrack.from_dict({**planned.to_dict(), "state": "lifted"})


def test_verified_grasps_and_release_update_only_the_selected_arm_registry():
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, SequenceModel([]))
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        left = runtime_lifted_track(ArmName.LEFT, "left-object")
        right = runtime_lifted_track(ArmName.RIGHT, "right-object")

        assert agent.history.read().meta["event_count"] == 0
        agent.active_track = left
        left_request = SkillRequest.from_dict(
            {"skill": "grasp", "arm": "left", "target": "left-object block"}
        )
        agent._complete(
            left_request,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.GRASP,
                ArmName.LEFT,
                {"object_attached": True},
            ),
        )
        agent.active_track = right
        right_request = SkillRequest.from_dict(
            {"skill": "grasp", "arm": "right", "target": "right-object block"}
        )
        agent._complete(
            right_request,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.GRASP,
                ArmName.RIGHT,
                {"object_attached": True},
            ),
        )

        assert agent.active_tracks[ArmName.LEFT].track_id == "left-object"
        assert agent.active_tracks[ArmName.RIGHT].track_id == "right-object"
        assert agent.active_tracks[ArmName.LEFT].appearance_image_path != agent.active_tracks[
            ArmName.RIGHT
        ].appearance_image_path

        release = SkillRequest.from_dict({"skill": "release", "arm": "left"})
        agent._complete(
            release,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.RELEASE,
                ArmName.LEFT,
                {"gripper_open_commanded": True},
            ),
        )
        assert ArmName.LEFT not in agent.active_tracks
        assert agent.active_tracks[ArmName.RIGHT].track_id == "right-object"
        assert agent.history.read().meta["event_count"] == 3


def test_place_reuses_the_destination_locked_by_successful_transport():
    destination = GroundedDestination(
        role="surface",
        center_m=np.array([-0.3, -0.1, 0.75]),
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=np.array([0.08, 0.08]),
        footprint_bounds_xy_m=np.array([[-0.32, -0.12], [-0.28, -0.08]]),
        support_bounds_xy_m=np.array([[-0.34, -0.14], [-0.26, -0.06]]),
        source_camera="head",
        uncertainty_m=0.005,
        diagnostics={"query": "blue rectangular mat"},
    )
    grounder = CountingDestinationGrounder(destination)
    target = {
        "query": "blue rectangular mat",
        "spatial_hint": "leftmost in the head view",
    }
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            SequenceModel([]),
            destination_grounder=grounder,
        )
        agent.prepare_case("place_block_mat", "episode-1", resume=False)
        agent.update_obs(observation(1))
        agent.held_objects.set(
            ArmName.LEFT,
            runtime_lifted_track(ArmName.LEFT, "block-a", source_version=1),
        )
        artifact = agent.episode_dir / "decisions" / "0000"
        artifact.mkdir(parents=True)
        transport = SkillRequest.from_dict(
            {"skill": "transport", "arm": "left", "target": target}
        )
        resolved = agent._ground_manipulation_target(transport, artifact)
        assert resolved.destination is destination
        agent._complete(
            transport,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.TRANSPORT,
                ArmName.LEFT,
                {
                    "object_transported": True,
                    "object_attached": True,
                },
            ),
        )

        place_target = {
            "query": "blue rectangular mat",
            "spatial_hint": "the leftmost mat in the head view",
        }
        place = SkillRequest.from_dict(
            {"skill": "place", "arm": "left", "target": place_target}
        )
        reused = agent._ground_manipulation_target(place, artifact)

        assert reused.destination.center_m == pytest.approx(destination.center_m)
        assert reused.destination.diagnostics["locked_by_successful_transport"] is True
        assert reused.retreat_position_m == pytest.approx([0.3, 0.2, 0.3])
        assert len(grounder.calls) == 1
        state = json.loads((agent.episode_dir / "runtime_state.json").read_text())
        assert state["transport_destinations"]["left"]["target"] == {
            **target,
            "part": None,
        }
        assert state["arm_rest_positions"]["left"] == pytest.approx(
            [0.3, 0.2, 0.3]
        )

        resumed = runtime(
            directory,
            SequenceModel([]),
            destination_grounder=grounder,
        )
        resumed.prepare_case("place_block_mat", "episode-1", resume=True)
        resumed.update_obs(observation(2))
        resumed_artifact = resumed.episode_dir / "decisions" / "0001"
        resumed_artifact.mkdir(parents=True, exist_ok=True)
        resumed_target = resumed._ground_manipulation_target(place, resumed_artifact)
        assert resumed_target.destination.center_m == pytest.approx(destination.center_m)
        assert resumed_target.retreat_position_m == pytest.approx([0.3, 0.2, 0.3])
        assert len(grounder.calls) == 1


def test_repeated_transport_reuses_the_destination_locked_by_successful_transport():
    destination = GroundedDestination(
        role="part",
        center_m=np.array([-0.2, -0.18, 0.78]),
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=np.array([0.04, 0.04]),
        footprint_bounds_xy_m=np.array([[-0.26, -0.24], [-0.14, -0.12]]),
        support_bounds_xy_m=np.array([[-0.22, -0.20], [-0.18, -0.16]]),
        source_camera="head",
        uncertainty_m=0.005,
        diagnostics={"query": "blue block"},
    )
    grounder = CountingDestinationGrounder(destination)
    target = {
        "query": "blue block",
        "spatial_hint": "leftmost block in the current head view",
    }
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            SequenceModel([]),
            destination_grounder=grounder,
        )
        agent.prepare_case("cover_blocks", "episode-1", resume=False)
        agent.update_obs(observation(1))
        agent.held_objects.set(
            ArmName.LEFT,
            runtime_lifted_track(ArmName.LEFT, "tan-lid", source_version=1),
        )
        first_artifact = agent.episode_dir / "decisions" / "0000"
        first_artifact.mkdir(parents=True)
        first = SkillRequest.from_dict(
            {
                "skill": "transport",
                "arm": "left",
                "target": target,
                "constraints": {"target_role": "part"},
            }
        )
        resolved = agent._ground_manipulation_target(first, first_artifact)
        assert resolved.destination is destination
        agent._complete(
            first,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.TRANSPORT,
                ArmName.LEFT,
                {"object_transported": True, "object_attached": True},
            ),
        )

        retry_artifact = agent.episode_dir / "decisions" / "0001"
        retry_artifact.mkdir(parents=True)
        retry = SkillRequest.from_dict(
            {
                "skill": "transport",
                "arm": "left",
                "target": {
                    "query": "blue block",
                    "spatial_hint": "the leftmost visible block",
                },
                "constraints": {"target_role": "part"},
            }
        )
        reused = agent._ground_manipulation_target(retry, retry_artifact)

        assert reused.destination is destination
        assert len(grounder.calls) == 1
        artifact = json.loads((retry_artifact / "destination.json").read_text())
        assert artifact["reused_from_transport"] is True


def test_transport_does_not_reuse_cached_destination_for_opposite_spatial_hint():
    destination = GroundedDestination(
        role="part",
        center_m=np.array([-0.2, -0.18, 0.78]),
        normal=np.array([0.0, 0.0, 1.0]),
        tangent_axes=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        extents_m=np.array([0.04, 0.04]),
        footprint_bounds_xy_m=np.array([[-0.26, -0.24], [-0.14, -0.12]]),
        support_bounds_xy_m=np.array([[-0.22, -0.20], [-0.18, -0.16]]),
        source_camera="head",
        uncertainty_m=0.005,
        diagnostics={"query": "blue block"},
    )
    grounder = CountingDestinationGrounder(destination)
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(
            directory,
            SequenceModel([]),
            destination_grounder=grounder,
        )
        agent.prepare_case("cover_blocks", "episode-1", resume=False)
        agent.update_obs(observation(1))
        agent.held_objects.set(
            ArmName.LEFT,
            runtime_lifted_track(ArmName.LEFT, "tan-lid", source_version=1),
        )
        first_artifact = agent.episode_dir / "decisions" / "0000"
        first_artifact.mkdir(parents=True)
        first = SkillRequest.from_dict(
            {
                "skill": "transport",
                "arm": "left",
                "target": {
                    "query": "blue block",
                    "spatial_hint": "leftmost block in the current head view",
                },
                "constraints": {"target_role": "part"},
            }
        )
        agent._ground_manipulation_target(first, first_artifact)
        agent._complete(
            first,
            SkillResult(
                SkillStatus.SUCCEEDED,
                SkillName.TRANSPORT,
                ArmName.LEFT,
                {"object_transported": True, "object_attached": True},
            ),
        )

        second_artifact = agent.episode_dir / "decisions" / "0001"
        second_artifact.mkdir(parents=True)
        second = SkillRequest.from_dict(
            {
                "skill": "transport",
                "arm": "left",
                "target": {
                    "query": "blue block",
                    "spatial_hint": "rightmost block in the current head view",
                },
                "constraints": {"target_role": "part"},
            }
        )
        agent._ground_manipulation_target(second, second_artifact)

        assert len(grounder.calls) == 2
        artifact = json.loads((second_artifact / "destination.json").read_text())
        assert "reused_from_transport" not in artifact


def test_episode_arm_rest_positions_are_captured_once_and_resume():
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, SequenceModel([]))
        agent.prepare_case("place_block_mat", "episode-1", resume=False)
        initial = observation(0)
        agent.update_obs(initial)
        moved = observation(1)
        moved.state["left"]["tcp_pose"][:3] = [0.1, 0.0, 0.8]
        agent.update_obs(moved)

        state = json.loads((agent.episode_dir / "runtime_state.json").read_text())
        assert state["arm_rest_positions"] == {
            "left": pytest.approx([0.3, 0.2, 0.3]),
            "right": pytest.approx([0.3, -0.2, 0.3]),
        }

        resumed = runtime(directory, SequenceModel([]))
        resumed.prepare_case("place_block_mat", "episode-1", resume=True)
        assert resumed._arm_rest_positions[ArmName.LEFT] == pytest.approx(
            [0.3, 0.2, 0.3]
        )


def test_held_registry_round_trips_and_invalidates_without_memory_events():
    with tempfile.TemporaryDirectory() as directory:
        first = runtime(directory, SequenceModel([]))
        first.prepare_case("observe_and_pickup", "episode-1", resume=False)
        first.update_obs(observation(5))
        first.held_objects.set(
            ArmName.LEFT,
            runtime_lifted_track(ArmName.LEFT, "left-object", source_version=5),
        )
        first.held_objects.set(
            ArmName.RIGHT,
            runtime_lifted_track(ArmName.RIGHT, "right-object", source_version=5),
        )
        first._persist_state()
        assert first.history.read().meta["event_count"] == 0

        state = json.loads((first.episode_dir / "runtime_state.json").read_text())
        assert set(state["active_tracks"]) == {"left", "right"}
        resumed = runtime(directory, SequenceModel([]))
        resumed.prepare_case("observe_and_pickup", "episode-1", resume=True)
        assert set(resumed.active_tracks) == {ArmName.LEFT, ArmName.RIGHT}
        assert resumed.history.read().meta["event_count"] == 0

        rewound = observation(0)
        resumed.update_obs(rewound)
        assert all(
            track.state is TrackState.INVALID
            for track in resumed.active_tracks.values()
        )
        assert resumed.history.read().meta["event_count"] == 0


def test_compatible_target_reuses_track_but_incompatible_target_reacquires():
    with tempfile.TemporaryDirectory() as directory:
        grounder = TinyGrounder()
        agent = runtime(
            directory,
            SequenceModel([]),
            grounder=grounder,
            confirmation_policy=confirm_target,
            wrist_refiner=FakeWristRefiner(),
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(3))
        first_request = SkillRequest.from_dict(
            {"skill": "grasp", "target": {"query": "green block", "part": "body"}}
        )
        first = agent._acquire_or_reuse_target(
            first_request, agent.episode_dir / "decisions" / "0000"
        )
        assert isinstance(first, TargetTrack)
        compatible = agent._acquire_or_reuse_target(
            first_request, agent.episode_dir / "decisions" / "0001"
        )
        incompatible_request = SkillRequest.from_dict(
            {"skill": "grasp", "target": "red cylinder"}
        )
        incompatible = agent._acquire_or_reuse_target(
            incompatible_request, agent.episode_dir / "decisions" / "0002"
        )
        assert compatible is first
        assert incompatible.track_id != first.track_id
        assert grounder.calls == ["green block body", "red cylinder"]


def test_changed_instance_hint_reacquires_same_category_target():
    with tempfile.TemporaryDirectory() as directory:
        grounder = TinyGrounder()
        agent = runtime(
            directory,
            SequenceModel([]),
            grounder=grounder,
            confirmation_policy=confirm_target,
            wrist_refiner=FakeWristRefiner(),
            grounding_quality=GroundingQualityConfig(),
        )
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(3))
        left = SkillRequest.from_dict(
            {
                "skill": "grasp",
                "target": {"query": "green block", "spatial_hint": "leftmost"},
            }
        )
        right = SkillRequest.from_dict(
            {
                "skill": "grasp",
                "target": {"query": "green block", "spatial_hint": "rightmost"},
            }
        )
        first = agent._acquire_or_reuse_target(
            left, agent.episode_dir / "decisions" / "0000"
        )
        second = agent._acquire_or_reuse_target(
            right, agent.episode_dir / "decisions" / "0001"
        )
        assert isinstance(first, TargetTrack) and isinstance(second, TargetTrack)
        assert second is not first
        assert second.semantic_target.spatial_hint == "rightmost"
        assert grounder.calls == ["green block", "green block"]


def test_explicit_wrist_view_hint_selects_that_public_rgbd_camera_for_grounding():
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, SequenceModel([]), grounder=TinyGrounder())
        agent.prepare_case("cover_blocks", "episode-1", resume=False)
        obs = observation(3)
        obs.depth["right_wrist"] = obs.depth["head"].copy()
        obs.camera["right_wrist"] = {
            key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value
            for key, value in obs.camera["head"].items()
        }
        agent.update_obs(obs)
        request = SkillRequest.from_dict(
            {
                "skill": "grasp",
                "arm": "right",
                "target": {
                    "query": "tan lid",
                    "part": "top handle",
                    "spatial_hint": "unused lid visible in the right wrist view",
                },
            }
        )
        artifact = agent.episode_dir / "decisions" / "0000"
        artifact.mkdir(parents=True)

        grounded = agent._ground_or_fail(request, artifact)

        assert isinstance(grounded, GroundedTarget)
        assert grounded.source_camera == "right_wrist"
        saved = json.loads((artifact / "grounding.json").read_text())
        assert saved["source_camera"] == "right_wrist"


@pytest.mark.parametrize(
    "budget",
    [
        Budget(max_model_calls=1),
        Budget(max_tokens=120),
        Budget(max_cost_usd=0.01),
    ],
)
def test_budget_blocks_confirmation_provider_call_and_preserves_partial_state(budget):
    model = SequenceModel(['{"skill":"grasp","target":"green block"}'])
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(directory, model, budget=budget)
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert agent.get_action() is None

        assert len(model.calls) == 1
        assert agent.terminal is True
        assert agent.summary["failure_code"] == "BUDGET_EXHAUSTED"
        assert agent.summary["termination_reason"].startswith("budget:")
        partial = json.loads((agent.episode_dir / "summary.partial.json").read_text())
        assert partial["failure_code"] == "BUDGET_EXHAUSTED"
        assert (agent.episode_dir / "decisions" / "0000" / "refinement" / "budget_exhausted.json").exists()


def test_zero_model_call_budget_blocks_the_initial_provider_call():
    model = SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model, budget=Budget(max_model_calls=0))
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation())
        assert agent.get_action() is None
        assert model.calls == []
        assert agent.terminal is True
        assert agent.summary["failure_code"] == "BUDGET_EXHAUSTED"


def test_step_budget_stops_before_emitting_the_next_queued_action():
    model = SequenceModel(['{"skill":"observe","arm":"right"}'])
    with tempfile.TemporaryDirectory() as directory:
        agent = runtime(directory, model, budget=Budget(max_steps=1))
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation())
        assert isinstance(agent.get_action(), ActionStep)
        assert agent.get_action() is None
        assert agent.summary["actions_emitted"] == 1
        assert agent.summary["termination_reason"] == "budget:max_steps"
        assert agent.terminal is True
        artifact = agent.episode_dir / "decisions" / "0000" / "budget_exhausted.json"
        assert artifact.exists()


def test_malformed_confirmation_after_retry_becomes_a_failed_grasp_event():
    model = SequenceModel(
        [
            '{"skill":"grasp","target":"green block"}',
            "not confirmation json",
            '{"target_confirmed":"yes"}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        agent = refinement_runtime(directory, model)
        agent.prepare_case("observe_and_pickup", "episode-1", resume=False)
        agent.update_obs(observation(0))
        assert isinstance(agent.get_action(), ActionStep)
        agent.update_obs(observation(1))
        assert agent.get_action() is None

        grasp_events = [
            item["event"]
            for item in agent._events
            if item["event"]["skill"] == "grasp"
        ]
        assert len(grasp_events) == 1
        assert grasp_events[0]["status"] == "failed"
        assert grasp_events[0]["failure_code"] == "INVALID_REQUEST"
        assert agent.active_track.state is TrackState.INVALID
        error = (
            agent.episode_dir
            / "decisions"
            / "0000"
            / "refinement"
            / "confirmation_error.json"
        )
        assert "schema" in json.loads(error.read_text())["message"].lower()


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rmbench_runtime: {len(tests)} tests passed")
