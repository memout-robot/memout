"""Point interface and single-attempt protocol tests for the RMBench runtime."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from robomem.skills.base import ActionChunk  # noqa: E402
from robomem.core.budget import Budget  # noqa: E402
from robomem.core.model import DummyModel  # noqa: E402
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
from robomem.core.types import MemoryPayload, Observation  # noqa: E402
from robomem.integrations.rmbench_bootstrap import build_runtime  # noqa: E402
from robomem.integrations.rmbench_protocol import (  # noqa: E402
    ProtocolConfig,
    classify_failure,
    max_model_calls_for,
)
from robomem.integrations.rmbench_runtime import RMBenchPolicyRuntime  # noqa: E402
from robomem.memory.episode_history import EpisodeHistory  # noqa: E402
from robomem.perception.contact_sheet import render_adaptive_contact_sheet  # noqa: E402
from robomem.perception.grounding import GroundingError, MaskProposal, ground_target  # noqa: E402
from robomem.policy.rmbench_prompt_notes import note_for_task  # noqa: E402
from robomem.policy.skill_policy import (  # noqa: E402
    POINT_SYSTEM_PROMPT,
    parse_point_response,
    render_point_messages,
)
from robomem.skills.base import PrecontactRefinementRequest, PregraspRefinementRequest  # noqa: E402


def _load(name: str):
    path = ROOT / "tests" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


runtime_fixtures = _load("test_rmbench_runtime")
machine_fixtures = _load("test_manipulation_skills")
import run_rmbench_eval as eval_module  # noqa: E402
import run_rmbench_sweep as sweep  # noqa: E402


# ---------------------------------------------------------------------------
# model interface
# ---------------------------------------------------------------------------


def test_point_schema_accepts_only_skill_point_and_record():
    request = parse_point_response('{"skill":"grasp","point":[12,40],"record":"red block"}', (24, 48))
    assert request.skill is SkillName.GRASP
    assert request.arm is ArmName.AUTO
    assert request.target is not None and request.target.point == (12, 40)
    assert request.target.query == "" and request.target.label == "point[12,40]"
    assert request.record == "red block"

    done = parse_point_response('{"skill":"done","record":null}')
    assert done.skill is SkillName.DONE and done.target is None


@pytest.mark.parametrize(
    "text,fragment",
    [
        ('{"skill":"grasp"}', "requires point"),
        ('{"skill":"done","point":[1,2]}', "must not carry a point"),
        ('{"skill":"reach","point":[1,2]}', "not available"),
        ('{"skill":"grasp","point":[1,2],"arm":"left"}', "unknown fields"),
        ('{"skill":"grasp","point":[1,2],"target":{"query":"x"}}', "unknown fields"),
        ('{"skill":"grasp","point":[1.5,2]}', "integers"),
        ('{"skill":"grasp","point":[30,2]}', "outside"),
        ('{"skill":"grasp","point":[1]}', "[row, col]"),
    ],
)
def test_point_schema_rejects_arm_query_and_bad_points(text, fragment):
    with pytest.raises(ValueError) as error:
        parse_point_response(text, (24, 48))
    assert fragment in str(error.value)


def test_point_prompt_shows_one_head_image_and_no_state_or_feedback():
    observation = runtime_fixtures.observation()
    memory = MemoryPayload(text="0 grasp point=[3,4] succeeded", images=[observation.views["head"]], meta={"mode": "symbolic_visual_memory"})
    messages = render_point_messages(task="place_block_mat", observation=observation, memory=memory, prompt_note="note")
    assert messages[0]["content"] == POINT_SYSTEM_PROMPT
    blocks = messages[1]["content"]
    start = next(i for i, block in enumerate(blocks) if block.get("text") == "BEGIN_MEMORY")
    before = blocks[:start]
    images_before = [block for block in before if block["type"] == "image_url"]
    assert len(images_before) == 1
    assert before[1]["text"] == "CURRENT_IMAGE head"
    context = before[0]["text"]
    assert "robot_state" not in context and "IMMEDIATE_RESULT" not in context
    assert "image_size" in context and '"rows":8' in context
    assert "wrist" not in json.dumps(before)
    for recovery in ("OBJECT_SLIPPED", "other empty arm", "wrist view", "transport fails"):
        assert recovery not in POINT_SYSTEM_PROMPT


def test_point_task_notes_contain_no_detector_phrases_or_recovery_advice():
    for task in ("observe_and_pickup", "place_block_mat", "cover_blocks"):
        note = note_for_task(task, "point")
        assert note
        lowered = note.lower()
        for banned in ("query", "wrist", "arm", "retry", "reacquire", "spatial_hint", "detector"):
            assert banned not in lowered, (task, banned)
    assert note_for_task("place_block_mat") != note_for_task("place_block_mat", "point")


# ---------------------------------------------------------------------------
# point grounding
# ---------------------------------------------------------------------------


class PointGrounder:
    def __init__(self, box=(2, 6, 3, 7)):
        self.box = box
        self.calls = []

    def segment_point(self, rgb, point_rc):
        self.calls.append(tuple(point_rc))
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        r1, r2, c1, c2 = self.box
        mask[r1:r2, c1:c2] = True
        return MaskProposal(mask=mask, confidence=1.0, label="point")


class BoxPointGrounder(PointGrounder):
    """Records the box+point tracking prompt the runtime builds from known extents."""

    def __init__(self, box=(2, 6, 3, 7)):
        super().__init__(box)
        self.box_calls = []

    def segment_box_point(self, rgb, box_xyxy, point_xy):
        self.box_calls.append((np.asarray(box_xyxy, dtype=float).round(1).tolist(), tuple(np.asarray(point_xy).tolist())))
        return self.segment_point(rgb, (int(point_xy[1]), int(point_xy[0])))


def test_point_grounding_segments_under_the_pixel_and_names_the_target_by_point():
    observation = runtime_fixtures.observation()
    grounder = PointGrounder()
    grounded = ground_target(observation, SemanticTarget("", point=(3, 4)), grounder)
    assert grounder.calls == [(3, 4)]
    assert grounded.query == "point[3,4]"
    assert grounded.mask_bbox_xyxy == (3, 2, 6, 5)
    assert grounded.point_count > 0


def test_point_grounding_takes_a_candidate_mask_that_contains_the_pixel():
    class MissingPreferredMask(PointGrounder):
        def segment_point(self, rgb, point_rc):
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            mask[0:2, 0:2] = True  # the preferred hypothesis misses the prompt pixel
            return MaskProposal(mask=mask, confidence=0.9, label="point")

        def segment_point_candidates(self, rgb, point_rc):
            return [super().segment_point(rgb, point_rc)]

    observation = runtime_fixtures.observation()
    grounded = ground_target(observation, SemanticTarget("", point=(3, 4)), MissingPreferredMask())
    assert grounded.mask_bbox_xyxy == (3, 2, 6, 5)


def test_point_grounding_attributes_bad_pixels_to_the_planner():
    observation = runtime_fixtures.observation()
    with pytest.raises(GroundingError) as outside:
        ground_target(observation, SemanticTarget("", point=(3, 40)), PointGrounder())
    assert outside.value.code is FailureCode.INVALID_REQUEST

    with pytest.raises(GroundingError) as missed:
        ground_target(observation, SemanticTarget("", point=(0, 0)), PointGrounder())
    assert missed.value.code is FailureCode.POINT_OFF_OBJECT

    no_depth = runtime_fixtures.observation()
    no_depth.depth["head"] = no_depth.depth["head"].copy()
    no_depth.depth["head"][3, 4] = 0.0
    with pytest.raises(GroundingError) as hole:
        ground_target(no_depth, SemanticTarget("", point=(3, 4)), PointGrounder())
    assert hole.value.code is FailureCode.POINT_OFF_OBJECT

    with pytest.raises(GroundingError) as unsupported:
        ground_target(observation, SemanticTarget("", point=(3, 4)), runtime_fixtures.FakeGrounder())
    assert unsupported.value.code is FailureCode.INVALID_REQUEST


# ---------------------------------------------------------------------------
# memory payload
# ---------------------------------------------------------------------------


def test_adaptive_contact_sheet_tiles_only_existing_frames_and_marks_points():
    frame = np.full((40, 60, 3), 90, dtype=np.uint8)
    single = render_adaptive_contact_sheet([frame], points=[(20, 30)])
    assert single.shape == (40, 60, 3)
    assert not np.array_equal(single[13:28, 23:38], frame[13:28, 23:38])
    assert np.array_equal(single[30:40, 40:60], frame[30:40, 40:60])

    seven = render_adaptive_contact_sheet([frame] * 7, points=[None] * 7)
    assert seven.shape == (80, 360, 3)
    assert np.all(seven[40:, 60:] == 0)

    wide = render_adaptive_contact_sheet([np.full((240, 320, 3), 5, dtype=np.uint8)] * 6, max_width=640)
    assert wide.shape[1] == 640 and wide.shape[0] == 80


def test_compact_event_text_has_no_coordinates_and_history_uses_it():
    request = SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(5, 7)), record="leftmost red block")
    result = SkillResult(
        SkillStatus.SUCCEEDED,
        SkillName.GRASP,
        ArmName.LEFT,
        {"object_attached": True, "world_centroid": [0.123456789, -0.1, 0.88]},
    )
    event = CanonicalEvent.from_result(0, request, result)
    line = event.render_compact()
    assert line == "0 grasp point=[5,7] succeeded record: leftmost red block"
    assert "0.123" not in line

    history = EpisodeHistory("symbolic_visual_memory", sheet_layout="adaptive", text_style="compact")
    frame = np.zeros((8, 10, 3), dtype=np.uint8)
    history.record(event, frame)
    payload = history.read()
    assert payload.text == line
    assert payload.images is not None and payload.images[0].shape == (8, 10, 3)
    with pytest.raises(ValueError):
        EpisodeHistory("symbolic_memory", sheet_layout="grid")


# ---------------------------------------------------------------------------
# protocol configuration
# ---------------------------------------------------------------------------


def test_protocol_config_parses_and_rejects_unknown_keys():
    config = ProtocolConfig.from_config({"single_attempt": True, "target_spec": "point", "arm_selection": "harness"})
    assert config.points and config.harness_selects_arm and config.execution_retries == 2
    assert ProtocolConfig.from_config(None) == ProtocolConfig()
    with pytest.raises(ValueError):
        ProtocolConfig.from_config({"retries": 1})
    with pytest.raises(ValueError):
        ProtocolConfig.from_config({"target_spec": "pixel"})
    assert classify_failure(FailureCode.POINT_OFF_OBJECT) == "planning"
    assert classify_failure(FailureCode.OBJECT_SLIPPED) == "execution"
    assert classify_failure(FailureCode.BUDGET_EXHAUSTED) == "budget"
    assert max_model_calls_for(config, "observe_and_pickup") == 5
    # trial-and-error tasks have no plan length but still a hard cap
    assert max_model_calls_for(config, "press_button") == 20
    assert max_model_calls_for(config, "blocks_ranking_try") == 40
    assert max_model_calls_for(ProtocolConfig(), "observe_and_pickup") is None


def test_bootstrap_derives_the_call_budget_and_disables_refinement():
    with tempfile.TemporaryDirectory() as directory:
        runtime = build_runtime(
            {
                "run_root": directory,
                "task": "observe_and_pickup",
                "model_instance": DummyModel(),
                "grounder_instance": PointGrounder(),
                "decision_protocol": {"single_attempt": True, "target_spec": "point", "arm_selection": "harness"},
                "grasp_refinement": {"mode": "disabled"},
                "budget": {"max_cost_usd": 1.0},
            }
        )
    assert runtime.protocol.points and runtime.protocol.single_attempt
    assert runtime.budget == Budget(max_cost_usd=1.0)
    with tempfile.TemporaryDirectory() as directory:
        runtime.run_dir = Path(directory)
        runtime.prepare_case("place_block_mat", "1")
        assert runtime.effective_budget() == Budget(max_model_calls=21, max_cost_usd=1.0)
        assert runtime.summary["max_model_calls"] == 21
        runtime.prepare_case("observe_and_pickup", "1")
        assert runtime.effective_budget().max_model_calls == 5
        runtime.prepare_case("press_button", "1")
        assert runtime.effective_budget().max_model_calls == 20
    assert runtime.wrist_refiner is None and runtime.confirmation_policy is None
    assert runtime.history.sheet_layout == "adaptive" and runtime.history.text_style == "compact"
    machine = runtime.skill_machine_factory()
    assert machine.precontact_refinement is False


def test_evaluator_config_accepts_disabled_refinement_and_decision_protocol():
    config = {
        "task": "place_block_mat",
        "memory_mode": "symbolic_visual_memory",
        "embodiment": "franka",
        "action_type": "ee",
        "seeds": [1],
        "model": {"model": "x"},
        "grasp_refinement": {"mode": "disabled"},
        "decision_protocol": {"single_attempt": True, "target_spec": "point"},
    }
    eval_module.validate_config(config)
    with pytest.raises(ValueError):
        eval_module.validate_config({**config, "decision_protocol": {"bogus": 1}})


# ---------------------------------------------------------------------------
# runtime behaviour
# ---------------------------------------------------------------------------


class FlakyMachine(runtime_fixtures.FakeSkillMachine):
    """Fail the first ``failures`` advances with one failure code, then succeed."""

    plan: list[FailureCode] = []

    def advance(self, observation):
        self.advanced += 1
        if FlakyMachine.plan:
            code = FlakyMachine.plan.pop(0)
            return SkillResult(SkillStatus.FAILED, self.request.skill, ArmName.LEFT, {}, failure_code=code, message="synthetic")
        return SkillResult(SkillStatus.SUCCEEDED, self.request.skill, ArmName.LEFT, {"completed": True})


class FlakyFactory:
    def __init__(self):
        self.instances = []

    def __call__(self):
        machine = FlakyMachine()
        self.instances.append(machine)
        return machine


def _point_runtime(directory, model, factory=None, grounder=None, **kwargs):
    return RMBenchPolicyRuntime(
        model=model,
        history=EpisodeHistory("symbolic_visual_memory", sheet_layout="adaptive", text_style="compact"),
        grounder=grounder or PointGrounder(),
        skill_machine_factory=factory or FlakyFactory(),
        capabilities={},
        run_dir=directory,
        protocol=ProtocolConfig(single_attempt=True, execution_retries=2, target_spec="point", arm_selection="harness"),
        **kwargs,
    )


def _point_observation(runtime, step):
    """The fixture observation with the point grounder's box standing 4 cm proud."""

    observation = runtime_fixtures.observation(step)
    box = getattr(runtime.grounder, "box", None)
    if box is not None:
        r1, r2, c1, c2 = box
        observation.depth["head"][r1:r2, c1:c2] = 1040.0  # +z up; the camera looks along +z
    return observation


def _drain(runtime, steps=30):
    actions = 0
    for step in range(steps):
        runtime.update_obs(_point_observation(runtime, step))
        while True:
            action = runtime.get_action()
            if action is None:
                break
            actions += 1
        if runtime.terminal:
            break
    return actions


def test_point_runtime_makes_one_call_per_decision_and_records_compact_head_memory():
    model = runtime_fixtures.SequenceModel(
        [
            '{"skill":"observe","record":"target is the slim white pen"}',
            '{"skill":"grasp","point":[3,4],"record":null}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model)
        runtime.prepare_case("observe_and_pickup", "7")
        _drain(runtime)
        assert runtime.terminal and runtime.summary["failure_class"] == "none"
        assert runtime.summary["model_calls"] == 3
        assert runtime.summary["decisions_made"] == 3
        assert runtime.summary["plan_length"] == 3
        # second decision sees exactly one current image, head only, and compact text
        second = model.calls[1][1]["content"]
        images = [block for block in second if block["type"] == "image_url"]
        assert len(images) == 2  # current head + one adaptive memory sheet
        memory_text = next(block["text"] for block in second if block.get("text", "").startswith("MEMORY_METADATA"))
        assert "0 observe succeeded record: target is the slim white pen" in memory_text
        assert "effects" not in memory_text and "world_centroid" not in memory_text
        # the grasp request kept the pixel and the harness chose the arm
        grasp_event = json.loads((Path(directory) / "observe_and_pickup" / "7" / "runtime_state.json").read_text())["events"][1]["event"]
        assert grasp_event["target"]["point"] == [3, 4]
        assert grasp_event["record"] is None
        frame = (Path(directory) / "observe_and_pickup" / "7" / "events" / "0001_frame.png")
        assert frame.exists()
        import cv2 as cv

        assert cv.imread(str(frame)).shape == (8, 10, 3)
        grounding = json.loads((Path(directory) / "observe_and_pickup" / "7" / "decisions" / "0001" / "grounding.json").read_text())
        assert grounding["query"] == "point[3,4]"


def test_planning_failure_ends_the_episode_without_a_second_call_or_memory_event():
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[0,0]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model)
        runtime.prepare_case("observe_and_pickup", "8")
        _drain(runtime)
        assert runtime.terminal
        assert runtime.summary["failure_class"] == "planning"
        assert runtime.summary["termination_reason"] == "planning:POINT_OFF_OBJECT"
        assert runtime.summary["model_calls"] == 1
        assert runtime.history.read().text is None
        assert (Path(directory) / "observe_and_pickup" / "8" / "events" / "0000_failed.json").exists()
        assert not (Path(directory) / "observe_and_pickup" / "8" / "decisions" / "0001").exists()
        assert runtime.trial_end(False)["failure_class"] == "planning"


def test_execution_failures_are_retried_by_the_harness_without_a_model_call():
    FlakyMachine.plan = [FailureCode.OBJECT_SLIPPED, FailureCode.EXECUTION_TIMEOUT]
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        factory = FlakyFactory()
        runtime = _point_runtime(directory, model, factory)
        runtime.prepare_case("observe_and_pickup", "9")
        _drain(runtime)
        assert runtime.terminal and runtime.summary["failure_class"] == "none"
        assert runtime.summary["model_calls"] == 2
        assert runtime.summary["execution_retries_used"] == 2
        assert len(factory.instances) == 4  # grasp x3 attempts + done
        # the harness, not the model, chose a concrete arm for every grasp attempt
        assert all(machine.request.arm in (ArmName.LEFT, ArmName.RIGHT) for machine in factory.instances[:3])
        decision = Path(directory) / "observe_and_pickup" / "9" / "decisions" / "0000"
        assert (decision / "attempt_01.json").exists() and (decision / "attempt_02.json").exists()
        attempts = json.loads((decision / "attempt_02.json").read_text())
        assert attempts["failure_class"] == "execution"
        assert "0 grasp point=[3,4] succeeded" in runtime.history.read().text
        # the model never saw a failure
        assert "OBJECT_SLIPPED" not in json.dumps(model.calls)


def test_exhausted_execution_retries_end_the_episode_as_an_execution_failure():
    FlakyMachine.plan = [FailureCode.OBJECT_SLIPPED] * 3
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model)
        runtime.prepare_case("observe_and_pickup", "10")
        _drain(runtime)
        assert runtime.terminal
        assert runtime.summary["failure_class"] == "execution"
        assert runtime.summary["termination_reason"] == "execution:OBJECT_SLIPPED"
        assert runtime.summary["model_calls"] == 1
        assert runtime.summary["execution_retries_used"] == 2
        summary = runtime.trial_end(False)
        assert summary["failure_class"] == "execution"


def test_evaluator_failure_without_a_recorded_failure_is_a_planning_failure():
    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model)
        runtime.prepare_case("observe_and_pickup", "11")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.trial_end(False)["termination_reason"] == "planning:evaluator_failed"


def test_legacy_query_protocol_still_records_failures_and_feeds_them_back():
    model = runtime_fixtures.SequenceModel(
        ['{"skill":"grasp","arm":"left","target":{"query":"green block"}}', '{"skill":"done"}']
    )
    FlakyMachine.plan = [FailureCode.OBJECT_SLIPPED]
    with tempfile.TemporaryDirectory() as directory:
        runtime = RMBenchPolicyRuntime(
            model=model,
            history=EpisodeHistory("symbolic_memory"),
            grounder=runtime_fixtures.FakeGrounder(),
            skill_machine_factory=FlakyFactory(),
            capabilities={},
            run_dir=directory,
        )
        runtime.prepare_case("observe_and_pickup", "12")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert "OBJECT_SLIPPED" in runtime.history.read().text
        assert "IMMEDIATE_RESULT" in json.dumps(model.calls[1])


# ---------------------------------------------------------------------------
# skill machine without wrist refinement
# ---------------------------------------------------------------------------


def test_grasp_without_precontact_refinement_goes_straight_to_approach():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    initial = machine_fixtures.target()
    moved = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([moved]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.track(initial),
        obs,
    )
    phases = []
    while not isinstance(output, SkillResult):
        assert not isinstance(output, (PregraspRefinementRequest, PrecontactRefinementRequest))
        phases.append(output.phase)
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    collapsed = [phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]]
    assert collapsed[:4] == ["pre_grasp", "approach", "close", "lift"]
    assert "view_alignment" not in phases and "correction" not in phases
    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["object_attached"] is True


@pytest.mark.parametrize("shortfall_m, status", [(0.004, SkillStatus.SUCCEEDED), (0.02, SkillStatus.FAILED)])
def test_grasp_approach_stalled_just_above_its_goal_closes_anyway(shortfall_m, status):
    """Fingertips of a short object touch the support before the modelled contact."""

    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    initial = machine_fixtures.target()
    moved = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([moved]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.track(initial),
        obs,
    )
    floor_z = None
    phases = []
    for _ in range(200):
        if isinstance(output, SkillResult):
            break
        phases.append(output.phase)
        obs = machine_fixtures.apply_chunk(obs, output)
        if output.phase == "approach":
            goal_z = float(output.steps[-1].commands[machine.arm].pose.position_m[2])
            floor_z = goal_z + shortfall_m if floor_z is None else floor_z
            for key in ("ee_pose", "tcp_pose"):
                obs.state[machine.arm.value][key][2] = max(obs.state[machine.arm.value][key][2], floor_z)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is status
    if status is SkillStatus.SUCCEEDED:
        assert "close" in phases and phases.count("approach") <= 4
    else:
        assert output.failure_code is FailureCode.EXECUTION_TIMEOUT


def test_place_without_precontact_refinement_descends_from_the_global_destination():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    final_object = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m.copy(),
        top_surface=destination.center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([final_object]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), destination),
        obs,
    )
    phases = []
    grippers_after_release = []
    while not isinstance(output, SkillResult):
        assert not isinstance(output, PrecontactRefinementRequest)
        phases.append(output.phase)
        if "open_settle" in phases and output.phase != "open_settle":
            grippers_after_release.append(output.steps[-1].commands[machine.arm].gripper)
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    collapsed = [phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]]
    while collapsed and collapsed[0] in ("safe_lift", "transit"):  # a far hover travels there first
        collapsed.pop(0)
    # the single-command hover may land exactly, leaving nothing to correct
    assert [phase for phase in collapsed if phase != "place_correction"] == ["pre_place", "descend", "open_settle", "retreat"]
    # the retreat after the release keeps the fingers open: closing them again would drag the object
    assert grippers_after_release and all(g == machine_fixtures.Gripper().open_command(machine.arm) for g in grippers_after_release)
    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["object_placed"] is True


# ---------------------------------------------------------------------------
# sweep summary
# ---------------------------------------------------------------------------


def test_sweep_protocol_metrics_separate_planning_from_execution():
    episodes = [
        {"failure_class": "none", "evaluator_success": True, "model_calls": 3, "cost_usd": 0.2},
        {"failure_class": "none", "evaluator_success": True, "model_calls": 3, "cost_usd": 0.2},
        {"failure_class": "execution", "evaluator_success": False, "model_calls": 1, "cost_usd": 0.1},
        {"failure_class": "planning", "evaluator_success": False, "model_calls": 1, "cost_usd": 0.1},
        {"status": "completed"},  # no policy summary yet
    ]
    metrics = sweep.protocol_metrics(episodes)
    assert metrics["episodes_with_protocol_summary"] == 4
    assert metrics["failure_classes"] == {"none": 2, "planning": 1, "execution": 1, "budget": 0}
    assert metrics["planning_correct"]["rate"] == 0.75
    assert metrics["end_to_end_success"]["rate"] == 0.5
    assert metrics["execution_conditioned_success"]["rate"] == pytest.approx(2 / 3)
    assert metrics["model_calls"] == 8 and metrics["cost_usd"] == pytest.approx(0.6)
    assert 0.0 <= metrics["planning_correct"]["low"] < 0.75 < metrics["planning_correct"]["high"] <= 1.0


def test_sweep_summary_finds_the_policy_episode_by_evaluated_seed():
    config = {"tasks": ["observe_and_pickup"], "seeds": [0], "repetitions": 1}
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        key = sweep.EpisodeKey("observe_and_pickup", 0, 1)
        evaluator_dir = key.evaluator_dir(root)
        evaluator_dir.mkdir(parents=True)
        (evaluator_dir / "summary.json").write_text(
            json.dumps({"status": "completed", "returncode": 0, "evaluated_seed": 100000, "evaluator_success": True})
        )
        policy_dir = key.policy_root(root) / "observe_and_pickup" / "100000"
        policy_dir.mkdir(parents=True)
        (policy_dir / "summary.json").write_text(
            json.dumps({"failure_class": "none", "model_calls": 2, "cost_usd": 0.023, "evaluator_success": True})
        )
        aggregate = sweep.write_sweep_summary(config, root)
    episode = aggregate["episodes"][0]
    assert episode["failure_class"] == "none" and episode["model_calls"] == 2
    assert aggregate["protocol"]["episodes_with_protocol_summary"] == 1
    assert aggregate["protocol"]["planning_correct"]["rate"] == 1.0


# ---------------------------------------------------------------------------
# embodiment-portable lift and retreat
# ---------------------------------------------------------------------------


class ShortLiftMotion(machine_fixtures.Motion):
    """Deliver only part of every upward command, like a short arm near its reach."""

    def plan_pose(self, arm, target_pose, current_state):
        start = np.asarray(current_state[arm.value]["ee_pose"][:3], dtype=float)
        goal = np.asarray(target_pose.position_m, dtype=float).copy()
        if goal[2] > start[2] + 0.02:
            goal[2] = start[2] + 0.4 * (goal[2] - start[2])
        from robomem.skills.base import PoseTarget

        return super().plan_pose(arm, PoseTarget(goal, target_pose.quaternion_xyzw, target_pose.frame), current_state)


def test_lift_keeps_commanding_until_the_goal_height_before_verifying():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    initial = machine_fixtures.target()
    moved = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.10]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.10]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(ShortLiftMotion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([moved]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.track(initial),
        obs,
    )
    lift_chunks = 0
    close_height = None
    while not isinstance(output, SkillResult):
        if output.phase == "lift":
            lift_chunks += 1
        if output.phase == "close" and close_height is None:
            close_height = float(obs.state["right"]["ee_pose"][2])
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert output.status is SkillStatus.SUCCEEDED, output
    assert lift_chunks >= 3
    assert output.observed_effects["tcp_motion_m"][2] >= 0.09
    # the success retreat keeps the lifted height instead of returning to the low start
    assert float(obs.state["right"]["ee_pose"][2]) >= close_height + 0.09


class TerminalRuntime:
    def __init__(self, observation):
        self.observation = observation
        self.terminal = True

    def get_action(self):
        return None


def test_shim_holds_the_current_pose_instead_of_returning_an_empty_chunk():
    install_tests = _load("test_rmbench_install")
    module = install_tests.load_shim_module()
    observation = runtime_fixtures.observation()
    observation.state["left"]["ee_pose"] = np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0])
    shim = module.Model({"runtime": TerminalRuntime(observation), "agentic_robo_mem_root": str(ROOT)})
    actions = shim.get_action()
    assert len(actions) == 1
    hold = actions[0]
    assert set(hold) == {"left_ee_pose", "right_ee_pose", "left_ee_joint_state", "right_ee_joint_state"}
    assert np.allclose(hold["left_ee_pose"], [0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0])
    assert hold["left_ee_joint_state"].tolist() == [0.0]
    assert shim.get_action()[0]["right_ee_pose"].dtype == np.float32
    assert module.Model({"runtime": TerminalRuntime(None), "agentic_robo_mem_root": str(ROOT)}).get_action() == []


def test_point_tracking_projects_the_expected_position_instead_of_the_stale_pixel():
    observation = runtime_fixtures.observation()  # K: f=100, c=(5,4); extrinsics identity; depth 1 m
    grounder = PointGrounder(box=(0, 8, 0, 10))
    # world point (0.02, -0.01, 1.0) in an identity camera -> col = 100*0.02/1+5 = 7, row = 100*-0.01+4 = 3
    grounded = ground_target(
        observation,
        SemanticTarget("", point=(0, 0)),
        grounder,
        reference_world_m=np.array([0.02, -0.01, 1.0]),
    )
    assert grounder.calls == [(3, 7)]
    assert grounded.query == "point[0,0]"

    with pytest.raises(GroundingError) as outside:
        ground_target(
            observation,
            SemanticTarget("", point=(0, 0)),
            grounder,
            reference_world_m=np.array([5.0, 5.0, 1.0]),
        )
    assert outside.value.code is FailureCode.TARGET_NOT_FOUND

    empty = PointGrounder(box=(0, 0, 0, 0))
    with pytest.raises(GroundingError) as lost:
        ground_target(observation, SemanticTarget("", point=(0, 0)), empty, reference_world_m=np.array([0.0, 0.0, 1.0]))
    assert lost.value.code is FailureCode.TARGET_NOT_FOUND  # tracking loss is the harness's, not the planner's


def _large_observation(rows=40, cols=50):
    observation = runtime_fixtures.observation()
    observation.views = {"head": np.full((rows, cols, 3), 20, dtype=np.uint8)}
    observation.depth = {"head": np.full((rows, cols), 1000.0)}
    return observation


def test_point_tracking_prompts_with_a_box_sized_from_the_object_and_rejects_arm_sized_masks():
    observation = _large_observation()  # f=100, depth 1 m -> 4 cm object = 4 px, limit 12 px
    grounder = BoxPointGrounder(box=(0, 30, 0, 40))
    with pytest.raises(GroundingError) as too_big:
        ground_target(
            observation,
            SemanticTarget("", point=(0, 0)),
            grounder,
            reference_world_m=np.array([0.02, -0.01, 1.0]),
            reference_extents_m=np.array([0.04, 0.04, 0.04]),
        )
    assert too_big.value.code is FailureCode.TARGET_NOT_FOUND
    assert "larger than the tracked object" in str(too_big.value)
    box, point = grounder.box_calls[0]
    assert point == (7.0, 3.0)
    assert box == [3.0, 0.0, 11.0, 7.0]  # max(4, 0.75 * 4 px) half-size around (row 3, col 7)

    small = BoxPointGrounder(box=(2, 5, 6, 9))
    grounded = ground_target(
        observation,
        SemanticTarget("", point=(0, 0)),
        small,
        reference_world_m=np.array([0.02, -0.01, 1.0]),
        reference_extents_m=np.array([0.04, 0.04, 0.04]),
    )
    assert grounded.mask_bbox_xyxy == (6, 2, 8, 4)


class OccludedTracker(machine_fixtures.Tracker):
    """Post-lift candidates are the gripper; the origin check decides."""

    def __init__(self, values, vacated):
        super().__init__(values)
        self.vacated = vacated
        self.origin_calls = []

    def origin_vacated(self, observation, semantic_target, *, reference_world_m, reference_extents_m=None, tolerance_m=0.04):
        self.origin_calls.append((np.asarray(reference_world_m).round(3).tolist(), tolerance_m))
        return self.vacated


@pytest.mark.parametrize("vacated,expected", [(True, "succeeded"), (False, "OBJECT_SLIPPED"), (None, "UNVERIFIED_EFFECT")])
def test_lift_verification_falls_back_to_the_vacated_origin_when_the_gripper_hides_the_object(vacated, expected):
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    initial = machine_fixtures.target()
    gripper_like = replace(
        initial,
        world_centroid=initial.world_centroid + np.array([0.0, 0.0, 0.25]),
        top_surface=initial.top_surface + np.array([0.0, 0.0, 0.25]),
    )
    tracker = OccludedTracker([gripper_like, gripper_like], vacated)
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        tracker,
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.track(initial),
        obs,
    )
    while not isinstance(output, SkillResult):
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert tracker.origin_calls and tracker.origin_calls[0][0] == initial.world_centroid.round(3).tolist()
    if expected == "succeeded":
        assert output.status is SkillStatus.SUCCEEDED
        assert output.observed_effects["verification_mode"] == "origin_vacated"
        assert output.observed_effects["origin_vacated"] is True
        assert machine.active_track.state.value == "lifted"
    else:
        assert output.status is SkillStatus.FAILED
        assert output.failure_code.value == expected


def test_rgbd_tracker_origin_check_uses_tracking_grounding():
    from robomem.integrations.rmbench_bootstrap import RGBDTargetTracker

    observation = _large_observation()
    tracker = RGBDTargetTracker(BoxPointGrounder(box=(0, 30, 0, 40)))  # arm-sized -> TARGET_NOT_FOUND
    assert tracker.origin_vacated(observation, SemanticTarget("", point=(0, 0)), reference_world_m=np.array([0.02, -0.01, 1.0]), reference_extents_m=np.array([0.04, 0.04, 0.04])) is True
    tracker = RGBDTargetTracker(BoxPointGrounder(box=(2, 5, 6, 9)))  # object still at the origin
    assert tracker.origin_vacated(observation, SemanticTarget("", point=(0, 0)), reference_world_m=np.array([0.02, -0.01, 1.0]), reference_extents_m=np.array([0.04, 0.04, 0.04])) is False
    observation.depth = {}
    assert tracker.origin_vacated(observation, SemanticTarget("", point=(0, 0)), reference_world_m=np.array([0.02, -0.01, 1.0])) is None


# ---------------------------------------------------------------------------
# reach-aware arm choice and place recovery
# ---------------------------------------------------------------------------


def test_next_point_is_parsed_only_for_grasp():
    request = parse_point_response('{"skill":"grasp","point":[3,4],"next_point":[6,8]}', (8, 10))
    assert request.parameters == {"next_point": [6, 8]}
    with pytest.raises(ValueError):
        parse_point_response('{"skill":"place","point":[3,4],"next_point":[6,8]}', (8, 10))
    with pytest.raises(ValueError):
        parse_point_response('{"skill":"grasp","point":[3,4],"next_point":[60,8]}', (8, 10))


class ArmRecordingMachine(runtime_fixtures.FakeSkillMachine):
    arms: list = []

    def start(self, request, target, observation):
        ArmRecordingMachine.arms.append(request.arm)
        return super().start(request, target, observation)


def test_grasp_with_next_point_chooses_the_arm_on_the_destination_side():
    ArmRecordingMachine.arms = []
    factory = lambda: ArmRecordingMachine()  # noqa: E731
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, factory)
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        # rest positions: left arm base at x=-0.2, right arm base at x=+0.2; the
        # destination pixel (3, 9) lifts to x=+0.04 in this identity camera.
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        while runtime.get_action() is not None:
            pass
        choice = json.loads((Path(directory) / "observe_and_pickup" / "13" / "decisions" / "0000" / "arm_choice.json").read_text())
    assert ArmRecordingMachine.arms[0] is ArmName.RIGHT
    assert choice["arm"] == "right" and choice["next_point"] == [3, 9]


class ReleasedPlaceMachine(runtime_fixtures.FakeSkillMachine):
    """First place releases off-target; the recovery regrasp and second place succeed."""

    log: list = []

    def start(self, request, target, observation):
        ReleasedPlaceMachine.log.append((request.skill, request.target.point if request.target else None, request.parameters.get("next_point")))
        if request.skill is SkillName.GRASP:
            self._track = TargetTrackFactory.lifted(target, ArmName.LEFT)
        return super().start(request, target, observation)

    @property
    def active_track(self):
        return getattr(self, "_track", None)

    def advance(self, observation):
        self.advanced += 1
        skill = self.request.skill
        if skill is SkillName.PLACE and ReleasedPlaceMachine.log.count((SkillName.PLACE, (3, 4), None)) == 1:
            return SkillResult(
                SkillStatus.FAILED,
                skill,
                ArmName.LEFT,
                {"released_from_tcp": True, "observed_object_center_m": [0.02, -0.01, 1.0]},
                failure_code=FailureCode.PLACE_NOT_CONTAINED,
            )
        effects = {"object_attached": True} if skill is SkillName.GRASP else {"object_placed": True}
        return SkillResult(SkillStatus.SUCCEEDED, skill, ArmName.LEFT, effects)


class TargetTrackFactory:
    @staticmethod
    def lifted(target, arm):
        from robomem.perception.target_track import TargetTrack, TrackState

        grounded = target.grounding if hasattr(target, "grounding") else target
        semantic = target.semantic_target if hasattr(target, "semantic_target") else SemanticTarget("", point=(3, 4))
        track = TargetTrack(
            track_id="t",
            semantic_target=semantic,
            grounding=grounded,
            source_observation_id="episode-1",
            source_observation_version=0,
            state=TrackState.ACQUIRED,
        ).with_grasp_plan(
            arm=arm,
            grasp_position_m=[0.0, 0.0, 1.0],
            grasp_quaternion_xyzw=runtime_fixtures.IDENTITY,
            pregrasp_position_m=[0.0, 0.0, 1.1],
            pregrasp_quaternion_xyzw=runtime_fixtures.IDENTITY,
        )
        return TargetTrack.from_dict({**track.to_dict(), "state": "lifted"})


def test_released_place_failure_regrasps_the_observed_object_before_placing_again():
    ReleasedPlaceMachine.log = []
    factory = lambda: ReleasedPlaceMachine()  # noqa: E731
    model = runtime_fixtures.SequenceModel(
        ['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,4]}', '{"skill":"done"}']
    )
    with tempfile.TemporaryDirectory() as directory:
        destinations = runtime_fixtures.CountingDestinationGrounder(
            runtime_fixtures.GroundedDestination(
                role="surface", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
                extents_m=[0.1, 0.1], footprint_bounds_xy_m=[[-0.03, -0.04], [0.07, 0.02]], support_bounds_xy_m=[[-0.03, -0.06], [0.07, 0.04]],
                source_camera="head", uncertainty_m=0.003, diagnostics={"mask_bbox_xyxy": [0, 0, 9, 7]},
            )
        )
        runtime = _point_runtime(directory, model, factory, grounder=PointGrounder(box=(2, 6, 3, 9)), destination_grounder=destinations)
        runtime.prepare_case("observe_and_pickup", "14")
        _drain(runtime)
        # the re-place aims at the destination grounded before the object covered it
        assert len(destinations.calls) == 1
        assert runtime.terminal and runtime.summary["failure_class"] == "none"
        assert runtime.summary["model_calls"] == 3
        assert runtime.summary["execution_retries_used"] == 1
        text = runtime.history.read().text
    skills = [entry[0] for entry in ReleasedPlaceMachine.log]
    assert skills == [SkillName.GRASP, SkillName.PLACE, SkillName.GRASP, SkillName.PLACE, SkillName.DONE]
    # recovery regrasp pointed at the projected observed object (0.02,-0.01,1.0) -> (row 3, col 7), with the place as next_point
    assert ReleasedPlaceMachine.log[2][1] == (3, 7) and ReleasedPlaceMachine.log[2][2] == [3, 4]
    assert text.count("grasp") == 1 and "2 place" not in text and "1 place point=[3,4] succeeded" in text
    assert [o.get("internal") for o in runtime._origins] == [False, True]  # the recovery regrasp is not a place the object came from


class FlakyRecoveryMachine(ReleasedPlaceMachine):
    """The first recovery regrasp finds nothing; the second picks the object up."""

    misses = 1

    def advance(self, observation):
        if (
            self.request.skill is SkillName.GRASP
            and self.request.parameters.get("recovery_regrasp")
            and FlakyRecoveryMachine.misses > 0
        ):
            FlakyRecoveryMachine.misses -= 1
            return SkillResult(SkillStatus.FAILED, SkillName.GRASP, ArmName.LEFT, {}, failure_code=FailureCode.EXECUTION_TIMEOUT)
        return super().advance(observation)


def test_a_failed_recovery_regrasp_is_retried_before_the_place():
    ReleasedPlaceMachine.log = []
    FlakyRecoveryMachine.misses = 1
    model = runtime_fixtures.SequenceModel(
        ['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,4]}', '{"skill":"done"}']
    )
    with tempfile.TemporaryDirectory() as directory:
        destinations = runtime_fixtures.CountingDestinationGrounder(
            runtime_fixtures.GroundedDestination(
                role="surface", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
                extents_m=[0.1, 0.1], footprint_bounds_xy_m=[[-0.03, -0.04], [0.07, 0.02]], support_bounds_xy_m=[[-0.03, -0.06], [0.07, 0.04]],
                source_camera="head", uncertainty_m=0.003, diagnostics={"mask_bbox_xyxy": [0, 0, 9, 7]},
            )
        )
        runtime = _point_runtime(directory, model, lambda: FlakyRecoveryMachine(), grounder=PointGrounder(box=(2, 6, 3, 9)), destination_grounder=destinations)
        runtime.prepare_case("observe_and_pickup", "14")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none", runtime.summary
        assert runtime.summary["execution_retries_used"] == 2
    skills = [entry[0] for entry in ReleasedPlaceMachine.log]
    # grasp, missed place, regrasp that finds nothing, regrasp again, place, done
    assert skills == [SkillName.GRASP, SkillName.PLACE, SkillName.GRASP, SkillName.GRASP, SkillName.PLACE, SkillName.DONE]


class UnseenPlaceMachine(ReleasedPlaceMachine):
    """Every place opens the gripper and then sees nothing where the object went."""

    def advance(self, observation):
        if self.request.skill is SkillName.PLACE:
            self.advanced += 1
            return SkillResult(
                SkillStatus.FAILED, SkillName.PLACE, ArmName.LEFT,
                {"object_placed": False, "place_contained": False, "released_from_tcp": True},
                failure_code=FailureCode.PLACE_NOT_CONTAINED, message="placed object is not visible in public observations",
            )
        return super().advance(observation)


def test_an_unseen_place_is_followed_by_a_pickup_never_an_empty_place():
    ReleasedPlaceMachine.log = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        destinations = runtime_fixtures.CountingDestinationGrounder(
            runtime_fixtures.GroundedDestination(
                role="surface", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
                extents_m=[0.1, 0.1], footprint_bounds_xy_m=[[-0.03, -0.04], [0.07, 0.02]], support_bounds_xy_m=[[-0.03, -0.06], [0.07, 0.04]],
                source_camera="head", uncertainty_m=0.003, diagnostics={"mask_bbox_xyxy": [0, 0, 9, 7]},
            )
        )
        runtime = _point_runtime(directory, model, lambda: UnseenPlaceMachine(), grounder=PointGrounder(box=(2, 6, 3, 9)), destination_grounder=destinations)
        runtime.prepare_case("observe_and_pickup", "14")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "execution", runtime.summary
    skills = [entry[0] for entry in ReleasedPlaceMachine.log]
    # every place follows a grasp: never a place with an empty gripper
    assert all(skills[i - 1] is SkillName.GRASP for i, skill in enumerate(skills) if skill is SkillName.PLACE)


# ---------------------------------------------------------------------------
# a pointed-at spot on bare table is a free region around that spot
# ---------------------------------------------------------------------------



def test_free_region_anchor_picks_the_candidate_nearest_the_pointed_spot():
    destination_tests = _load("test_destination_grounding")
    from robomem.perception.destination import FreeRegionEstimator

    observation = destination_tests.scene()
    estimator = FreeRegionEstimator(None, "head")
    left = estimator.estimate(observation, "left", np.array([0.04, 0.04]), 0.005)
    anchored = estimator.estimate(observation, None, np.array([0.04, 0.04]), 0.005, anchor_xy_m=left.center_m[:2])
    shadowed = estimator.estimate(
        observation, None, np.array([0.04, 0.04]), 0.005, anchor_xy_m=left.center_m[:2],
        avoid_xy_m=[left.center_m[:2].tolist()], avoid_radius_m=0.05,
    )
    assert float(np.linalg.norm(shadowed.center_m[:2] - left.center_m[:2])) > 0.05  # pushed out of the avoided disc
    assert np.allclose(anchored.center_m[:2], left.center_m[:2], atol=1e-6)
    assert anchored.diagnostics["anchor_xy_m"] == pytest.approx(left.center_m[:2].tolist())
    assert anchored.role.value == "region"


def test_free_region_reach_keeps_only_spots_within_every_listed_radius():
    destination_tests = _load("test_destination_grounding")
    from robomem.perception.destination import FreeRegionEstimator
    from robomem.perception.grounding import GroundingError

    observation = destination_tests.scene()
    estimator = FreeRegionEstimator(None, "head")
    left = estimator.estimate(observation, "left", np.array([0.04, 0.04]), 0.005)
    right = estimator.estimate(observation, "right", np.array([0.04, 0.04]), 0.005)
    middle = 0.5 * (left.center_m[:2] + right.center_m[:2])
    half_gap = 0.5 * float(np.linalg.norm(right.center_m[:2] - left.center_m[:2]))
    # anchored at the left edge, but only spots near the middle are reachable
    reached = estimator.estimate(
        observation, None, np.array([0.04, 0.04]), 0.005, anchor_xy_m=left.center_m[:2],
        reach_xy_m=[left.center_m[:2].tolist(), right.center_m[:2].tolist()], reach_radius_m=half_gap + 0.01,
    )
    assert float(np.linalg.norm(reached.center_m[:2] - middle)) <= 0.011 + 1e-6
    with pytest.raises(GroundingError):
        estimator.estimate(
            observation, None, np.array([0.04, 0.04]), 0.005,
            reach_xy_m=[left.center_m[:2].tolist(), right.center_m[:2].tolist()], reach_radius_m=0.5 * half_gap,
        )


class TableOnlyDestinationGrounder:
    def __init__(self, region):
        self.region = region
        self.free_region_margin_m = 0.005
        self.calls = []
        grounder = self

        class Regions:
            def estimate(self, observation, hint, footprint, margin, *, anchor_xy_m=None, **kwargs):
                grounder.calls.append(("region", None if anchor_xy_m is None else np.asarray(anchor_xy_m).round(3).tolist()))
                grounder.last_kwargs = dict(kwargs)
                grounder.last_margin = float(margin)
                return grounder.region

        self.free_regions = Regions()

    def ground(self, observation, target, role, footprint):
        self.calls.append(("ground", role.value))
        raise GroundingError(FailureCode.POINT_OFF_OBJECT, "segment is only the support surface")


def test_place_on_bare_table_becomes_a_region_around_the_pointed_pixel():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    ReleasedPlaceMachine.log = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: ReleasedPlaceMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    assert grounder.calls[0] == ("ground", "surface")
    assert grounder.calls[1][0] == "region"
    assert grounder.calls[1][1] == pytest.approx([0.04, -0.01], abs=0.002)  # pixel (3,9), clear of the grasped object's origin
    assert saved["role"] == "region"


class FlatPatchDestinationGrounder(TableOnlyDestinationGrounder):
    def __init__(self, region, patch):
        super().__init__(region)
        self.patch = patch

    def ground(self, observation, target, role, footprint):
        self.calls.append(("ground", role.value))
        return self.patch


def _flat_patch(center, height):
    return runtime_fixtures.GroundedDestination(
        role="surface", center_m=center, normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.06, 0.06], footprint_bounds_xy_m=[[center[0] - 0.03, center[1] - 0.03], [center[0] + 0.03, center[1] + 0.03]],
        support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]], source_camera="head", uncertainty_m=0.003,
        diagnostics={"vertical_extent_m": height, "mask_bbox_xyxy": [0, 0, 9, 7]},
    )


@pytest.mark.parametrize(
    "center, height, reanchored",
    [
        ([0.09, -0.01, 1.0], 0.002, True),  # a shadow 5 cm from the pixel: place at the pixel
        ([0.05, -0.01, 1.0], 0.002, False),  # a mat the planner pointed near the middle of: keep it
        ([0.09, -0.01, 1.0], 0.04, False),  # a block top is an object, its centre stands
    ],
)
def test_flat_destination_far_from_the_pixel_is_reanchored_at_the_pixel(center, height, reanchored):
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = FlatPatchDestinationGrounder(region, _flat_patch(center, height))
    ReleasedPlaceMachine.log = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: ReleasedPlaceMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    region_calls = [call for call in grounder.calls if call[0] == "region"]
    if reanchored:
        assert len(region_calls) == 1 and region_calls[0][0] == "region" and saved["role"] == "region"
        assert region_calls[0][1] == pytest.approx([0.04, -0.01], abs=0.002)
        assert saved["diagnostics"]["reanchored_offset_m"] == pytest.approx(0.05, abs=0.002)
    else:
        assert region_calls == [] and saved["role"] == "surface"


# ---------------------------------------------------------------------------
# press
# ---------------------------------------------------------------------------


def test_press_is_a_point_skill_that_requires_a_point():
    request = parse_point_response('{"skill":"press","point":[3,4]}', (8, 10))
    assert request.skill is SkillName.PRESS and request.target.point == (3, 4)
    with pytest.raises(ValueError):
        parse_point_response('{"skill":"press"}', (8, 10))
    from robomem.integrations.rmbench_protocol import plan_length_for_task

    assert plan_length_for_task("swap_blocks") == 11 and plan_length_for_task("press_button") is None


def _press_machine(motion, **limits):
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    return ManipulationSkillMachine(
        FrankaExecutionBackend(motion, machine_fixtures.Gripper(), close_settle_steps=1, **limits),
        machine_fixtures.Tracker([]),
        precontact_refinement=False,
    )


def _run_press(machine):
    obs = machine_fixtures.observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PRESS, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.target(),
        obs,
    )
    phases, lowest = [], float("inf")
    while not isinstance(output, SkillResult):
        phases.append(output.phase)
        obs = machine_fixtures.apply_chunk(obs, output)
        lowest = min(lowest, float(obs.state[machine.arm.value]["ee_pose"][2]))
        output = machine.advance(obs)
    collapsed = [phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]]
    return output, collapsed, lowest, obs


class ButtonMotion(machine_fixtures.Motion):
    """Rigid first contact at ``contact_z``; the cap then gives ``travel`` more."""

    def __init__(self, contact_z, travel):
        self.contact_z = float(contact_z)
        self.travel = float(travel)

    def plan_pose(self, arm, target_pose, current_state):
        from robomem.skills.base import PoseTarget

        position = np.asarray(target_pose.position_m, dtype=float).copy()
        start_z = float(current_state[arm.value]["ee_pose"][2])
        floor = self.contact_z - self.travel if start_z <= self.contact_z + 1e-6 else self.contact_z
        position[2] = max(position[2], floor)
        return super().plan_pose(arm, PoseTarget(position, target_pose.quaternion_xyzw, target_pose.frame), current_state)


def test_press_descends_to_the_measured_contact_pushes_the_cap_and_lifts_off():
    # fingertips 6 cm longer than the nominal tool offset: contact 6 cm above the modelled height
    probe = _press_machine(machine_fixtures.Motion())
    probe.start(SkillRequest(skill=SkillName.PRESS, target=SemanticTarget("", point=(20, 30))), machine_fixtures.target(), machine_fixtures.observation())
    contact_z = float(probe._press_contact_m[2]) + 0.06
    machine = _press_machine(ButtonMotion(contact_z, travel=0.008))
    output, phases, lowest, obs = _run_press(machine)
    assert phases == ["pre_press", "press_descend", "press_push", "press_release", "press_retreat"]
    assert output.status is SkillStatus.SUCCEEDED, output
    assert output.observed_effects["pressed"] is True
    assert output.observed_effects["retreated"] is True
    # the cap's 8 mm of travel is taken during the descent; the stall is the bottomed-out cap
    assert output.observed_effects["contact_height_m"] == pytest.approx(contact_z - 0.008, abs=1e-6)
    assert lowest == pytest.approx(contact_z - 0.008, abs=1e-6)
    # back where the arm started, out of the other arm's way
    start = machine_fixtures.observation().state[machine.arm.value]["ee_pose"][:3]
    assert np.allclose(obs.state[machine.arm.value]["ee_pose"][:3], start, atol=1e-6)
    assert obs.state[machine.arm.value]["gripper"] == 1.0
    assert np.allclose(machine._press_orientation, [0.0, 0.70710678, 0.0, 0.70710678])


def test_press_counts_a_rigid_stall_near_the_button_as_a_press_but_not_one_far_above():
    probe = _press_machine(machine_fixtures.Motion())
    probe.start(SkillRequest(skill=SkillName.PRESS, target=SemanticTarget("", point=(20, 30))), machine_fixtures.target(), machine_fixtures.observation())
    modelled = float(probe._press_contact_m[2])
    # a stall 1 cm above the modelled contact with no further give: the cap bottomed out during the descent
    output, phases, _, _ = _run_press(_press_machine(ButtonMotion(modelled + 0.01, travel=0.0)))
    assert output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["press_depth_m"] == 0.0
    assert output.observed_effects["contact_height_m"] == pytest.approx(modelled + 0.01, abs=1e-6)
    # a stall 12 cm above the modelled contact is not a button
    output, phases, _, _ = _run_press(_press_machine(ButtonMotion(modelled + 0.12, travel=0.0)))
    assert output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.EXECUTION_TIMEOUT
    assert "far above" in output.message


def test_press_checks_a_far_stall_again_before_failing():
    probe = _press_machine(machine_fixtures.Motion())
    probe.start(SkillRequest(skill=SkillName.PRESS, target=SemanticTarget("", point=(20, 30))), machine_fixtures.target(), machine_fixtures.observation())
    modelled = float(probe._press_contact_m[2])

    class LaggingButtonMotion(ButtonMotion):
        """The first descent command shows no motion, as when the observation trails a chunk."""

        lagged = False

        def plan_pose(self, arm, target_pose, current_state):
            from robomem.skills.base import PoseTarget

            start_z = float(current_state[arm.value]["ee_pose"][2])
            if not self.lagged and float(target_pose.position_m[2]) < start_z - 0.01:
                self.lagged = True
                held = np.asarray(current_state[arm.value]["ee_pose"][:3], dtype=float)
                return super().plan_pose(arm, PoseTarget(held, target_pose.quaternion_xyzw, target_pose.frame), current_state)
            return super().plan_pose(arm, target_pose, current_state)

    output, phases, _, _ = _run_press(_press_machine(LaggingButtonMotion(modelled + 0.01, travel=0.004)))
    assert output.status is SkillStatus.SUCCEEDED, output
    assert phases == ["pre_press", "press_descend", "press_push", "press_release", "press_retreat"]


def test_press_fails_when_nothing_resists_the_descent():
    machine = _press_machine(machine_fixtures.Motion())
    output, phases, lowest, _ = _run_press(machine)
    assert output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.CONTACT_NOT_ESTABLISHED
    assert "no resistance" in output.message


class LocalPointGrounder:
    """A 3x3 segment centred on the pointed pixel; the grasp target at (3,2) stands proud."""

    box = (2, 5, 1, 4)

    def segment_point(self, rgb, point_rc):
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        r, c = int(point_rc[0]), int(point_rc[1])
        mask[max(0, r - 1) : r + 2, max(0, c - 1) : c + 2] = True
        return MaskProposal(mask=mask, confidence=1.0, label="point")


def test_press_and_plain_grasp_pick_the_arm_whose_base_is_nearest_the_target():
    ArmRecordingMachine.arms = []
    model = runtime_fixtures.SequenceModel(['{"skill":"press","point":[3,8]}', '{"skill":"grasp","point":[3,2]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: ArmRecordingMachine(), grounder=LocalPointGrounder())
        runtime.prepare_case("observe_and_pickup", "16")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
    # press pixel (3,8) lifts to x=+0.03 -> right base is nearer; grasp pixel (3,2) lifts to x=-0.03 -> left
    assert ArmRecordingMachine.arms[:2] == [ArmName.RIGHT, ArmName.LEFT]


def test_a_wide_flat_segment_is_support_surface_not_an_object():
    observation = _large_observation(rows=60, cols=80)  # f=100, depth 1 m: 1 px = 1 cm
    table = PointGrounder(box=(5, 55, 5, 75))  # 50 x 70 cm flat patch
    with pytest.raises(GroundingError) as flat:
        ground_target(observation, SemanticTarget("", point=(30, 40)), table)
    assert flat.value.code is FailureCode.POINT_OFF_OBJECT
    assert "flat support surface" in str(flat.value)
    # The same table with a 5 x 5 cm block leaked into the mask (4 cm above
    # the plane): still the table, not an object sized by the leak.
    depth = observation.depth["head"].copy()
    depth[28:33, 38:43] = 960.0
    leaky = _large_observation(rows=60, cols=80)
    leaky.depth = {"head": depth}
    with pytest.raises(GroundingError) as leaked:
        ground_target(leaky, SemanticTarget("", point=(30, 50)), table)
    assert "flat support surface" in str(leaked.value)
    mat = PointGrounder(box=(26, 34, 36, 44))  # 8 x 8 cm, flat: still a valid destination
    grounded = ground_target(observation, SemanticTarget("", point=(30, 40)), mat)
    assert grounded.point_count > 0


# ---------------------------------------------------------------------------
# rotate
# ---------------------------------------------------------------------------


def _t_points(stem_dir_rad, n_bar=240, n_stem=320, centre=(0.0, 0.0)):
    """World points of a T lying flat: a 2 x 8 cm bar and an 8 x 2 cm stem."""

    rng = np.random.default_rng(0)
    bar = np.c_[rng.uniform(0.0, 0.02, n_bar), rng.uniform(-0.04, 0.04, n_bar)]
    stem = np.c_[rng.uniform(0.02, 0.10, n_stem), rng.uniform(-0.01, 0.01, n_stem)]
    local = np.r_[bar, stem]
    c, s = np.cos(stem_dir_rad), np.sin(stem_dir_rad)
    world = local @ np.array([[c, s], [-s, c]])
    return np.c_[world + np.asarray(centre), np.full(len(world), 0.76)]


def test_directed_heading_points_along_the_stem_and_is_absent_for_a_block():
    from robomem.perception.rgbd import directed_heading_rad, yaw_delta_rad

    for stem_dir in (0.0, np.pi / 2, -2.0, 2.9):
        heading = directed_heading_rad(_t_points(stem_dir))
        assert heading is not None
        assert abs(yaw_delta_rad(stem_dir, heading)) < np.deg2rad(5.0)
    rng = np.random.default_rng(1)
    block = np.c_[rng.uniform(0, 0.04, 400), rng.uniform(0, 0.04, 400), np.full(400, 0.76)]
    assert directed_heading_rad(block) is None
    bar = np.c_[rng.uniform(0, 0.10, 400), rng.uniform(0, 0.02, 400), np.full(400, 0.76)]
    assert directed_heading_rad(bar) is None  # long but symmetric: no direction
    assert yaw_delta_rad(3.0, -3.0) == pytest.approx(6.0 - 2 * np.pi)


def test_rotate_requests_take_a_point_or_degrees_but_not_both():
    request = parse_point_response('{"skill":"rotate","point":[3,4]}', (8, 10))
    assert request.skill is SkillName.ROTATE and request.target.point == (3, 4)
    request = parse_point_response('{"skill":"rotate","degrees":-90}', (8, 10))
    assert request.target is None and request.parameters["degrees"] == -90.0
    for text in (
        '{"skill":"rotate"}',
        '{"skill":"rotate","point":[3,4],"degrees":90}',
        '{"skill":"rotate","degrees":"ninety"}',
        '{"skill":"grasp","point":[3,4],"degrees":90}',
    ):
        with pytest.raises(ValueError):
            parse_point_response(text, (8, 10))
    assert "rotate" in POINT_SYSTEM_PROMPT and "degrees" in POINT_SYSTEM_PROMPT
    from robomem.integrations.rmbench_protocol import plan_length_for_task

    assert plan_length_for_task("swap_T") == 10


def test_machine_rotates_the_wrist_about_vertical_in_place():
    from robomem.core.action import quat_mul, quat_normalize

    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper()),
        machine_fixtures.Tracker([]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    obs.state["right"]["gripper"] = 0.4  # the measured width around the held object, not the close command
    before = np.asarray(obs.state["right"]["ee_pose"], dtype=float)
    request = SkillRequest(
        skill=SkillName.ROTATE,
        arm=ArmName.RIGHT,
        parameters={"yaw_delta_rad": np.pi / 2, "heading_rad": 1.0},
    )
    held = TargetTrackFactory.lifted(machine_fixtures.track(machine_fixtures.target()), ArmName.RIGHT)
    held = replace(held, grasp_position_m=before[:3].copy())  # grasped right here: rotate in place
    output = machine.start(request, held, obs)
    assert isinstance(output, ActionChunk) and output.phase == "rotate"
    command = output.steps[-1].commands[ArmName.RIGHT]
    assert command.gripper == machine_fixtures.Gripper().close_command(ArmName.RIGHT)  # keep clamping while turning
    expected = quat_normalize(quat_mul(np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)]), before[3:]))
    assert np.allclose(command.pose.position_m, before[:3])
    assert np.allclose(np.abs(np.dot(command.pose.quaternion_xyzw, expected)), 1.0, atol=1e-6)
    obs = machine_fixtures.apply_chunk(obs, output)
    result = machine.advance(obs)
    assert isinstance(result, SkillResult) and result.status is SkillStatus.SUCCEEDED
    assert result.observed_effects == {"rotated": True, "yaw_delta_rad": pytest.approx(np.pi / 2), "heading_rad": 1.0}
    rejected = machine.start(SkillRequest(skill=SkillName.ROTATE, arm=ArmName.RIGHT), None, obs)
    assert isinstance(rejected, SkillResult) and rejected.status is SkillStatus.REJECTED


def test_machine_moves_back_above_the_grasp_point_before_rotating():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper()),
        machine_fixtures.Tracker([]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    before = np.asarray(obs.state["right"]["ee_pose"], dtype=float)
    track = replace(
        machine_fixtures.track(machine_fixtures.target()),
        active_arm=ArmName.RIGHT,
        grasp_position_m=np.array([0.45, -0.1, 0.2]),
    )
    request = SkillRequest(skill=SkillName.ROTATE, arm=ArmName.RIGHT, parameters={"yaw_delta_rad": -1.0})
    output = machine.start(request, track, obs)
    assert isinstance(output, ActionChunk) and output.phase == "rotate_transit"
    command = output.steps[-1].commands[ArmName.RIGHT]
    assert np.allclose(np.abs(np.dot(command.pose.quaternion_xyzw, before[3:])), 1.0, atol=1e-6)  # orientation kept while moving
    phases = [output.phase]
    for _ in range(20):
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
        if isinstance(output, SkillResult):
            break
        phases.append(output.phase)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED
    collapsed = [phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]]
    assert collapsed == ["rotate_transit", "rotate"]
    assert np.allclose(obs.state["right"]["ee_pose"][:3], [0.45, -0.1, before[2]])  # grasp xy, current height


def _paint_t(mask, origin_rc, stem_dr_dc, stem_len=9, bar_half=4, width=1):
    r0, c0 = origin_rc
    dr, dc = stem_dr_dc
    pr, pc = -dc, dr
    for k in range(0, stem_len):
        for w in range(-width, width + 1):
            mask[r0 + k * dr + w * pr, c0 + k * dc + w * pc] = True
    for j in range(-bar_half, bar_half + 1):
        for w in range(0, 2 * width + 1):
            mask[r0 - w * dr + j * pr, c0 - w * dc + j * pc] = True


class TwoTGrounder:
    """Point prompts on two 12 x 9 cm T outlines: stems toward +row and toward -col."""

    def __init__(self, rows=60, cols=80):
        self.first = np.zeros((rows, cols), dtype=bool)
        _paint_t(self.first, (12, 20), (1, 0))
        self.second = np.zeros((rows, cols), dtype=bool)
        _paint_t(self.second, (30, 70), (0, -1))

    def segment_point(self, rgb, point_rc):
        row, col = point_rc
        mask = self.first if self.first[row, col] else self.second
        if not mask[row, col]:
            mask = np.zeros_like(self.first)
        return MaskProposal(mask=mask.copy(), confidence=1.0, label="point")


class BarOfTGrounder:
    """SAM2 prefers one bar of a T; its whole is a slightly larger candidate."""

    def __init__(self, extra=None):
        self.whole = np.zeros((60, 80), dtype=bool)
        _paint_t(self.whole, (12, 20), (1, 0))
        self.bar = np.zeros_like(self.whole)
        _paint_t(self.bar, (12, 20), (1, 0), stem_len=0)
        self.extra = extra

    def segment_point(self, rgb, point_rc):
        return MaskProposal(mask=self.bar.copy(), confidence=1.0, label="point")

    def segment_point_candidates(self, rgb, point_rc):
        items = [self.bar, self.whole] if self.extra is None else [self.bar, self.extra]
        return [MaskProposal(mask=m.copy(), confidence=0.7, label="point-candidate") for m in items]


def _t_observation(grounder, mask):
    observation = _large_observation(rows=60, cols=80)
    observation.depth["head"][mask] = 1040.0
    return observation


def test_a_part_mask_without_a_heading_gives_way_to_the_whole_object():
    grounder = BarOfTGrounder()
    observation = _t_observation(grounder, grounder.whole)
    bar_only = ground_target(observation, SemanticTarget("", point=(12, 20)), _FixedBar(grounder))
    assert bar_only.heading_rad is None
    grounded = ground_target(observation, SemanticTarget("", point=(12, 20)), grounder)
    assert grounded.heading_rad is not None
    assert grounded.mask_area_px == int(grounder.whole.sum())


def test_a_much_larger_candidate_is_not_taken_for_the_whole_object():
    big = np.zeros((60, 80), dtype=bool)
    big[2:40, 5:60] = True  # a mat around the bar: many times its area
    grounder = BarOfTGrounder(extra=big)
    observation = _t_observation(grounder, grounder.bar)
    grounded = ground_target(observation, SemanticTarget("", point=(12, 20)), grounder)
    assert grounded.heading_rad is None
    assert grounded.mask_area_px == int(grounder.bar.sum())


class _FixedBar:
    def __init__(self, grounder):
        self.grounder = grounder

    def segment_point(self, rgb, point_rc):
        return self.grounder.segment_point(rgb, point_rc)


class RotatingMachine(runtime_fixtures.FakeSkillMachine):
    rotations: list = []

    def start(self, request, target, observation):
        if request.skill is SkillName.GRASP:
            self._track = TargetTrackFactory.lifted(target, ArmName.LEFT)
        if request.skill is SkillName.ROTATE:
            RotatingMachine.rotations.append(dict(request.parameters))
        return super().start(request, target, observation)

    @property
    def active_track(self):
        return getattr(self, "_track", None)

    def advance(self, observation):
        self.advanced += 1
        skill = self.request.skill
        if skill is SkillName.ROTATE:
            effects = {"rotated": True, **{k: v for k, v in self.request.parameters.items() if k in ("yaw_delta_rad", "heading_rad")}}
            return SkillResult(SkillStatus.SUCCEEDED, skill, ArmName.LEFT, effects)
        effects = {"object_attached": True} if skill is SkillName.GRASP else {}
        return SkillResult(SkillStatus.SUCCEEDED, skill, ArmName.LEFT, effects)


def test_rotate_matches_the_object_under_the_point_and_then_the_vacated_origin():
    grounder = TwoTGrounder()
    RotatingMachine.rotations = []
    model = runtime_fixtures.SequenceModel(
        [
            '{"skill":"grasp","point":[18,20]}',  # the first T, stem toward +row
            '{"skill":"rotate","point":[30,65]}',  # like the second T, stem toward -col
            '{"skill":"rotate","point":[16,20]}',  # like the first T lay where it was picked up
            '{"skill":"rotate","degrees":45}',
            '{"skill":"done"}',
        ]
    )
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: RotatingMachine(), grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        for step in range(30):
            observation = _large_observation(rows=60, cols=80)
            observation.depth["head"][grounder.first | grounder.second] = 1040.0  # 4 cm tall, +z up
            runtime.update_obs(observation)
            while runtime.get_action() is not None:
                pass
            if runtime.terminal:
                break
        assert runtime.summary["failure_class"] == "none"
        decisions = Path(directory) / "observe_and_pickup" / "15" / "decisions"
        current = json.loads((decisions / "0001" / "rotate.json").read_text())
        origin = json.loads((decisions / "0002" / "rotate.json").read_text())
        turn = json.loads((decisions / "0003" / "rotate.json").read_text())
        state = json.loads((Path(directory) / "observe_and_pickup" / "15" / "runtime_state.json").read_text())
    assert current["reference"] == "current"
    assert abs(abs(current["yaw_delta_rad"]) - np.pi / 2) < np.deg2rad(8.0)
    assert origin["reference"] == "origin" and origin["origin"]["decision"] == 0
    assert origin["yaw_delta_rad"] == pytest.approx(-current["yaw_delta_rad"], abs=1e-6)
    assert turn["reference"] == "degrees" and turn["yaw_delta_rad"] == pytest.approx(np.pi / 4)
    assert [round(r["yaw_delta_rad"], 6) for r in RotatingMachine.rotations] == [
        round(current["yaw_delta_rad"], 6), round(origin["yaw_delta_rad"], 6), round(np.pi / 4, 6)
    ]
    assert len(state["origins"]) == 1 and state["origins"][0]["heading_rad"] is not None


def test_rotate_without_a_held_object_is_a_planning_failure():
    model = runtime_fixtures.SequenceModel(['{"skill":"rotate","degrees":90}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: RotatingMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "planning"
        assert runtime.summary["termination_reason"] == "planning:INVALID_REQUEST"


@pytest.mark.parametrize("reach_m, outcome", [(10.0, "none"), (0.001, "planning")])
def test_targets_beyond_the_arm_reach_end_the_episode_as_planning_failures(reach_m, outcome):
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: RotatingMachine(), arm_reach_m=reach_m)
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == outcome
        if outcome == "planning":
            assert runtime.summary["termination_reason"] == "planning:UNREACHABLE_TARGET"
            failed = json.loads((Path(directory) / "observe_and_pickup" / "15" / "events" / "0000_failed.json").read_text())
            assert failed["failure_code"] == "UNREACHABLE_TARGET"


def test_a_destination_beyond_reach_fails_before_execution():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    ReleasedPlaceMachine.log = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,7]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: ReleasedPlaceMachine(), grounder=PointGrounder(box=(2, 6, 3, 9)),
            destination_grounder=grounder, arm_reach_m=10.0,
        )
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._arm_rest_positions = {ArmName.LEFT: np.array([5.0, 5.0, 1.0]), ArmName.RIGHT: np.array([5.0, 5.0, 1.0])}
        runtime.arm_reach_m = 0.5
        _drain(runtime)
        assert runtime.summary["termination_reason"] == "planning:UNREACHABLE_TARGET"
        assert runtime.summary["execution_retries_used"] == 0


def test_grasping_a_flat_patch_is_a_planning_failure():
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: RotatingMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        for step in range(5):
            observation = runtime_fixtures.observation(step)
            observation.depth["head"][:] = 1000.0  # a shadow: same depth as the table
            runtime.update_obs(observation)
            while runtime.get_action() is not None:
                pass
            if runtime.terminal:
                break
        assert runtime.summary["termination_reason"] == "planning:POINT_OFF_OBJECT"


class PregraspStallMachine(runtime_fixtures.FakeSkillMachine):
    """The first grasp never reaches its pre-grasp pose; later ones succeed."""

    arms: list = []
    stalls = 1

    def start(self, request, target, observation):
        PregraspStallMachine.arms.append(request.arm)
        return super().start(request, target, observation)

    def advance(self, observation):
        self.advanced += 1
        if self.request.skill is SkillName.GRASP and PregraspStallMachine.stalls > 0:
            PregraspStallMachine.stalls -= 1
            return SkillResult(
                SkillStatus.FAILED, self.request.skill, self.request.arm, {},
                failure_code=FailureCode.EXECUTION_TIMEOUT,
                message="pregrasp did not converge within the replan limit",
            )
        effects = {"object_attached": True} if self.request.skill is SkillName.GRASP else {}
        return SkillResult(SkillStatus.SUCCEEDED, self.request.skill, self.request.arm, effects)


def test_a_grasp_whose_arm_never_reaches_the_pregrasp_retries_with_the_other_arm():
    PregraspStallMachine.arms = []
    PregraspStallMachine.stalls = 1
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: PregraspStallMachine())
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.summary["execution_retries_used"] == 1
        choice = json.loads((Path(directory) / "observe_and_pickup" / "13" / "decisions" / "0000" / "arm_choice.json").read_text())
    assert PregraspStallMachine.arms[:2] == [ArmName.RIGHT, ArmName.LEFT]
    assert choice["arm"] == "left" and choice["avoided"] == ["right"]


def test_a_pregrasp_that_never_converges_retreats_before_failing():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([machine_fixtures.target()]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    start = np.asarray(obs.state["right"]["ee_pose"][:3], dtype=float).copy()
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))),
        machine_fixtures.track(machine_fixtures.target()),
        obs,
    )
    phases = []
    for _ in range(60):
        if isinstance(output, SkillResult):
            break
        phases.append(output.phase)
        if output.phase != "pre_grasp":  # the arm is stuck during pre_grasp, free afterwards
            obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.FAILED
    assert output.failure_code is FailureCode.EXECUTION_TIMEOUT and "pregrasp" in output.message
    assert "grasp_failure_retreat" in phases and phases[-1] == "grasp_failure_retreat"
    assert np.allclose(obs.state["right"]["ee_pose"][:3], start, atol=1e-6)


class HandoffMachine(runtime_fixtures.FakeSkillMachine):
    calls: list = []

    def start(self, request, target, observation):
        HandoffMachine.calls.append((request.skill, request.arm, dict(request.parameters)))
        if request.skill is SkillName.GRASP:
            self._track = TargetTrackFactory.lifted(target, request.arm)
        return super().start(request, target, observation)

    @property
    def active_track(self):
        return getattr(self, "_track", None)

    def advance(self, observation):
        self.advanced += 1
        skill = self.request.skill
        effects = {"object_attached": True} if skill is SkillName.GRASP else {"object_placed": True}
        return SkillResult(SkillStatus.SUCCEEDED, skill, self.request.arm, effects)


def test_a_grasp_no_arm_can_carry_to_its_next_point_is_handed_over_in_the_middle():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 1, 6)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        # the object (box centre, col 3) lifts to x=-0.02, next_point (3,9) to x=+0.04 (identity camera);
        # bases at x=-0.2 and x=+0.2 reach 0.21 m: left reaches the object only, right the next_point
        # only, both reach the middle at x=0, where the set-down pixel (col 5) is still inside the box
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.summary["model_calls"] == 2 and runtime.summary["execution_retries_used"] == 0
        handoff = json.loads((Path(directory) / "observe_and_pickup" / "13" / "decisions" / "0000" / "handoff.json").read_text())
        events = sorted(p.name for p in (Path(directory) / "observe_and_pickup" / "13" / "events").glob("*.json"))
    skills = [(skill, arm) for skill, arm, _ in HandoffMachine.calls]
    assert skills == [(SkillName.GRASP, ArmName.LEFT), (SkillName.PLACE, ArmName.LEFT), (SkillName.GRASP, ArmName.RIGHT), (SkillName.DONE, ArmName.AUTO)]
    assert HandoffMachine.calls[1][2]["handoff_anchor_xy_m"] == pytest.approx([0.0, -0.01], abs=0.01)
    assert grounder.last_margin == pytest.approx(0.06)  # a gripper's width clear of neighbours
    assert handoff["first_arm"] == "left" and handoff["second_arm"] == "right"
    assert grounder.calls == [("region", pytest.approx([0.0, -0.01], abs=0.01))]
    assert events == []  # the hand-over wrote nothing into memory; done writes no event either
    assert runtime.held_objects.get(ArmName.RIGHT) is not None and runtime.held_objects.get(ArmName.LEFT) is None
    origins = runtime._origins
    assert [o["internal"] for o in origins] == [False, True]  # the set-down spot is not a place the object came from
    assert runtime._origin_at(np.asarray(origins[1]["position_m"][:2])) is None or runtime._origin_at(np.asarray(origins[1]["position_m"][:2]))["decision"] == origins[0]["decision"]


def test_placing_where_a_grasped_object_lay_restores_that_origin_exactly():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 3, 7)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        origin = json.loads((Path(directory) / "observe_and_pickup" / "15" / "runtime_state.json").read_text())["origins"][0]
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    assert saved["role"] == "region" and saved["diagnostics"]["origin_restored"] == 0
    assert saved["diagnostics"]["origin_matched"] == 0
    assert saved["center_m"][:2] == pytest.approx(origin["position_m"][:2], abs=1e-6)
    assert saved["diagnostics"]["estimator_center_m"][:2] == pytest.approx([0.02, -0.01])
    assert grounder.calls[-1][1] == pytest.approx(origin["position_m"][:2], abs=1e-3)  # the estimator was anchored at the origin (fake rounds to mm)


def test_coordinate_grid_is_drawn_on_the_prompt_image_only():
    from robomem.policy.skill_policy import draw_coordinate_grid

    image = np.full((120, 160, 3), 200, dtype=np.uint8)
    gridded = draw_coordinate_grid(image)
    assert gridded.shape == image.shape and gridded.dtype == np.uint8
    assert not np.array_equal(gridded, image)
    assert np.array_equal(image, np.full((120, 160, 3), 200, dtype=np.uint8))  # input untouched
    assert np.any(gridded[:, 40] != 200) and np.any(gridded[80, :] != 200)  # lines at multiples of 40
    assert "grid lines" in POINT_SYSTEM_PROMPT


def test_free_space_legs_go_to_their_goal_in_one_command():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, free_space_single_command=True),
        machine_fixtures.Tracker([machine_fixtures.target()]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.observation()
    track = machine_fixtures.track(machine_fixtures.target())
    output = machine.start(
        SkillRequest(skill=SkillName.GRASP, target=SemanticTarget("", point=(20, 30))), track, obs
    )
    assert isinstance(output, ActionChunk) and output.phase == "pre_grasp"
    goal = machine._active_track.pregrasp_position_m
    last = output.steps[-1].commands[machine.arm].pose.position_m
    assert np.allclose(last, goal)  # the whole leg in one chunk, not a 5 cm hop
    assert float(np.linalg.norm(np.asarray(obs.state[machine.arm.value]["ee_pose"][:3]) - goal)) > machine.max_cartesian_step_m


def test_free_regions_keep_clear_of_the_arm_rest_positions():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.3, -0.3, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.3, -0.3, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
    assert grounder.last_kwargs["avoid_radius_m"] == pytest.approx(0.12)
    assert sorted(grounder.last_kwargs["avoid_xy_m"]) == [[-0.3, -0.3], [0.3, -0.3]]
    assert "hidden behind that arm" in POINT_SYSTEM_PROMPT


class OneStepMotion(machine_fixtures.Motion):
    """A planner that returns a single step to the goal, like the RMBench backend."""

    def plan_pose(self, arm, target_pose, current_state):
        chunk = super().plan_pose(arm, target_pose, current_state)
        return replace(chunk, steps=chunk.steps[-1:])


def test_place_retreat_lifts_clear_of_the_object_before_moving_sideways():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    final_object = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m.copy(),
        top_surface=destination.center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(OneStepMotion(), machine_fixtures.Gripper(), close_settle_steps=1, pregrasp_clearance_m=0.10),
        machine_fixtures.Tracker([final_object]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    rest = np.array([0.3, -0.2, 0.3])
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), destination, retreat_position_m=rest),
        obs,
    )
    phases, release_z, transit_start_z = [], None, None
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        phases.append(output.phase)
        if output.phase == "open_settle" and release_z is None:
            release_z = float(obs.state["right"]["ee_pose"][2])
        if output.phase == "retreat_transit" and transit_start_z is None:
            transit_start_z = float(obs.state["right"]["ee_pose"][2])
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED
    assert phases.count("retreat_lift") >= 2  # 5 cm per bounded step, 10 cm of clearance
    assert transit_start_z is not None and release_z is not None
    assert transit_start_z >= release_z + 0.10 - 0.02


def test_trial_end_writes_a_final_check_of_every_recorded_origin():
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        runtime.trial_end(False)
        check = json.loads((Path(directory) / "observe_and_pickup" / "15" / "final_check.json").read_text())
    assert len(check) == 1 and check[0]["decision"] == 0
    assert check[0]["pixel"] is not None and "found_center_m" in check[0]
    assert check[0]["position_offset_m"] < 0.02


def test_a_destination_pixel_covered_by_an_arm_is_traced_down_to_the_table():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.04, -0.01, 1.04], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.02, -0.03], [0.06, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        for step in range(6):
            observation = _point_observation(runtime, step)
            observation.depth["head"][3, 9] = 1300.0  # something 26 cm above the table covers the pointed pixel
            runtime.update_obs(observation)
            while runtime.get_action() is not None:
                pass
            if runtime.terminal:
                break
        assert runtime.summary["failure_class"] == "none"
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    assert saved["diagnostics"]["occluded_pixel"] == [3, 9]
    assert grounder.calls == [("region", pytest.approx([0.04, -0.01], abs=0.003))]  # traced along the ray to the table, not the occluder


def test_top_face_centroid_ignores_the_far_side_noise_bias():
    from robomem.perception.rgbd import estimate_geometry

    rng = np.random.default_rng(3)
    n = 600
    xy = np.c_[rng.uniform(-0.02, 0.02, n), rng.uniform(-0.02, 0.02, n)]
    # a block top at z=0.78 whose depth noise grows toward +y (farther from the camera)
    z = 0.78 + rng.normal(0.0, 0.001, n) * (1.0 + 40.0 * (xy[:, 1] + 0.02))
    sides = np.c_[rng.uniform(-0.02, 0.02, 100), np.full(100, -0.02), rng.uniform(0.745, 0.78, 100)]
    geometry = estimate_geometry(np.r_[np.c_[xy, z], sides])
    assert abs(geometry.centroid[1]) < 0.004  # the band keeps the whole face; a top-quartile mean leaned +y
    assert geometry.top_surface[2] == pytest.approx(0.78, abs=0.003)


class SidewaysPatchDestinationGrounder(TableOnlyDestinationGrounder):
    def ground(self, observation, target, role, footprint):
        self.calls.append(("ground", role.value))
        raise GroundingError(FailureCode.DESTINATION_NOT_FOUND, "visible destination geometry is not an upward supporting surface")


def test_a_table_level_patch_with_a_sideways_normal_is_still_a_free_region():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.04, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.02, -0.03], [0.06, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = SidewaysPatchDestinationGrounder(region)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._support_z_m = 1.0  # the table, as learnt from an earlier free region
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
    assert [c[0] for c in grounder.calls] == ["ground", "region"]


def test_handoff_regrasp_uses_the_observed_set_down_position_and_the_depth_image():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class ObservingHandoffMachine(HandoffMachine):
        def advance(self, observation):
            result = super().advance(observation)
            if result.skill is SkillName.PLACE:
                # the block was actually seen 1 cm right of the planned spot, at table level
                return SkillResult(result.status, result.skill, result.arm, {**result.observed_effects, "observed_object_center_m": [0.01, -0.01, 1.0]})
            return result

    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: ObservingHandoffMachine(), grounder=PointGrounder(box=(2, 6, 1, 8)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime._handoff_world_m.tolist() == [0.01, -0.01, 1.0]
    regrasp = [c for c in HandoffMachine.calls if c[0] is SkillName.GRASP and c[1] is ArmName.RIGHT]
    assert len(regrasp) == 1


def test_pixel_on_object_near_searches_the_depth_image():
    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        observation = runtime_fixtures.observation(0)
        observation.depth["head"][:] = 1000.0
        observation.depth["head"][4:6, 6:9] = 1040.0  # a block right of the pointed pixel
        runtime.update_obs(observation)
        runtime._support_z_m = 1.0
        assert runtime._pixel_on_object_near((4, 7)) == (4, 7)  # already on it
        assert runtime._pixel_on_object_near((4, 2)) == (4, 6)  # nearest pixel that rises above the table
        assert runtime._pixel_on_object_near((0, 0), radius_px=2) is None


def test_a_failed_handoff_step_is_retried_without_repeating_the_models_grasp():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class FlakyRegraspMachine(HandoffMachine):
        failures = 1

        def advance(self, observation):
            if self.request.skill is SkillName.GRASP and self.request.parameters.get("handoff_regrasp") and FlakyRegraspMachine.failures > 0:
                FlakyRegraspMachine.failures -= 1
                return SkillResult(SkillStatus.FAILED, self.request.skill, self.request.arm, {}, failure_code=FailureCode.EXECUTION_TIMEOUT, message="grasp approach did not converge")
            return super().advance(observation)

    HandoffMachine.calls = []
    FlakyRegraspMachine.failures = 1
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: FlakyRegraspMachine(), grounder=PointGrounder(box=(2, 6, 1, 6)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.summary["model_calls"] == 2 and runtime.summary["execution_retries_used"] == 1
    skills = [(c[0], c[1]) for c in HandoffMachine.calls]
    assert skills == [
        (SkillName.GRASP, ArmName.LEFT), (SkillName.PLACE, ArmName.LEFT),
        (SkillName.GRASP, ArmName.RIGHT), (SkillName.GRASP, ArmName.RIGHT),  # the regrasp alone is retried
        (SkillName.DONE, ArmName.AUTO),
    ]


def test_an_unseen_handoff_set_down_is_followed_by_the_regrasp_not_another_set_down():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class UnseenSetDownMachine(HandoffMachine):
        failures = 1

        def advance(self, observation):
            if self.request.skill is SkillName.PLACE and self.request.parameters.get("handoff_anchor_xy_m") and UnseenSetDownMachine.failures > 0:
                UnseenSetDownMachine.failures -= 1
                return SkillResult(
                    SkillStatus.FAILED, self.request.skill, self.request.arm,
                    {"object_placed": False, "place_contained": False, "released_from_tcp": True},
                    failure_code=FailureCode.PLACE_NOT_CONTAINED, message="placed object is not visible in public observations",
                )
            return super().advance(observation)

    HandoffMachine.calls = []
    UnseenSetDownMachine.failures = 1
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: UnseenSetDownMachine(), grounder=PointGrounder(box=(2, 6, 1, 6)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
    skills = [(c[0], c[1]) for c in HandoffMachine.calls]
    assert skills == [
        (SkillName.GRASP, ArmName.LEFT), (SkillName.PLACE, ArmName.LEFT),
        (SkillName.GRASP, ArmName.RIGHT),  # the open gripper is not sent to set down again
        (SkillName.DONE, ArmName.AUTO),
    ]


def test_a_place_on_a_large_surface_goes_where_the_planner_pointed():
    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    strip = runtime_fixtures.GroundedDestination(
        role="surface", center_m=[0.0, -0.18, 0.74], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.10, 0.26], footprint_bounds_xy_m=[[-0.02, -0.20], [0.02, -0.16]],
        support_bounds_xy_m=[[-0.05, -0.31], [0.05, -0.05]], source_camera="head", uncertainty_m=0.003,
        diagnostics={"vertical_extent_m": 0.04},
    )
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        request = SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(3, 4)))
        runtime._world_for_pixel = lambda pixel: np.array([0.01, -0.10, 0.74])
        moved = runtime._pointed_spot_on_surface(request, strip, np.array([0.04, 0.04]))
        assert np.allclose(moved.center_m[:2], [0.01, -0.10])
        assert np.allclose(moved.footprint_bounds_xy_m, [[-0.01, -0.12], [0.03, -0.08]])
        # a pointed spot past the surface's edge is pulled in by half the footprint
        runtime._world_for_pixel = lambda pixel: np.array([0.01, -0.02, 0.74])
        edge = runtime._pointed_spot_on_surface(request, strip, np.array([0.04, 0.04]))
        assert np.allclose(edge.center_m[:2], [0.01, -0.07])
        # a merged segment's bounds say nothing about the pointed spot: no clamping
        free = runtime._pointed_spot_on_surface(request, strip, np.array([0.04, 0.04]), clamp=False)
        assert np.allclose(free.center_m[:2], [0.01, -0.02])
        # a spot where an object stood before it was picked up restores that origin
        runtime._origins = [{"decision": 2, "position_m": [0.024, -0.102, 0.76], "extents_m": [0.04, 0.04, 0.04]}]
        runtime._world_for_pixel = lambda pixel: np.array([0.01, -0.10, 0.74])
        restored = runtime._pointed_spot_on_surface(request, strip, np.array([0.04, 0.04]))
        assert np.allclose(restored.center_m[:2], [0.024, -0.102])
        assert restored.diagnostics["origin_restored"] == 2


def test_a_pointed_free_region_is_searched_within_the_holding_arms_reach():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )

    class RecordingFreeRegions:
        calls = []

        def estimate(self, observation, hint, footprint, margin, **kwargs):
            RecordingFreeRegions.calls.append(kwargs)
            return replace(region, diagnostics={})

    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), arm_reach_m=0.42, destination_grounder=TableOnlyDestinationGrounder(region))
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._arm_rest_positions = {ArmName.LEFT: np.array([-0.3, -0.31, 1.0]), ArmName.RIGHT: np.array([0.3, -0.31, 1.0])}
        runtime._placing_arm = ArmName.LEFT
        runtime._region_at_anchor(np.array([-0.04, -0.22]), np.array([0.07, 0.12]), RecordingFreeRegions())
    assert RecordingFreeRegions.calls[-1]["reach_xy_m"] == [[-0.3, -0.31]]
    assert RecordingFreeRegions.calls[-1]["reach_radius_m"] == 0.42


def test_origin_lookup_takes_the_nearest_origin_within_a_capped_footprint():
    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine())
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._origins = [
            {"decision": 0, "position_m": [0.0, 0.0, 0.78], "extents_m": [0.07, 0.125, 0.04], "heading_rad": 0.1},
            {"decision": 2, "position_m": [0.09, 0.0, 0.78], "extents_m": [0.10, 0.10, 0.04], "heading_rad": 0.2},
            {"decision": 3, "position_m": [0.045, 0.0, 0.78], "extents_m": [0.10, 0.10, 0.04], "heading_rad": 0.3, "internal": True},
        ]
        assert runtime._origin_at(np.array([0.085, 0.0]))["decision"] == 2  # nearest, not most recent
        assert runtime._origin_at(np.array([0.07, 0.0]))["decision"] == 2  # 2 cm from origin 2, 7 cm from origin 0
        assert runtime._origin_at(np.array([0.055, 0.0]))["decision"] == 2  # the internal origin 1 cm away is ignored; origin 2 is 3.5 cm away
        assert runtime._origin_at(np.array([0.0, 0.07])) is None  # 7 cm away: beyond the 3 cm cap plus 2 cm margin


def test_a_place_far_from_its_destination_travels_like_a_transport_first():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    far_destination = replace(destination, center_m=destination.center_m + np.array([0.25, 0.0, 0.0]),
                              footprint_bounds_xy_m=destination.footprint_bounds_xy_m + np.array([0.25, 0.0]),
                              support_bounds_xy_m=np.array([[-1.0, -1.0], [1.0, 1.0]]))
    final_object = replace(
        machine_fixtures.target(),
        world_centroid=far_destination.center_m.copy(),
        top_surface=far_destination.center_m + np.array([0.0, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1),
        machine_fixtures.Tracker([final_object]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), far_destination),
        obs,
    )
    phases = []
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        phases.append(output.phase)
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED
    collapsed = [phase for i, phase in enumerate(phases) if i == 0 or phase != phases[i - 1]]
    assert collapsed[0] in ("safe_lift", "transit") and "transit" in collapsed
    assert collapsed.index("pre_place") > collapsed.index("transit")
    assert collapsed[-3:] == ["descend", "open_settle", "retreat"]


def test_a_handoff_regrasp_that_misses_the_object_is_an_execution_failure():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class OffObjectRegraspMachine(HandoffMachine):
        failures = 1

        def advance(self, observation):
            if self.request.skill is SkillName.GRASP and self.request.parameters.get("handoff_regrasp") and OffObjectRegraspMachine.failures > 0:
                OffObjectRegraspMachine.failures -= 1
                return SkillResult(SkillStatus.FAILED, self.request.skill, self.request.arm, {}, failure_code=FailureCode.POINT_OFF_OBJECT, message="segment is a flat support surface")
            return super().advance(observation)

    HandoffMachine.calls = []
    OffObjectRegraspMachine.failures = 1
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: OffObjectRegraspMachine(), grounder=PointGrounder(box=(2, 6, 1, 6)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.summary["execution_retries_used"] == 1  # a planning-class code on a harness step still retries


def test_a_grasp_retry_follows_the_object_where_it_was_last_seen():
    class SlipOnceMachine(HandoffMachine):
        failures = 1

        def advance(self, observation):
            if self.request.skill is SkillName.GRASP and SlipOnceMachine.failures > 0:
                SlipOnceMachine.failures -= 1
                return SkillResult(SkillStatus.FAILED, self.request.skill, ArmName.LEFT, {}, failure_code=FailureCode.OBJECT_SLIPPED, message="the target remained at its pre-lift position")
            return super().advance(observation)

    HandoffMachine.calls = []
    SlipOnceMachine.failures = 1
    grounder = PointGrounder(box=(2, 6, 3, 6))
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,3]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: SlipOnceMachine(), grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._support_z_m = 1.0
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none" and runtime.summary["execution_retries_used"] == 1
        retry = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0000" / "attempt_01.json").read_text())
    grasps = [c for c in HandoffMachine.calls if c[0] is SkillName.GRASP]
    assert len(grasps) == 2
    # the retry re-pointed at the object's last seen centre (the box centre), not the planner's edge pixel
    assert grasps[1][2].get("retry_point_from") == [3, 3]
    assert retry["failure_code"] == "OBJECT_SLIPPED"


class TwoBoxGrounder:
    """A 4x4 block (the handed-over one) and a 7x7 neighbour, by point."""

    def __init__(self, rows=60, cols=80):
        self.small = np.zeros((rows, cols), dtype=bool)
        self.small[18:22, 44:48] = True
        self.big = np.zeros((rows, cols), dtype=bool)
        self.big[26:33, 30:37] = True

    def segment_point(self, rgb, point_rc):
        row, col = point_rc
        mask = self.small if self.small[row, col] else (self.big if self.big[row, col] else np.zeros_like(self.small))
        return MaskProposal(mask=mask.copy(), confidence=1.0, label="point")


def test_handoff_regrasp_rejects_a_neighbour_of_another_size():
    model = runtime_fixtures.SequenceModel(['{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        grounder = TwoBoxGrounder()
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        observation = _large_observation(rows=60, cols=80)
        observation.depth["head"][grounder.small | grounder.big] = 1040.0
        runtime.update_obs(observation)
        runtime._support_z_m = 1.0
        reference = ground_target(observation, SemanticTarget("", point=(20, 46)), grounder)
        runtime._handoff_object = reference
        # the projection lands between the two, nearer the big neighbour
        nearest = runtime._pixel_on_object_near((27, 38), radius_px=24)
        assert grounder.big[nearest[0], nearest[1]]
        located = runtime._locate_handoff_object((27, 38))
        assert grounder.small[located[0], located[1]]  # the matching block, not the nearer bigger one
        runtime._handoff_object = None
        assert grounder.big[runtime._locate_handoff_object((27, 38))[0], runtime._locate_handoff_object((27, 38))[1]]  # without a reference the nearest wins


def test_a_destination_grounded_on_an_arm_is_traced_down_to_the_table():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.04, -0.01, 1.04], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.02, -0.03], [0.06, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    arm = replace(region, role="surface", center_m=np.array([0.1, -0.3, 1.5]), diagnostics={"vertical_extent_m": 0.2, "mask_bbox_xyxy": [0, 0, 9, 7]})
    grounder = FlatPatchDestinationGrounder(region, arm)
    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: HandoffMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._support_z_m = 1.04
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    assert saved["diagnostics"]["occluded_pixel"] == [3, 9] and saved["role"] == "region"
    assert grounder.calls[-1] == ("region", pytest.approx([0.04, -0.01], abs=0.003))


@pytest.mark.parametrize("tolerance, status", [(None, SkillStatus.SUCCEEDED), (0.02, SkillStatus.FAILED)])
def test_a_place_seen_off_centre_fails_as_uncontained_when_a_tolerance_is_set(tolerance, status):
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    landed = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m + np.array([0.03, 0.0, 0.0]),
        top_surface=destination.center_m + np.array([0.03, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=tolerance),
        machine_fixtures.Tracker([landed]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), destination),
        obs,
    )
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is status
    assert output.observed_effects["place_error_m"] == pytest.approx(0.03, abs=1e-6)
    if status is SkillStatus.FAILED:
        assert output.failure_code is FailureCode.PLACE_NOT_CONTAINED
        assert output.observed_effects["released_from_tcp"] is True  # so the harness regrasps and places again


def test_a_released_handoff_set_down_resumes_with_the_regrasp_only():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.03], [0.02, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class OffCentreSetDownMachine(HandoffMachine):
        failures = 1

        def advance(self, observation):
            if self.request.skill is SkillName.PLACE and self.request.parameters.get("handoff_anchor_xy_m") and OffCentreSetDownMachine.failures > 0:
                OffCentreSetDownMachine.failures -= 1
                return SkillResult(
                    SkillStatus.FAILED, self.request.skill, self.request.arm,
                    {"released_from_tcp": True, "observed_object_center_m": [0.02, -0.01, 1.0], "place_error_m": 0.021},
                    failure_code=FailureCode.PLACE_NOT_CONTAINED,
                )
            return super().advance(observation)

    HandoffMachine.calls = []
    OffCentreSetDownMachine.failures = 1
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,2],"next_point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(
            directory, model, lambda: OffCentreSetDownMachine(), grounder=PointGrounder(box=(2, 6, 1, 8)),
            destination_grounder=grounder, arm_reach_m=0.21,
        )
        runtime.prepare_case("observe_and_pickup", "13")
        observation = _point_observation(runtime, 0)
        observation.state["left"]["tcp_pose"] = np.r_[[-0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        observation.state["right"]["tcp_pose"] = np.r_[[0.2, 0.0, 0.3], runtime_fixtures.IDENTITY]
        runtime.update_obs(observation)
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime._handoff_world_m.tolist() == [0.02, -0.01, 1.0]
    skills = [(c[0], c[1]) for c in HandoffMachine.calls]
    assert skills == [
        (SkillName.GRASP, ArmName.LEFT), (SkillName.PLACE, ArmName.LEFT),
        (SkillName.GRASP, ArmName.RIGHT),  # no second set-down with an empty gripper
        (SkillName.DONE, ArmName.AUTO),
    ]


def test_a_handoff_set_down_is_not_judged_off_centre():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    landed = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m + np.array([0.03, 0.0, 0.0]),
        top_surface=destination.center_m + np.array([0.03, 0.0, 0.02]),
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=0.02),
        machine_fixtures.Tracker([landed]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50)), parameters={"handoff_anchor_xy_m": [0.0, 0.0]}),
        ManipulationTarget(machine_fixtures.held_track(), destination),
        obs,
    )
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED


def test_a_cover_over_an_object_must_sit_close_to_its_centre():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    over = replace(destination, role="region", diagnostics={**destination.diagnostics, "enclosing": True})
    held = machine_fixtures.held_track()

    def outcome(offset_m):
        landed = replace(
            machine_fixtures.target(),
            world_centroid=destination.center_m + np.array([offset_m, 0.0, 0.02]),
            top_surface=destination.center_m + np.array([offset_m, 0.0, 0.04]),
        )
        machine = ManipulationSkillMachine(
            FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=0.012),
            machine_fixtures.Tracker([landed]),
            precontact_refinement=False,
        )
        obs = machine_fixtures.held_observation()
        output = machine.start(
            SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
            ManipulationTarget(held, over),
            obs,
        )
        for _ in range(80):
            if isinstance(output, SkillResult):
                break
            obs = machine_fixtures.apply_chunk(obs, output)
            output = machine.advance(obs)
        return output

    assert outcome(0.010).status is SkillStatus.SUCCEEDED
    off = outcome(0.026)  # inside the loose 3 cm bound of a free patch, but on the edge of the object
    assert off.status is SkillStatus.FAILED
    assert off.observed_effects["placement_relation"] == "off_centre"


def test_a_centred_place_on_a_pointed_surface_spot_counts_whatever_the_segment_bounds():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    spot = replace(
        destination,
        role="surface",
        support_bounds_xy_m=np.vstack((destination.center_m[:2] - 0.025, destination.center_m[:2] + 0.025)),
        diagnostics={**destination.diagnostics, "pointed_spot_on_surface": True},
    )
    landed = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m + np.array([0.005, 0.0, 0.02]),
        top_surface=destination.center_m + np.array([0.005, 0.0, 0.04]),
        extents=np.array([0.07, 0.07, 0.04]),  # the outline overhangs the merged segment's bounds
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=0.012),
        machine_fixtures.Tracker([landed]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), spot),
        obs,
    )
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED, output
    assert output.observed_effects["placement_relation"] == "centred_on_pointed_spot"


def test_a_region_place_at_the_table_edge_counts_when_centred():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    destination = machine_fixtures.destination()
    edge = replace(
        destination,
        role="region",
        support_bounds_xy_m=np.vstack((destination.center_m[:2] - 0.02, destination.center_m[:2] + 0.02)),  # the visible table ends 2 cm out
    )
    landed = replace(
        machine_fixtures.target(),
        world_centroid=destination.center_m + np.array([0.005, 0.0, 0.0]),
        top_surface=destination.center_m + np.array([0.005, 0.0, 0.02]),
        extents=np.array([0.06, 0.06, 0.04]),  # the outline the camera sees is wider than the footprint
    )
    machine = ManipulationSkillMachine(
        FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=0.012),
        machine_fixtures.Tracker([landed]),
        precontact_refinement=False,
    )
    obs = machine_fixtures.held_observation()
    output = machine.start(
        SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50))),
        ManipulationTarget(machine_fixtures.held_track(), edge),
        obs,
    )
    for _ in range(80):
        if isinstance(output, SkillResult):
            break
        obs = machine_fixtures.apply_chunk(obs, output)
        output = machine.advance(obs)
    assert isinstance(output, SkillResult) and output.status is SkillStatus.SUCCEEDED
    assert output.observed_effects["placement_relation"] == "centred_in_region"


def test_place_centre_tolerance_is_strict_only_where_an_object_is_put_back():
    _, FrankaExecutionBackend, _, ManipulationSkillMachine = machine_fixtures.architecture_api()
    ManipulationTarget = machine_fixtures.manipulation_target_type()
    base = replace(machine_fixtures.destination(), role="region")
    restored = replace(base, diagnostics={**base.diagnostics, "origin_restored": 0})

    def run(destination, parameters=None, error=0.018):
        landed = replace(
            machine_fixtures.target(),
            world_centroid=destination.center_m + np.array([error, 0.0, 0.0]),
            top_surface=destination.center_m + np.array([error, 0.0, 0.02]),
        )
        machine = ManipulationSkillMachine(
            FrankaExecutionBackend(machine_fixtures.Motion(), machine_fixtures.Gripper(), close_settle_steps=1, place_center_tolerance_m=0.012),
            machine_fixtures.Tracker([landed]),
            precontact_refinement=False,
        )
        obs = machine_fixtures.held_observation()
        output = machine.start(
            SkillRequest(skill=SkillName.PLACE, target=SemanticTarget("", point=(50, 50)), parameters=parameters or {}),
            ManipulationTarget(machine_fixtures.held_track(), destination),
            obs,
        )
        for _ in range(80):
            if isinstance(output, SkillResult):
                return output
            obs = machine_fixtures.apply_chunk(obs, output)
            output = machine.advance(obs)
        raise AssertionError("no result")

    assert run(base).status is SkillStatus.SUCCEEDED  # a temporary spot: 1.8 cm is fine
    assert run(restored).status is SkillStatus.FAILED  # putting an object back: 1.8 cm is not
    matched = replace(base, diagnostics={**base.diagnostics, "origin_matched": 0})
    assert run(matched).status is SkillStatus.FAILED  # also when the origin needed no centre override
    assert run(restored, {"place_center_tolerance_m": 0.025}).status is SkillStatus.SUCCEEDED  # the last re-place stands


def test_the_last_allowed_replace_carries_a_loose_tolerance():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.02, -0.01, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[0.0, -0.03], [0.04, 0.01]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    grounder = TableOnlyDestinationGrounder(region)

    class AlwaysOffMachine(HandoffMachine):
        tolerances: list = []

        def advance(self, observation):
            if self.request.skill is SkillName.PLACE:
                AlwaysOffMachine.tolerances.append(self.request.parameters.get("place_center_tolerance_m"))
                if self.request.parameters.get("place_center_tolerance_m") is None:
                    return SkillResult(SkillStatus.FAILED, self.request.skill, ArmName.LEFT, {"released_from_tcp": True, "observed_object_center_m": [-0.01, -0.01, 1.0], "place_error_m": 0.015}, failure_code=FailureCode.PLACE_NOT_CONTAINED)  # seen back on the grounder's box, so the regrasp finds it
            return super().advance(observation)

    HandoffMachine.calls = []
    AlwaysOffMachine.tolerances = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: AlwaysOffMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        assert runtime.summary["execution_retries_used"] == 2
        assert runtime.summary["decisions_made"] == 3 and runtime.summary["model_calls"] == 3  # grasp, place, done
        assert "1 place" in runtime.history.read().text  # the loose re-place completed the model's own place
    assert AlwaysOffMachine.tolerances == [None, None, 0.025]


def test_origin_vacated_ignores_a_shadow_at_table_level_and_the_hovering_gripper():
    from robomem.integrations.rmbench_bootstrap import RGBDTargetTracker

    observation = _large_observation(rows=60, cols=80)  # a flat table at depth 1 m
    grounder = BoxPointGrounder(box=(20, 24, 30, 34))  # a 4x4 cm segment where the object was
    tracker = RGBDTargetTracker(grounder)
    origin = np.asarray(ground_target(observation, SemanticTarget("", point=(22, 32)), grounder).world_centroid)
    # the object was 4 cm tall when grasped; the segment now found there is flat (a shadow)
    assert tracker.origin_vacated(observation, SemanticTarget("", point=(22, 32)), reference_world_m=origin + np.array([0, 0, 0.02]), reference_extents_m=np.array([0.04, 0.04, 0.04])) is True
    # a segment standing as tall as the object did still counts as the object
    tall = _large_observation(rows=60, cols=80)
    tall.depth["head"][20:24, 30:34] = 1040.0
    found = ground_target(tall, SemanticTarget("", point=(22, 32)), grounder)
    assert tracker.origin_vacated(tall, SemanticTarget("", point=(22, 32)), reference_world_m=found.world_centroid, reference_extents_m=found.extents + np.array([0, 0, 0.04])) is False


class SmallBlockDestinationGrounder(TableOnlyDestinationGrounder):
    def __init__(self, region, part):
        super().__init__(region)
        self.part = part

    def ground(self, observation, target, role, footprint):
        self.calls.append(("ground", role.value))
        if role.value == "surface":
            raise GroundingError(FailureCode.DESTINATION_TOO_SMALL, "destination is smaller than the held object")
        return self.part


def test_a_lid_pointed_at_a_smaller_block_goes_over_it_onto_the_table():
    region = runtime_fixtures.GroundedDestination(
        role="region", center_m=[0.0, 0.0, 1.0], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.04, 0.04], footprint_bounds_xy_m=[[-0.02, -0.02], [0.02, 0.02]], support_bounds_xy_m=[[-0.5, -0.5], [0.5, 0.5]],
        source_camera="head", uncertainty_m=0.003,
    )
    block = runtime_fixtures.GroundedDestination(
        role="part", center_m=[0.04, -0.01, 1.02], normal=[0, 0, 1], tangent_axes=[[1, 0, 0], [0, 1, 0]],
        extents_m=[0.01, 0.01], footprint_bounds_xy_m=[[0.035, -0.015], [0.045, -0.005]], support_bounds_xy_m=[[0.035, -0.015], [0.045, -0.005]],
        source_camera="head", uncertainty_m=0.003, diagnostics={"vertical_extent_m": 0.01},
    )
    grounder = SmallBlockDestinationGrounder(region, block)

    class LidMachine(HandoffMachine):
        def start(self, request, target, observation):
            output = super().start(request, target, observation)
            if request.skill is SkillName.GRASP:  # a 12 x 12 x 10 cm lid
                self._track = replace(self._track, grounding=replace(self._track.grounding, extents=np.array([0.12, 0.12, 0.10])))
            return output

    HandoffMachine.calls = []
    model = runtime_fixtures.SequenceModel(['{"skill":"grasp","point":[3,4]}', '{"skill":"place","point":[3,9]}', '{"skill":"done"}'])
    with tempfile.TemporaryDirectory() as directory:
        runtime = _point_runtime(directory, model, lambda: LidMachine(), grounder=PointGrounder(box=(2, 6, 3, 6)), destination_grounder=grounder)
        runtime.prepare_case("observe_and_pickup", "15")
        runtime._support_z_m = 1.0
        _drain(runtime)
        assert runtime.summary["failure_class"] == "none"
        saved = json.loads((Path(directory) / "observe_and_pickup" / "15" / "decisions" / "0001" / "destination.json").read_text())
    assert saved["role"] == "region" and saved["diagnostics"]["enclosing"] is True
    assert saved["center_m"] == pytest.approx([0.04, -0.01, 1.0])  # the block's xy, on the table


def test_a_square_handle_is_gripped_across_its_faces_not_its_corners():
    from robomem.perception.grounding import _planar_axes

    rng = np.random.default_rng(0)
    square = rng.uniform(-0.021, 0.021, size=(400, 2))
    for degrees in (0.0, 7.0, 20.0, 33.0):
        a = np.deg2rad(degrees)
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        xy = square @ rotation.T
        axes = _planar_axes(np.c_[xy, np.full(len(xy), 0.84)])
        yaw = np.rad2deg(np.arctan2(axes[0, 1], axes[0, 0])) % 90.0
        assert min(abs(yaw - degrees), 90.0 - abs(yaw - degrees)) < 2.0
