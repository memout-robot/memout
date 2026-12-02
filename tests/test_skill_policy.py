"""Benchmark-independent semantic skill-policy request tests."""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.cache import DiskCache  # noqa: E402
from robomem.core.model import Model, ModelResponse  # noqa: E402
from robomem.core.skill import (  # noqa: E402
    ArmName,
    FailureCode,
    SkillName,
    SkillResult,
    SkillStatus,
)
from robomem.core.types import MemoryPayload, Observation  # noqa: E402
from robomem.policy.rmbench_prompt_notes import note_for_task  # noqa: E402
from robomem.policy.skill_policy import (  # noqa: E402
    decide_skill,
    parse_skill_response,
    render_skill_messages,
)


CAPABILITIES = {
    "grasp": {"target": "required", "parameters": {"approach": ["top", "side"]}},
    "observe": {"target": "optional"},
    "done": {"target": "forbidden"},
}


def observation() -> Observation:
    return Observation(
        t=3,
        episode_id="episode-7",
        lang="pick up the block that was shown before the wall appeared",
        views={
            "head": np.full((8, 10, 3), [10, 20, 30], dtype=np.uint8),
            "left_wrist": np.full((8, 10, 3), [40, 50, 60], dtype=np.uint8),
            "right_wrist": np.full((8, 10, 3), [70, 80, 90], dtype=np.uint8),
        },
        state={"left": {"gripper": 0.0}, "right": {"gripper": 1.0}},
    )


def result(message: str = "object slipped") -> SkillResult:
    return SkillResult(
        status=SkillStatus.FAILED,
        skill=SkillName.GRASP,
        arm=ArmName.RIGHT,
        observed_effects={"contact": True, "attached": False},
        failure_code=FailureCode.OBJECT_SLIPPED,
        message=message,
        private={"actor_id": 91},
    )


def content_blocks(messages: list[dict]) -> list[dict]:
    return messages[1]["content"]


def memory_bounds(blocks: list[dict]) -> tuple[int, int]:
    start = next(i for i, block in enumerate(blocks) if block.get("text") == "BEGIN_MEMORY")
    end = next(i for i, block in enumerate(blocks) if block.get("text") == "END_MEMORY")
    return start, end


def without_memory_slot(messages: list[dict]) -> list[dict]:
    normalized = copy.deepcopy(messages)
    blocks = content_blocks(normalized)
    start, end = memory_bounds(blocks)
    blocks[start + 1 : end] = [{"type": "text", "text": "<MEMORY_SLOT>"}]
    return normalized


class SequenceModel(Model):
    name = "sequence-model"

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        self.calls.append(copy.deepcopy(messages))
        return ModelResponse(text=self.replies.pop(0), tokens_in=17, tokens_out=5)


def test_semantic_grasp_and_optional_spatial_hint_parse_without_pixels():
    request = parse_skill_response(
        '{"skill":"grasp","arm":"auto","target":{"query":"green block",'
        '"spatial_hint":"leftmost visible block"},"constraints":{"approach":"top"}}'
    )
    assert request.skill is SkillName.GRASP
    assert request.arm is ArmName.AUTO
    assert request.target.query == "green block"
    assert request.target.spatial_hint == "leftmost visible block"
    assert request.constraints == {"approach": "top"}


def test_invalid_skill_and_arm_are_rejected():
    for text, fragment in (
        ('{"skill":"solve_task","arm":"auto"}', "unknown skill"),
        ('{"skill":"grasp","arm":"middle","target":"block"}', "unknown arm"),
    ):
        try:
            parse_skill_response(text)
        except ValueError as exc:
            assert fragment in str(exc)
        else:
            raise AssertionError(f"accepted invalid response: {text}")


def test_current_head_and_both_wrist_images_are_attached_and_labeled():
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=None,
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
        prompt_note=note_for_task("observe_and_pickup"),
    )
    blocks = content_blocks(messages)
    labels = [block["text"] for block in blocks if block["type"] == "text"]
    images = [block for block in blocks if block["type"] == "image_url"]
    assert "CURRENT_IMAGE head" in labels
    assert "CURRENT_IMAGE left_wrist" in labels
    assert "CURRENT_IMAGE right_wrist" in labels
    assert len(images) == 3
    assert all(block["image_url"]["url"].startswith("data:image/png;base64,") for block in images)


def test_memory_text_and_images_live_only_inside_named_memory_section():
    marker = "UNIQUE_MEMORY_TEXT_8172"
    sheet = np.full((8, 10, 3), 111, dtype=np.uint8)
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result(),
        memory=MemoryPayload(text=marker, images=[sheet], meta={"mode": "symbolic_visual_memory"}),
        capabilities=CAPABILITIES,
    )
    blocks = content_blocks(messages)
    start, end = memory_bounds(blocks)
    inside = blocks[start + 1 : end]
    outside = blocks[:start] + blocks[end + 1 :]
    assert marker in str(inside)
    assert marker not in str(outside)
    assert sum(block["type"] == "image_url" for block in inside) == 1
    assert any(block.get("text") == "MEMORY_IMAGE 0" for block in inside)
    assert sum(block["type"] == "image_url" for block in outside) == 3


def test_no_memory_changes_no_prompt_content_outside_memory_slot():
    common = dict(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result(),
        capabilities=CAPABILITIES,
        prompt_note=note_for_task("observe_and_pickup"),
    )
    symbolic = render_skill_messages(
        **common,
        memory=MemoryPayload(text='{"decision":1,"skill":"observe"}', meta={"mode": "symbolic_memory"}),
    )
    empty = render_skill_messages(
        **common,
        memory=MemoryPayload(meta={"mode": "no_memory"}),
    )
    assert symbolic != empty
    assert without_memory_slot(symbolic) == without_memory_slot(empty)


def test_only_the_supplied_immediate_result_is_rendered_and_private_data_is_omitted():
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result("LATEST_RESULT_MARKER"),
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
    )
    outside = without_memory_slot(messages)
    rendered = str(outside)
    assert rendered.count("LATEST_RESULT_MARKER") == 1
    assert "actor_id" not in rendered
    assert "IMMEDIATE_RESULT" in rendered


def test_system_prompt_defines_empty_gripper_recovery_after_failed_grasp():
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result(),
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
    )
    system = " ".join(messages[0]["content"].lower().split())
    assert "object_attached=false" in system
    assert "object_slipped" in system
    assert "grasp_not_established" in system
    for forbidden in ("lift", "transport", "place", "release"):
        assert forbidden in system
    assert "later grasp succeeds" in system


def test_system_prompt_defines_cross_arm_recovery_for_local_vision_failure():
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result(),
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
    )
    system = " ".join(messages[0]["content"].lower().split())
    assert "local_refinement_ambiguous" in system
    assert "target_identity_rejected" in system
    assert "current head view" in system
    assert "other empty arm" in system
    assert "intended destination" in system


def test_system_prompt_defines_held_object_recovery_after_transport_failure():
    messages = render_skill_messages(
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=result(),
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
    )
    system = " ".join(messages[0]["content"].lower().split())
    assert "execution_timeout" in system
    assert "unreachable_target" in system
    assert "object_attached=true" in system
    assert "safe visible support" in system
    assert "do not issue place at a newly grounded destination" in system
    assert "transport to a closer reachable" in system
    assert "only after that transport succeeds" in system
    assert "other arm" in system
    assert "repeated observe" in system


def test_decide_skill_retries_once_only_for_schema_error_without_new_scene_data():
    model = SequenceModel(
        [
            "I think the robot should grab it.",
            '{"skill":"grasp","arm":"left","target":{"query":"red block"}}',
        ]
    )
    request, response = decide_skill(
        model=model,
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=None,
        memory=MemoryPayload(text="remember red", meta={"mode": "symbolic_memory"}),
        capabilities=CAPABILITIES,
    )
    assert request.target.query == "red block"
    assert response.text.startswith("{")
    assert len(model.calls) == 2
    assert model.calls[1][:-2] == model.calls[0]
    assert model.calls[1][-2] == {"role": "assistant", "content": "I think the robot should grab it."}
    correction = model.calls[1][-1]["content"]
    assert "schema" in correction.lower()
    assert "no JSON object" in correction
    assert str(model.calls[1]).count("data:image/png;base64,") == 3
    assert str(model.calls[1]).count("remember red") == 1


def test_decide_skill_uses_content_addressed_cache():
    reply = '{"skill":"observe","arm":"both","record":"target seen"}'
    model = SequenceModel([reply])
    kwargs = dict(
        model=model,
        task="observe_and_pickup",
        observation=observation(),
        immediate_result=None,
        memory=MemoryPayload(meta={"mode": "no_memory"}),
        capabilities=CAPABILITIES,
    )
    with tempfile.TemporaryDirectory() as directory:
        cache = DiskCache(directory)
        first, _ = decide_skill(**kwargs, cache=cache)
        second, _ = decide_skill(**kwargs, cache=cache)
    assert first == second
    assert len(model.calls) == 1


def test_observe_and_pickup_note_is_semantic_not_a_hidden_trajectory():
    note = note_for_task("observe_and_pickup")
    assert "identity" in note.lower()
    assert "occlusion" in note.lower() or "wall" in note.lower()
    assert "appearance" in note.lower()
    assert "spatial_hint" in note
    assert "grasp skill owns" in note.lower()
    assert "separate reach" in note.lower()
    assert "short concrete noun" in note.lower()
    for forbidden in ("pixel", "coordinate", "0.", "centimeter", "move left", "move right"):
        assert forbidden not in note.lower()


def test_place_block_mat_note_explains_original_location_and_completion_only():
    note = note_for_task("place_block_mat")
    assert note is not None
    lowered = note.lower()
    assert "green mat" in lowered
    assert "original" in lowered
    assert "remember" in lowered
    assert "all three" in lowered
    assert "done" in lowered or "complete" in lowered
    assert "bottommost" in lowered
    assert "green rectangular mat" in lowered
    assert "'red block'" in lowered
    assert "relation" in lowered and "spatial_hint" in lowered
    assert "target_role surface" in lowered
    assert "arbitrary table" in lowered
    assert "left-to-right" in lowered
    assert "return" in lowered and "before starting the next" in lowered
    assert "head view only" in lowered
    assert "wrist" in lowered and "refinement" in lowered
    assert "concrete arm" in lowered
    assert "both the block's current support and its remembered original mat" in lowered
    assert "do not use auto" in lowered
    for forbidden in (
        "actor",
        "private stage",
        "world coordinate",
        "meter",
        "centimeter",
        "left arm",
        "right arm",
        "trajectory",
        "skill sequence",
        "first grasp",
        '"skill"',
        "0.",
    ):
        assert forbidden not in lowered


def test_cover_blocks_note_explains_observable_state_color_order_and_stop():
    note = note_for_task("cover_blocks")
    assert note is not None
    lowered = note.lower()
    assert "left-to-right" in lowered
    assert all(color in lowered for color in ("red", "green", "blue"))
    assert "remember" in lowered
    assert "visib" in lowered
    assert "covered" in lowered and "uncovered" in lowered
    assert "done" in lowered or "complete" in lowered
    assert "tan lid" in lowered
    assert "spatial_hint" in note
    assert "target_role part" in lowered
    assert "named block" in lowered
    assert "not region" in lowered
    assert "central free tabletop" in lowered
    assert "table edges" in lowered
    assert "corners" in lowered
    for forbidden in (
        "actor",
        "private stage",
        "world coordinate",
        "meter",
        "centimeter",
        "left arm",
        "right arm",
        "trajectory",
        "skill sequence",
        "first grasp",
        '"skill"',
        "0.",
    ):
        assert forbidden not in lowered


def test_placement_task_history_still_changes_only_the_memory_payload_slot():
    common = dict(
        task="place_block_mat",
        observation=observation(),
        immediate_result=None,
        capabilities=CAPABILITIES,
        prompt_note=note_for_task("place_block_mat"),
    )
    first = render_skill_messages(
        **common,
        memory=MemoryPayload(
            text="ORIGINAL_MAT_MEMORY_A",
            meta={"mode": "symbolic_memory"},
        ),
    )
    second = render_skill_messages(
        **common,
        memory=MemoryPayload(
            text="ORIGINAL_MAT_MEMORY_B",
            meta={"mode": "symbolic_memory"},
        ),
    )
    assert first != second
    assert without_memory_slot(first) == without_memory_slot(second)
    assert "ORIGINAL_MAT_MEMORY_A" not in str(without_memory_slot(first))
    assert "ORIGINAL_MAT_MEMORY_B" not in str(without_memory_slot(second))


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"skill_policy: {len(tests)} tests passed")
