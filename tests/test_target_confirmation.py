"""Schema and prompt tests for semantic-only pre-grasp confirmation."""

from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.core.cache import DiskCache  # noqa: E402
from robomem.core.model import Model, ModelResponse  # noqa: E402
from robomem.core.skill import (  # noqa: E402
    ArmName,
    FailureCode,
    SemanticTarget,
    SkillName,
    SkillResult,
    SkillStatus,
)
from robomem.policy.target_confirmation import (  # noqa: E402
    confirm_target,
    parse_confirmation_response,
    render_confirmation_messages,
)


MEMORY = np.full((6, 24, 3), [5, 15, 25], dtype=np.uint8)
CANDIDATE = np.full((6, 8, 3), [10, 20, 30], dtype=np.uint8)
HEAD = np.full((6, 8, 3), [40, 50, 60], dtype=np.uint8)
WRIST = np.full((6, 8, 3), [70, 80, 90], dtype=np.uint8)


class SequenceModel(Model):
    name = "confirmation-sequence"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, tools=None, **kwargs):
        self.calls.append(copy.deepcopy(messages))
        return ModelResponse(
            text=self.replies.pop(0),
            tokens_in=31,
            tokens_out=7,
            cost_usd=0.01,
        )


def immediate_result():
    return SkillResult(
        status=SkillStatus.SUCCEEDED,
        skill=SkillName.REACH,
        arm=ArmName.LEFT,
        observed_effects={"reached_pregrasp": True},
        failure_code=None,
        message="at locked pregrasp",
        private={"actor_id": 77, "HISTORY_SECRET": "must-not-leak"},
    )


def prompt_kwargs():
    return {
        "semantic_target": SemanticTarget(
            "slender white tool", "middle section", "center-left"
        ),
        "original_memory_image": MEMORY,
        "current_candidate_image": CANDIDATE,
        "current_head_image": HEAD,
        "active_wrist_image": WRIST,
        "arm": ArmName.LEFT,
        "immediate_result": immediate_result(),
    }


def test_exact_confirmation_schema_parses():
    decision = parse_confirmation_response(
        '{"target_confirmed":true,"grasp_part":"middle section",'
        '"reacquire":false,"reason":"same white body and orange end"}'
    )
    assert decision.target_confirmed is True
    assert decision.grasp_part == "middle section"
    assert decision.reacquire is False
    assert decision.reason == "same white body and orange end"


@pytest.mark.parametrize(
    "reply, fragment",
    [
        (
            '{"target_confirmed":true,"grasp_part":null,"reacquire":false,'
            '"reason":"match","pixel":[10,20]}',
            "unknown",
        ),
        (
            '{"target_confirmed":true,"grasp_part":null,"reacquire":false,'
            '"reason":"match","confidence":0.9}',
            "unknown",
        ),
        (
            '{"target_confirmed":1,"grasp_part":null,"reacquire":false,'
            '"reason":"match"}',
            "boolean",
        ),
        (
            '{"target_confirmed":true,"grasp_part":null,"reacquire":"no",'
            '"reason":"match"}',
            "boolean",
        ),
        (
            '{"target_confirmed":true,"grasp_part":null,"reacquire":true,'
            '"reason":"conflict"}',
            "cannot",
        ),
    ],
)
def test_confirmation_rejects_coordinates_unknown_fields_types_and_conflicts(
    reply, fragment
):
    with pytest.raises(ValueError, match=fragment):
        parse_confirmation_response(reply)


def test_confirmation_prompt_compares_memory_and_candidate_before_context_views():
    messages = render_confirmation_messages(**prompt_kwargs())
    rendered = str(messages)
    blocks = messages[1]["content"]
    labels = [block["text"] for block in blocks if block["type"] == "text"]
    assert "ORIGINAL_MEMORY_IMAGE" in labels
    assert "CURRENT_LOCKED_CANDIDATE_CROP" in labels
    assert "CURRENT_HEAD_IMAGE" in labels
    assert "ACTIVE_WRIST_IMAGE left_wrist" in labels
    assert sum(block["type"] == "image_url" for block in blocks) == 4
    assert "slender white tool" in rendered
    assert "middle section" in rendered
    assert "center-left" in rendered
    assert "BEGIN_MEMORY" not in rendered and "END_MEMORY" not in rendered
    assert "HISTORY_SECRET" not in rendered and "actor_id" not in rendered
    final_instruction = labels[-1].lower()
    assert "which object" in final_instruction
    assert "where should the robot move" not in final_instruction
    assert "what coordinates" not in final_instruction


def test_confirmation_without_memory_uses_semantic_candidate_and_marks_absence():
    kwargs = prompt_kwargs()
    kwargs["original_memory_image"] = None

    messages = render_confirmation_messages(**kwargs)
    blocks = messages[1]["content"]
    labels = [block["text"] for block in blocks if block["type"] == "text"]
    rendered = str(messages).lower()

    assert "ORIGINAL_MEMORY_IMAGE_UNAVAILABLE" in labels
    assert "original_memory_image" not in labels
    assert sum(block["type"] == "image_url" for block in blocks) == 3
    assert "must not reject solely" in rendered
    assert "semantic target" in rendered


def test_confirmation_retries_once_for_schema_only_without_new_scene_or_history():
    model = SequenceModel(
        [
            "yes, it looks right",
            '{"target_confirmed":true,"grasp_part":"middle",'
            '"reacquire":false,"reason":"appearance matches"}',
        ]
    )
    decision, response = confirm_target(model=model, **prompt_kwargs())
    assert decision.target_confirmed is True
    assert decision.grasp_part == "middle"
    assert response.text.startswith("{")
    assert len(model.calls) == 2
    assert model.calls[1][:-2] == model.calls[0]
    assert model.calls[1][-2] == {
        "role": "assistant",
        "content": "yes, it looks right",
    }
    correction = model.calls[1][-1]["content"]
    assert "schema" in correction.lower()
    assert "no JSON object" in correction
    assert str(model.calls[1]).count("data:image/png;base64,") == 4
    assert "BEGIN_MEMORY" not in str(model.calls[1])


def test_confirmation_uses_the_existing_content_addressed_cache():
    reply = (
        '{"target_confirmed":false,"grasp_part":null,'
        '"reacquire":true,"reason":"target is occluded"}'
    )
    model = SequenceModel([reply])
    with tempfile.TemporaryDirectory() as directory:
        cache = DiskCache(directory)
        first, _ = confirm_target(model=model, cache=cache, **prompt_kwargs())
        second, _ = confirm_target(model=model, cache=cache, **prompt_kwargs())
    assert first == second
    assert len(model.calls) == 1
