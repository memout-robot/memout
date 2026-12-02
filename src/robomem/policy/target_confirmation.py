"""Restricted semantic identity check at a locked target's pre-grasp pose."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.action import extract_json
from ..core.cache import DiskCache
from ..core.model import Model, ModelResponse
from ..core.skill import ArmName, SemanticTarget, SkillResult
from .model_policy import ask, encode_png


SYSTEM_PROMPT = """You are a semantic target-confirmation gate for a robot grasp.

Decide only whether the locked current candidate is the physical object described by
the semantic target. When ORIGINAL_MEMORY_IMAGE is present, also require it to match
that image. When ORIGINAL_MEMORY_IMAGE_UNAVAILABLE is explicitly present, use the
semantic target and calibrated candidate crop; you must not reject solely because no
original memory image exists. The candidate crop is the object selected by calibrated
global RGB-D grounding; the head and wrist images are context. Do not reject a clear
memory-to-candidate appearance match merely because the wrist view is partly occluded.
You may name a semantic grasp part. Do not output
pixels, coordinates, distances, offsets, poses, trajectories, joint values, or motion
commands. Geometry and motion are handled by calibrated RGB-D code after your answer.

Return one JSON object and nothing else, with exactly these fields:
{"target_confirmed":true,"grasp_part":"middle section","reacquire":false,
 "reason":"appearance matches the locked target"}

`target_confirmed` and `reacquire` must be booleans. `grasp_part` is short semantic
text or null. If identity is uncertain or contradictory, set target_confirmed false
and reacquire true. Never set both target_confirmed and reacquire true.
"""


@dataclass(frozen=True)
class TargetConfirmation:
    target_confirmed: bool
    grasp_part: str | None
    reacquire: bool
    reason: str


def _image_block(image: Any) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": f"data:image/png;base64,{encode_png(np.asarray(image))}"
        },
    }


def _presentation_crop(
    image: Any,
    *,
    min_side: int = 192,
    max_side: int = 512,
) -> np.ndarray:
    """Upscale tiny detector crops so multimodal providers retain their details."""

    rgb = np.asarray(image, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("confirmation images must be non-empty HxWx3 RGB arrays")
    height, width = rgb.shape[:2]
    scale = max(1.0, min_side / float(min(height, width)))
    scale = min(scale, max_side / float(max(height, width)))
    if scale <= 1.0:
        return rgb
    import cv2 as cv

    return cv.resize(
        rgb,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv.INTER_CUBIC,
    )


def _result_payload(result: SkillResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "status": result.status.value,
        "skill": result.skill.value,
        "arm": result.arm.value,
        "observed_effects": result.observed_effects,
        "failure_code": (
            None if result.failure_code is None else result.failure_code.value
        ),
        "message": result.message,
    }


def render_confirmation_messages(
    *,
    semantic_target: SemanticTarget,
    original_memory_image: Any | None,
    current_candidate_image: Any,
    current_head_image: Any,
    active_wrist_image: Any,
    arm: ArmName,
    immediate_result: SkillResult | None,
) -> list[dict[str, Any]]:
    if arm not in (ArmName.LEFT, ArmName.RIGHT):
        raise ValueError("target confirmation requires one concrete arm")
    context = {
        "semantic_target": semantic_target.to_dict(),
        "active_arm": arm.value,
        "immediate_result": _result_payload(immediate_result),
    }
    blocks: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": "CONFIRMATION_CONTEXT\n"
            + json.dumps(
                context,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        },
    ]
    if original_memory_image is not None:
        blocks.extend(
            [
                {"type": "text", "text": "ORIGINAL_MEMORY_IMAGE"},
                _image_block(original_memory_image),
            ]
        )
    else:
        blocks.append(
            {
                "type": "text",
                "text": "ORIGINAL_MEMORY_IMAGE_UNAVAILABLE",
            }
        )
    blocks.extend(
        [
            {"type": "text", "text": "CURRENT_LOCKED_CANDIDATE_CROP"},
            _image_block(_presentation_crop(current_candidate_image)),
            {"type": "text", "text": "CURRENT_HEAD_IMAGE"},
            _image_block(current_head_image),
            {"type": "text", "text": f"ACTIVE_WRIST_IMAGE {arm.value}_wrist"},
            _image_block(active_wrist_image),
            {
                "type": "text",
                "text": (
                    "Which object identity is visible now: confirm whether it matches "
                    "the semantic target and, when supplied, the original image; "
                    "otherwise request reacquisition. "
                    "Return only the required JSON."
                ),
            },
        ]
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": blocks},
    ]


def parse_confirmation_response(text: str) -> TargetConfirmation:
    raw = extract_json(text)
    expected = {"target_confirmed", "grasp_part", "reacquire", "reason"}
    unknown = set(raw) - expected
    missing = expected - set(raw)
    if unknown:
        raise ValueError(f"unknown confirmation fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing confirmation fields: {sorted(missing)}")
    if type(raw["target_confirmed"]) is not bool:
        raise ValueError("target_confirmed must be a boolean")
    if type(raw["reacquire"]) is not bool:
        raise ValueError("reacquire must be a boolean")
    grasp_part = raw["grasp_part"]
    if grasp_part is not None:
        if not isinstance(grasp_part, str):
            raise ValueError("grasp_part must be text or null")
        grasp_part = grasp_part.strip() or None
    reason = raw["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be non-empty text")
    if raw["target_confirmed"] and raw["reacquire"]:
        raise ValueError("target_confirmed and reacquire cannot both be true")
    return TargetConfirmation(
        target_confirmed=raw["target_confirmed"],
        grasp_part=grasp_part,
        reacquire=raw["reacquire"],
        reason=reason.strip(),
    )


def confirm_target(
    *,
    model: Model,
    semantic_target: SemanticTarget,
    original_memory_image: Any | None,
    current_candidate_image: Any,
    current_head_image: Any,
    active_wrist_image: Any,
    arm: ArmName,
    immediate_result: SkillResult | None,
    cache: DiskCache | None = None,
    **model_kwargs: Any,
) -> tuple[TargetConfirmation, ModelResponse]:
    """Ask once, with at most one schema-only retry using the same visual evidence."""

    messages = render_confirmation_messages(
        semantic_target=semantic_target,
        original_memory_image=original_memory_image,
        current_candidate_image=current_candidate_image,
        current_head_image=current_head_image,
        active_wrist_image=active_wrist_image,
        arm=arm,
        immediate_result=immediate_result,
    )
    response = ask(model, messages, cache=cache, **model_kwargs)
    try:
        return parse_confirmation_response(response.text), response
    except ValueError as error:
        correction_messages = messages + [
            {"role": "assistant", "content": response.text},
            {
                "role": "user",
                "content": (
                    "Your previous reply failed the required confirmation JSON schema: "
                    f"{error}. Correct only the format/schema and return one valid "
                    "confirmation object. No new scene, metric, or history information "
                    "is being provided."
                ),
            },
        ]
        corrected = ask(model, correction_messages, cache=cache, **model_kwargs)
        return parse_confirmation_response(corrected.text), corrected


__all__ = [
    "SYSTEM_PROMPT",
    "TargetConfirmation",
    "confirm_target",
    "parse_confirmation_response",
    "render_confirmation_messages",
]
