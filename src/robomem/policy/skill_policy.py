"""Benchmark-independent VLM policy that emits one semantic robot skill."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..core.action import extract_json
from ..core.cache import DiskCache
from ..core.model import Model, ModelResponse
from ..core.skill import ArmName, SemanticTarget, SkillName, SkillRequest, SkillResult
from ..core.types import MemoryPayload, Observation
from .model_policy import ask, encode_png


SYSTEM_PROMPT = """You are the semantic decision policy for a dual-Franka robot.

Choose exactly one skill for the next decision. Do not output pixels, joint angles,
Cartesian poses, paths, or low-level motor commands. Refer to objects semantically;
the grounding and execution layers resolve them using the current RGB-D observation.

World frame convention: +x is forward, +y is left, and +z is up. The available arms
are left, right, both, and auto. Use auto when either arm can perform the skill.

The harness reports the immediately preceding skill result with a status, observed
effects, and (on failure) a structured failure code. React to that result, but do not
invent unreported effects. Episode history, when enabled, is supplied only inside the
explicit BEGIN_MEMORY / END_MEMORY section.

Treat OBJECT_SLIPPED, GRASP_NOT_ESTABLISHED, or any observed object_attached=false as
an empty gripper. Do not issue lift, transport, place, or release until a later grasp
succeeds. You may observe or reach to improve visibility, but then reacquire and grasp
the object before continuing any held-object operation.

After LOCAL_REFINEMENT_AMBIGUOUS or TARGET_IDENTITY_REJECTED, reacquire the target in
the current head view. If the other arm is empty and can reach both the target and
the intended destination, retry grasp with that other empty arm to obtain an
independent wrist view instead of repeating the same occluded wrist approach. Never
switch arms when doing so would make the intended destination unreachable.

Global target grounding uses the current head RGB-D by default. If the target is
absent or ambiguous there but clearly visible in exactly one current wrist RGB-D,
name the exact "left wrist view" or "right wrist view" in target.spatial_hint and
use the matching arm. Do not name a wrist view unless the target is actually visible
there.

After transport fails with UNREACHABLE_TARGET or EXECUTION_TIMEOUT while the reported
effect still says object_attached=true, do not spend repeated observe or lift actions
without changing the manipulation state. Do not issue place at a newly grounded
destination from the failed transit pose. First transport to a closer reachable safe
visible support using the holding arm; only after that transport succeeds, place at
the same destination. Then, if needed, reacquire the object with the other arm chosen
for reachability to the intended destination. Retry the original route only when
current visual evidence shows a removable obstruction or another useful change.

Return one JSON object and nothing else:
{"skill":"grasp","arm":"auto","target":{"query":"green block", "part":null,
 "spatial_hint":"leftmost"},"parameters":{},"constraints":{"approach":"top"},
 "record":null}

Supported skill names are: observe, reach, grasp, lift, transport, place, release,
move_relative, rotate, push, pull, press, insert, wait, done. A target is required for
reach, grasp, transport, place, rotate, push, pull, press, and insert. `record` is an
optional short semantic fact that the harness may append to memory.
"""


def _jsonable(value: Any) -> Any:
    """Convert public observation data to compact JSON-compatible values."""

    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _compact_json(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _result_payload(result: SkillResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    return {
        "status": result.status.value,
        "skill": result.skill.value,
        "arm": result.arm.value,
        "observed_effects": result.observed_effects,
        "failure_code": None if result.failure_code is None else result.failure_code.value,
        "message": result.message,
    }


def _current_views(observation: Observation) -> dict[str, Any]:
    views = dict(observation.views)
    if not views and observation.rgb is not None:
        views["head"] = observation.rgb
    if observation.wrist is not None and not any("wrist" in name for name in views):
        views["wrist"] = observation.wrist
    preferred = ("head", "left_wrist", "right_wrist", "wrist", "third_view")
    ordered: dict[str, Any] = {}
    for name in preferred:
        if name in views:
            ordered[name] = views.pop(name)
    ordered.update(sorted(views.items()))
    return ordered


GRID_SPACING_PX = 40


def draw_coordinate_grid(image: Any, spacing: int = GRID_SPACING_PX) -> np.ndarray:
    """Overlay faint grid lines with row labels down the left edge and column
    labels along the top, so a planner can read [row, col] off the image."""

    from PIL import Image, ImageDraw

    array = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))
    if array.ndim != 3 or array.shape[2] != 3:
        return array
    rows, cols = array.shape[:2]
    canvas = Image.fromarray(array, mode="RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    line = (0, 0, 0, 70)
    for col in range(spacing, cols, spacing):
        draw.line([(col, 0), (col, rows - 1)], fill=line, width=1)
    for row in range(spacing, rows, spacing):
        draw.line([(0, row), (cols - 1, row)], fill=line, width=1)
    for col in range(spacing, cols, spacing):
        _label(draw, (col + 1, 1), str(col))
    for row in range(spacing, rows, spacing):
        _label(draw, (1, row + 1), str(row))
    return np.asarray(canvas)


def _label(draw: Any, origin: tuple[int, int], text: str) -> None:
    x, y = origin
    box = draw.textbbox((x, y), text)
    draw.rectangle([box[0] - 1, box[1] - 1, box[2] + 1, box[3] + 1], fill=(255, 255, 255, 200))
    draw.text((x, y), text, fill=(0, 0, 0, 255))


def _image_block(image: Any) -> dict[str, Any]:
    array = np.asarray(image)
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encode_png(array)}"},
    }


def render_skill_messages(
    *,
    task: str,
    observation: Observation,
    immediate_result: SkillResult | None,
    memory: MemoryPayload,
    capabilities: Any,
    prompt_note: str | None = None,
) -> list[dict]:
    """Render one decision request with memory confined to a named slot."""

    context = {
        "task_name": task,
        "instruction": observation.lang,
        "decision_time": observation.t,
        "episode_id": observation.episode_id,
        "robot_state": observation.state,
        "IMMEDIATE_RESULT": _result_payload(immediate_result),
        "capabilities": capabilities,
        "task_semantics_note": prompt_note,
    }
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"CURRENT_CONTEXT\n{_compact_json(context)}"},
    ]
    for name, image in _current_views(observation).items():
        blocks.append({"type": "text", "text": f"CURRENT_IMAGE {name}"})
        blocks.append(_image_block(image))

    blocks.append({"type": "text", "text": "BEGIN_MEMORY"})
    blocks.append(
        {
            "type": "text",
            "text": "MEMORY_METADATA\n"
            + _compact_json(
                {
                    "mode": memory.meta.get("mode", "unspecified"),
                    "text": memory.text,
                }
            ),
        }
    )
    for index, image in enumerate(memory.images or []):
        blocks.append({"type": "text", "text": f"MEMORY_IMAGE {index}"})
        blocks.append(_image_block(image))
    blocks.extend(
        [
            {"type": "text", "text": "END_MEMORY"},
            {"type": "text", "text": "Return the next single skill request as JSON."},
        ]
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": blocks},
    ]


def parse_skill_response(text: str) -> SkillRequest:
    """Parse and validate one model-produced semantic skill request."""

    raw = extract_json(text)
    return SkillRequest.from_dict(raw)


# ---------------------------------------------------------------------------
# Point interface: the model is a high-level planner that names a skill and a
# pixel.  Everything else -- arm choice, geometry, recovery -- is the harness's.
# ---------------------------------------------------------------------------

POINT_SKILLS = (
    SkillName.OBSERVE,
    SkillName.GRASP,
    SkillName.TRANSPORT,
    SkillName.PLACE,
    SkillName.PRESS,
    SkillName.ROTATE,
    SkillName.RELEASE,
    SkillName.DONE,
)
POINT_REQUIRED = frozenset(
    {SkillName.GRASP, SkillName.TRANSPORT, SkillName.PLACE, SkillName.PRESS}
)

POINT_SYSTEM_PROMPT = """You are the high-level planner for a dual-arm tabletop robot.

Each turn you see one image from the fixed head camera and, inside the explicit
BEGIN_MEMORY / END_MEMORY section, what you have already done. Choose exactly one
skill for the next step. The robot executes it; you do not control motion.

Skills:
  observe    look without moving; use it only to write something into memory
  grasp      pick up the object under `point` and lift it
  transport  carry the held object above the surface under `point`
  place      lower the held object onto the surface under `point` and release
  press      push the button under `point` down once and lift off again
  rotate     turn the held object so it lies the way the object under `point`
             lies; pointing at the spot an object was picked up from means
             the way that object lay there
  release    open the gripper where it is
  done       the task is complete

`point` is {"row": r, "col": c} in the head image, with row 0, col 0 at the
top-left corner; rows count down, columns count right. Name both keys so the
two numbers cannot be swapped.
Faint grid lines every 40 pixels carry row numbers down the left edge and
column numbers along the top edge; read the point off them.
It is required for grasp, transport, place, press, and rotate; it must be
omitted for observe, release, and done. Point at the middle of the object's
visible body, not at its edge and not next to it; the robot finds handles and
grasp points itself. One press is one push; to press a button three times, request press three
times. The robot holds one object at a time. Instead of a point, rotate may
give `degrees`: a turn of the held object counterclockwise as seen from above.
Point whenever the orientation you want exists or existed somewhere in the
scene: the robot measures it far better than you can estimate an angle from
the image. Use `degrees` only when the task itself names an angle, or with
180 to turn an object end for end.
The arms stand at the bottom corners of the image and reach only about 40 cm,
so the far third of the table, near the top of the image, is out of reach. The
robot picks the arm, and hands an object from one arm to the other by itself
when the object has to cross the table. An object set down next to a bottom
corner ends up hidden behind that arm, so keep temporary spots away from the
corners, towards the middle of the table.

For grasp you may add `next_point`: {"row": r, "col": c} of where you intend to put the
object afterwards. The robot has two arms and uses it to pick the arm that can
reach both places; it is not a command to move there.

`record` is an optional short fact to remember, such as which object you moved
and where it came from. Anything you do not record is not remembered.

Return one JSON object and nothing else:
{"skill":"grasp","point":{"row":150,"col":96},"next_point":{"row":176,"col":91},"record":null}
{"skill":"rotate","degrees":90,"record":null}
"""


def render_point_messages(
    *,
    task: str,
    observation: Observation,
    memory: MemoryPayload,
    prompt_note: str | None = None,
    view: str = "head",
) -> list[dict]:
    """Render one point-interface decision: one view, the memory slot, nothing else."""

    context = {
        "task_name": task,
        "instruction": observation.lang,
        "decision_time": observation.t,
        "task_semantics_note": prompt_note,
    }
    image = observation.views.get(view)
    if image is None and view == "head":
        image = observation.rgb
    if image is None:
        raise ValueError(f"point interface requires the {view!r} view")
    array = np.asarray(image)
    context["image_size"] = {"rows": int(array.shape[0]), "cols": int(array.shape[1])}
    array = draw_coordinate_grid(array)
    blocks: list[dict[str, Any]] = [
        {"type": "text", "text": f"CURRENT_CONTEXT\n{_compact_json(context)}"},
        {"type": "text", "text": f"CURRENT_IMAGE {view}"},
        _image_block(array),
        {"type": "text", "text": "BEGIN_MEMORY"},
        {
            "type": "text",
            "text": "MEMORY_METADATA\n"
            + _compact_json(
                {
                    "mode": memory.meta.get("mode", "unspecified"),
                    "text": memory.text,
                }
            ),
        },
    ]
    for index, memory_image in enumerate(memory.images or []):
        blocks.append({"type": "text", "text": f"MEMORY_IMAGE {index}"})
        blocks.append(_image_block(memory_image))
    blocks.extend(
        [
            {"type": "text", "text": "END_MEMORY"},
            {"type": "text", "text": "Return the next single skill request as JSON."},
        ]
    )
    return [
        {"role": "system", "content": POINT_SYSTEM_PROMPT},
        {"role": "user", "content": blocks},
    ]


def parse_point_response(text: str, image_shape: tuple[int, ...] | None = None) -> SkillRequest:
    """Parse the strict point-interface schema: skill, point, record only."""

    raw = extract_json(text)
    if not isinstance(raw, dict):
        raise ValueError("skill request must be a JSON object")
    unknown = set(raw) - {"skill", "point", "next_point", "degrees", "record"}
    if unknown:
        raise ValueError(
            f"unknown fields {sorted(unknown)}; allowed: skill, point, next_point, degrees, record"
        )
    skill_value = str(raw.get("skill", "")).strip()
    try:
        skill = SkillName(skill_value)
    except ValueError as exc:
        raise ValueError(
            f"unknown skill {skill_value!r}; expected one of "
            + ", ".join(item.value for item in POINT_SKILLS)
        ) from exc
    if skill not in POINT_SKILLS:
        raise ValueError(
            f"skill {skill.value!r} is not available; expected one of "
            + ", ".join(item.value for item in POINT_SKILLS)
        )
    point_raw = raw.get("point")
    degrees_raw = raw.get("degrees")
    if degrees_raw is not None and skill is not SkillName.ROTATE:
        raise ValueError("degrees is only allowed with rotate")
    if skill is SkillName.ROTATE:
        if (point_raw is None) == (degrees_raw is None):
            raise ValueError("rotate requires exactly one of point=[row,col] or degrees")
        if degrees_raw is not None and (
            isinstance(degrees_raw, bool) or not isinstance(degrees_raw, (int, float))
        ):
            raise ValueError("degrees must be a number")
    if skill in POINT_REQUIRED and point_raw is None:
        raise ValueError(f"skill {skill.value!r} requires point=[row,col]")
    if skill not in POINT_REQUIRED and skill is not SkillName.ROTATE and point_raw is not None:
        raise ValueError(f"skill {skill.value!r} must not carry a point")
    target = None
    if point_raw is not None:
        target = SemanticTarget.from_value({"point": point_raw})
        assert target.point is not None
        if image_shape is not None:
            rows, cols = int(image_shape[0]), int(image_shape[1])
            row, col = target.point
            if not (0 <= row < rows and 0 <= col < cols):
                raise ValueError(f"point [{row},{col}] is outside the {rows}x{cols} image")
    parameters: dict[str, Any] = {}
    if degrees_raw is not None:
        parameters["degrees"] = float(degrees_raw)
    next_raw = raw.get("next_point")
    if next_raw is not None:
        if skill is not SkillName.GRASP:
            raise ValueError("next_point is only allowed with grasp")
        next_row, next_col = SemanticTarget.from_value({"point": next_raw}).point
        if image_shape is not None:
            rows, cols = int(image_shape[0]), int(image_shape[1])
            if not (0 <= next_row < rows and 0 <= next_col < cols):
                raise ValueError(f"next_point [{next_row},{next_col}] is outside the {rows}x{cols} image")
        parameters["next_point"] = [next_row, next_col]
    record = raw.get("record")
    if record is not None:
        if not isinstance(record, str):
            raise ValueError("record must be text or null")
        record = record.strip() or None
    return SkillRequest(
        skill=skill, arm=ArmName.AUTO, target=target, parameters=parameters, record=record
    )


def decide_point_skill(
    *,
    model: Model,
    task: str,
    observation: Observation,
    memory: MemoryPayload,
    prompt_note: str | None = None,
    cache: DiskCache | None = None,
    view: str = "head",
    **model_kwargs: Any,
) -> tuple[SkillRequest, ModelResponse]:
    """One decision call plus at most one schema-only correction."""

    messages = render_point_messages(
        task=task,
        observation=observation,
        memory=memory,
        prompt_note=prompt_note,
        view=view,
    )
    image = observation.views.get(view)
    if image is None and view == "head":
        image = observation.rgb
    shape = None if image is None else np.asarray(image).shape
    response = ask(model, messages, cache=cache, **model_kwargs)
    try:
        return parse_point_response(response.text, shape), response
    except ValueError as error:
        correction_messages = messages + [
            {"role": "assistant", "content": response.text},
            {
                "role": "user",
                "content": (
                    "Your previous reply failed the required JSON schema: "
                    f"{error}. Correct only the format/schema and return one valid JSON "
                    "skill request. No new scene or memory information is being provided."
                ),
            },
        ]
        corrected = ask(model, correction_messages, cache=cache, **model_kwargs)
        return parse_point_response(corrected.text, shape), corrected


def decide_skill(
    *,
    model: Model,
    task: str,
    observation: Observation,
    immediate_result: SkillResult | None,
    memory: MemoryPayload,
    capabilities: Any,
    prompt_note: str | None = None,
    cache: DiskCache | None = None,
    **model_kwargs: Any,
) -> tuple[SkillRequest, ModelResponse]:
    """Call the model and make at most one schema-only correction request."""

    messages = render_skill_messages(
        task=task,
        observation=observation,
        immediate_result=immediate_result,
        memory=memory,
        capabilities=capabilities,
        prompt_note=prompt_note,
    )
    response = ask(model, messages, cache=cache, **model_kwargs)
    try:
        return parse_skill_response(response.text), response
    except ValueError as error:
        correction_messages = messages + [
            {"role": "assistant", "content": response.text},
            {
                "role": "user",
                "content": (
                    "Your previous reply failed the required JSON schema: "
                    f"{error}. Correct only the format/schema and return one valid JSON "
                    "skill request. No new scene or memory information is being provided."
                ),
            },
        ]
        corrected = ask(model, correction_messages, cache=cache, **model_kwargs)
        return parse_skill_response(corrected.text), corrected


__all__ = [
    "POINT_REQUIRED",
    "POINT_SKILLS",
    "POINT_SYSTEM_PROMPT",
    "SYSTEM_PROMPT",
    "decide_point_skill",
    "decide_skill",
    "parse_point_response",
    "parse_skill_response",
    "render_point_messages",
    "render_skill_messages",
]
