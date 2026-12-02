"""A policy whose decisions come from a vision model.

What the model is shown each step: the two camera frames, its own tool pose, the
task, and the memory rendered as text. What it returns: one action, pointing at
a pixel rather than naming a coordinate, because nothing in an image says where
the base frame's origin is.

The memory text is the experimental variable. Everything else -- the frames, the
geometry, the controller -- is held fixed, so a run with a count-preserving log
and a run with a consolidated one differ only in what the model is told it has
already done.

The model proposes what to remember; the harness writes it. That keeps the
memory observable and comparable across runs instead of hidden in the model's
context.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.action import extract_json
from ..core.model import Model
from ..envs.robomme_embodiment import IMAGE_SIZE

MAX_STEP_CM = 15.0
from .pointing import convention_for, in_frame, to_pixels

ACTIONS = ("move_delta", "move_to_pixel", "grasp", "release", "done")

SYSTEM = """You are controlling a Franka arm over a tabletop, one command at a time.

You do not set the arm's position. You nudge it. Every command is a movement
relative to where the tool is right now, in centimetres, and the harness keeps
track of where that leaves you. Your current position is given to you each turn.

Axes, from the robot's point of view:
  +x is forward, away from the base
  +y is left
  +z is up
The table is at z = 0.

Because commands are relative, a small correction is cheap and a repeated one
accumulates. If you asked to move left last turn and you are still not far
enough left, ask again; do not restate the whole plan.

The tool travels in a straight line, so anything in the way is your problem:
lift before you traverse, and descend only when you are over the target.

Actions:
  move_delta      d_pos_cm, a [dx, dy, dz] nudge in centimetres from here
  move_to_pixel   coarse targeting only: go above the named pixel at height_m,
                  where the frame is {size}x{size} and (col, row) starts top-left
  grasp           close the gripper on whatever is under it, without moving
  release         open the gripper, without moving
  done            the task is finished

To pick something up:

  1. you are told how far the cube is from the tool, sideways and forwards.
     move_delta to cancel that offset until both numbers are under 1 cm
  2. only then descend to about 2 cm above the table
  3. grasp

The cubes are about 4 cm across, so being 3 cm off to the side means the fingers
close on bare table beside the cube. From the far camera that looks exactly like
being on top of it, which is why the offset is measured for you rather than left
to your eye. Cancel it first; height is never the reason a grasp fails.

Reply with one JSON object and nothing else:

{{"see": "...", "recall": "...", "action": "move_delta",
  "d_pos_cm": [0.0, -3.0, -2.0], "record": null}}

{{"see": "...", "recall": "...", "action": "move_to_pixel",
  "col": 128, "row": 93, "height_m": 0.12, "record": null}}

{{"see": "...", "recall": "...", "action": "grasp", "record": null}}

Keep `see` and `recall` to one short line each. A reply that runs long is cut
off mid-JSON and thrown away, which costs you the turn.

move_delta needs d_pos_cm. move_to_pixel needs col, row and height_m. grasp,
release and done need neither. A single nudge is limited to {max_cm:.0f} cm and
anything larger is trimmed. `record` is an event to write to memory, or null."""


@dataclass
class ModelAction:
    action: str
    d_pos_cm: list[float] | None = None      # the nudge, when action is move_delta
    col: float | None = None
    row: float | None = None
    height_m: float | None = None
    gripper: str = "keep"
    record: str | None = None
    see: str = ""
    recall: str = ""
    raw: str = ""


def encode_png(rgb: np.ndarray) -> str:
    import cv2 as cv

    ok, buf = cv.imencode(".png", cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode()


def render_messages(task: str, frames: dict[str, np.ndarray], tcp_pos,
                    gripper_open: bool, memory_text: str,
                    image_size: int = IMAGE_SIZE,
                    max_step_cm: float = MAX_STEP_CM,
                    last_outcome: str | None = None,
                    clearance_cm: float | None = None,
                    offset_cm=None) -> list[dict]:
    """Build the request. Memory arrives as text, which is the whole point.

    `last_outcome` is what the previous command actually achieved -- how far the
    tool really moved, whether the nudge was trimmed. That is immediate feedback
    on the action just taken, not a history of the episode, and it is separate
    from `memory_text` so the two can be ablated apart.

    `clearance_cm` is how far above the table the tool is. An earlier version read
    this off the wrist depth map, which does not look straight down: it reported
    12.7 cm while the tool sat 1.6 cm above the table, and the model duly grasped
    at 12.7 and closed on air. Height above the table is the number that means
    what it says.
    """
    pos = np.asarray(tcp_pos, dtype=float)
    content: list[dict[str, Any]] = [{
        "type": "text",
        "text": (f"Task: {task}\n\n"
                 f"You are here: x={pos[0] * 100:+.1f} cm, y={pos[1] * 100:+.1f} cm, "
                 f"z={pos[2] * 100:+.1f} cm above the table.\n"
                 + (f"Height above the table: {clearance_cm:.1f} cm.\n"
                    if clearance_cm is not None else "")
                 + (f"The cube is {abs(offset_cm[1]):.1f} cm to your "
                    f"{'left' if offset_cm[1] > 0 else 'right'} and "
                    f"{abs(offset_cm[0]):.1f} cm "
                    f"{'forward' if offset_cm[0] > 0 else 'back'}.\n"
                    if offset_cm is not None else
                    "The cube is not visible from the wrist camera.\n")
                 + f"Gripper: {'open' if gripper_open else 'closed'}\n\n"
                 + (f"Your last command: {last_outcome}\n\n" if last_outcome else "")
                 + f"Memory of what has happened so far:\n{memory_text}\n\n"
                 f"Give the next command."),
    }]
    for name, rgb in frames.items():
        content.append({"type": "text", "text": f"{name} camera:"})
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encode_png(rgb)}"}})
    return [{"role": "system", "content": SYSTEM.format(size=image_size, max_cm=max_step_cm)},
            {"role": "user", "content": content}]


def parse_model_action(text: str, model_id: str = "",
                       image_size: int = IMAGE_SIZE) -> ModelAction:
    """Parse the reply and put any pixel into this frame's coordinates."""
    d = extract_json(text)
    action = str(d.get("action", "")).strip()
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")

    d_pos_cm = None
    if action == "move_delta":
        raw = d.get("d_pos_cm")
        if raw is None or len(raw) != 3:
            raise ValueError("move_delta needs d_pos_cm as [dx, dy, dz] in centimetres")
        d_pos_cm = [float(v) for v in raw]

    col = row = None
    if action == "move_to_pixel":
        if d.get("col") is None or d.get("row") is None:
            raise ValueError("move_to_pixel needs col and row")
        col, row = to_pixels(float(d["col"]), float(d["row"]), image_size,
                             convention_for(model_id))
        if not in_frame(col, row, image_size):
            raise ValueError(f"pixel ({col:.0f},{row:.0f}) is outside the {image_size}px frame")

    return ModelAction(
        action=action, d_pos_cm=d_pos_cm, col=col, row=row,
        height_m=None if d.get("height_m") is None else float(d["height_m"]),
        gripper=str(d.get("gripper", "keep")),
        record=d.get("record") or None,
        see=str(d.get("see", ""))[:200],
        recall=str(d.get("recall", ""))[:200],
        raw=text[:2000],
    )


def ask(model: Model, messages: list[dict], cache=None, **kwargs):
    """One model call, memoised on disk when a cache is supplied.

    Every LLM call in this repo is supposed to go through the content-addressed
    cache, so replaying a run costs nothing and a changed prompt is a new key.
    """
    if cache is None:
        return model.generate(messages, **kwargs)
    from ..core.cache import cache_key

    key = cache_key(model=getattr(model, "name", ""), messages=messages, kwargs=kwargs)
    hit = cache.get(key)
    if hit is not None:
        return hit
    out = model.generate(messages, **kwargs)
    cache.put(key, out)
    return out
