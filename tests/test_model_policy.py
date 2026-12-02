"""Prompt construction and reply parsing, with no model and no network.

Run:  .venv/bin/python tests/test_model_policy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.memory.event_log import EventLog, SummarisingLog  # noqa: E402
from robomem.policy.model_policy import (  # noqa: E402
    parse_model_action, render_messages,
)

FRAME = np.zeros((256, 256, 3), dtype=np.uint8)
REPLY = ('{"see": "a green cube", "recall": "two passes done", '
         '"action": "move_to_pixel", "col": 128, "row": 93, "height_m": 0.09, '
         '"gripper": "keep", "record": "pass_right"}')


def test_parses_a_well_formed_reply():
    a = parse_model_action(REPLY, "gpt-6-astra")
    assert a.action == "move_to_pixel" and (a.col, a.row) == (128.0, 93.0)
    assert a.height_m == 0.09 and a.record == "pass_right"


def test_qwen_coordinates_are_rescaled_on_the_way_in():
    """The same reply from a Qwen model means a different pixel."""
    reply = REPLY.replace('"col": 128, "row": 93', '"col": 500, "row": 363')
    a = parse_model_action(reply, "qwen3-vl-30b-a3b-instruct")
    assert abs(a.col - 128) < 1 and abs(a.row - 93) < 1


def test_parses_a_delta_command():
    a = parse_model_action('{"action": "move_delta", "d_pos_cm": [0, -3, -2], '
                           '"gripper": "keep"}', "gpt-6-astra")
    assert a.action == "move_delta" and a.d_pos_cm == [0.0, -3.0, -2.0]


def test_delta_without_three_components_is_rejected():
    for bad in ('{"action": "move_delta"}',
                '{"action": "move_delta", "d_pos_cm": [1, 2]}'):
        try:
            parse_model_action(bad, "gpt-6-astra")
        except ValueError:
            continue
        raise AssertionError(f"expected rejection of {bad}")


def test_position_is_stated_in_centimetres_and_the_axes_are_explained():
    """A model asked for a nudge needs to know where it is and which way is which."""
    msgs = render_messages("t", {"base": FRAME}, [0.12, -0.034, 0.25], True, "-")
    user = msgs[1]["content"][0]["text"]
    assert "x=+12.0 cm" in user and "y=-3.4 cm" in user and "z=+25.0 cm" in user
    system = msgs[0]["content"]
    assert "+x is forward" in system and "+y is left" in system and "+z is up" in system


def test_feedback_is_separate_from_memory_so_they_can_be_ablated_apart():
    with_fb = render_messages("t", {"base": FRAME}, [0, 0, 0.3], True, "MEM",
                              last_outcome="you moved [0.0, -2.8, 0.0] cm")
    without = render_messages("t", {"base": FRAME}, [0, 0, 0.3], True, "MEM")
    assert "actually moved" not in without[1]["content"][0]["text"]
    assert "-2.8" in with_fb[1]["content"][0]["text"]
    assert "MEM" in without[1]["content"][0]["text"]


def test_unknown_action_is_rejected():
    for bad in ('{"action": "teleport"}', '{"action": ""}'):
        try:
            parse_model_action(bad, "gpt-6-astra")
        except ValueError:
            continue
        raise AssertionError(f"expected rejection of {bad}")


def test_pixel_outside_the_frame_is_rejected():
    reply = REPLY.replace('"col": 128', '"col": 900')
    try:
        parse_model_action(reply, "gpt-6-astra")     # pixel convention, so 900 is out
    except ValueError as e:
        assert "outside" in str(e)
        return
    raise AssertionError("expected rejection of an out-of-frame pixel")


def test_move_without_a_pixel_is_rejected():
    try:
        parse_model_action('{"action": "move_to_pixel", "height_m": 0.1}', "gpt-6-astra")
    except ValueError:
        return
    raise AssertionError("expected rejection")


def test_reply_wrapped_in_prose_and_fences_still_parses():
    a = parse_model_action(f"Sure.\n```json\n{REPLY}\n```\nHope that helps.", "gpt-6-astra")
    assert a.action == "move_to_pixel"


def test_memory_text_reaches_the_prompt_and_is_the_only_difference():
    kept, merged = EventLog(), SummarisingLog()
    for store in (kept, merged):
        for kind in ("pass_right", "pass_left", "pass_right"):
            store.record(kind, t=0)
    merged.flush()

    def build(store):
        return render_messages("swing three times", {"base": FRAME},
                               [0.0, 0.0, 0.3], True, store.read().text)

    a, b = build(kept), build(merged)
    assert a[0] == b[0]                                   # same system prompt
    text_a = a[1]["content"][0]["text"]
    text_b = b[1]["content"][0]["text"]
    assert text_a.count("pass_right") == 2                # every occurrence
    assert text_b.count("pass_right") == 1                # consolidated away
    assert a[1]["content"][1:] == b[1]["content"][1:]     # identical images


def test_frames_are_attached_as_data_uris():
    msgs = render_messages("t", {"base": FRAME, "wrist": FRAME}, [0, 0, 0.3], True, "-")
    images = [c for c in msgs[1]["content"] if c["type"] == "image_url"]
    assert len(images) == 2
    assert images[0]["image_url"]["url"].startswith("data:image/png;base64,")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"model_policy: {len(fns)} tests passed")
