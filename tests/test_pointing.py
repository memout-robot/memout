"""Coordinate conventions, pinned against a real model's answers.

Run:  .venv/bin/python tests/test_pointing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.policy.pointing import convention_for, in_frame, to_pixels  # noqa: E402

# What qwen3-vl-30b-a3b-instruct answered for tests/data/swingx_ep1000_seg0.png,
# against the ground truth that frame's annotation and a colour mask give.
QWEN_ANSWERS = {
    "red cube": ((428, 260), (113, 64)),
    "button": ((578, 260), (151, 67)),
    "right pad": ((310, 290), (83, 83)),
}


def test_qwen_answers_land_on_the_objects_once_normalised():
    for name, (reported, truth) in QWEN_ANSWERS.items():
        col, row = to_pixels(*reported, 256, "normalised_1000")
        assert abs(col - truth[0]) < 14 and abs(row - truth[1]) < 14, (name, col, row)


def test_convention_is_looked_up_by_model_family():
    assert convention_for("qwen3-vl-30b-a3b-instruct") == "normalised_1000"
    assert convention_for("gpt-6-astra") == "pixels"
    assert convention_for("something-unknown") == "auto"


def test_pixel_models_pass_through_unchanged():
    assert to_pixels(113, 64, 256, "pixels") == (113.0, 64.0)


def test_auto_detects_normalised_values_that_cannot_be_pixels():
    col, row = to_pixels(428, 260, 256, "auto")
    assert abs(col - 109.6) < 0.1 and abs(row - 66.6) < 0.1


def test_auto_leaves_in_frame_values_alone():
    assert to_pixels(113, 64, 256, "auto") == (113.0, 64.0)


def test_reading_normalised_as_pixels_leaves_the_frame():
    """The failure this module exists to prevent."""
    assert not in_frame(*to_pixels(428, 260, 256, "pixels"), 256)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"pointing: {len(fns)} tests passed")
