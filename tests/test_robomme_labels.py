"""Tests for the grounded_subgoal convention.

The row/col swap is verified against a real frame in
tests/data/swingx_ep1000_seg0.png, so the convention cannot drift silently.

Run:  .venv/bin/python tests/test_robomme_labels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.envs.robomme_labels import parse_grounded, strip_coordinates  # noqa: E402

FRAME = Path(__file__).parent / "data" / "swingx_ep1000_seg0.png"


def test_pair_is_row_col_not_xy():
    p = parse_grounded("pick up the red cube at <64, 113>")
    assert (p.row, p.col) == (64, 113)
    assert p.as_xy() == (113, 64)


def test_missing_coordinates_return_none():
    assert parse_grounded("put the red cube on the table") is None
    assert parse_grounded("") is None


def test_right_side_label_is_the_smaller_column():
    """The text names the robot's side, which is the opposite side of the image."""
    right = parse_grounded("move to the top of the right-side target at <77, 79>")
    left = parse_grounded("move to the top of the left-side target at <86, 181>")
    assert right.col < left.col


def test_strip_coordinates_leaves_a_clean_instruction():
    out = strip_coordinates("move to the top of the right-side target at <77, 79> for the first time")
    assert "<" not in out and out.endswith("for the first time")


def test_convention_matches_a_real_frame():
    """The red cube's centroid in a real SwingXtimes frame must land on the label."""
    if not FRAME.exists():
        print(f"  skip  {FRAME.name} not present")
        return
    import cv2 as cv
    import numpy as np

    hsv = cv.cvtColor(cv.imread(str(FRAME)), cv.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    mask = ((h < 8) | (h > 172)) & (s > 200) & (v > 120)
    rows, cols = np.nonzero(mask)

    label = parse_grounded("pick up the red cube at <64, 113>")
    assert abs(cols.mean() - label.col) < 3, (cols.mean(), label.col)
    assert abs(rows.mean() - label.row) < 3, (rows.mean(), label.row)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"robomme_labels: {len(fns)} tests passed")
