"""Parsing for RoboMME's grounded_subgoal annotations.

The labels look like:

    "pick up the red cube at <64, 113>"
    "move to the top of the right-side target at <77, 79> for the first time"

Two conventions in here are easy to get backwards, and both fail silently.

**The pair is <row, col>, not <x, y>.** Verified on SwingXtimes episode 1000:
the label says <64, 113> and an HSV mask puts the red cube's centroid at
col 113.0, row 64.2 in the 256x256 base_camera frame. Reading it as <x, y>
mirrors every target about the diagonal.

**"right-side" is the smaller column.** In the same episode the right-side
target is <77, 79> and the left-side target is <86, 181>, so the side named in
the text is the opposite side of the image. The camera faces the robot.

Some steps carry no coordinates at all -- roughly a quarter -- so callers must
handle None. "put the red cube on the table" is one such label.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

IMAGE_SIZE = 256

_COORD = re.compile(r"<\s*(-?\d+)\s*,\s*(-?\d+)\s*>")


@dataclass(frozen=True)
class Pixel:
    """A point in the 256x256 base_camera image, stored the way images index."""

    col: int      # x, horizontal
    row: int      # y, vertical

    def as_xy(self) -> tuple[int, int]:
        return self.col, self.row

    def in_bounds(self, size: int = IMAGE_SIZE) -> bool:
        return 0 <= self.col < size and 0 <= self.row < size


def parse_grounded(grounded_subgoal: str) -> Pixel | None:
    """Pull the target pixel out of a grounded_subgoal label.

    The annotation writes <row, col>, so the numbers are swapped on the way in.
    """
    m = _COORD.search(grounded_subgoal or "")
    if not m:
        return None
    row, col = int(m.group(1)), int(m.group(2))
    return Pixel(col=col, row=row)


def strip_coordinates(grounded_subgoal: str) -> str:
    """The same instruction with the coordinates removed, for prompting a model
    that is supposed to locate the target itself."""
    return _COORD.sub("", grounded_subgoal or "").replace(" at  ", " ").replace("  ", " ").strip()
