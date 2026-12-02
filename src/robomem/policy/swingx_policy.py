"""A SwingXtimes policy whose pass count lives in memory, not in the policy.

The phase machine here is deliberately dull. The one interesting decision --
which side to swing to next, and whether the swinging is finished -- is answered
by querying the memory store, never by a counter the policy keeps itself. Swap
in a memory that cannot count and the policy swings the wrong number of times
and fails the episode, which is the comparison the project is for.

Passes are recorded by the policy after its own servo reports arrival, so the
event is proprioceptive. Nothing here reads the simulator's swing counter.

Geometry that has to be right, all of it measured rather than assumed:
  * the pass check is `cube_z < 0.12`, so the cube is swung *down* over a pad
  * a pass counts on a rising edge, and one too many fails the episode, so the
    cube is carried clear of both pads before release
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..memory.event_log import EventLog
from .swingx_perception import Scene

PASS_RIGHT = "pass_right"
PASS_LEFT = "pass_left"

HOVER_Z = 0.15          # above the cube before descending
GRASP_Z = 0.022         # tool at the cube's centre height
CARRY_Z = 0.20          # clear of the table while moving to the first pad
SWING_Z = 0.09          # cube below the 0.12 pass threshold, with margin
PLACE_Z = 0.035         # low enough to release without dropping far
BUTTON_APPROACH_Z = 0.12
BUTTON_PRESS_Z = 0.012


@dataclass
class Command:
    kind: Literal["waypoint", "grip"]
    pos: np.ndarray | None = None
    gripper: str = "keep"
    tol: float = 0.01
    steps: int = 20
    label: str = ""
    records: str | None = None       # event to write to memory once it lands


@dataclass
class SwingXPolicy:
    """`n_repeats` comes from the instruction ("repeating ... three times"),
    not from the environment."""

    scene: Scene
    memory: EventLog
    n_repeats: int
    phase: str = "approach"
    _done: bool = field(default=False, init=False)

    # ---- the only question that consults memory ----

    def passes(self) -> tuple[int, int]:
        return self.memory.count(PASS_RIGHT), self.memory.count(PASS_LEFT)

    def swings_finished(self) -> bool:
        right, left = self.passes()
        return right >= self.n_repeats and left >= self.n_repeats

    def next_side(self) -> str:
        """Alternate, starting on the right, using only what memory reports."""
        right, left = self.passes()
        return PASS_RIGHT if right <= left else PASS_LEFT

    # ---- phases ----

    def next_command(self) -> Command | None:
        s = self.scene
        if self.phase == "approach":
            self.phase = "descend"
            return Command("waypoint", np.r_[s.cube[:2], HOVER_Z], "open", 0.008,
                           label="above cube")
        if self.phase == "descend":
            self.phase = "grasp"
            return Command("waypoint", np.r_[s.cube[:2], GRASP_Z], "open", 0.006,
                           label="down to cube")
        if self.phase == "grasp":
            self.phase = "lift"
            return Command("grip", gripper="close", steps=20, label="close on cube")
        if self.phase == "lift":
            self.phase = "swing"
            return Command("waypoint", np.r_[s.cube[:2], CARRY_Z], "close", 0.01,
                           label="lift clear")
        if self.phase == "swing":
            if self.swings_finished():
                self.phase = "place"
            else:
                side = self.next_side()
                pad = s.right_target if side == PASS_RIGHT else s.left_target
                return Command("waypoint", np.r_[pad[:2], SWING_Z], "close", 0.01,
                               label=f"swing {side}", records=side)
        if self.phase == "place":
            self.phase = "release"
            # Back to where the cube started, which is clear of both pads, so
            # releasing cannot trip another rising edge.
            return Command("waypoint", np.r_[s.cube[:2], PLACE_Z], "close", 0.008,
                           label="carry clear and lower")
        if self.phase == "release":
            self.phase = "retreat"
            return Command("grip", gripper="open", steps=20, label="release")
        if self.phase == "retreat":
            self.phase = "above_button"
            return Command("waypoint", np.r_[s.cube[:2], HOVER_Z], "open", 0.01,
                           label="retreat")
        if self.phase == "above_button":
            self.phase = "press"
            return Command("waypoint", np.r_[s.button[:2], BUTTON_APPROACH_Z], "close",
                           0.01, label="above button")
        if self.phase == "press":
            self.phase = "done"
            return Command("waypoint", np.r_[s.button[:2], BUTTON_PRESS_Z], "close",
                           0.006, steps=60, label="press button")
        return None

    def on_landed(self, command: Command, t: float) -> None:
        """Called once a command has been executed, so memory sees the pass."""
        if command.records:
            self.memory.record(command.records, t=t)
