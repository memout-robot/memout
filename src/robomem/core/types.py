"""Shared data types.

Design rule: keep Observation close to the raw benchmark obs and avoid
over-abstracting. Representation changes belong in the perception layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Observation:
    """One control step. Field names mirror RoboMemArena obs keys."""

    t: float                      # step index / relative time within the episode
    episode_id: str
    rgb: Any | None = None        # agentview_rgb
    wrist: Any | None = None      # eye_in_hand_rgb
    state: Any | None = None      # ee_states / gripper_states / joint_states
    lang: str | None = None       # current task prompt, if any
    meta: dict = field(default_factory=dict)
    views: dict[str, Any] = field(default_factory=dict)
    depth: dict[str, Any] = field(default_factory=dict)
    camera: dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryPayload:
    """What a memory read returns, to be injected into the model context.

    `latent` exists for the recurrent / memory-token route; unused on the
    current training-free route, but kept so the interface survives a pivot back.
    """

    text: str | None = None
    images: list[Any] | None = None
    latent: Any | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Plan:
    """Output of the high-level planner."""

    subtask: str                  # instruction string handed to the VLA
    step_idx: int = -1            # which observation step this plan was computed from
    staleness: int = 0            # how many steps behind it was when consumed
    meta: dict = field(default_factory=dict)
