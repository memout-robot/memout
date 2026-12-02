"""Keyframe selection: which frames are worth putting into memory.

The reference lets the VLM pick from the most recent 5-frame window (it emits
keyframe_positions). Cheap alternatives: state deltas, gripper open/close,
optical-flow thresholds. Only the cheap kind may be used inside write().
"""

from __future__ import annotations

from ..core.types import Observation


def is_keyframe(prev: Observation | None, cur: Observation) -> bool:
    """Cheap heuristic, callable from write() inside the control loop."""
    raise NotImplementedError


def select_keyframes_vlm(window: list[Observation], model=None) -> list[int]:
    """VLM-based selection. Expensive, so it may only run inside flush()."""
    raise NotImplementedError
