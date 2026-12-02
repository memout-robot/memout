"""Baseline 2: replicate the official RoboMemArena reference memory. Main target.

What the reference does: pick keyframes out of the most recent 5-frame window,
pile them up without a cap (K_MAX=0), and re-feed every historical keyframe as
a raw image on each call.

Its four weaknesses are exactly what explicit memory can attack, and they can
be ablated one at a time:
  - no structure (just a heap of images)
  - no revision (an object moves, the stale image stays, and they contradict)
  - no forgetting (blows up over a long horizon)
  - no querying (cannot ask "where is the spoon now")

Reference implementation:
  RoboMemArena/evaluation_benchmark/async_vlm26_reference/eval_fullvlm26_async_vlm_vla.py
"""

from ..core.memory import MemoryStore
from ..core.types import MemoryPayload, Observation


class KeyframePile(MemoryStore):
    def __init__(self, k_max: int = 0, window: int = 5, use_wrist: bool = True) -> None:
        self.k_max = k_max          # 0 = unbounded
        self.window = window
        self.use_wrist = use_wrist

    def write(self, obs: Observation) -> None:
        raise NotImplementedError

    def read(self, query: str | None = None) -> MemoryPayload:
        raise NotImplementedError
