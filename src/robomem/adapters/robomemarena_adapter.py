"""RoboMemArena policy adapter.

Contract (fixed by the benchmark, not ours to change):

    def infer_actions(self, obs, prompt, resize_size) -> np.ndarray  # [horizon, action_dim]

The official docs explicitly allow "a VLM planner that chooses a subtask,
followed by a VLA policy", so the entire memory method lives inside this adapter:

    each step obs -> memory.write(obs)
                          |
              [inline] async_planner.latest() -> subtask
                          |
              [background] memory.flush()
                          |
                          +-> VLA (pi0.5) -> action chunk

Usage:
    python scripts/run_all_tasks1_26.py \
      --adapter-spec <this_file>:build_adapter \
      --adapter-kwargs '{...}'

Template:
  RoboMemArena/evaluation_benchmark/scripts/example_policy_adapter_template.py
"""

from __future__ import annotations

from typing import Any


class RoboMemAdapter:
    def __init__(
        self,
        memory: str = "",           # a name in the memory REGISTRY
        planner_model: str = "",    # VLM checkpoint / vLLM endpoint
        vla_ckpt: str = "",         # pi0.5; TODO: confirm which (VLA_CONFIG=pi05_robomemarena)
        plan_every: int = 20,       # submit a planning request every N control steps
        run_dir: str = "",
        **kwargs: Any,
    ) -> None:
        raise NotImplementedError

    def reset(self) -> None:
        """Episode boundary: clear memory, reset the planner and the trace."""
        raise NotImplementedError

    def infer_actions(self, obs: dict[str, Any], prompt: str, resize_size: int):
        raise NotImplementedError


def build_adapter(**kwargs: Any) -> RoboMemAdapter:
    return RoboMemAdapter(**kwargs)
