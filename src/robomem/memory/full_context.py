"""Baseline 3: the whole trajectory in context. Upper bound.

Decision rule: if our method cannot beat it, the method is pointless;
if it scores perfectly, the benchmark is pointless.
"""

from ..core.memory import MemoryStore
from ..core.types import MemoryPayload, Observation


class FullContext(MemoryStore):
    def __init__(self, stride: int = 1) -> None:
        self.stride = stride        # frame subsampling; an all-image upper bound blows up context

    def write(self, obs: Observation) -> None:
        raise NotImplementedError

    def read(self, query: str | None = None) -> MemoryPayload:
        raise NotImplementedError
