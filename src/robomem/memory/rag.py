"""Baseline 4: vector retrieval. Conventional comparison.

caption -> embedding -> top-k. Embedding calls go through DiskCache.
"""

from ..core.memory import MemoryStore
from ..core.tools import Tool
from ..core.types import MemoryPayload, Observation


class RagMemory(MemoryStore):
    def __init__(self, k: int = 20, embed_model: str = "") -> None:
        self.k = k
        self.embed_model = embed_model

    def write(self, obs: Observation) -> None:
        raise NotImplementedError

    def read(self, query: str | None = None) -> MemoryPayload:
        raise NotImplementedError

    def tools(self) -> list[Tool]:
        # search(query, k) -- used by the offline QA track
        raise NotImplementedError
