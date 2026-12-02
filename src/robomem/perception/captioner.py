"""VLM captioning: frame -> text entry.

Must go through DiskCache (key = frame content hash + model + prompt), so that
swapping the memory method never re-runs perception.
"""

from __future__ import annotations

from ..core.model import Model
from ..core.types import Observation


class Captioner:
    def __init__(self, model: Model, prompt: str = "", cache=None) -> None:
        self.model = model
        self.prompt = prompt
        self.cache = cache

    def caption(self, obs: Observation) -> str:
        raise NotImplementedError

    def caption_batch(self, obss: list[Observation]) -> list[str]:
        raise NotImplementedError
