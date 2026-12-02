"""Memory method plug-in layer.

Baseline ladder (see DESIGN 7):
  0 no_memory        lower bound                       [implemented]
  1 sliding_window   naive lower bound                 [implemented]
  2 keyframe_pile    official reference; main target
  3 full_context     upper bound
  4 rag              conventional comparison
  4b event_log        count-preserving append-only log     [implemented]
  4c summarising_log  the same log, consolidated           [implemented, a foil]
  5 agentic          this project's method, undecided

Rule: measure the baselines before touching the method.
"""

from __future__ import annotations

import importlib
from typing import Any

# name -> "module:ClassName". Lazy so that listing a name does not drag in torch.
_LAZY: dict[str, str] = {
    "no_memory": "robomem.memory.no_memory:NoMemory",
    "sliding_window": "robomem.memory.sliding_window:SlidingWindow",
    "keyframe_pile": "robomem.memory.keyframe_pile:KeyframePile",
    "full_context": "robomem.memory.full_context:FullContext",
    "rag": "robomem.memory.rag:RagMemory",
    "event_log": "robomem.memory.event_log:EventLog",
    "summarising_log": "robomem.memory.event_log:SummarisingLog",
    "agentic": "robomem.memory.agentic:AgenticMemory",
}

REGISTRY: dict[str, type] = {}


def register(name: str):
    """Decorator registering a custom MemoryStore subclass."""

    def deco(cls):
        REGISTRY[name] = cls
        return cls

    return deco


def resolve(name: str) -> type:
    if name in REGISTRY:
        return REGISTRY[name]
    if name not in _LAZY:
        raise KeyError(
            f"unknown memory: {name!r}; available: {sorted(set(_LAZY) | set(REGISTRY))}"
        )
    mod_path, cls_name = _LAZY[name].split(":")
    return getattr(importlib.import_module(mod_path), cls_name)


def build(name: str, **kwargs: Any):
    return resolve(name)(**kwargs)
