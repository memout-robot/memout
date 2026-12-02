"""Benchmark adapter layer. No benchmark is reimplemented here, only adapted."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY: dict[str, str] = {
    "robomemarena": "robomem.envs.robomemarena:RoboMemArenaEnv",
    "robomme": "robomem.envs.robomme:RoboMMEEnv",
    "rmbench": "robomem.envs.rmbench:RMBenchEnv",
}


def build(name: str, **kwargs: Any):
    if name not in _LAZY:
        raise KeyError(f"unknown env: {name!r}; available: {sorted(_LAZY)}")
    mod_path, cls_name = _LAZY[name].split(":")
    return getattr(importlib.import_module(mod_path), cls_name)(**kwargs)
