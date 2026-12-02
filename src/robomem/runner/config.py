"""Config loading. YAML (needs pyyaml) or JSON, with single-level `defaults:` and ${now}.

Deliberately not hydra: this project's config complexity does not justify the
mental overhead.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any


def _load_raw(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as e:                                  # pragma: no cover
        raise ImportError(
            "reading .yaml configs needs pyyaml (pip install pyyaml), or use .json"
        ) from e
    return yaml.safe_load(text) or {}


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    p = Path(path)
    cfg = _load_raw(p)
    parent = cfg.pop("defaults", None)
    if parent:
        cfg = deep_merge(_load_raw(p.parent / parent), cfg)
    return _substitute(cfg)


def _substitute(obj: Any) -> Any:
    now = time.strftime("%Y%m%d-%H%M%S")
    if isinstance(obj, dict):
        return {k: _substitute(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("${now}", now)
    return obj


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    """Command-line --set a.b=c. Values parse as JSON, falling back to a string."""
    for pair in pairs:
        key, _, raw = pair.partition("=")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        node = cfg
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return cfg
