"""Content-addressed disk cache.

Every LLM / VLM / embedding call goes through here, keyed by
hash(model, prompt, params). Swapping the memory method must not force a
re-run of perception: ingestion cost is paid once.
"""

from __future__ import annotations

import functools
import hashlib
import pickle
from pathlib import Path
from typing import Any


def _stable_repr(obj: Any) -> bytes:
    """Stable serialization of call arguments. Arrays/bytes hash by content, not identity."""
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj)
    if hasattr(obj, "tobytes") and hasattr(obj, "shape"):      # numpy-like
        return f"arr{obj.shape}{obj.dtype}".encode() + obj.tobytes()
    if isinstance(obj, dict):
        return b"{" + b",".join(
            _stable_repr(k) + b":" + _stable_repr(v) for k, v in sorted(obj.items())
        ) + b"}"
    if isinstance(obj, (list, tuple)):
        return b"[" + b",".join(_stable_repr(v) for v in obj) + b"]"
    return repr(obj).encode()


def cache_key(**parts: Any) -> str:
    return hashlib.sha256(_stable_repr(parts)).hexdigest()


class DiskCache:
    """Sharded on disk to avoid hundreds of thousands of files in one directory."""

    def __init__(self, root: str | Path, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.pkl"

    def get(self, key: str) -> Any | None:
        if not self.enabled:
            return None
        p = self._path(key)
        if not p.exists():
            self.misses += 1
            return None
        self.hits += 1
        with p.open("rb") as f:
            return pickle.load(f)

    def put(self, key: str, value: Any) -> None:
        if not self.enabled:
            return
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(value, f)
        tmp.replace(p)                      # atomic, so concurrent runs never read a partial file

    def memoize(self, fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            key = cache_key(fn=fn.__qualname__, args=args, kwargs=kwargs)
            hit = self.get(key)
            if hit is not None:
                return hit
            out = fn(*args, **kwargs)
            self.put(key, out)
            return out

        return wrapper
