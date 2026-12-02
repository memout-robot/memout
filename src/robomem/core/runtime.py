"""Runtime configuration shared by workstation and cluster entrypoints.

Secrets and machine-specific paths live outside the repository.  Shell wrappers
source ``~/.config/robomem/env``; Python entrypoints load the same simple
``export NAME=value`` format so direct workstation runs behave identically.
"""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path
from typing import Iterable


_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_env_file(path: str | Path | None = None) -> Path | None:
    """Load shell-style assignments without overriding the process environment.

    Supported lines are ``NAME=value`` and ``export NAME=value`` with ordinary
    shell quoting.  Command substitutions and variable expansion are
    deliberately not evaluated: this file is for credentials and paths, not a
    general shell program.
    """
    configured = path or os.environ.get("ROBOMEM_SECRETS", "~/.config/robomem/env")
    env_path = Path(configured).expanduser()
    if not env_path.is_file():
        return None

    for lineno, raw in enumerate(env_path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            fields = shlex.split(raw, comments=True, posix=True)
        except ValueError as exc:
            raise ValueError(f"{env_path}:{lineno}: {exc}") from exc
        if not fields:
            continue
        if fields[0] == "export":
            fields = fields[1:]
        if len(fields) != 1 or "=" not in fields[0]:
            raise ValueError(
                f"{env_path}:{lineno}: expected NAME=value or export NAME=value"
            )
        name, value = fields[0].split("=", 1)
        if not _ENV_NAME.fullmatch(name):
            raise ValueError(f"{env_path}:{lineno}: invalid variable name {name!r}")
        os.environ.setdefault(name, value)
    return env_path


def first_existing_path(env_name: str, candidates: Iterable[str | Path]) -> Path | None:
    """Resolve a machine-specific path from an override or known installations."""
    override = os.environ.get(env_name)
    if override:
        return Path(override).expanduser()
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    return None
