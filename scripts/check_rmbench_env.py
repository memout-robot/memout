#!/usr/bin/env python3
"""Read-only RMBench and dual-Franka environment preflight."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import subprocess
from pathlib import Path
from typing import Sequence

import yaml

from robomem.core.runtime import first_existing_path, load_env_file


OFFICIAL_EVALUATOR = Path("scripts/eval_policy_xpolicylab.py")
FRANKA_CONFIG = Path("assets/embodiments/franka-panda/config.yml")
TASK_LIST = Path("env_cfg/eval/all_tasks.yml")


def _repo_candidates() -> tuple[Path, ...]:
    repo_parent = Path(__file__).resolve().parents[2]
    return (repo_parent / "RMBench", Path.home() / "repos" / "RMBench")


def resolve_rmbench_root(explicit: str | None = None) -> Path:
    """Resolve and validate an RMBench checkout without changing it."""
    path = Path(explicit).expanduser() if explicit else first_existing_path(
        "RMBENCH_ROOT", _repo_candidates()
    )
    if path is None:
        raise FileNotFoundError(
            "RMBench checkout not found; set RMBENCH_ROOT or pass --root"
        )
    path = path.resolve()
    entrypoint = path / OFFICIAL_EVALUATOR
    if not entrypoint.is_file():
        raise FileNotFoundError(
            f"invalid RMBench root {path}: missing {OFFICIAL_EVALUATOR}"
        )
    return path


def _command_version(command: list[str], *, timeout_s: float = 5.0) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return f"unavailable ({type(exc).__name__})"
    text = (result.stdout or result.stderr).strip()
    if result.returncode != 0:
        first_line = text.splitlines()[0] if text else f"exit {result.returncode}"
        return f"unavailable ({first_line})"
    return text.splitlines()[0] if text else "available"


def _git_commit(path: Path) -> str:
    if not (path / ".git").exists():
        return "unavailable"
    return _command_version(["git", "-C", str(path), "rev-parse", "HEAD"])


def _task_names(path: Path) -> list[str]:
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    tasks = data.get("tasks", [])
    return [str(task) for task in tasks] if isinstance(tasks, list) else []


def inspect_rmbench(root: Path) -> dict:
    """Return a serializable report. This function performs no writes."""
    root = Path(root).resolve()
    franka_config = root / FRANKA_CONFIG
    xpolicylab_root = root / "XPolicyLab"
    task_list = root / TASK_LIST

    cuda = _command_version(
        ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"]
    )
    vulkan = _command_version(["vulkaninfo", "--summary"])
    curobo = "available" if importlib.util.find_spec("curobo") is not None else "unavailable"

    missing: list[str] = []
    if not franka_config.is_file():
        missing.append("franka_assets")
    if not xpolicylab_root.is_dir():
        missing.append("xpolicylab")
    if not task_list.is_file():
        missing.append("task_list")
    if cuda.startswith("unavailable"):
        missing.append("cuda")
    if vulkan.startswith("unavailable"):
        missing.append("vulkan")
    if curobo == "unavailable":
        missing.append("curobo")

    return {
        "ready": not missing,
        "missing": missing,
        "versions": {
            "python": platform.python_version(),
            "cuda": cuda,
            "vulkan": vulkan,
            "rmbench_commit": _git_commit(root),
            "xpolicylab_commit": _git_commit(xpolicylab_root),
            "curobo": curobo,
        },
        "paths": {
            "rmbench_root": str(root),
            "official_evaluator": str(root / OFFICIAL_EVALUATOR),
            "franka_config": str(franka_config),
            "xpolicylab_root": str(xpolicylab_root),
            "task_list": str(task_list),
        },
        "tasks": _task_names(task_list),
        "asset_command": f"cd {root} && bash scripts/_download_assets.sh",
        "note": (
            "If the official asset bundle still lacks franka-panda, obtain that embodiment "
            "from the RMBench/RoboTwin release matching this checkout; do not substitute "
            "unversioned assets."
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", help="RMBench checkout; otherwise use RMBENCH_ROOT")
    parser.add_argument("--json", action="store_true", help="print the complete JSON report")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_env_file()
    args = build_parser().parse_args(argv)
    try:
        root = resolve_rmbench_root(args.root)
        report = inspect_rmbench(root)
    except FileNotFoundError as exc:
        report = {
            "ready": False,
            "missing": ["rmbench_root"],
            "versions": {"python": platform.python_version()},
            "paths": {},
            "tasks": [],
            "error": str(exc),
        }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"RMBench ready: {report['ready']}")
        if report["missing"]:
            print("Missing: " + ", ".join(report["missing"]))
        if report.get("asset_command") and "franka_assets" in report["missing"]:
            print("Official asset command: " + report["asset_command"])
            print(report["note"])
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
