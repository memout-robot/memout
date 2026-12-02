#!/usr/bin/env python3
"""Install or remove the managed AgenticRoboMem XPolicyLab policy shim."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


MANAGER = "agentic-robo-mem"
POLICY_NAME = "AgenticRoboMem"
MANIFEST_NAME = ".agentic_robo_mem_install.json"
REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "integrations" / "xpolicylab" / POLICY_NAME


def _target(rmbench_root: str | Path) -> Path:
    root = Path(rmbench_root).expanduser().resolve()
    policy_dir = root / "XPolicyLab" / "policy"
    if not policy_dir.is_dir():
        raise ValueError(f"not an RMBench/XPolicyLab checkout: missing {policy_dir}")
    return policy_dir / POLICY_NAME


def _source_files() -> list[Path]:
    if not SOURCE.is_dir():
        raise RuntimeError(f"integration source is missing: {SOURCE}")
    return sorted(
        path
        for path in SOURCE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _copy_manifest() -> dict:
    files = {
        str(path.relative_to(SOURCE)): _sha256(path)
        for path in _source_files()
    }
    return {
        "manager": MANAGER,
        "policy_name": POLICY_NAME,
        "source_root": str(REPO_ROOT),
        "source_commit": _source_commit(),
        "files": files,
    }


def _load_manifest(target: Path) -> dict | None:
    path = target / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _copy_matches(target: Path, manifest: dict) -> bool:
    if manifest.get("manager") != MANAGER or manifest.get("policy_name") != POLICY_NAME:
        return False
    expected = manifest.get("files")
    if not isinstance(expected, dict):
        return False
    actual_paths = {
        str(path.relative_to(target))
        for path in target.rglob("*")
        if path.is_file()
        and path.name != MANIFEST_NAME
        and "__pycache__" not in path.parts
        and path.suffix != ".pyc"
    }
    if actual_paths != set(expected):
        return False
    return all(_sha256(target / name) == digest for name, digest in expected.items())


def install(rmbench_root: str | Path, *, mode: str = "symlink") -> Path:
    """Install at exactly XPolicyLab/policy/AgenticRoboMem."""

    if mode not in {"symlink", "copy"}:
        raise ValueError("mode must be 'symlink' or 'copy'")
    target = _target(rmbench_root)
    source = SOURCE.resolve()
    if target.is_symlink():
        if target.resolve() == source and mode == "symlink":
            return target
        raise RuntimeError(f"refusing to overwrite non-matching symlink: {target}")
    if target.exists():
        manifest = _load_manifest(target) if target.is_dir() else None
        if mode == "copy" and manifest is not None and _copy_matches(target, manifest):
            current = _copy_manifest()
            if manifest["files"] == current["files"]:
                return target
        raise RuntimeError(f"refusing to overwrite unrelated or modified content: {target}")

    if mode == "symlink":
        relative_source = os.path.relpath(source, start=target.parent)
        target.symlink_to(relative_source, target_is_directory=True)
        return target

    target.mkdir()
    manifest = _copy_manifest()
    for relative in manifest["files"]:
        source_path = source / relative
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)
    (target / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return target


def remove(rmbench_root: str | Path) -> bool:
    """Remove only an exact managed symlink or an unmodified managed copy."""

    target = _target(rmbench_root)
    if target.is_symlink():
        if target.resolve() != SOURCE.resolve():
            raise RuntimeError(f"refusing to remove non-matching symlink: {target}")
        target.unlink()
        return True
    if not target.exists():
        return False
    if not target.is_dir():
        raise RuntimeError(f"refusing to remove unmanaged target: {target}")
    manifest = _load_manifest(target)
    if manifest is None or not _copy_matches(target, manifest):
        raise RuntimeError(f"refusing to remove modified or unmanaged installation: {target}")
    shutil.rmtree(target)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rmbench-root", required=True)
    parser.add_argument("--mode", choices=("symlink", "copy"), default="symlink")
    parser.add_argument("--remove", action="store_true")
    args = parser.parse_args()
    if args.remove:
        changed = remove(args.rmbench_root)
        print(json.dumps({"removed": changed, "target": str(_target(args.rmbench_root))}))
    else:
        target = install(args.rmbench_root, mode=args.mode)
        print(json.dumps({"installed": True, "mode": args.mode, "target": str(target)}))


if __name__ == "__main__":
    main()
