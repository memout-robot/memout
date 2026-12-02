#!/usr/bin/env python3
"""Run a sequential, immutable, resumable RMBench Franka evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

from robomem.core.runtime import load_env_file
from robomem.runner.config import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_TASKS = (
    "battery_try",
    "blocks_ranking_try",
    "cover_blocks",
    "observe_and_pickup",
    "place_block_mat",
    "press_button",
    "put_back_block",
    "rearrange_blocks",
    "swap_T",
    "swap_blocks",
)
MEMORY_MODES = {"no_memory", "symbolic_memory", "symbolic_visual_memory"}
COMPATIBILITY_KEYS = (
    "task",
    "seeds",
    "policy_name",
    "protocol",
    "model",
    "memory_mode",
    "embodiment",
    "action_type",
    "task_config_sha256",
    "grasp_refinement",
    "budget",
    "agent_config_sha256",
    "franka_execution",
    "evaluator",
)

FRANKA_EXECUTION_DEFAULTS = {
    "max_chunk_steps": 8,
    "max_phase_replans": 12,
    "max_cartesian_step_m": 0.04,
    "close_settle_steps": 40,
    "pregrasp_clearance_m": 0.10,
    "approach_clearance_m": 0.02,
    "tool_contact_offset_m": 0.12,
    "top_down_tilt_rad": 0.10,
    "lift_distance_m": 0.10,
    "attachment_tolerance_m": 0.04,
    "minimum_lift_progress_m": 0.01,
    "place_containment_tolerance_m": 0.005,
    "reference_ambiguity_margin_m": 0.02,
}
EVALUATOR_DEFAULTS = {
    "instruction_type": "seen",
    "expert_check": True,
    "frequency": 30,
    "timeout_s": 1200,
    "eval_batch": True,
    "num_workers": 1,
    "max_seed_attempts": 20,
    # A timed-out evaluator is a harness hang, not a policy outcome: the seed
    # is run again from scratch up to this many times.
    "hang_retries": 2,
}


@dataclass(frozen=True)
class PreparedRun:
    run_dir: Path
    manifest: dict[str, Any]
    task_config_name: str
    installed_task_config: Path


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


# RMBench env_cfg names: the official dual-arm ALOHA and the two-Panda composition.
EMBODIMENTS = frozenset({"aloha_agilex", "franka"})


def validate_config(config: dict[str, Any]) -> None:
    if config.get("task") not in OFFICIAL_TASKS:
        raise ValueError(
            "task must be an official RMBench task: " + ", ".join(OFFICIAL_TASKS)
        )
    if config.get("memory_mode") not in MEMORY_MODES:
        raise ValueError(f"memory_mode must be one of {sorted(MEMORY_MODES)}")
    if config.get("embodiment") not in EMBODIMENTS:
        raise ValueError(f"embodiment must be one of {sorted(EMBODIMENTS)}")
    if config.get("action_type") != "ee":
        raise ValueError("the Franka adapter currently requires action_type='ee'")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("every seed must be an integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    max_seed_attempts = config.get(
        "max_seed_attempts", EVALUATOR_DEFAULTS["max_seed_attempts"]
    )
    if (
        isinstance(max_seed_attempts, bool)
        or not isinstance(max_seed_attempts, int)
        or max_seed_attempts < 1
    ):
        raise ValueError("max_seed_attempts must be a positive integer")
    hang_retries = config.get("hang_retries", EVALUATOR_DEFAULTS["hang_retries"])
    if isinstance(hang_retries, bool) or not isinstance(hang_retries, int) or hang_retries < 0:
        raise ValueError("hang_retries must be a non-negative integer")
    if config.get("eval_batch", EVALUATOR_DEFAULTS["eval_batch"]) is not True:
        raise ValueError("RMBench evaluation requires eval_batch=true")
    if config.get("num_workers", EVALUATOR_DEFAULTS["num_workers"]) != 1:
        raise ValueError("RMBench evaluation currently requires num_workers=1")
    model = config.get("model")
    if not isinstance(model, dict) or not model.get("model"):
        raise ValueError("model.model is required")
    decision_protocol = config.get("decision_protocol")
    if decision_protocol is not None:
        from robomem.integrations.rmbench_protocol import ProtocolConfig

        ProtocolConfig.from_config(decision_protocol)
    refinement = config.get("grasp_refinement")
    if refinement is not None and not isinstance(refinement, dict):
        raise ValueError("grasp_refinement must be an object")
    if refinement is not None and str(refinement.get("mode", "")).strip().lower() in (
        "disabled",
        "none",
    ):
        refinement = None
    if refinement is not None:
        if refinement.get("mode") != "wrist_rgbd":
            raise ValueError("grasp_refinement.mode must be 'wrist_rgbd' or 'disabled'")
        if refinement.get("active_wrist_only", True) is not True:
            raise ValueError("grasp_refinement requires active_wrist_only=true")
        budget = config.get("budget")
        if not isinstance(budget, dict) or not any(
            budget.get(name) is not None
            for name in (
                "max_model_calls",
                "max_tokens",
                "max_cost_usd",
                "max_latency_s",
            )
        ):
            raise ValueError("wrist_rgbd refinement requires explicit model/cost limits")


def resolve_paths(
    config: dict[str, Any],
    rmbench_root: str | Path | None = None,
    run_root: str | Path | None = None,
) -> tuple[Path, Path]:
    configured_rmbench = rmbench_root or config.get("rmbench_root") or os.environ.get(
        "RMBENCH_ROOT"
    )
    configured_runs = run_root or config.get("run_root") or os.environ.get(
        "ROBOMEM_RUN_ROOT"
    )
    if not configured_rmbench:
        raise ValueError("set rmbench_root, RMBENCH_ROOT, or --rmbench-root")
    if not configured_runs:
        raise ValueError("set run_root, ROBOMEM_RUN_ROOT, or --run-root")
    rmbench = Path(str(configured_rmbench)).expanduser().resolve()
    evaluator = rmbench / "scripts" / "eval_policy_xpolicylab.py"
    if not evaluator.is_file():
        raise ValueError(f"invalid RMBench root; missing {evaluator}")
    return rmbench, Path(str(configured_runs)).expanduser().resolve()


def _task_config_source(config: dict[str, Any]) -> Path:
    raw = config.get("task_config_source")
    if not raw:
        raise ValueError("task_config_source is required")
    path = Path(str(raw)).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"task config source does not exist: {path}")
    return path


def _public_model_config(model: dict[str, Any]) -> dict[str, Any]:
    allowed = (
        "backend",
        "provider",
        "base_url",
        "model",
        "key_env",
        "reasoning",
        "max_tokens",
        "temperature",
    )
    public = {key: model[key] for key in allowed if key in model}
    forbidden = ("api_key", "authorization", "secret", "token_value")
    lowered = json.dumps(public, ensure_ascii=False).lower()
    if any(name in lowered for name in forbidden):
        raise ValueError("model config contains a secret-bearing field")
    return public


def _effective_settings(
    config: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    return {key: config.get(key, default) for key, default in defaults.items()}


def _manifest(config: dict[str, Any], rmbench: Path, task_config_hash: str) -> dict[str, Any]:
    franka_execution = _effective_settings(config, FRANKA_EXECUTION_DEFAULTS)
    evaluator = _effective_settings(config, EVALUATOR_DEFAULTS)
    protocol_snapshot = {
        "task": config["task"],
        "seeds": list(config["seeds"]),
        "model": _public_model_config(config["model"]),
        "memory_mode": config["memory_mode"],
        "embodiment": config["embodiment"],
        "action_type": config["action_type"],
        "grasp_refinement": dict(config.get("grasp_refinement") or {}),
        "budget": dict(config.get("budget") or {}),
        "perception": dict(config.get("perception") or {}),
        "franka_execution": franka_execution,
        "evaluator": evaluator,
    }
    config_hash = hashlib.sha256(
        json.dumps(
            protocol_snapshot,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 1,
        "created_at": _now(),
        "name": str(config.get("name") or "rmbench_run"),
        "task": config["task"],
        "seeds": list(config["seeds"]),
        "policy_name": str(config.get("policy_name") or "AgenticRoboMem"),
        "protocol": str(config.get("protocol") or "ws"),
        "host": str(config.get("host") or "localhost"),
        "port": int(config.get("port") or 6000),
        "model": _public_model_config(config["model"]),
        "memory_mode": config["memory_mode"],
        "embodiment": config["embodiment"],
        "action_type": config["action_type"],
        "grasp_refinement": protocol_snapshot["grasp_refinement"],
        "budget": protocol_snapshot["budget"],
        "franka_execution": franka_execution,
        "evaluator": evaluator,
        "agent_config_sha256": config_hash,
        "task_config_sha256": task_config_hash,
        "rmbench_commit": _git_commit(rmbench),
        "agentic_robo_mem_commit": _git_commit(REPO_ROOT),
        "sequential": True,
    }


def _mismatches(existing: dict[str, Any], requested: dict[str, Any]) -> list[str]:
    return [
        key
        for key in COMPATIBILITY_KEYS
        if existing.get(key) != requested.get(key)
    ]


def _install_task_config(source: Path, rmbench: Path, name: str) -> Path:
    target = rmbench / "env_cfg" / "task_config" / f"{name}.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = source.read_bytes()
    if target.exists():
        if target.read_bytes() != content:
            raise RuntimeError(f"managed task config name collision: {target}")
        return target
    temporary = target.with_suffix(".yml.tmp")
    temporary.write_bytes(content)
    temporary.replace(target)
    return target


def prepare_run(config: dict[str, Any], rmbench: Path, run_root: Path) -> PreparedRun:
    validate_config(config)
    rmbench = Path(rmbench).resolve()
    run_root = Path(run_root).resolve()
    source = _task_config_source(config)
    task_hash = _sha256(source)
    task_config_name = f"agentic_robomem_{task_hash[:12]}"
    run_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(config.get("name") or "rmbench_run"))
    run_dir = run_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    requested = _manifest(config, rmbench, task_hash)
    manifest_path = run_dir / "manifest.json"
    existing = _read_json(manifest_path)
    if existing is None:
        _atomic_json(manifest_path, requested)
        manifest = requested
    else:
        mismatches = _mismatches(existing, requested)
        if mismatches:
            raise RuntimeError(
                "refusing incompatible resume; changed settings: " + ", ".join(mismatches)
            )
        manifest = existing

    snapshot = run_dir / "task_config.yml"
    if snapshot.exists() and snapshot.read_bytes() != source.read_bytes():
        raise RuntimeError(f"task config snapshot changed inside run: {snapshot}")
    if not snapshot.exists():
        temporary = snapshot.with_suffix(".yml.tmp")
        temporary.write_bytes(source.read_bytes())
        temporary.replace(snapshot)
    installed = _install_task_config(source, rmbench, task_config_name)
    return PreparedRun(run_dir, manifest, task_config_name, installed)


def build_eval_command(
    config: dict[str, Any],
    rmbench: Path,
    task_config_name: str,
    *,
    seed: int,
    python: str = sys.executable,
) -> list[str]:
    validate_config(config)
    return [
        python,
        "-u",
        str(Path(rmbench).resolve() / "scripts" / "eval_policy_xpolicylab.py"),
        "--bench_name",
        "RMBench",
        "--task_name",
        config["task"],
        "--env_cfg_type",
        config["embodiment"],
        "--policy_name",
        str(config.get("policy_name") or "AgenticRoboMem"),
        "--host",
        str(config.get("host") or "localhost"),
        "--port",
        str(int(config.get("port") or 6000)),
        "--protocol",
        str(config.get("protocol") or "ws"),
        "--root_dir",
        str(Path(rmbench).resolve()),
        "--seed",
        str(int(seed)),
        "--task_config",
        task_config_name,
        "--test_num",
        "1",
        "--eval_batch",
        "true",
        "--num_workers",
        str(int(config.get("num_workers", EVALUATOR_DEFAULTS["num_workers"]))),
        "--max_seed_attempts",
        str(
            int(
                config.get(
                    "max_seed_attempts", EVALUATOR_DEFAULTS["max_seed_attempts"]
                )
            )
        ),
        "--instruction_type",
        str(config.get("instruction_type") or "seen"),
        "--expert_check",
        str(bool(config.get("expert_check", True))).lower(),
        "--frequency",
        str(int(config.get("frequency") or 30)),
        "--additional_info",
        f"action_type={config['action_type']}",
    ]


def evaluator_environment(
    run_dir: Path,
    *,
    environ: dict[str, str] | None = None,
    bundled_executable: Path | None = None,
) -> dict[str, str]:
    """Return an evaluator environment with a working ``ffmpeg`` command.

    RMBench starts ffmpeg by command name whenever evaluation video logging is
    enabled.  Some conda environments ship imageio-ffmpeg's static binary under
    a versioned filename instead, so expose it through a run-local symlink
    without modifying the benchmark checkout or the user's environment.
    """

    environment = dict(os.environ if environ is None else environ)
    if shutil.which("ffmpeg", path=environment.get("PATH")):
        return environment
    if bundled_executable is None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError(
                "RMBench video logging requires ffmpeg; install ffmpeg or imageio-ffmpeg"
            ) from exc
        bundled_executable = Path(imageio_ffmpeg.get_ffmpeg_exe())
    bundled_executable = Path(bundled_executable).expanduser().resolve()
    if not bundled_executable.is_file():
        raise RuntimeError(f"ffmpeg executable does not exist: {bundled_executable}")

    tool_dir = Path(run_dir).resolve() / ".tools"
    tool_dir.mkdir(parents=True, exist_ok=True)
    shim = tool_dir / "ffmpeg"
    if shim.is_symlink() and shim.resolve() != bundled_executable:
        shim.unlink()
    elif shim.exists() and not shim.is_symlink():
        raise RuntimeError(f"refusing to replace non-symlink ffmpeg shim: {shim}")
    if not shim.exists():
        shim.symlink_to(bundled_executable)
    current_path = environment.get("PATH", "")
    environment["PATH"] = str(tool_dir) + (os.pathsep + current_path if current_path else "")
    return environment


def parse_evaluator_outcome(text: str) -> dict[str, Any]:
    """Extract the official task outcome separately from evaluator process status."""

    clean_text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    rates = re.findall(
        r"Final (?:batch )?success rate:\s*(\d+)\s*/\s*(\d+)", clean_text
    )
    artifacts = re.findall(r"Data has been saved to\s+([^\r\n]+)", clean_text)
    evaluated = re.findall(
        r"\|\s*seed=(\d+)\s*\|\s*success=(?:True|False)\s*\|", clean_text
    )
    expert_skips = []
    for match in re.finditer(
        r"error occurs during expert check!\s*seed=(\d+)\s*err=([^\r\n]+)",
        clean_text,
    ):
        error = match.group(2).strip()
        reason = (
            "expert_infeasible"
            if "target_pose cannot be None" in error
            else "expert_error"
        )
        expert_skips.append(
            {"seed": int(match.group(1)), "reason": reason, "error": error}
        )
    metadata: dict[str, Any] = {}
    if evaluated:
        metadata["evaluated_seed"] = int(evaluated[-1])
    if expert_skips:
        metadata["skipped_seed_count"] = len(expert_skips)
        metadata["expert_skips"] = expert_skips
    if not rates:
        return {
            "evaluator_success": None,
            "success_count": None,
            "trial_count": None,
            "result_artifact": artifacts[-1].strip() if artifacts else None,
            **metadata,
        }
    successes, trials = (int(value) for value in rates[-1])
    return {
        "evaluator_success": trials > 0 and successes == trials,
        "success_count": successes,
        "trial_count": trials,
        "result_artifact": artifacts[-1].strip() if artifacts else None,
        **metadata,
    }


def seed_is_finished(summary: dict[str, Any]) -> bool:
    """Completed, or out of time while the policy was still acting (a failure)."""

    if summary.get("status") == "timeout":
        return True
    return summary.get("status") == "completed" and summary.get("returncode") == 0


def pending_seeds(run_dir: Path, seeds: list[int]) -> list[int]:
    pending = []
    for seed in seeds:
        summary = _read_json(Path(run_dir) / "seeds" / f"seed_{seed:06d}" / "summary.json")
        if not summary or not seed_is_finished(summary):
            pending.append(seed)
    return pending


def initial_attempt_ledger(seed_dir: Path) -> tuple[list[dict[str, Any]], int]:
    persisted = _read_json(seed_dir / "attempts.json") or {}
    attempts = []
    known = set()
    for item in persisted.get("attempts", []):
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("attempt"))
        except (TypeError, ValueError):
            continue
        if number < 1:
            continue
        normalized = dict(item)
        normalized["attempt"] = number
        normalized.setdefault("log", f"attempt_{number:03d}.log")
        if normalized.get("status") == "running":
            normalized["status"] = "interrupted_process"
        attempts.append(normalized)
        known.add(number)
    for path in seed_dir.glob("attempt_*.log"):
        match = re.fullmatch(r"attempt_(\d+)\.log", path.name)
        if not match:
            continue
        number = int(match.group(1))
        if number not in known:
            attempts.append(
                {
                    "attempt": number,
                    "status": "interrupted_process",
                    "log": path.name,
                }
            )
    attempts.sort(key=lambda item: item["attempt"])
    return attempts, max((item["attempt"] for item in attempts), default=0) + 1


def _write_aggregate(run_dir: Path, seeds: list[int]) -> dict[str, Any]:
    summaries = []
    for seed in seeds:
        value = _read_json(run_dir / "seeds" / f"seed_{seed:06d}" / "summary.json")
        if value:
            summaries.append(value)
    aggregate = {
        "updated_at": _now(),
        "expected_seeds": len(seeds),
        "recorded_seeds": len(summaries),
        "completed_seeds": sum(item.get("status") == "completed" for item in summaries),
        "failed_seeds": sum(item.get("status") == "process_error" for item in summaries),
        "successful_seeds": sum(
            item.get("evaluator_success") is True for item in summaries
        ),
        "unsuccessful_seeds": sum(
            item.get("evaluator_success") is False for item in summaries
        ),
        "seeds": summaries,
    }
    _atomic_json(run_dir / "summary.json", aggregate)
    return aggregate



def _run_process_group(command, *, cwd, env, stream, timeout_s: float) -> int:
    """Run the evaluator in its own process group; on timeout stop the group.

    The evaluator spawns simulator workers with multiprocessing.  Killing
    only the main process on a timeout left them running and connected to
    the policy server, where they fed it observations from a finished
    episode in the middle of the next one.  Returns 124 on timeout.
    """

    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=stream,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        return process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _stop_process_group(process)
        return HANG_RETURNCODE
    finally:
        # the sweep itself being stopped must not leave the group running
        if process.poll() is None:
            _stop_process_group(process)


def _stop_process_group(process) -> None:
    for sig, grace_s in ((signal.SIGTERM, 15.0), (signal.SIGKILL, 15.0)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace_s)
            return
        except subprocess.TimeoutExpired:
            continue

HANG_RETURNCODE = 124


# A timed-out attempt whose policy trace was still growing this recently is a
# slow episode (the policy outcome), not a hang.  A hung policy call writes
# nothing while the evaluator waits for its reply.
HANG_QUIET_S = 300.0


def _touched_episodes(policy_task_root: Path | None, started: float) -> dict[Path, float]:
    """Policy episode directories written since ``started``, with their last write."""

    if policy_task_root is None or not policy_task_root.is_dir():
        return {}
    touched = {}
    for path in sorted(policy_task_root.iterdir()):
        if not path.is_dir() or ".hung_attempt_" in path.name:
            continue
        last = max([path.stat().st_mtime] + [child.stat().st_mtime for child in path.iterdir()])
        if last >= started:
            touched[path] = last
    return touched


def attempt_was_hung(policy_task_root: Path | None, started: float, now: float | None = None) -> bool:
    """A timed-out attempt is hung unless its policy episode was still being written."""

    touched = _touched_episodes(policy_task_root, started)
    if not touched:
        return True
    return (time.time() if now is None else now) - max(touched.values()) > HANG_QUIET_S


def quarantine_hung_episodes(policy_task_root: Path | None, started: float, attempt: int) -> list[str]:
    """Move the policy episode directories a hung attempt wrote out of the way.

    The rerun must start from an empty episode directory; otherwise the hung
    attempt's trace, events and frames mix with the rerun's.  The evaluator
    does not report the episode id of an attempt it never finished, so every
    episode directory touched since the attempt started is moved.
    """

    moved = []
    for path in _touched_episodes(policy_task_root, started):
        target = path.with_name(f"{path.name}.hung_attempt_{attempt:03d}")
        path.rename(target)
        moved.append(target.name)
    return moved


def run_evaluation(
    config: dict[str, Any],
    prepared: PreparedRun,
    rmbench: Path,
    *,
    on_hang: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Evaluate each pending seed; a hung attempt is killed and run again.

    ``on_hang`` runs after a hang and before the rerun.  The sweep passes a
    policy server restart: the call that hung is still stuck inside the
    server and may hold locks the rerun would need.
    """

    seeds = list(config["seeds"])
    evaluator_env = evaluator_environment(prepared.run_dir)
    hang_retries = int(config.get("hang_retries", EVALUATOR_DEFAULTS["hang_retries"]))
    policy_run_root = config.get("policy_run_root")
    policy_task_root = (
        Path(policy_run_root) / str(config["task"]) if policy_run_root else None
    )
    for seed in pending_seeds(prepared.run_dir, seeds):
        seed_dir = prepared.run_dir / "seeds" / f"seed_{seed:06d}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        attempts, number = initial_attempt_ledger(seed_dir)
        for _ in range(hang_retries + 1):
            attempt, returncode, outcome = _run_attempt(
                config, prepared, rmbench, evaluator_env, seed, seed_dir, attempts, number
            )
            number += 1
            if returncode != HANG_RETURNCODE:
                break
            if not attempt_was_hung(policy_task_root, attempt["started_epoch_s"]):
                # still acting when the clock ran out: the episode failed on time
                attempt["status"] = "timeout"
                attempt["evaluator_success"] = outcome["evaluator_success"] = False
                _atomic_json(seed_dir / "attempts.json", {"attempts": attempts})
                break
            attempt["status"] = "hung"
            if on_hang is not None:
                on_hang()
            attempt["quarantined_policy_episodes"] = quarantine_hung_episodes(
                policy_task_root, attempt["started_epoch_s"], attempt["attempt"]
            )
            _atomic_json(seed_dir / "attempts.json", {"attempts": attempts})
        _atomic_json(
            seed_dir / "summary.json",
            {
                "seed": seed,
                "status": attempt["status"],
                "returncode": returncode,
                "hung_attempts": sum(item.get("status") == "hung" for item in attempts),
                "attempts": attempts,
                **outcome,
            },
        )
        _write_aggregate(prepared.run_dir, seeds)
    return _write_aggregate(prepared.run_dir, seeds)


def _run_attempt(config, prepared, rmbench, evaluator_env, seed, seed_dir, attempts, number):
    log_name = f"attempt_{number:03d}.log"
    attempt = {
        "attempt": number,
        "status": "running",
        "started_at": _now(),
        "started_epoch_s": time.time(),
        "log": log_name,
    }
    attempts.append(attempt)
    _atomic_json(seed_dir / "attempts.json", {"attempts": attempts})
    command = build_eval_command(
        config,
        rmbench,
        prepared.task_config_name,
        seed=seed,
    )
    with (seed_dir / log_name).open("w", encoding="utf-8") as stream:
        returncode = _run_process_group(
            command,
            cwd=rmbench,
            env=evaluator_env,
            stream=stream,
            timeout_s=float(config.get("timeout_s") or 1200),
        )
    outcome = parse_evaluator_outcome(
        (seed_dir / log_name).read_text(encoding="utf-8", errors="replace")
    )
    attempt.update(
        {
            "status": "completed" if returncode == 0 else "process_error",
            "returncode": returncode,
            "finished_at": _now(),
            **outcome,
        }
    )
    _atomic_json(seed_dir / "attempts.json", {"attempts": attempts})
    return attempt, returncode, outcome


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "rmbench" / "agentic_policy.yaml"),
    )
    parser.add_argument("--rmbench-root")
    parser.add_argument("--run-root")
    parser.add_argument("--seeds", help="comma-separated seed indices overriding config")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_env_file()
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.seeds:
        config["seeds"] = [int(value) for value in args.seeds.split(",") if value.strip()]
    validate_config(config)
    rmbench, run_root = resolve_paths(config, args.rmbench_root, args.run_root)
    prepared = prepare_run(config, rmbench, run_root)
    if args.dry_run:
        output = {
            "run_dir": str(prepared.run_dir),
            "manifest": prepared.manifest,
            "commands": [
                build_eval_command(
                    config,
                    rmbench,
                    prepared.task_config_name,
                    seed=seed,
                )
                for seed in pending_seeds(prepared.run_dir, config["seeds"])
            ],
        }
        print(json.dumps(output, indent=2))
        return 0
    aggregate = run_evaluation(config, prepared, rmbench)
    print(json.dumps(aggregate, indent=2))
    return 0 if aggregate["failed_seeds"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
