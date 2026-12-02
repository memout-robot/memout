#!/usr/bin/env python3
"""Run a supervised, resumable task × seed × repetition RMBench sweep."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from robomem.core.runtime import load_env_file
from robomem.runner.config import load_config

from run_rmbench_eval import (
    OFFICIAL_TASKS,
    prepare_run,
    seed_is_finished,
    resolve_paths,
    run_evaluation,
    validate_config,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "rmbench" / "all_tasks.yaml"
SWEEP_COMPATIBILITY_KEYS = (
    "tasks",
    "seeds",
    "repetitions",
    "policy_name",
    "protocol",
    "model",
    "memory_mode",
    "embodiment",
    "action_type",
    "task_config_source",
)


@dataclass(frozen=True, order=True)
class EpisodeKey:
    task: str
    seed: int
    repetition: int

    def __post_init__(self) -> None:
        if self.task not in OFFICIAL_TASKS:
            raise ValueError(f"task must be an official RMBench task: {self.task!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError("seed must be an integer")
        if (
            isinstance(self.repetition, bool)
            or not isinstance(self.repetition, int)
            or self.repetition < 1
        ):
            raise ValueError("repetition must be a positive integer")

    @property
    def repetition_name(self) -> str:
        return f"rep_{self.repetition:03d}"

    def evaluator_root(self, sweep_root: str | Path) -> Path:
        return Path(sweep_root).resolve() / "evaluator" / self.repetition_name

    def evaluator_dir(self, sweep_root: str | Path) -> Path:
        return (
            self.evaluator_root(sweep_root)
            / self.task
            / "seeds"
            / f"seed_{self.seed:06d}"
        )

    def policy_root(self, sweep_root: str | Path) -> Path:
        return Path(sweep_root).resolve() / "policy" / self.repetition_name

    def as_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "seed": self.seed,
            "repetition": self.repetition,
        }


def iter_episode_keys(
    tasks: Iterable[str], seeds: Iterable[int], repetitions: int
) -> Iterable[EpisodeKey]:
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    pinned_tasks = tuple(tasks)
    pinned_seeds = tuple(seeds)
    for repetition in range(1, repetitions + 1):
        for task in pinned_tasks:
            for seed in pinned_seeds:
                yield EpisodeKey(task, seed, repetition)


def validate_sweep_config(config: dict[str, Any]) -> None:
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a non-empty list")
    if len(set(tasks)) != len(tasks):
        raise ValueError("tasks must be unique")
    unknown = [task for task in tasks if task not in OFFICIAL_TASKS]
    if unknown:
        raise ValueError(f"task must be an official RMBench task: {unknown[0]!r}")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("seeds must be a non-empty list")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("every seed must be an integer")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")
    repetitions = config.get("repetitions")
    if (
        isinstance(repetitions, bool)
        or not isinstance(repetitions, int)
        or repetitions < 1
    ):
        raise ValueError("repetitions must be a positive integer")
    probe = copy.deepcopy(config)
    probe["task"] = tasks[0]
    validate_config(probe)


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


def _sweep_manifest(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "created_at": _now(),
        **{
            key: copy.deepcopy(config.get(key))
            for key in SWEEP_COMPATIBILITY_KEYS
        },
    }


def prepare_sweep(config: dict[str, Any], sweep_root: str | Path) -> Path:
    validate_sweep_config(config)
    root = Path(sweep_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    requested = _sweep_manifest(config)
    existing = _read_json(manifest_path)
    if existing is None:
        _atomic_json(manifest_path, requested)
        return root
    mismatches = [
        key
        for key in SWEEP_COMPATIBILITY_KEYS
        if existing.get(key) != requested.get(key)
    ]
    if mismatches:
        raise RuntimeError(
            "refusing incompatible sweep resume; changed settings: "
            + ", ".join(mismatches)
        )
    return root


def completed_episode_keys(
    sweep_root: str | Path, keys: Iterable[EpisodeKey]
) -> set[EpisodeKey]:
    completed = set()
    for key in keys:
        summary = _read_json(key.evaluator_dir(sweep_root) / "summary.json")
        if summary and seed_is_finished(summary):
            completed.add(key)
    return completed


def _task_config(config: dict[str, Any], task: str) -> dict[str, Any]:
    value = copy.deepcopy(config)
    value["name"] = task
    value["task"] = task
    value["task_name"] = task
    value.pop("tasks", None)
    value.pop("repetitions", None)
    validate_config(value)
    return value


def wait_for_policy_server(
    host: str,
    port: int,
    process: subprocess.Popen[Any],
    *,
    timeout_s: float = 60.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    last_error: OSError | None = None
    while time.monotonic() < deadline:
        returncode = process.poll()
        if returncode is not None:
            raise RuntimeError(f"policy server exited before ready: {returncode}")
        try:
            with socket.create_connection((host, port), timeout=0.5):
                returncode = process.poll()
                if returncode is not None:
                    raise RuntimeError(
                        f"policy server exited before ready: {returncode}"
                    )
                return
        except OSError as exc:
            last_error = exc
            time.sleep(0.2)
    raise TimeoutError(f"policy server did not open {host}:{port}: {last_error}")


def wait_for_port_free(
    host: str,
    port: int,
    *,
    timeout_s: float = 60.0,
) -> None:
    """Wait until an earlier policy listener has fully released the endpoint."""

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                time.sleep(0.2)
        except OSError:
            return
    raise TimeoutError(f"stale policy server still owns {host}:{port}")


def _default_evaluation_runner(
    task_config: dict[str, Any],
    rmbench: Path,
    evaluator_root: Path,
    *,
    on_hang: Callable[[], None] | None = None,
) -> dict[str, Any]:
    prepared = prepare_run(task_config, rmbench, evaluator_root)
    return run_evaluation(task_config, prepared, rmbench, on_hang=on_hang)


def _stop_process(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=15)


def run_repetition(
    config: dict[str, Any],
    rmbench: str | Path,
    sweep_root: str | Path,
    repetition: int,
    *,
    popen_factory: Callable[..., subprocess.Popen[Any]] = subprocess.Popen,
    port_free_waiter: Callable[..., None] = wait_for_port_free,
    port_waiter: Callable[..., None] = wait_for_policy_server,
    evaluation_runner: Callable[..., dict[str, Any]] = _default_evaluation_runner,
    server_config_path: str | Path = DEFAULT_CONFIG,
) -> None:
    validate_sweep_config(config)
    keys = list(iter_episode_keys(config["tasks"], config["seeds"], config["repetitions"]))
    repetition_keys = [key for key in keys if key.repetition == repetition]
    if not repetition_keys:
        raise ValueError(f"repetition is outside configured range: {repetition}")
    pending = set(repetition_keys) - completed_episode_keys(sweep_root, repetition_keys)
    if not pending:
        return

    rmbench_path = Path(rmbench).resolve()
    root = Path(sweep_root).resolve()
    policy_root = repetition_keys[0].policy_root(root)
    policy_root.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ)
    environment["ROBOMEM_RUN_ROOT"] = str(policy_root)
    command = [
        sys.executable,
        "-u",
        str(rmbench_path / "XPolicyLab" / "client_server" / "ws" / "model_server.py"),
        "--config-path",
        str(Path(server_config_path).resolve()),
    ]
    log_path = policy_root / "server.log"
    host = str(config.get("host") or "localhost")
    port = int(config.get("port") or 6000)
    start_timeout_s = float(config.get("server_start_timeout_s") or 60)
    with log_path.open("a", encoding="utf-8") as stream:
        server: dict[str, subprocess.Popen[Any]] = {}

        def start_server() -> None:
            port_free_waiter(host, port, timeout_s=start_timeout_s)
            server["process"] = popen_factory(
                command,
                cwd=REPO_ROOT,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                text=True,
            )
            port_waiter(
                host,
                port,
                server["process"],
                timeout_s=start_timeout_s,
            )

        def restart_server() -> None:
            _stop_process(server["process"])
            start_server()

        try:
            start_server()
            evaluator_root = root / "evaluator" / repetition_keys[0].repetition_name
            for task in config["tasks"]:
                task_keys = {key for key in pending if key.task == task}
                if not task_keys:
                    continue
                task_config = _task_config(config, task)
                # a hung attempt's policy episode is moved aside before its rerun
                task_config["policy_run_root"] = str(policy_root)
                task_config["seeds"] = [
                    seed
                    for seed in config["seeds"]
                    if EpisodeKey(task, seed, repetition) in task_keys
                ]
                evaluation_runner(
                    task_config, rmbench_path, evaluator_root, on_hang=restart_server
                )
                write_sweep_summary(config, root)
        finally:
            if "process" in server:
                _stop_process(server["process"])


def _wilson(successes: int, total: int, z: float = 1.96) -> dict[str, float | None]:
    if total <= 0:
        return {"rate": None, "low": None, "high": None}
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return {"rate": p, "low": max(0.0, center - half), "high": min(1.0, center + half)}


def _policy_summary(
    root: Path, key: EpisodeKey, evaluator_summary: dict[str, Any]
) -> dict[str, Any]:
    """The runtime names its episode after the seed RMBench actually evaluated.

    ``key.seed`` is the seed *index* passed to the evaluator; the evaluator
    summary records the resolved ``evaluated_seed`` (for example index 0 ->
    100000), which is the policy episode directory name.
    """

    task_root = key.policy_root(root) / _safe_component(key.task)
    candidates = []
    evaluated = evaluator_summary.get("evaluated_seed")
    if evaluated is not None:
        candidates.append(str(evaluated))
    candidates.append(str(key.seed))
    for name in candidates:
        summary = _read_json(task_root / _safe_component(name) / "summary.json")
        if summary:
            return summary
    return {}


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._") or "unnamed"


def protocol_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """The three single-attempt rates, each with a Wilson interval.

    planning-correct counts episodes whose failure class is ``none`` or
    ``execution``; execution-conditioned success restricts end-to-end success to
    episodes the harness did not lose on execution.
    """

    recorded = [item for item in episodes if item.get("failure_class") is not None]
    classes = {
        name: sum(item.get("failure_class") == name for item in recorded)
        for name in ("none", "planning", "execution", "budget")
    }
    planning_correct = classes["none"] + classes["execution"]
    successes = sum(item.get("evaluator_success") is True for item in recorded)
    conditioned = [item for item in recorded if item.get("failure_class") != "execution"]
    conditioned_successes = sum(
        item.get("evaluator_success") is True for item in conditioned
    )
    return {
        "episodes_with_protocol_summary": len(recorded),
        "failure_classes": classes,
        "planning_correct": _wilson(planning_correct, len(recorded)),
        "end_to_end_success": _wilson(successes, len(recorded)),
        "execution_conditioned_success": _wilson(conditioned_successes, len(conditioned)),
        "model_calls": sum(int(item.get("model_calls") or 0) for item in recorded),
        "cost_usd": round(sum(float(item.get("cost_usd") or 0.0) for item in recorded), 6),
    }


def write_sweep_summary(config: dict[str, Any], sweep_root: str | Path) -> dict[str, Any]:
    root = Path(sweep_root).resolve()
    keys = list(iter_episode_keys(config["tasks"], config["seeds"], config["repetitions"]))
    episodes = []
    for key in keys:
        summary = _read_json(key.evaluator_dir(root) / "summary.json") or {}
        policy = _policy_summary(root, key, summary)
        merged = {**key.as_dict(), **summary}
        for name in (
            "failure_class",
            "termination_reason",
            "plan_length",
            "decisions_made",
            "execution_retries_used",
            "model_calls",
            "tokens_in",
            "tokens_out",
            "cost_usd",
        ):
            if name in policy:
                merged[name] = policy[name]
        if "evaluator_success" not in merged and "evaluator_success" in policy:
            merged["evaluator_success"] = policy["evaluator_success"]
        episodes.append(merged)
    aggregate = {
        "updated_at": _now(),
        "expected_episodes": len(keys),
        "recorded_episodes": sum(bool(item.get("status")) for item in episodes),
        "completed_episodes": sum(
            item.get("status") == "completed" and item.get("returncode") == 0
            for item in episodes
        ),
        "successful_episodes": sum(
            item.get("evaluator_success") is True for item in episodes
        ),
        "hung_attempts": sum(int(item.get("hung_attempts") or 0) for item in episodes),
        "protocol": protocol_metrics(episodes),
        "episodes": episodes,
    }
    _atomic_json(root / "summary.json", aggregate)
    return aggregate


def _safe_name(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "rmbench_sweep"))


def dry_run_plan(config: dict[str, Any]) -> dict[str, Any]:
    keys = list(iter_episode_keys(config["tasks"], config["seeds"], config["repetitions"]))
    return {
        "name": _safe_name(config.get("name")),
        "episode_count": len(keys),
        "episodes": [
            {
                **key.as_dict(),
                "evaluator_dir": str(
                    Path("evaluator")
                    / key.repetition_name
                    / key.task
                    / "seeds"
                    / f"seed_{key.seed:06d}"
                ),
                "policy_root": str(Path("policy") / key.repetition_name),
            }
            for key in keys
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--rmbench-root")
    parser.add_argument("--run-root")
    parser.add_argument("--tasks", help="comma-separated tasks or 'all'")
    parser.add_argument("--seeds", help="comma-separated seed indices")
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    # A SIGTERM ends the sweep through its cleanup: the policy server and a
    # running evaluator's process group are stopped instead of orphaned.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    load_env_file()
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.tasks and args.tasks != "all":
        config["tasks"] = [value.strip() for value in args.tasks.split(",") if value.strip()]
    if args.seeds:
        config["seeds"] = [int(value) for value in args.seeds.split(",") if value.strip()]
    if args.repetitions is not None:
        config["repetitions"] = args.repetitions
    validate_sweep_config(config)
    if args.dry_run:
        print(json.dumps(dry_run_plan(config), indent=2))
        return 0

    rmbench, run_root = resolve_paths(config, args.rmbench_root, args.run_root)
    sweep_root = prepare_sweep(config, run_root / _safe_name(config.get("name")))
    for repetition in range(1, config["repetitions"] + 1):
        run_repetition(
            config,
            rmbench,
            sweep_root,
            repetition,
            server_config_path=args.config,
        )
    aggregate = write_sweep_summary(config, sweep_root)
    print(json.dumps(aggregate, indent=2))
    return 0 if aggregate["recorded_episodes"] == aggregate["expected_episodes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
