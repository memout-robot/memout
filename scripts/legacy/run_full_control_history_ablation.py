"""Run the clean 10-episode control-history ablation.

This is the publication-oriented sweep. It keeps every artifact below one
dedicated root, writes progress after each cell, resumes completed cells, and
runs sequentially so Vulkan environments do not contend for the same GPU.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from _robomme_tasks import MODES, TASKS


INFRA_FAILURES = {
    "model_error",
    "runner_error",
    "runner_process_error",
}

MANIFEST_COMPATIBILITY_KEYS = (
    "model",
    "provider",
    "reasoning_enabled",
    "episodes",
    "tasks",
    "modes",
    "max_tokens",
    "max_decisions",
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def manifest_mismatches(existing: dict, requested: dict) -> list[tuple]:
    """Return protocol changes that would make a resumed sweep heterogeneous."""
    mismatches = []
    for key in MANIFEST_COMPATIBILITY_KEYS:
        default = False if key == "reasoning_enabled" else None
        old_value = existing.get(key, default)
        new_value = requested.get(key, default)
        if old_value != new_value:
            mismatches.append((key, old_value, new_value))
    return mismatches


def initial_attempt_ledger(
    existing: dict | None,
    *,
    rerun: bool,
    persisted: dict | None = None,
    observed_attempt_numbers: list[int] | None = None,
) -> tuple[list[dict], int]:
    """Preserve infrastructure retry evidence across ordinary resumes."""
    if rerun:
        return [], 1
    if existing and existing.get("status") in INFRA_FAILURES:
        raw_attempts = existing.get("attempts", [])
    else:
        raw_attempts = (persisted or {}).get("attempts", [])
    attempts = []
    if isinstance(raw_attempts, list):
        for item in raw_attempts:
            if not isinstance(item, dict):
                continue
            try:
                attempt = int(item.get("attempt", 0))
            except (TypeError, ValueError):
                continue
            if attempt < 1:
                continue
            normalized = dict(item)
            normalized["attempt"] = attempt
            attempts.append(normalized)
    known = {item["attempt"] for item in attempts}
    observed = []
    for value in observed_attempt_numbers or []:
        try:
            observed.append(int(value))
        except (TypeError, ValueError):
            continue
    for attempt in sorted(set(observed)):
        if attempt > 0 and attempt not in known:
            attempts.append({
                "attempt": attempt,
                "returncode": None,
                "status": "interrupted_process",
                "log": f"runner_attempt_{attempt}.log",
            })
    attempts.sort(key=lambda item: item["attempt"])
    next_attempt = max(
        (item["attempt"] for item in attempts), default=0
    ) + 1
    return attempts, next_attempt


def retry_delay_seconds(failed_attempt_index: int, base_delay: float) -> float:
    """Return exponential recovery time after a failed infrastructure attempt."""
    if failed_attempt_index < 1:
        raise ValueError("failed attempt index must be positive")
    if base_delay < 0:
        raise ValueError("base retry delay must be non-negative")
    return base_delay * (2 ** (failed_attempt_index - 1))


def clear_cell_artifacts(out: Path) -> None:
    """Remove artifacts that could make a retry look like a fresh result."""
    names = (
        "summary.json", "trace.jsonl", "episode.mp4", "video_error.txt",
        "demo_sheet.png",
    )
    for name in names:
        (out / name).unlink(missing_ok=True)
    for pattern in ("step_*.png", "control_sheet_*.png"):
        for path in out.glob(pattern):
            path.unlink()


def aggregate(results: list[dict], episodes: list[int], model: str,
              reasoning_enabled: bool = False) -> dict:
    valid = [
        item for item in results
        if item.get("status") not in INFRA_FAILURES
    ]
    by_mode = {}
    for mode in MODES:
        cells = [item for item in results if item.get("control_history") == mode]
        by_mode[mode] = {
            "cells": len(cells),
            "successes": sum(bool(item.get("success")) for item in cells),
            "non_successes": sum(not bool(item.get("success")) for item in cells),
            "failures": sum(bool(item.get("fail")) for item in cells),
            "decisions": sum(int(item.get("decisions", 0)) for item in cells),
            "cost_usd": round(
                sum(float(item.get("cost_usd", 0.0)) for item in cells), 4),
        }

    by_task = {}
    for task in TASKS:
        task_cells = [item for item in results if item.get("task") == task]
        by_task[task] = {}
        for mode in MODES:
            cells = [
                item for item in task_cells
                if item.get("control_history") == mode
            ]
            by_task[task][mode] = {
                "cells": len(cells),
                "successes": sum(bool(item.get("success")) for item in cells),
                "non_successes": sum(
                    not bool(item.get("success")) for item in cells),
                "failures": sum(bool(item.get("fail")) for item in cells),
                "cost_usd": round(
                    sum(float(item.get("cost_usd", 0.0)) for item in cells), 4),
            }

    return {
        "updated_at": now(),
        "model": model,
        "reasoning_enabled": reasoning_enabled,
        "episodes": episodes,
        "tasks": list(TASKS),
        "modes": list(MODES),
        "expected_cells": len(episodes) * len(TASKS) * len(MODES),
        "recorded_cells": len(results),
        "completed_cells": len(valid),
        "infrastructure_failures": len(results) - len(valid),
        "successes": sum(bool(item.get("success")) for item in results),
        "non_successes": sum(
            not bool(item.get("success")) for item in results),
        "failures": sum(bool(item.get("fail")) for item in results),
        "cost_usd": round(
            sum(float(item.get("cost_usd", 0.0)) for item in results), 4),
        "by_mode": by_mode,
        "by_task": by_task,
        "cells": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=10)
    parser.add_argument("--model", default="openai/gpt-6-astra")
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--max-decisions", type=int, default=30)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--infra-retries", type=int, default=2)
    parser.add_argument(
        "--infra-retry-delay", type=float, default=30.0,
        help="base seconds between infrastructure retries; doubles each retry",
    )
    parser.add_argument("--cell-timeout", type=int, default=1200)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    if args.num_episodes < 1:
        parser.error("--num-episodes must be positive")
    if args.infra_retries < 0:
        parser.error("--infra-retries must be non-negative")
    if args.infra_retry_delay < 0:
        parser.error("--infra-retry-delay must be non-negative")
    episodes = list(range(
        args.episode_start, args.episode_start + args.num_episodes))
    root = Path(args.out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    runner = ROOT / 'scripts/run_multichoice_episode.py'

    manifest = {
        "name": "full_control_history_ablation",
        "created_at": now(),
        "root": str(root),
        "model": args.model,
        "provider": args.provider,
        "reasoning_enabled": args.reasoning,
        "episodes": episodes,
        "tasks": list(TASKS),
        "modes": list(MODES),
        "expected_cells": len(episodes) * len(TASKS) * len(MODES),
        "max_tokens": args.max_tokens,
        "max_decisions": args.max_decisions,
        "protocol": {
            "constant": [
                "prompt text",
                "demonstration contact sheet",
                "structured action history",
                "current RGB observation",
                "multi_choice action interface",
            ],
            "manipulated_variable": "presence of a 24-frame control-history contact sheet",
            "none": "no prior control images",
            "contact-sheet": "24 uniformly sampled prior control frames",
        },
    }
    existing_manifest = read_json(root / "manifest.json")
    if existing_manifest is None:
        write_json(root / "manifest.json", manifest)
    else:
        mismatches = manifest_mismatches(existing_manifest, manifest)
        if mismatches:
            changes = ", ".join(
                f"{key}: {old!r} -> {new!r}"
                for key, old, new in mismatches
            )
            raise SystemExit(
                "Refusing to mix incompatible experiment settings in "
                f"{root}: {changes}. Choose a new --out-root."
            )
    readme = root / "README.md"
    if not readme.exists():
        readme.write_text(
            "# Full control-history ablation\n\n"
            "This directory is the clean publication-oriented experiment. Do not "
            "mix exploratory runs into it. It contains 16 RoboMME tasks, episodes "
            "0--9, and matched `none` / `contact-sheet` conditions.\n\n"
            "- `manifest.json`: frozen protocol\n"
            "- `status.json`: live/resumable progress\n"
            "- `summary.json`: aggregate and per-cell results\n"
            "- `episode_XXX/<task>/<mode>/`: cell artifacts and per-attempt logs\n",
            encoding="utf-8",
        )

    results: list[dict] = []
    total_cells = len(episodes) * len(TASKS) * len(MODES)
    cell_index = 0

    for episode in episodes:
        for task in TASKS:
            for mode in MODES:
                cell_index += 1
                out = root / f"episode_{episode:03d}" / task / mode
                out.mkdir(parents=True, exist_ok=True)
                summary_path = out / "summary.json"
                existing = read_json(summary_path)
                if (existing is not None and not args.rerun
                        and existing.get("status") not in INFRA_FAILURES):
                    results.append(existing)
                    print(
                        f"SKIP [{cell_index}/{total_cells}] episode={episode} "
                        f"task={task} mode={mode} status={existing.get('status')}",
                        flush=True,
                    )
                    continue

                observed_attempt_numbers = []
                for log_path in out.glob("runner_attempt_*.log"):
                    try:
                        observed_attempt_numbers.append(
                            int(log_path.stem.rsplit("_", 1)[1]))
                    except (IndexError, ValueError):
                        continue
                attempts, next_attempt = initial_attempt_ledger(
                    existing,
                    rerun=args.rerun,
                    persisted=read_json(out / "attempts.json"),
                    observed_attempt_numbers=observed_attempt_numbers,
                )
                final_summary = None
                for retry_index in range(args.infra_retries + 1):
                    attempt = next_attempt + retry_index
                    clear_cell_artifacts(out)
                    write_json(root / "status.json", {
                        "state": "running",
                        "updated_at": now(),
                        "completed_cells": len(results),
                        "expected_cells": total_cells,
                        "current": {
                            "index": cell_index,
                            "episode": episode,
                            "task": task,
                            "mode": mode,
                            "attempt": attempt,
                        },
                    })
                    print(
                        f"RUN [{cell_index}/{total_cells}] episode={episode} "
                        f"task={task} mode={mode} attempt={attempt}",
                        flush=True,
                    )
                    command = [
                        sys.executable, "-u", str(runner),
                        "--task", task,
                        "--episode", str(episode),
                        "--model", args.model,
                        "--provider", args.provider,
                        "--max-tokens", str(args.max_tokens),
                        "--max-decisions", str(args.max_decisions),
                        "--control-history", mode,
                        "--out", str(out),
                    ]
                    if args.reasoning:
                        command.append("--reasoning")
                    if args.no_video:
                        command.append("--no-video")
                    log_path = out / f"runner_attempt_{attempt}.log"
                    try:
                        with log_path.open("w", encoding="utf-8") as log:
                            completed = subprocess.run(
                                command,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                check=False,
                                timeout=args.cell_timeout,
                            )
                        returncode = completed.returncode
                    except subprocess.TimeoutExpired:
                        returncode = 124

                    final_summary = read_json(summary_path)
                    attempt_status = (
                        final_summary.get("status") if final_summary is not None
                        else "runner_process_error"
                    )
                    attempts.append({
                        "attempt": attempt,
                        "finished_at": now(),
                        "returncode": returncode,
                        "status": attempt_status,
                        "log": log_path.name,
                    })
                    write_json(out / "attempts.json", {"attempts": attempts})
                    if (returncode == 0 and final_summary is not None
                            and attempt_status not in INFRA_FAILURES):
                        break
                    if retry_index < args.infra_retries:
                        delay = retry_delay_seconds(
                            retry_index + 1, args.infra_retry_delay)
                        print(
                            f"WAIT infrastructure recovery {delay:.1f}s before "
                            f"attempt {attempt + 1}",
                            flush=True,
                        )
                        time.sleep(delay)

                if final_summary is None:
                    final_summary = {
                        "task": task,
                        "episode": episode,
                        "model": args.model,
                        "control_history": mode,
                        "status": "runner_process_error",
                        "success": False,
                        "fail": False,
                        "attempts": attempts,
                    }
                final_summary["attempts"] = attempts
                write_json(summary_path, final_summary)
                results.append(final_summary)
                current_aggregate = aggregate(
                    results, episodes, args.model, args.reasoning)
                write_json(root / "summary.json", current_aggregate)
                print(
                    f"DONE [{cell_index}/{total_cells}] episode={episode} "
                    f"task={task} mode={mode} status={final_summary.get('status')} "
                    f"success={final_summary.get('success')} "
                    f"cost=${float(final_summary.get('cost_usd', 0.0)):.4f}",
                    flush=True,
                )

    final_aggregate = aggregate(results, episodes, args.model, args.reasoning)
    write_json(root / "summary.json", final_aggregate)
    final_state = (
        "complete" if final_aggregate["infrastructure_failures"] == 0
        else "incomplete_infrastructure_failures"
    )
    write_json(root / "status.json", {
        "state": final_state,
        "updated_at": now(),
        "completed_cells": len(results),
        "expected_cells": total_cells,
        "successes": final_aggregate["successes"],
        "failures": final_aggregate["failures"],
        "cost_usd": final_aggregate["cost_usd"],
    })
    print(json.dumps({
        "state": final_state,
        "completed_cells": len(results),
        "successes": final_aggregate["successes"],
        "failures": final_aggregate["failures"],
        "cost_usd": final_aggregate["cost_usd"],
    }), flush=True)


if __name__ == "__main__":
    main()
