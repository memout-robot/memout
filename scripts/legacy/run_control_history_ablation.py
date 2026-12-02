"""Run the matched control-history ablation over every RoboMME task.

Each task is evaluated twice with the same model-facing text and structured
state. The only manipulated variable is whether prior control frames are added
as a 24-frame contact sheet. Demonstration frames are unchanged, and structured
action history is retained in both conditions.

The sweep is sequential so multiple Vulkan environments do not contend for one
GPU. Completed cells are skipped by default, making the command safe to resume
on either a workstation or a cluster job.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from _robomme_tasks import MODES, TASKS


def read_summary(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="runs/control_history_ablation")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--model", default="openai/gpt-6-astra")
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--max-decisions", type=int, default=30)
    parser.add_argument("--reasoning", action="store_true")
    parser.add_argument("--rerun", action="store_true",
                        help="run cells again even when a summary already exists")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)
    runner = ROOT / 'scripts/run_multichoice_episode.py'
    results: list[dict] = []

    for task in TASKS:
        for mode in MODES:
            out = root / task / mode
            summary_path = out / "summary.json"
            existing = read_summary(summary_path)
            if existing is not None and not args.rerun:
                print(f"SKIP task={task} mode={mode} status={existing.get('status')}",
                      flush=True)
                results.append(existing)
                continue

            command = [
                sys.executable, "-u", str(runner),
                "--task", task,
                "--episode", str(args.episode),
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

            print(f"RUN task={task} mode={mode} out={out}", flush=True)
            completed = subprocess.run(command, check=False)
            summary = read_summary(summary_path)
            if summary is None:
                summary = {
                    "task": task,
                    "episode": args.episode,
                    "model": args.model,
                    "control_history": mode,
                    "status": "runner_process_error",
                    "returncode": completed.returncode,
                    "success": False,
                    "fail": False,
                }
            results.append(summary)
            (root / "summary.json").write_text(
                json.dumps({"cells": results}, indent=2), encoding="utf-8")

    successes = sum(bool(item.get("success")) for item in results)
    failures = sum(bool(item.get("fail")) for item in results)
    total_cost = round(sum(float(item.get("cost_usd", 0.0)) for item in results), 4)
    by_mode = {}
    for mode in MODES:
        cells = [item for item in results if item.get("control_history") == mode]
        by_mode[mode] = {
            "cells": len(cells),
            "successes": sum(bool(item.get("success")) for item in cells),
            "failures": sum(bool(item.get("fail")) for item in cells),
            "decisions": sum(int(item.get("decisions", 0)) for item in cells),
            "cost_usd": round(sum(float(item.get("cost_usd", 0.0)) for item in cells), 4),
        }
    outcome_differences = []
    for task in TASKS:
        pair = {
            item.get("control_history"): item
            for item in results if item.get("task") == task
        }
        none_success = bool(pair.get("none", {}).get("success"))
        history_success = bool(pair.get("contact-sheet", {}).get("success"))
        if none_success != history_success:
            outcome_differences.append({
                "task": task,
                "none": "success" if none_success else "not_success",
                "contact-sheet": "success" if history_success else "not_success",
            })
    aggregate = {
        "episode": args.episode,
        "model": args.model,
        "reasoning_enabled": args.reasoning,
        "tasks": list(TASKS),
        "modes": list(MODES),
        "cell_count": len(results),
        "successes": successes,
        "failures": failures,
        "total_cost_usd": total_cost,
        "by_mode": by_mode,
        "outcome_differences": outcome_differences,
        "cells": results,
    }
    (root / "summary.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in aggregate.items() if key != "cells"}),
          flush=True)


if __name__ == "__main__":
    main()
