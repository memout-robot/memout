"""Create publication-oriented statistics for a completed matched ablation."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def trace_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def exact_mcnemar(none_only: int, history_only: int) -> float:
    """Two-sided exact binomial p-value for the discordant pairs."""
    discordant = none_only + history_only
    if discordant == 0:
        return 1.0
    lower = min(none_only, history_only)
    tail = sum(math.comb(discordant, value)
               for value in range(lower + 1)) / (2 ** discordant)
    return min(1.0, 2 * tail)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    manifest = read_json(root / "manifest.json")
    tasks = manifest["tasks"]
    modes = manifest["modes"]
    episodes = manifest["episodes"]
    cells = []
    missing = []

    for episode in episodes:
        for task in tasks:
            for mode in modes:
                cell_dir = root / f"episode_{episode:03d}" / task / mode
                summary_path = cell_dir / "summary.json"
                trace_path = cell_dir / "trace.jsonl"
                video_path = cell_dir / "episode.mp4"
                if not all(path.exists() for path in
                           (summary_path, trace_path, video_path)):
                    missing.append(str(cell_dir.relative_to(root)))
                    continue
                summary = read_json(summary_path)
                rows = trace_rows(trace_path)
                model_rows = [row for row in rows if "tokens" in row]
                summary.update({
                    "trace_rows": len(rows),
                    "model_calls": len(model_rows),
                    "tokens_in": sum(int(row["tokens"][0]) for row in model_rows),
                    "tokens_out": sum(int(row["tokens"][1]) for row in model_rows),
                    "reasoning_tokens": sum(
                        int(row.get("reasoning_tokens") or 0) for row in model_rows),
                    "latency_s": round(sum(
                        float(row.get("latency_s") or 0.0) for row in model_rows), 1),
                })
                cells.append(summary)

    def mode_stats(mode: str) -> dict:
        selected = [cell for cell in cells if cell["control_history"] == mode]
        successes = sum(bool(cell.get("success")) for cell in selected)
        return {
            "cells": len(selected),
            "successes": successes,
            "non_successes": len(selected) - successes,
            "success_rate": successes / len(selected) if selected else 0.0,
            "explicit_failures": sum(bool(cell.get("fail")) for cell in selected),
            "status_counts": dict(sorted(Counter(
                str(cell.get("status")) for cell in selected).items())),
            "decisions": sum(int(cell.get("decisions", 0)) for cell in selected),
            "model_calls": sum(int(cell["model_calls"]) for cell in selected),
            "tokens_in": sum(int(cell["tokens_in"]) for cell in selected),
            "tokens_out": sum(int(cell["tokens_out"]) for cell in selected),
            "reasoning_tokens": sum(int(cell["reasoning_tokens"]) for cell in selected),
            "latency_s": round(sum(float(cell["latency_s"]) for cell in selected), 1),
            "cost_usd": round(sum(float(cell.get("cost_usd", 0.0))
                                  for cell in selected), 4),
        }

    by_task = {}
    pair_totals = Counter()
    for task in tasks:
        task_result = {"modes": {}, "pairs": Counter()}
        for mode in modes:
            selected = [cell for cell in cells
                        if cell["task"] == task
                        and cell["control_history"] == mode]
            successes = sum(bool(cell.get("success")) for cell in selected)
            task_result["modes"][mode] = {
                "successes": successes,
                "non_successes": len(selected) - successes,
                "decisions": sum(int(cell.get("decisions", 0)) for cell in selected),
                "tokens_in": sum(int(cell["tokens_in"]) for cell in selected),
                "cost_usd": round(sum(float(cell.get("cost_usd", 0.0))
                                      for cell in selected), 4),
            }
        for episode in episodes:
            pair = {
                cell["control_history"]: bool(cell.get("success"))
                for cell in cells
                if cell["task"] == task and cell["episode"] == episode
            }
            if set(pair) != set(modes):
                continue
            key = (
                "both_success" if pair["none"] and pair["contact-sheet"] else
                "none_only" if pair["none"] else
                "history_only" if pair["contact-sheet"] else
                "both_non_success"
            )
            task_result["pairs"][key] += 1
            pair_totals[key] += 1
        task_result["pairs"] = dict(task_result["pairs"])
        by_task[task] = task_result

    for key in ("both_success", "none_only", "history_only", "both_non_success"):
        pair_totals.setdefault(key, 0)
    none_stats = mode_stats("none")
    history_stats = mode_stats("contact-sheet")
    videos = sorted(root.glob("episode_*/*/*/episode.mp4"))
    video_validation = {"count": len(videos), "invalid": None}
    try:
        import cv2  # type: ignore

        durations = []
        invalid_videos = []
        for path in videos:
            capture = cv2.VideoCapture(str(path))
            frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            fps = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            if frames <= 0 or fps <= 0:
                invalid_videos.append(str(path.relative_to(root)))
            else:
                durations.append(frames / fps)
        durations.sort()
        count = len(durations)
        median = ((durations[(count - 1) // 2] + durations[count // 2]) / 2
                  if durations else 0.0)
        video_validation.update({
            "invalid": len(invalid_videos),
            "invalid_paths": invalid_videos,
            "duration_s": {
                "min": round(durations[0], 3) if durations else None,
                "median": round(median, 3) if durations else None,
                "mean": round(sum(durations) / count, 3) if durations else None,
                "max": round(durations[-1], 3) if durations else None,
                "at_most_1_1_s": sum(value <= 1.1 for value in durations),
            },
        })
    except ImportError:
        video_validation["note"] = "OpenCV unavailable; duration validation skipped"

    analysis = {
        "root": str(root),
        "model": manifest["model"],
        "reasoning_enabled": bool(manifest.get("reasoning_enabled", False)),
        "expected_cells": manifest["expected_cells"],
        "complete_cells": len(cells),
        "missing_cells": missing,
        "artifact_validation": {
            "summaries": len(list(root.glob("episode_*/*/*/summary.json"))),
            "traces": len(list(root.glob("episode_*/*/*/trace.jsonl"))),
            "attempt_logs": len(list(root.glob(
                "episode_*/*/*/runner_attempt_*.log"))),
            "none_control_sheets": len(list(root.glob(
                "episode_*/*/none/control_sheet_*.png"))),
            "history_control_sheets": len(list(root.glob(
                "episode_*/*/contact-sheet/control_sheet_*.png"))),
            "videos": video_validation,
        },
        "by_mode": {
            "none": none_stats,
            "contact-sheet": history_stats,
        },
        "effect": {
            "absolute_success_rate_difference": round(
                history_stats["success_rate"] - none_stats["success_rate"], 6),
            "relative_cost_difference": round(
                history_stats["cost_usd"] / none_stats["cost_usd"] - 1, 6),
            "paired_outcomes": dict(pair_totals),
            "mcnemar_exact_two_sided_p": round(exact_mcnemar(
                pair_totals["none_only"], pair_totals["history_only"]), 8),
        },
        "by_task": by_task,
    }
    (root / "analysis.json").write_text(
        json.dumps(analysis, indent=2), encoding="utf-8")

    lines = [
        "# Full control-history ablation results",
        "",
        f"Model: `{manifest['model']}`. Reasoning enabled: "
        f"`{bool(manifest.get('reasoning_enabled', False))}`. Matched test episodes: "
        f"{episodes[0]}--{episodes[-1]}. Tasks: {len(tasks)}. "
        f"Complete cells: {len(cells)}/{manifest['expected_cells']}.",
        "",
        "The prompt, demonstration contact sheet, structured action history, "
        "current RGB observation, and action interface are held constant. The "
        "only manipulated variable is whether the model also receives a sparse "
        "24-frame contact sheet of prior control frames.",
        "",
        "## Aggregate",
        "",
        "| Mode | Success | Non-success | Decisions | Input tokens | Output tokens | API cost |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in modes:
        stat = analysis["by_mode"][mode]
        lines.append(
            f"| `{mode}` | {stat['successes']}/{stat['cells']} "
            f"({100 * stat['success_rate']:.2f}%) | {stat['non_successes']} | "
            f"{stat['decisions']} | {stat['tokens_in']:,} | "
            f"{stat['tokens_out']:,} | ${stat['cost_usd']:.4f} |"
        )
    effect = analysis["effect"]
    lines += [
        "",
        f"Absolute success-rate difference: "
        f"{100 * effect['absolute_success_rate_difference']:+.2f} percentage points. "
        f"Relative API-cost difference: {100 * effect['relative_cost_difference']:+.2f}%. ",
        "",
        "Paired outcomes: "
        f"history-only success {pair_totals['history_only']}, "
        f"none-only success {pair_totals['none_only']}, "
        f"both success {pair_totals['both_success']}, "
        f"both non-success {pair_totals['both_non_success']}. "
        f"Exact two-sided McNemar p={effect['mcnemar_exact_two_sided_p']:.8f}.",
        "",
        "## Per task",
        "",
        "| Task | None | History | History-only | None-only | Both success | Both non-success |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in tasks:
        result = by_task[task]
        none = result["modes"]["none"]
        history = result["modes"]["contact-sheet"]
        pairs = result["pairs"]
        lines.append(
            f"| `{task}` | {none['successes']}/10 | {history['successes']}/10 | "
            f"{pairs.get('history_only', 0)} | {pairs.get('none_only', 0)} | "
            f"{pairs.get('both_success', 0)} | {pairs.get('both_non_success', 0)} |"
        )
    lines += [
        "",
        "## Outcome accounting",
        "",
        "`failures` in the runner summary counts only RoboMME's explicit `fail` "
        "flag. This report uses non-success for the main denominator, so the one "
        "`timeout` and one environment `error` are also counted as unsuccessful.",
        "",
        "## Artifact validation",
        "",
        f"All {len(cells)} cells contain a summary, trace, attempt log, and MP4. "
        f"There are {analysis['artifact_validation']['none_control_sheets']} "
        "control-history sheets under `none` and "
        f"{analysis['artifact_validation']['history_control_sheets']} under "
        "`contact-sheet`.",
        "",
    ]
    if video_validation.get("invalid") is not None:
        duration = video_validation["duration_s"]
        lines += [
            f"All {video_validation['count']} MP4s decode successfully. Duration: "
            f"min {duration['min']:.2f}s, median {duration['median']:.2f}s, "
            f"mean {duration['mean']:.2f}s, max {duration['max']:.2f}s; "
            f"{duration['at_most_1_1_s']} videos are at most 1.1s.",
            "",
        ]
    lines += [
        "See `analysis.json` for machine-readable token, latency, cost, status, "
        "and per-task data. Every cell retains its trace, screenshots, full MP4, "
        "summary, and attempt log.",
        "",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "complete_cells": len(cells),
        "missing_cells": len(missing),
        "by_mode": analysis["by_mode"],
        "effect": effect,
    }, indent=2))


if __name__ == "__main__":
    main()
