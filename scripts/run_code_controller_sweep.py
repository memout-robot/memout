"""Frozen one-shot RoboMME evaluation, with durable progress and no episode retries."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from _robomme_tasks import TASKS


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def fingerprints(sources):
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def reviewed_model_failure(out, task, episode, summary):
    """Only host-reviewed model errors may resume; failure labels stay unchanged."""
    path=out/'reviews'/task/f'test{episode:03d}.json'
    try:
        review=json.loads(path.read_text())
    except (OSError,ValueError):
        return False
    return (review.get('attribution') in {'model_semantic','model_program'}
            and review.get('resume_evaluation') is True
            and bool(summary.get('controller_sha256'))
            and review.get('controller_sha256')==summary['controller_sha256']
            and isinstance(review.get('evidence'),list) and bool(review['evidence']))


def run_sweep(out, protocol, command_prefix, sources, heartbeat_s=10, episode_timeout_s=900):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    hashes = fingerprints(sources)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["protocol"] != protocol:
            raise ValueError("Frozen protocol does not match requested protocol")
        if manifest["source_sha256"] != hashes or manifest["command_prefix"] != command_prefix:
            raise ValueError("Frozen source/command does not match")
    else:
        manifest = {"protocol": protocol, "source_sha256": hashes,
                    "command_prefix": command_prefix,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "git_commit": subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
        write_json(manifest_path, manifest)
    total = len(protocol["tasks"]) * len(protocol["episodes"])
    results = []
    started = time.monotonic()

    def progress(state, current=None):
        elapsed = time.monotonic() - started
        by_task = {}
        for task in protocol["tasks"]:
            cells = [r for r in results if r["task"] == task]
            by_task[task] = {"completed": len(cells),
                             "successes": sum(bool(r.get("success")) for r in cells)}
        value = {"state": state, "current": current, "completed": len(results), "total": total,
                 "successes": sum(bool(r.get("success")) for r in results),
                 "cost_usd": sum(float(r.get("cost_usd") or 0) for r in results),
                 "tokens_in": sum(int(r.get("tokens_in") or 0) for r in results),
                 "tokens_out": sum(int(r.get("tokens_out") or 0) for r in results),
                 "updated_at": datetime.now(timezone.utc).isoformat(),
                 "elapsed_this_invocation_s": elapsed, "by_task": by_task,
                 "results": results}
        walls = [float(r["wall_s"]) for r in results if r.get("wall_s")]
        value["eta_s"] = (sum(walls) / len(walls) * (total-len(results))) if walls else None
        write_json(out / "progress.json", value)

    for task in protocol["tasks"]:
        for episode in protocol["episodes"]:
            if fingerprints(sources) != hashes:
                progress("stopped_source_changed")
                raise ValueError("Frozen source changed while evaluation was running")
            cell = out / task / f"test{episode:03d}"
            summary_path = cell / "summary.json"
            if not cell.exists():
                cell.parent.mkdir(parents=True, exist_ok=True)
                command = [*command_prefix, "--task", task, "--split", "test", "--formal",
                           "--episode", str(episode), "--out", str(cell),
                           "--model", protocol["model"], "--provider", protocol["provider"],
                           "--max-tokens", str(protocol["max_tokens"]),
                           "--max-steps", str(protocol["max_steps"]),
                           "--timeout", str(protocol["timeout"])]
                if protocol.get('skill_library'):
                    command.append('--skill-library')
                current = {"task": task, "episode": episode, "started_at":
                           datetime.now(timezone.utc).isoformat()}
                print(f"RUN {task} test/{episode}", flush=True)
                cell_start = time.monotonic()
                log_path = cell.parent / f"test{episode:03d}.log"
                with log_path.open("x") as log:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        progress("running", {**current, "pid": process.pid})
                        if time.monotonic() - cell_start > episode_timeout_s:
                            process.kill()
                            process.wait()
                            break
                        time.sleep(heartbeat_s)
                cell.mkdir(exist_ok=True)
                write_json(cell / "process.json", {"returncode": process.returncode,
                           "wall_s": time.monotonic()-cell_start, "command": command})
            if not summary_path.exists():
                # Never reuse a partially attempted episode, even if it made no API call.
                write_json(summary_path, {"success": False, "status": "runner_process_error",
                                         "error": "Interrupted or crashed episode; no automatic retry"})
            summary = json.loads(summary_path.read_text())
            summary.update(task=task, episode=episode)
            results.append(summary)
            if summary.get("status") in {"runner_error", "setup_error", "runner_process_error"}:
                progress("stopped_infrastructure_error")
                return
            if (protocol.get('stop_on_failure') and not summary.get('success')
                    and not reviewed_model_failure(out,task,episode,summary)):
                progress('stopped_unreviewed_failure',{'task':task,'episode':episode,
                    'reason':'Host must diagnose model vs skill failure before continuation'})
                return
            progress("running")
            print(f"DONE {task} test/{episode} success={summary.get('success')} "
                  f"completed={len(results)}/{total}", flush=True)
    progress("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--model", default="openai/gpt-6-astra")
    parser.add_argument("--provider", default="auto")
    parser.add_argument("--max-tokens", type=int, default=14000)
    parser.add_argument("--max-steps", type=int, default=1300)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument('--skill-library',action='store_true')
    parser.add_argument('--stop-on-failure',action='store_true',
                        help='Pause on every non-success until host-reviewed model attribution')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    protocol = {key: value for key, value in vars(args).items() if key != "out"}
    protocol.update(episodes=list(range(args.episodes)), split="test", stage="formal",
                    retry_rule="one generation per cell; preserve failures; source frozen within batch",
                    reasoning="provider default; no explicit reasoning request",
                    execution_model_calls=0, episode_timeout_s=900)
    sources = sorted((ROOT / "src/robomem").rglob("*.py")) + [
        Path(__file__), ROOT / "scripts/run_code_controller_episode.py",
        ROOT / "scripts/_robomme_tasks.py", ROOT / "scripts/run_multichoice_episode.py",
        ROOT / "scripts/make_episode_video.py"]
    run_sweep(args.out, protocol,
              [sys.executable, "-u", str(ROOT / "scripts/run_code_controller_episode.py")], sources)


if __name__ == "__main__":
    main()
