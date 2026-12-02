#!/usr/bin/env python3
"""Run one public-observation RMBench Franka diagnostic without a model API.

This is deliberately not a benchmark evaluator.  It replays three semantic
high-level decisions (observe, grasp, done) so simulator, perception, memory,
and skill execution can be diagnosed independently of model behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from robomem.core.model import Model, ModelResponse
from robomem.envs.rmbench_observation import normalize_xpolicy_observation
from robomem.integrations.rmbench_bootstrap import build_runtime
from robomem.runner.config import load_config


REPO_ROOT = Path(__file__).resolve().parents[1]


class OfflineProbeModel(Model):
    name = "offline-public-rmbench-probe"

    def __init__(self, *, query: str, spatial_hint: str, record: str) -> None:
        target = {"query": query, "spatial_hint": spatial_hint}
        self._replies = iter(
            [
                json.dumps(
                    {"skill": "observe", "arm": "left", "record": record},
                    ensure_ascii=False,
                ),
                json.dumps(
                    {
                        "skill": "grasp",
                        "arm": "auto",
                        "target": target,
                        "constraints": {"approach": "top"},
                        "record": f"Attempted to grasp the remembered {query}.",
                    },
                    ensure_ascii=False,
                ),
                '{"skill":"done"}',
            ]
        )

    def generate(self, messages, tools=None, **kwargs) -> ModelResponse:
        if "semantic target-confirmation gate" in str(messages).lower():
            return ModelResponse(
                text=json.dumps(
                    {
                        "target_confirmed": True,
                        "grasp_part": None,
                        "reacquire": False,
                        "reason": "offline deterministic identity confirmation",
                    },
                    ensure_ascii=False,
                )
            )
        try:
            return ModelResponse(text=next(self._replies))
        except StopIteration as exc:
            raise RuntimeError("offline probe requested more than three decisions") from exc


def _git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _git_status(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return ["unavailable"]
    return [line for line in result.stdout.splitlines() if line]


def _source_tree_digest(root: Path) -> str:
    """Hash the local adapter source, including uncommitted and untracked files."""

    candidates = []
    for directory in (
        root / "src" / "robomem",
        root / "integrations" / "xpolicylab" / "AgenticRoboMem",
    ):
        candidates.extend(path for path in directory.rglob("*") if path.is_file())
    candidates.extend(
        [
            root / "configs" / "rmbench" / "agentic_policy.yaml",
            root / "configs" / "rmbench" / "franka_demo_clean.yaml",
            root / "scripts" / "run_rmbench_offline_probe.py",
            root / "pyproject.toml",
        ]
    )
    digest = hashlib.sha256()
    for path in sorted(set(candidates)):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        content = path.read_bytes()
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _install_task_config(source: Path, rmbench_root: Path) -> str:
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    name = f"agentic_robomem_{digest[:12]}"
    target = rmbench_root / "env_cfg" / "task_config" / f"{name}.yml"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.read_bytes() != source.read_bytes():
        raise RuntimeError(f"task config hash collision at {target}")
    if not target.exists():
        temporary = target.with_suffix(".yml.tmp")
        temporary.write_bytes(source.read_bytes())
        temporary.replace(target)
    return name


def _wire_action(step) -> dict[str, np.ndarray]:
    from robomem.core.skill import ArmName

    result = {}
    for arm, prefix in ((ArmName.LEFT, "left"), (ArmName.RIGHT, "right")):
        command = step.commands[arm]
        quaternion = np.asarray(command.pose.quaternion_xyzw, dtype=np.float32)
        result[f"{prefix}_ee_pose"] = np.r_[
            np.asarray(command.pose.position_m, dtype=np.float32),
            quaternion[[3, 0, 1, 2]],
        ]
        result[f"{prefix}_ee_joint_state"] = np.array(
            [command.gripper], dtype=np.float32
        )
    return result


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "rmbench" / "agentic_policy.yaml"),
    )
    parser.add_argument(
        "--rmbench-root",
        default=os.environ.get("RMBENCH_ROOT"),
        help="RMBench checkout (defaults to RMBENCH_ROOT)",
    )
    parser.add_argument(
        "--run-root",
        default=str(REPO_ROOT / "runs" / "rmbench_offline_probe"),
    )
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--query", default="gray stapler")
    parser.add_argument(
        "--spatial-hint", default="lower-left in the current head view"
    )
    parser.add_argument(
        "--record", default="The displayed target is a slim light-gray stapler."
    )
    parser.add_argument("--max-actions", type=int, default=100)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    cli = _parse_args(argv)
    if not cli.rmbench_root:
        raise ValueError("set RMBENCH_ROOT or pass --rmbench-root")
    rmbench_root = Path(cli.rmbench_root).expanduser().resolve()
    if not (rmbench_root / "scripts" / "eval_policy_xpolicylab.py").is_file():
        raise FileNotFoundError(f"invalid RMBench root: {rmbench_root}")
    if cli.max_actions < 1:
        raise ValueError("--max-actions must be positive")

    config_path = Path(cli.config).expanduser().resolve()
    run_root = Path(cli.run_root).expanduser().resolve()
    config = load_config(config_path)
    resolved_config_text = yaml.safe_dump(config, sort_keys=True)
    resolved_config_hash = hashlib.sha256(
        resolved_config_text.encode("utf-8")
    ).hexdigest()
    task_config = Path(str(config["task_config_source"])).expanduser()
    if not task_config.is_absolute():
        task_config = (REPO_ROOT / task_config).resolve()
    task_config_name = _install_task_config(task_config, rmbench_root)

    for path in (rmbench_root, rmbench_root / "scripts"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    os.chdir(rmbench_root)
    from eval_policy_xpolicylab import (
        class_decorator,
        load_task_args,
        robotwin_obs_to_xpolicylab,
        xpolicylab_action_to_robotwin,
    )

    stamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%z")
    run_dir = run_root / f"seed_{cli.seed}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "resolved_agent_config.yaml").write_text(
        resolved_config_text,
        encoding="utf-8",
    )
    git_status = _git_status(REPO_ROOT)
    manifest = {
        "schema_version": 1,
        "diagnostic_only": True,
        "public_observation_only": True,
        "model": "offline-public-rmbench-probe",
        "api_calls": 0,
        "seed": cli.seed,
        "query": cli.query,
        "spatial_hint": cli.spatial_hint,
        "record": cli.record,
        "max_actions": cli.max_actions,
        "grasp_refinement": config.get("grasp_refinement"),
        "budget": config.get("budget"),
        "config_path": str(config_path),
        "resolved_agent_config_sha256": resolved_config_hash,
        "task_config": str(task_config),
        "task_config_sha256": hashlib.sha256(task_config.read_bytes()).hexdigest(),
        "agentic_robo_mem_commit": _git_commit(REPO_ROOT),
        "agentic_robo_mem_dirty": bool(git_status),
        "agentic_robo_mem_status": git_status,
        "agentic_source_tree_sha256": _source_tree_digest(REPO_ROOT),
        "rmbench_commit": _git_commit(rmbench_root),
        "xpolicylab_commit": _git_commit(rmbench_root / "XPolicyLab"),
    }
    (run_dir / "probe_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    config.update(
        {
            "model_instance": OfflineProbeModel(
                query=cli.query,
                spatial_hint=cli.spatial_hint,
                record=cli.record,
            ),
            "run_root": str(run_dir),
        }
    )
    runtime = build_runtime(config)
    user_args = {
        "task_name": "observe_and_pickup",
        "task_config": task_config_name,
        "ckpt_setting": "offline-public-probe",
        "policy_name": "AgenticRoboMem",
    }
    task_args, _ = load_task_args(user_args)
    task_args["eval_mode"] = True
    task_args["eval_video_log"] = False
    task_env = class_decorator("observe_and_pickup")
    episode_id = str(cli.seed)
    actions = 0
    try:
        task_env.setup_demo(now_ep_num=0, seed=cli.seed, is_test=True, **task_args)
        task_env.set_instruction("observe_and_pickup")
        runtime.prepare_case("observe_and_pickup", episode_id, resume=False)
        while not runtime.terminal and actions < cli.max_actions:
            raw_observation = task_env.get_obs()
            public_observation = robotwin_obs_to_xpolicylab(
                raw_observation,
                instruction=task_env.get_instruction(),
                env_idx=0,
                frequency=int(config.get("frequency", 30)),
                task_env=task_env,
            )
            runtime.update_obs(
                normalize_xpolicy_observation(
                    public_observation,
                    episode_id,
                    actions,
                )
            )
            action = runtime.get_action()
            if action is None:
                if runtime.terminal:
                    break
                raise RuntimeError("runtime returned no action before terminal state")
            flat_action, action_type = xpolicylab_action_to_robotwin(
                _wire_action(action),
                action_type="ee",
                current_observation=raw_observation,
            )
            task_env.take_action(flat_action, action_type=action_type)
            actions += 1
        if not runtime.terminal:
            raise RuntimeError(f"offline probe exceeded {cli.max_actions} actions")
        summary = runtime.trial_end(
            bool(task_env.eval_success),
            {"probe": True, "sim_actions": actions},
        )
    finally:
        try:
            task_env.close_env()
        except Exception:
            pass

    output = {
        "run_dir": str(run_dir),
        "summary": summary,
        "canonical_events": [item["event"] for item in runtime._events],
    }
    (run_dir / "probe_result.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
