"""Manifest, resume, and command tests for the RMBench launcher."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_rmbench_eval as rmbench_eval  # noqa: E402
from run_rmbench_eval import (  # noqa: E402
    build_eval_command,
    evaluator_environment,
    initial_attempt_ledger,
    pending_seeds,
    prepare_run,
    parse_evaluator_outcome,
    resolve_paths,
    validate_config,
)


def config():
    return {
        "name": "rmbench_franka_observe_pickup",
        "policy_name": "AgenticRoboMem",
        "protocol": "ws",
        "host": "localhost",
        "port": 6000,
        "task": "observe_and_pickup",
        "seeds": [0, 1],
        "memory_mode": "symbolic_visual_memory",
        "embodiment": "franka",
        "action_type": "ee",
        "task_config_source": str(ROOT / "configs" / "rmbench" / "franka_demo_clean.yaml"),
        "model": {
            "backend": "api",
            "provider": "openrouter",
            "model": "openai/gpt-6-astra",
            "key_env": "OPEN_ROUTER_KEY",
            "reasoning": {"enabled": True},
            "max_tokens": 3000,
        },
        "grasp_refinement": {
            "mode": "wrist_rgbd",
            "max_translation_m": 0.03,
            "max_yaw_delta_deg": 15.0,
            "active_wrist_only": True,
        },
        "budget": {
            "max_model_calls": 12,
            "max_tokens": 36000,
            "max_cost_usd": 5.0,
            "max_latency_s": 600.0,
        },
        "rmbench_root": None,
        "run_root": None,
        "timeout_s": 1200,
    }


def fake_rmbench(root):
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "eval_policy_xpolicylab.py").write_text("# evaluator\n")
    task_configs = root / "env_cfg" / "task_config"
    task_configs.mkdir(parents=True)
    (task_configs / "demo_clean.yml").write_text("original: true\n")
    return root


def test_paths_resolve_from_explicit_config_then_environment_without_defaults_leaking():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        env_rmbench = fake_rmbench(base / "env-rmbench")
        env_runs = base / "env-runs"
        old = {key: os.environ.get(key) for key in ("RMBENCH_ROOT", "ROBOMEM_RUN_ROOT")}
        os.environ["RMBENCH_ROOT"] = str(env_rmbench)
        os.environ["ROBOMEM_RUN_ROOT"] = str(env_runs)
        try:
            rmbench, runs = resolve_paths(config())
            assert rmbench == env_rmbench.resolve()
            assert runs == env_runs.resolve()

            explicit = config()
            explicit["rmbench_root"] = str(fake_rmbench(base / "explicit-rmbench"))
            explicit["run_root"] = str(base / "explicit-runs")
            rmbench, runs = resolve_paths(explicit)
            assert "explicit-rmbench" in str(rmbench)
            assert "explicit-runs" in str(runs)
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def test_manifest_is_secret_free_and_installs_a_run_scoped_task_config():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        rmbench = fake_rmbench(base / "RMBench")
        run_root = base / "runs"
        cfg = config()
        old_key = os.environ.get("OPEN_ROUTER_KEY")
        os.environ["OPEN_ROUTER_KEY"] = "TOP_SECRET_VALUE"
        try:
            prepared = prepare_run(cfg, rmbench, run_root)
        finally:
            if old_key is None:
                os.environ.pop("OPEN_ROUTER_KEY", None)
            else:
                os.environ["OPEN_ROUTER_KEY"] = old_key
        manifest_text = (prepared.run_dir / "manifest.json").read_text()
        assert "TOP_SECRET_VALUE" not in manifest_text
        assert "api_key" not in manifest_text.lower()
        assert '"key_env": "OPEN_ROUTER_KEY"' in manifest_text
        assert prepared.manifest["grasp_refinement"] == cfg["grasp_refinement"]
        assert prepared.manifest["budget"] == cfg["budget"]
        assert len(prepared.manifest["agent_config_sha256"]) == 64
        assert prepared.task_config_name.startswith("agentic_robomem_")
        installed = rmbench / "env_cfg" / "task_config" / f"{prepared.task_config_name}.yml"
        assert installed.read_bytes() == Path(cfg["task_config_source"]).read_bytes()
        assert (rmbench / "env_cfg" / "task_config" / "demo_clean.yml").read_text() == "original: true\n"


def test_changed_model_memory_or_embodiment_rejects_resume():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        rmbench = fake_rmbench(base / "RMBench")
        runs = base / "runs"
        original = config()
        prepare_run(original, rmbench, runs)
        changes = (
            ("model", lambda value: value["model"].update({"model": "anthropic/claude-opus-5.5"})),
            ("memory_mode", lambda value: value.update({"memory_mode": "no_memory"})),
            ("embodiment", lambda value: value.update({"embodiment": "aloha"})),
            (
                "grasp_refinement",
                lambda value: value["grasp_refinement"].update(
                    {"max_translation_m": 0.02}
                ),
            ),
        )
        for expected, mutate in changes:
            changed = copy.deepcopy(original)
            mutate(changed)
            try:
                prepare_run(changed, rmbench, runs)
            except (RuntimeError, ValueError) as exc:
                assert expected in str(exc)
            else:
                raise AssertionError(f"incompatible {expected} setting was resumed")


@pytest.mark.parametrize(
    "key,original,changed,expected",
    [
        ("tool_contact_offset_m", 0.12, 0.10, "franka_execution"),
        ("attachment_tolerance_m", 0.08, 0.04, "franka_execution"),
        ("frequency", 30, 20, "evaluator"),
        ("instruction_type", "seen", "unseen", "evaluator"),
    ],
)
def test_behavior_changing_execution_or_evaluator_setting_rejects_resume(
    key, original, changed, expected
):
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        rmbench = fake_rmbench(base / "RMBench")
        runs = base / "runs"
        initial = config()
        initial[key] = original
        prepare_run(initial, rmbench, runs)

        incompatible = copy.deepcopy(initial)
        incompatible[key] = changed
        with pytest.raises(RuntimeError, match=expected):
            prepare_run(incompatible, rmbench, runs)


def test_completed_seeds_are_skipped_and_interrupted_attempt_is_recovered():
    with tempfile.TemporaryDirectory() as directory:
        run_dir = Path(directory)
        completed = run_dir / "seeds" / "seed_000000"
        completed.mkdir(parents=True)
        (completed / "summary.json").write_text(
            json.dumps({"status": "completed", "returncode": 0})
        )
        interrupted = run_dir / "seeds" / "seed_000001"
        interrupted.mkdir(parents=True)
        (interrupted / "attempt_001.log").write_text("partial")
        (interrupted / "attempts.json").write_text(
            json.dumps({"attempts": [{"attempt": 1, "status": "running"}]})
        )
        assert pending_seeds(run_dir, [0, 1, 2]) == [1, 2]
        attempts, number = initial_attempt_ledger(interrupted)
        assert attempts == [
            {"attempt": 1, "status": "interrupted_process", "log": "attempt_001.log"}
        ]
        assert number == 2


def test_official_command_selects_policy_franka_ee_and_generated_config():
    with tempfile.TemporaryDirectory() as directory:
        rmbench = fake_rmbench(Path(directory) / "RMBench")
        command = build_eval_command(
            config(), rmbench, "agentic_robomem_deadbeef", seed=7, python="python-test"
        )
        rendered = " ".join(command)
        assert command[0] == "python-test"
        assert str(rmbench / "scripts" / "eval_policy_xpolicylab.py") in command
        for fragment in (
            "--policy_name AgenticRoboMem",
            "--env_cfg_type franka",
            "--task_name observe_and_pickup",
            "--task_config agentic_robomem_deadbeef",
            "--additional_info action_type=ee",
            "--seed 7",
            "--test_num 1",
            "--eval_batch true",
            "--num_workers 1",
            "--max_seed_attempts 20",
        ):
            assert fragment in rendered


def test_non_positive_expert_seed_attempt_budget_is_rejected():
    cfg = config()
    cfg["max_seed_attempts"] = 0
    with pytest.raises(ValueError, match="max_seed_attempts"):
        validate_config(cfg)


def test_evaluator_environment_exposes_bundled_ffmpeg_under_expected_name():
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        bundled = base / "ffmpeg-static"
        bundled.write_text("#!/bin/sh\nexit 0\n")
        bundled.chmod(0o755)

        env = evaluator_environment(
            base / "run",
            environ={"PATH": str(base / "empty-bin")},
            bundled_executable=bundled,
        )

        shim = Path(env["PATH"].split(os.pathsep, 1)[0]) / "ffmpeg"
        assert shim.is_symlink()
        assert shim.resolve() == bundled.resolve()


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Final success rate: 1/1 = 100.0%", True),
        ("Final success rate: 0/1 = 0.0%", False),
    ],
)
def test_evaluator_outcome_distinguishes_task_success_from_process_completion(
    line, expected
):
    outcome = parse_evaluator_outcome(
        "noise\n"
        "Data has been saved to eval_result/task/run/_result.txt\n"
        f"{line}\n"
    )
    assert outcome == {
        "evaluator_success": expected,
        "success_count": 1 if expected else 0,
        "trial_count": 1,
        "result_artifact": "eval_result/task/run/_result.txt",
    }


def test_batch_outcome_records_actual_seed_and_expert_infeasible_skip():
    outcome = parse_evaluator_outcome(
        "Batch Eval: workers=1, target_episodes=1, seed_start=100000, "
        "max_seed_attempts=20\n"
        "error occurs during expert check! seed=100000 "
        "err=AssertionError: target_pose cannot be None for move action.\n"
        "place_block_mat | episode=0 | worker=0 | seed=100001 | success=True | "
        "batch success: 1/1 => 100.0%\n"
        "Data has been saved to eval_result/task/run/_result.txt\n"
        "Final batch success rate: 1/1 = 100.0%\n"
    )

    assert outcome == {
        "evaluator_success": True,
        "success_count": 1,
        "trial_count": 1,
        "result_artifact": "eval_result/task/run/_result.txt",
        "evaluated_seed": 100001,
        "skipped_seed_count": 1,
        "expert_skips": [
            {
                "seed": 100000,
                "reason": "expert_infeasible",
                "error": "AssertionError: target_pose cannot be None for move action.",
            }
        ],
    }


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


def test_runner_exports_the_pinned_official_task_set():
    assert getattr(rmbench_eval, "OFFICIAL_TASKS", None) == OFFICIAL_TASKS


@pytest.mark.parametrize("task", OFFICIAL_TASKS)
def test_all_official_tasks_are_accepted(task):
    candidate = config()
    candidate["task"] = task
    validate_config(candidate)


@pytest.mark.parametrize("task", ["", "unknown_task", "ObserveAndPickup", None])
def test_non_official_tasks_are_rejected(task):
    candidate = config()
    candidate["task"] = task
    with pytest.raises(ValueError, match="official RMBench task"):
        validate_config(candidate)


def test_repository_config_is_valid_and_contains_no_machine_path():
    path = ROOT / "configs" / "rmbench" / "agentic_policy.yaml"
    loaded = yaml.safe_load(path.read_text())
    validate_config(loaded)
    text = path.read_text()
    assert "/home/" not in text
    assert "api_key" not in text.lower()
    assert loaded["grasp_refinement"] == {
        "mode": "wrist_rgbd",
        "max_translation_m": 0.03,
        "max_yaw_delta_deg": 15.0,
        "active_wrist_only": True,
        "roi_padding_px": 8,
        "max_roi_fraction": 0.75,
            "max_precontact_roi_fraction": 0.95,
        "metric_gate_margin_m": 0.01,
        "alignment_tolerance_px": 12.0,
        "max_alignment_translation_m": 0.10,
            "alignment_target_x_fraction": 0.4,
        "alignment_target_y_fraction": 0.5,
        "min_depth_points": 3,
        "max_mask_fraction": 0.85,
        "max_uncertainty_m": 0.08,
        "max_support_spill_fraction": 0.90,
    }
    assert loaded["budget"] == {
        "max_model_calls": 12,
        "max_tokens": 36000,
        "max_cost_usd": 5.0,
        "max_latency_s": 600.0,
    }
    for path in (ROOT / "configs" / "base.yaml", ROOT / "configs" / "closed_loop.yaml"):
        assert "grasp_refinement" not in path.read_text(encoding="utf-8")


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rmbench_manifest: {len(tests)} tests passed")
