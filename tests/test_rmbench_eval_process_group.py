import importlib.util
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_eval_script():
    spec = importlib.util.spec_from_file_location("run_rmbench_eval", ROOT / "scripts" / "run_rmbench_eval.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_a_timed_out_evaluator_takes_its_spawned_workers_down_with_it():
    module = _load_eval_script()
    with tempfile.TemporaryDirectory() as directory:
        marker = Path(directory) / "child.pid"
        # the main process spawns a worker that outlives it unless the group is stopped
        command = ["sh", "-c", f"sleep 60 & echo $! > {marker}; wait"]
        with (Path(directory) / "log").open("w") as stream:
            started = time.monotonic()
            returncode = module._run_process_group(command, cwd=directory, env=None, stream=stream, timeout_s=1.0)
        assert returncode == 124
        assert time.monotonic() - started < 20
        child = int(marker.read_text().strip())
        time.sleep(0.2)
        alive = subprocess.run(["kill", "-0", str(child)], capture_output=True).returncode == 0
        assert not alive


def test_a_hung_attempt_is_rerun_from_an_empty_policy_episode(monkeypatch):
    module = _load_eval_script()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        policy_root = root / "policy"
        counter = root / "count"
        # the first attempt writes a partial episode and hangs; the second finishes
        script = (
            f"n=$(cat {counter} 2>/dev/null || echo 0); echo $((n+1)) > {counter}; "
            f"mkdir -p {policy_root}/swap_T/500000; echo partial > {policy_root}/swap_T/500000/trace.jsonl; "
            '[ "$n" = 0 ] && sleep 60; echo done'
        )
        monkeypatch.setattr(module, "build_eval_command", lambda *args, **kwargs: ["sh", "-c", script])
        monkeypatch.setattr(module, "evaluator_environment", lambda run_dir: None)
        # the partial episode went quiet before the kill
        monkeypatch.setattr(module, "HANG_QUIET_S", 0.0)
        prepared = module.PreparedRun(root / "eval", {}, "task_config", root / "task_config.yml")
        config = {"task": "swap_T", "seeds": [4], "timeout_s": 1.0, "hang_retries": 2, "policy_run_root": str(policy_root)}
        aggregate = module.run_evaluation(config, prepared, root)
        summary = aggregate["seeds"][0]
        assert summary["status"] == "completed"
        assert summary["hung_attempts"] == 1
        assert [item["status"] for item in summary["attempts"]] == ["hung", "completed"]
        assert summary["attempts"][0]["quarantined_policy_episodes"] == ["500000.hung_attempt_001"]
        assert (policy_root / "swap_T" / "500000.hung_attempt_001" / "trace.jsonl").exists()


def test_a_seed_that_keeps_hanging_stops_after_the_retry_budget(monkeypatch):
    module = _load_eval_script()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        monkeypatch.setattr(module, "build_eval_command", lambda *args, **kwargs: ["sh", "-c", "sleep 60"])
        monkeypatch.setattr(module, "evaluator_environment", lambda run_dir: None)
        prepared = module.PreparedRun(root / "eval", {}, "task_config", root / "task_config.yml")
        config = {"task": "swap_T", "seeds": [4], "timeout_s": 0.5, "hang_retries": 1}
        summary = module.run_evaluation(config, prepared, root)["seeds"][0]
        assert summary["returncode"] == 124
        assert summary["hung_attempts"] == 2
        assert len(summary["attempts"]) == 2


def test_an_episode_still_acting_at_the_timeout_is_a_failure_not_a_hang(monkeypatch):
    module = _load_eval_script()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        policy_root = root / "policy"
        # the policy keeps writing its trace until the evaluator is killed
        script = (
            f"mkdir -p {policy_root}/blocks_ranking_try/100000; "
            f"while true; do echo step >> {policy_root}/blocks_ranking_try/100000/trace.jsonl; sleep 0.1; done"
        )
        monkeypatch.setattr(module, "build_eval_command", lambda *args, **kwargs: ["sh", "-c", script])
        monkeypatch.setattr(module, "evaluator_environment", lambda run_dir: None)
        restarts = []
        prepared = module.PreparedRun(root / "eval", {}, "task_config", root / "task_config.yml")
        config = {"task": "blocks_ranking_try", "seeds": [0], "timeout_s": 1.0, "hang_retries": 2, "policy_run_root": str(policy_root)}
        summary = module.run_evaluation(config, prepared, root, on_hang=lambda: restarts.append(1))["seeds"][0]
        assert summary["status"] == "timeout"
        assert summary["evaluator_success"] is False
        assert summary["hung_attempts"] == 0 and len(summary["attempts"]) == 1
        assert restarts == []
        assert (policy_root / "blocks_ranking_try" / "100000" / "trace.jsonl").exists()
        assert module.pending_seeds(prepared.run_dir, [0]) == []
