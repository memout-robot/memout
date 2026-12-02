"""Identity, resume, and process-lifecycle tests for RMBench sweeps."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def sweep_api():
    try:
        from run_rmbench_sweep import (  # type: ignore[import-not-found]
            EpisodeKey,
            completed_episode_keys,
            iter_episode_keys,
            prepare_sweep,
            run_repetition,
            validate_sweep_config,
            wait_for_port_free,
            wait_for_policy_server,
        )
    except ImportError as exc:
        pytest.fail(f"RMBench sweep API is missing: {exc}")
    return {
        "EpisodeKey": EpisodeKey,
        "completed_episode_keys": completed_episode_keys,
        "iter_episode_keys": iter_episode_keys,
        "prepare_sweep": prepare_sweep,
        "run_repetition": run_repetition,
        "validate_sweep_config": validate_sweep_config,
        "wait_for_port_free": wait_for_port_free,
        "wait_for_policy_server": wait_for_policy_server,
    }


def config():
    return {
        "name": "rmbench_franka_all_tasks",
        "tasks": [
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
        ],
        "seeds": [0],
        "repetitions": 3,
        "policy_name": "AgenticRoboMem",
        "protocol": "ws",
        "host": "localhost",
        "port": 6000,
        "memory_mode": "symbolic_visual_memory",
        "embodiment": "franka",
        "action_type": "ee",
        "task_config_source": str(
            ROOT / "configs" / "rmbench" / "franka_demo_clean.yaml"
        ),
        "model": {"backend": "api", "model": "openai/gpt-6-astra"},
    }


@pytest.mark.parametrize("repetition", [0, -1, True, 1.5, "1"])
def test_episode_key_requires_a_positive_integer_repetition(repetition):
    EpisodeKey = sweep_api()["EpisodeKey"]
    with pytest.raises((TypeError, ValueError), match="repetition"):
        EpisodeKey("observe_and_pickup", 0, repetition)


def test_three_repetitions_have_unique_evaluator_and_policy_roots(tmp_path):
    api = sweep_api()
    keys = list(api["iter_episode_keys"](["observe_and_pickup"], [0], 3))

    assert [key.repetition for key in keys] == [1, 2, 3]
    assert len({key.evaluator_dir(tmp_path) for key in keys}) == 3
    assert len({key.policy_root(tmp_path) for key in keys}) == 3


def test_all_episode_directories_are_collision_free(tmp_path):
    api = sweep_api()
    keys = list(
        api["iter_episode_keys"](
            ["observe_and_pickup", "swap_blocks"], [0, 7], 3
        )
    )

    directories = [key.evaluator_dir(tmp_path) for key in keys]
    assert len(directories) == 12
    assert len(set(directories)) == len(directories)


def test_completed_keys_are_skipped_independently(tmp_path):
    api = sweep_api()
    keys = list(api["iter_episode_keys"](["observe_and_pickup"], [0], 3))
    completed = keys[1]
    completed.evaluator_dir(tmp_path).mkdir(parents=True)
    (completed.evaluator_dir(tmp_path) / "summary.json").write_text(
        json.dumps({"status": "completed", "returncode": 0}), encoding="utf-8"
    )

    assert api["completed_episode_keys"](tmp_path, keys) == {completed}


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda value: value.update({"repetitions": 2}), "repetitions"),
        (lambda value: value.update({"tasks": value["tasks"][:-1]}), "tasks"),
    ],
)
def test_incompatible_sweep_resume_is_rejected(tmp_path, mutation, match):
    api = sweep_api()
    original = config()
    api["prepare_sweep"](original, tmp_path)
    changed = copy.deepcopy(original)
    mutation(changed)

    with pytest.raises(RuntimeError, match=match):
        api["prepare_sweep"](changed, tmp_path)


def test_sweep_validation_rejects_duplicates_and_non_official_tasks():
    validate = sweep_api()["validate_sweep_config"]
    duplicate = config()
    duplicate["tasks"].append(duplicate["tasks"][0])
    with pytest.raises(ValueError, match="unique"):
        validate(duplicate)

    unknown = config()
    unknown["tasks"][0] = "not_an_official_task"
    with pytest.raises(ValueError, match="official RMBench task"):
        validate(unknown)


class FakeProcess:
    def __init__(self):
        self.terminated = False
        self.waited = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        self.waited = True
        return 0

    def kill(self):
        self.killed = True


def test_server_readiness_rejects_a_stale_listener_when_spawned_process_exits(
    monkeypatch,
):
    class ExitingProcess:
        def __init__(self):
            self.polls = iter((None, 1))

        def poll(self):
            return next(self.polls)

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    import run_rmbench_sweep

    monkeypatch.setattr(
        run_rmbench_sweep.socket,
        "create_connection",
        lambda *args, **kwargs: Connection(),
    )

    with pytest.raises(RuntimeError, match="exited before ready"):
        sweep_api()["wait_for_policy_server"](
            "localhost", 6000, ExitingProcess(), timeout_s=0.1
        )


def test_port_preflight_waits_for_a_stale_listener_to_release(monkeypatch):
    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    attempts = iter((Connection(), ConnectionRefusedError()))

    def connect(*args, **kwargs):
        result = next(attempts)
        if isinstance(result, OSError):
            raise result
        return result

    import run_rmbench_sweep

    monkeypatch.setattr(run_rmbench_sweep.socket, "create_connection", connect)
    monkeypatch.setattr(run_rmbench_sweep.time, "sleep", lambda _: None)

    sweep_api()["wait_for_port_free"]("localhost", 6000, timeout_s=0.1)


def test_policy_server_is_terminated_when_evaluator_fails(tmp_path):
    api = sweep_api()
    process = FakeProcess()
    seen = {}

    def popen(command, **kwargs):
        seen["command"] = command
        seen["env"] = kwargs["env"]
        return process

    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("evaluator failed")

    with pytest.raises(RuntimeError, match="evaluator failed"):
        api["run_repetition"](
            config(),
            tmp_path / "RMBench",
            tmp_path / "sweep",
            1,
            popen_factory=popen,
            port_free_waiter=lambda *args, **kwargs: None,
            port_waiter=lambda *args, **kwargs: None,
            evaluation_runner=fail_evaluation,
        )

    assert process.terminated is True
    assert process.waited is True
    assert process.killed is False
    assert seen["env"]["ROBOMEM_RUN_ROOT"] == str(
        (tmp_path / "sweep" / "policy" / "rep_001").resolve()
    )
    assert seen["command"][-2:] == ["--config-path", str(ROOT / "configs" / "rmbench" / "all_tasks.yaml")]


def test_a_hang_restarts_the_policy_server_before_the_rerun(tmp_path):
    api = sweep_api()
    processes = []

    def popen(command, **kwargs):
        processes.append(FakeProcess())
        return processes[-1]

    def hanging_evaluation(*args, on_hang, **kwargs):
        on_hang()
        return {}

    api["run_repetition"](
        config(),
        tmp_path / "RMBench",
        tmp_path / "sweep",
        1,
        popen_factory=popen,
        port_free_waiter=lambda *args, **kwargs: None,
        port_waiter=lambda *args, **kwargs: None,
        evaluation_runner=hanging_evaluation,
    )

    tasks = len(config()["tasks"])
    assert len(processes) == tasks + 1
    assert all(process.terminated for process in processes)
