"""Focused checks for resumable ablation manifest compatibility."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/legacy"))

from run_full_control_history_ablation import (  # noqa: E402
    initial_attempt_ledger,
    manifest_mismatches,
    retry_delay_seconds,
)


def test_old_manifest_defaults_to_reasoning_disabled():
    existing = {"model": "m", "provider": "openrouter"}
    requested = {
        "model": "m",
        "provider": "openrouter",
        "reasoning_enabled": False,
    }
    assert manifest_mismatches(existing, requested) == []


def test_changed_reasoning_or_model_is_rejected_for_resume():
    existing = {
        "model": "openai/gpt-6-astra",
        "provider": "openrouter",
        "reasoning_enabled": False,
    }
    requested = {
        "model": "anthropic/claude-opus-5.5",
        "provider": "openrouter",
        "reasoning_enabled": True,
    }
    assert manifest_mismatches(existing, requested) == [
        ("model", "openai/gpt-6-astra", "anthropic/claude-opus-5.5"),
        ("reasoning_enabled", False, True),
    ]


def test_infrastructure_resume_preserves_attempt_ledger_and_numbers():
    existing = {
        "status": "runner_process_error",
        "attempts": [
            {"attempt": 1, "returncode": 1},
            {"attempt": 2, "returncode": 1},
            {"attempt": 3, "returncode": 1},
        ],
    }
    attempts, next_attempt = initial_attempt_ledger(existing, rerun=False)
    assert [item["attempt"] for item in attempts] == [1, 2, 3]
    assert next_attempt == 4
    assert initial_attempt_ledger(existing, rerun=True) == ([], 1)


def test_infrastructure_retry_delay_uses_exponential_backoff():
    assert retry_delay_seconds(1, 30.0) == 30.0
    assert retry_delay_seconds(2, 30.0) == 60.0
    assert retry_delay_seconds(3, 30.0) == 120.0
    assert retry_delay_seconds(3, 0.0) == 0.0


def test_interrupted_attempt_is_recovered_from_ledger_and_log_number():
    persisted = {
        "attempts": [
            {"attempt": 1, "returncode": 1},
            {"attempt": 2, "returncode": 1},
            {"attempt": 3, "returncode": 1},
        ]
    }
    attempts, next_attempt = initial_attempt_ledger(
        None,
        rerun=False,
        persisted=persisted,
        observed_attempt_numbers=[1, 2, 3, 4],
    )
    assert [item["attempt"] for item in attempts] == [1, 2, 3, 4]
    assert attempts[-1]["status"] == "interrupted_process"
    assert attempts[-1]["log"] == "runner_attempt_4.log"
    assert next_attempt == 5


def test_malformed_attempt_numbers_are_ignored_during_recovery():
    persisted = {
        "attempts": [
            {"attempt": None},
            {"attempt": "bad"},
            {"attempt": 2, "status": "runner_process_error"},
        ]
    }
    attempts, next_attempt = initial_attempt_ledger(
        None,
        rerun=False,
        persisted=persisted,
        observed_attempt_numbers=[3],
    )
    assert [item["attempt"] for item in attempts] == [2, 3]
    assert next_attempt == 4


if __name__ == "__main__":
    tests = [
        test_old_manifest_defaults_to_reasoning_disabled,
        test_changed_reasoning_or_model_is_rejected_for_resume,
        test_infrastructure_resume_preserves_attempt_ledger_and_numbers,
        test_infrastructure_retry_delay_uses_exponential_backoff,
        test_interrupted_attempt_is_recovered_from_ledger_and_log_number,
        test_malformed_attempt_numbers_are_ignored_during_recovery,
    ]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"ablation_manifest: {len(tests)} tests passed")
