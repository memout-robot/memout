"""Regression boundary between opt-in RMBench code and the RoboMME path."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.envs.robomme_control import servo_to
from robomem.core.model import DummyModel
from robomem.integrations.rmbench_bootstrap import build_runtime
from robomem.policy.model_policy import render_messages


def _normalized_message() -> dict[str, object]:
    frame = np.zeros((2, 2, 3), dtype=np.uint8)
    messages = render_messages(
        "move the cube",
        {"base": frame},
        [0.12, -0.034, 0.25],
        True,
        "picked once",
        last_outcome="moved 2 cm left",
        clearance_cm=7.5,
        offset_cm=[2.0, -3.0],
    )
    content = messages[1]["content"]
    return {
        "roles": [message["role"] for message in messages],
        "system_opening": messages[0]["content"].splitlines()[0],
        "user_text": content[0]["text"],
        "camera_label": content[1]["text"],
        "image_kind": content[2]["type"],
        "image_prefix": content[2]["image_url"]["url"][:22],
    }


class _FakeServoEnv:
    def __init__(self) -> None:
        pose = SimpleNamespace(p=np.array([0.0, 0.0, 0.20], dtype=float))
        self.unwrapped = SimpleNamespace(
            agent=SimpleNamespace(tcp=SimpleNamespace(pose=pose))
        )
        self.action_space = SimpleNamespace(shape=(4,))
        self.actions: list[list[float]] = []

    def step(self, action):
        command = np.asarray(action, dtype=float)
        self.actions.append(command.tolist())
        self.unwrapped.agent.tcp.pose.p += command[:3]
        return {"rgb": "unchanged"}, 0.0, False, False, {}


def _normalized_controller_output() -> dict[str, object]:
    env = _FakeServoEnv()
    result = servo_to(
        env,
        [0.01, -0.02, 0.23],
        gripper=1.0,
        max_steps=2,
        gain=1.0,
        step_clamp=0.6,
        tol=1e-9,
    )
    return {
        "actions": np.round(np.asarray(env.actions), 6).tolist(),
        "reached": result.reached,
        "steps_used": result.steps_used,
        "stopped_early": result.stopped_early,
        "final_position": np.round(env.unwrapped.agent.tcp.pose.p, 6).tolist(),
    }


def test_importing_rmbench_tracking_does_not_import_torch_or_transformers():
    env = dict(os.environ)
    src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    program = """
import importlib
import json
import sys
importlib.import_module('robomem.integrations.rmbench_bootstrap')
print(json.dumps({'torch': 'torch' in sys.modules,
                  'transformers': 'transformers' in sys.modules}))
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert json.loads(result.stdout) == {"torch": False, "transformers": False}


def test_importing_top_level_robomem_does_not_import_rmbench_bootstrap():
    env = dict(os.environ)
    src = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    program = """
import json
import sys
import robomem
print(json.dumps({'bootstrap': 'robomem.integrations.rmbench_bootstrap' in sys.modules}))
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert json.loads(result.stdout) == {"bootstrap": False}


def test_robomme_model_message_is_identical_before_and_after_rmbench_import():
    expected = {
        "roles": ["system", "user"],
        "system_opening": "You are controlling a Franka arm over a tabletop, one command at a time.",
        "user_text": (
            "Task: move the cube\n\n"
            "You are here: x=+12.0 cm, y=-3.4 cm, z=+25.0 cm above the table.\n"
            "Height above the table: 7.5 cm.\n"
            "The cube is 3.0 cm to your right and 2.0 cm forward.\n"
            "Gripper: open\n\n"
            "Your last command: moved 2 cm left\n\n"
            "Memory of what has happened so far:\n"
            "picked once\n\n"
            "Give the next command."
        ),
        "camera_label": "base camera:",
        "image_kind": "image_url",
        "image_prefix": "data:image/png;base64,",
    }
    before = _normalized_message()
    module = importlib.import_module("robomem.integrations.rmbench_bootstrap")
    importlib.reload(module)
    after = _normalized_message()
    assert before == expected
    assert after == expected


def test_robomme_controller_output_is_identical_before_and_after_rmbench_import():
    expected = {
        "actions": [[0.01, -0.02, 0.03, 1.0]],
        "reached": True,
        "steps_used": 1,
        "stopped_early": None,
        "final_position": [0.01, -0.02, 0.23],
    }
    before = _normalized_controller_output()
    module = importlib.import_module("robomem.integrations.rmbench_bootstrap")
    importlib.reload(module)
    after = _normalized_controller_output()
    assert before == expected
    assert after == expected


class _GrounderStub:
    def segment(self, query, rgb):
        return []

    def segment_box(self, rgb, box_xyxy):
        raise AssertionError("not called while constructing runtime")


def test_wrist_refinement_is_absent_without_explicit_rmbench_config():
    with tempfile.TemporaryDirectory() as directory:
        common = {
            "run_root": directory,
            "model_instance": DummyModel(),
            "grounder_instance": _GrounderStub(),
        }
        legacy = build_runtime(common)
        enabled = build_runtime(
            {
                **common,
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
            }
        )

    assert legacy.wrist_refiner is None
    assert legacy.confirmation_policy is None
    assert legacy.grounding_quality is None
    assert enabled.wrist_refiner.backend is common["grounder_instance"]
    assert enabled.wrist_refiner.config.max_translation_m == 0.03
    assert enabled.wrist_refiner.config.max_yaw_delta_deg == 15.0
    assert enabled.confirmation_policy is not None
    assert enabled.grounding_quality is not None
    assert enabled.budget.max_model_calls == 12
    assert enabled.budget.max_cost_usd == 5.0
