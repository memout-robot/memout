"""Reversible XPolicyLab install and thin-shim tests."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from install_rmbench_integration import install, remove  # noqa: E402
from robomem.core.skill import ArmName, FailureCode  # noqa: E402
from robomem.core.model import DummyModel  # noqa: E402
from robomem.integrations.rmbench_runtime import RMBenchPolicyRuntime  # noqa: E402
from robomem.skills.base import ActionChunk, ActionStep, ArmCommand, PoseTarget  # noqa: E402


def fake_rmbench(root: Path) -> Path:
    policy = root / "XPolicyLab" / "policy"
    policy.mkdir(parents=True)
    return policy


def test_symlink_install_is_relative_idempotent_and_confined_to_policy_directory():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "RMBench"
        policy = fake_rmbench(root)
        target = install(root, mode="symlink")
        assert target == policy / "AgenticRoboMem"
        assert target.is_symlink()
        assert not os.path.isabs(os.readlink(target))
        assert install(root, mode="symlink") == target
        assert sorted(path.name for path in policy.iterdir()) == ["AgenticRoboMem"]


def test_installer_refuses_to_overwrite_or_remove_unrelated_content():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "RMBench"
        policy = fake_rmbench(root)
        target = policy / "AgenticRoboMem"
        target.mkdir()
        marker = target / "owned_by_someone_else.txt"
        marker.write_text("keep", encoding="utf-8")
        for operation in (lambda: install(root, mode="copy"), lambda: remove(root)):
            try:
                operation()
            except RuntimeError as exc:
                assert "refus" in str(exc).lower() or "managed" in str(exc).lower()
            else:
                raise AssertionError("unrelated installation was accepted")
        assert marker.read_text() == "keep"


def test_remove_deletes_only_matching_managed_symlink():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "RMBench"
        policy = fake_rmbench(root)
        target = install(root, mode="symlink")
        assert remove(root) is True
        assert not target.exists() and not target.is_symlink()
        assert remove(root) is False

        unrelated = Path(directory) / "unrelated"
        unrelated.mkdir()
        target.symlink_to(unrelated, target_is_directory=True)
        try:
            remove(root)
        except RuntimeError as exc:
            assert "matching" in str(exc).lower()
        else:
            raise AssertionError("unrelated symlink was removed")
        assert target.is_symlink()


def test_copy_install_records_hashes_and_refuses_modified_remove():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "RMBench"
        fake_rmbench(root)
        target = install(root, mode="copy")
        manifest_path = target / ".agentic_robo_mem_install.json"
        manifest = json.loads(manifest_path.read_text())
        assert manifest["manager"] == "agentic-robo-mem"
        assert "model.py" in manifest["files"]
        assert manifest["source_commit"]
        assert install(root, mode="copy") == target

        (target / "model.py").write_text("modified", encoding="utf-8")
        try:
            remove(root)
        except RuntimeError as exc:
            assert "modified" in str(exc).lower()
        else:
            raise AssertionError("modified managed copy was removed")
        assert target.exists()


def load_shim_module():
    package = types.ModuleType("XPolicyLab")
    template_module = types.ModuleType("XPolicyLab.model_template")

    class ModelTemplate:
        pass

    template_module.ModelTemplate = ModelTemplate
    old_package = sys.modules.get("XPolicyLab")
    old_template = sys.modules.get("XPolicyLab.model_template")
    sys.modules["XPolicyLab"] = package
    sys.modules["XPolicyLab.model_template"] = template_module
    try:
        path = ROOT / "integrations" / "xpolicylab" / "AgenticRoboMem" / "model.py"
        spec = importlib.util.spec_from_file_location("agentic_shim_test", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module
    finally:
        if old_package is None:
            sys.modules.pop("XPolicyLab", None)
        else:
            sys.modules["XPolicyLab"] = old_package
        if old_template is None:
            sys.modules.pop("XPolicyLab.model_template", None)
        else:
            sys.modules["XPolicyLab.model_template"] = old_template


class FakeRuntime:
    def __init__(self, output=None):
        self.calls = []
        self.output = output

    def prepare_case(self, task, episode_id, *, resume=True):
        self.calls.append(("prepare_case", task, episode_id, resume))
        return Path("episode")

    def reset(self):
        self.calls.append(("reset",))

    def update_obs(self, obs):
        self.calls.append(("update_obs", obs))

    def get_action(self):
        self.calls.append(("get_action",))
        return self.output

    def trial_end(self, success, info=None):
        self.calls.append(("trial_end", success, info))
        return {"success": success}


def public_observation():
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    return {
        "instruction": "pick the remembered block",
        "vision": {
            "cam_head": {
                "color": rgb,
                "depth": np.ones((2, 3)),
                "intrinsic_matrix": np.eye(3),
                "extrinsics_matrix": np.eye(4),
                "shape": (2, 3),
            }
        },
        "state": {
            "left_arm_joint_state": np.zeros(7),
            "right_arm_joint_state": np.zeros(7),
            "left_ee_joint_state": np.array([0.0]),
            "right_ee_joint_state": np.array([0.0]),
            "left_tcp_pose": np.array([0.1, 0.2, 0.3, 0.9, 0.1, 0.2, 0.3]),
            "right_tcp_pose": np.array([0.4, 0.5, 0.6, 1.0, 0.0, 0.0, 0.0]),
        },
    }


def test_shim_delegates_lifecycle_normalizes_without_mutation_and_restores_wire_pose_order():
    module = load_shim_module()
    quaternion_xyzw = np.array([0.1, 0.2, 0.3, 0.9])
    left = ArmCommand(PoseTarget(np.array([0.7, 0.1, 0.4]), quaternion_xyzw), 0.25)
    right = ArmCommand(PoseTarget(np.array([0.6, -0.1, 0.4]), quaternion_xyzw), 0.75)
    runtime = FakeRuntime(ActionStep({ArmName.LEFT: left, ArmName.RIGHT: right}))
    shim = module.Model(
        {
            "runtime": runtime,
            "agentic_robo_mem_root": str(ROOT),
            "resume_episode": False,
        }
    )
    prepared_case = shim.prepare_case({"task_name": "observe_and_pickup", "seed": 42})
    assert prepared_case == "episode"
    assert json.loads(json.dumps({"result": prepared_case})) == {"result": "episode"}
    shim.reset()
    raw = public_observation()
    original = copy.deepcopy(raw)
    shim.update_obs(raw)
    normalized = runtime.calls[-1][1]
    assert normalized.views["head"] is raw["vision"]["cam_head"]["color"]
    assert np.array_equal(normalized.state["left"]["tcp_pose"][3:], [0.1, 0.2, 0.3, 0.9])
    assert np.array_equal(raw["vision"]["cam_head"]["color"], original["vision"]["cam_head"]["color"])
    assert np.array_equal(raw["state"]["left_tcp_pose"], original["state"]["left_tcp_pose"])

    actions = shim.get_action()
    assert isinstance(actions, list) and len(actions) == 1
    action = actions[0]
    assert set(action) == {
        "left_ee_pose",
        "right_ee_pose",
        "left_ee_joint_state",
        "right_ee_joint_state",
    }
    normalized_q = quaternion_xyzw / np.linalg.norm(quaternion_xyzw)
    assert np.allclose(action["left_ee_pose"][3:], normalized_q[[3, 0, 1, 2]])
    assert action["left_ee_joint_state"].tolist() == [0.25]
    assert shim.on_trial_end({"success": True, "seed": 42}) == {"success": True}
    assert [call[0] for call in runtime.calls] == [
        "prepare_case",
        "reset",
        "update_obs",
        "get_action",
        "trial_end",
    ]


def test_shim_passes_through_already_wire_formatted_action_dicts():
    module = load_shim_module()
    wire = [{"left_ee_pose": np.arange(7), "custom": "unchanged"}]
    runtime = FakeRuntime(wire)
    shim = module.Model({"runtime": runtime, "agentic_robo_mem_root": str(ROOT)})
    assert shim.get_action() is wire


def test_deploy_config_keeps_required_xpolicylab_keys():
    text = (ROOT / "integrations" / "xpolicylab" / "AgenticRoboMem" / "deploy.yml").read_text()
    for fragment in (
        "policy_name: AgenticRoboMem",
        "protocol: ws",
        "host:",
        "port:",
        "agentic_robo_mem_root:",
    ):
        assert fragment in text


def test_configured_runtime_factory_is_importable_and_builds_with_injected_backends():
    deploy_path = ROOT / "integrations" / "xpolicylab" / "AgenticRoboMem" / "deploy.yml"
    config = yaml.safe_load(deploy_path.read_text())
    module_name, attribute = config["runtime_factory"].split(":", 1)
    factory = getattr(__import__(module_name, fromlist=[attribute]), attribute)

    class Grounder:
        def segment(self, query, rgb):
            return []

    class Motion:
        def plan_pose(self, arm, target_pose, current_state):
            raise AssertionError("not called during construction")

    with tempfile.TemporaryDirectory() as directory:
        configured = dict(config)
        configured.update(
            {
                "model_instance": DummyModel(),
                "grounder_instance": Grounder(),
                "motion_instance": Motion(),
                "run_root": directory,
            }
        )
        runtime = factory(configured)
    assert isinstance(runtime, RMBenchPolicyRuntime)


def test_rmbench_motion_backend_delegates_one_ee_goal_to_environment_curobo():
    """Catch regressions back to policy-side linear waypoint interpolation."""

    from robomem.integrations.rmbench_bootstrap import RMBenchCuroboMotionBackend

    backend = RMBenchCuroboMotionBackend()
    target = PoseTarget(
        np.array([0.62, -0.18, 0.24]),
        np.array([0.0, 0.0, 0.0, 1.0]),
    )
    state = {
        "right": {
            "ee_pose": np.array([0.30, -0.20, 0.30, 0.0, 0.0, 0.0, 1.0]),
            "gripper": 0.25,
        }
    }

    result = backend.plan_pose(ArmName.RIGHT, target, state)

    assert isinstance(result, ActionChunk)
    assert len(result.steps) == 1
    command = result.steps[0].commands[ArmName.RIGHT]
    assert command.pose.position_m == pytest.approx([0.62, -0.18, 0.24])
    assert command.gripper == pytest.approx(0.25)
    assert result.cost == pytest.approx(np.linalg.norm([0.32, 0.02, -0.06]))
    assert result.meta == {
        "delegate": "rmbench.take_action",
        "action_type": "ee",
        "planner": "curobo",
    }


def test_runtime_uses_rmbench_curobo_motion_backend_by_default():
    """Catch accidental fallback to a backend that claims to plan locally."""

    from robomem.integrations.rmbench_bootstrap import (
        RMBenchCuroboMotionBackend,
        build_runtime,
    )

    class Grounder:
        def segment(self, query, rgb):
            return []

    with tempfile.TemporaryDirectory() as directory:
        runtime = build_runtime(
            {
                "model_instance": DummyModel(),
                "grounder_instance": Grounder(),
                "run_root": directory,
            }
        )
        machine = runtime.skill_machine_factory()

    assert isinstance(machine.motion, RMBenchCuroboMotionBackend)


@pytest.mark.parametrize("gripper", [None, float("nan")])
def test_rmbench_motion_backend_rejects_missing_or_nonfinite_gripper(gripper):
    """Catch incomplete observations being converted into a close command."""

    from robomem.integrations.rmbench_bootstrap import RMBenchCuroboMotionBackend

    arm_state = {
        "ee_pose": np.array([0.30, -0.20, 0.30, 0.0, 0.0, 0.0, 1.0]),
    }
    if gripper is not None:
        arm_state["gripper"] = gripper
    result = RMBenchCuroboMotionBackend().plan_pose(
        ArmName.RIGHT,
        PoseTarget(
            np.array([0.32, -0.18, 0.28]),
            np.array([0.0, 0.0, 0.0, 1.0]),
        ),
        {"right": arm_state},
    )

    assert result is FailureCode.INVALID_REQUEST


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rmbench_install: {len(tests)} tests passed")


@pytest.mark.parametrize("failure_class, expect_empty", [("planning", True), ("execution", True), ("none", False)])
def test_shim_ends_the_rollout_at_once_after_a_failure(failure_class, expect_empty):
    module = load_shim_module()
    runtime = FakeRuntime(None)
    runtime.terminal = True
    runtime.summary = {"failure_class": failure_class}

    class HeldObservation:
        state = {
            "left": {"ee_pose": np.array([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]), "gripper": 0.0},
            "right": {"ee_pose": np.array([0.4, 0.5, 0.6, 0.0, 0.0, 0.0, 1.0]), "gripper": 1.0},
        }

    runtime.observation = HeldObservation()
    shim = module.Model({"runtime": runtime, "agentic_robo_mem_root": str(ROOT)})
    actions = shim.get_action()
    assert (actions == []) is expect_empty  # a finished success holds still for the evaluator's own check
