"""RMBench preflight behavior without importing the simulator."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from check_rmbench_env import inspect_rmbench, main, resolve_rmbench_root  # noqa: E402
from run_rmbench_offline_probe import OfflineProbeModel  # noqa: E402


def make_rmbench_root(base: Path, *, with_franka: bool = False) -> Path:
    root = base / "RMBench"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "eval_policy_xpolicylab.py").write_text("# fixture\n")
    (root / "env_cfg" / "eval").mkdir(parents=True)
    (root / "env_cfg" / "eval" / "all_tasks.yml").write_text(
        "tasks:\n  - observe_and_pickup\n  - battery_try\n",
        encoding="utf-8",
    )
    (root / "XPolicyLab").mkdir()
    if with_franka:
        franka = root / "assets" / "embodiments" / "franka-panda"
        franka.mkdir(parents=True)
        (franka / "config.yml").write_text("robot: franka\n", encoding="utf-8")
    return root


def test_explicit_root_takes_precedence_over_environment():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        explicit = make_rmbench_root(base / "explicit")
        env_root = make_rmbench_root(base / "environment")
        old = os.environ.get("RMBENCH_ROOT")
        os.environ["RMBENCH_ROOT"] = str(env_root)
        try:
            assert resolve_rmbench_root(str(explicit)) == explicit.resolve()
        finally:
            if old is None:
                os.environ.pop("RMBENCH_ROOT", None)
            else:
                os.environ["RMBENCH_ROOT"] = old


def test_invalid_root_is_rejected_with_the_missing_entrypoint():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        try:
            resolve_rmbench_root(str(root))
        except FileNotFoundError as exc:
            assert "scripts/eval_policy_xpolicylab.py" in str(exc)
            return
        raise AssertionError("a directory without the official evaluator was accepted")


def test_inspection_reports_missing_franka_without_creating_it():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_rmbench_root(Path(tmp))
        expected = root / "assets" / "embodiments" / "franka-panda" / "config.yml"
        report = inspect_rmbench(root)
        assert "franka_assets" in report["missing"]
        assert report["ready"] is False
        assert report["tasks"] == ["observe_and_pickup", "battery_try"]
        assert report["paths"]["franka_config"] == str(expected)
        assert not expected.parent.exists()
        assert set(report["versions"]) >= {
            "python", "cuda", "vulkan", "rmbench_commit", "xpolicylab_commit", "curobo"
        }


def test_cli_json_contains_required_top_level_fields():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_rmbench_root(Path(tmp), with_franka=True)
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = main(["--root", str(root), "--json"])
        report = json.loads(stdout.getvalue())
        assert exit_code in (0, 1)
        assert set(report) >= {"ready", "missing", "versions", "paths", "tasks"}


def test_franka_template_exposes_only_public_rgbd_state():
    config_path = ROOT / "configs" / "rmbench" / "franka_demo_clean.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert config["embodiment"] == ["franka-panda", "franka-panda", 0.8]
    assert config["data_type"]["rgb"] is True
    assert config["data_type"]["depth"] is True
    assert config["data_type"]["endpose"] is True
    assert config["data_type"]["qpos"] is True
    assert config["data_type"]["third_view"] is True
    assert config["data_type"]["actor_segmentation"] is False
    assert config["data_type"]["mesh_segmentation"] is False


def test_offline_probe_answers_confirmation_without_consuming_a_skill_decision():
    model = OfflineProbeModel(query="white tool", spatial_hint="center", record="seen")
    confirmation = model.generate(
        [{"role": "system", "content": "semantic target-confirmation gate"}]
    )
    first_skill = model.generate([{"role": "system", "content": "skill policy"}])
    assert json.loads(confirmation.text) == {
        "target_confirmed": True,
        "grasp_part": None,
        "reacquire": False,
        "reason": "offline deterministic identity confirmation",
    }
    assert json.loads(first_skill.text)["skill"] == "observe"


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rmbench_preflight: {len(tests)} tests passed")
