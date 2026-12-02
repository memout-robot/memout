"""Action space tests. Pure numpy, no model or robot needed.

Run:  python tests/test_action.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.core.action import (  # noqa: E402
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    build_action_space,
    extract_json,
    quat_from_rpy_deg,
    quat_mul,
    quat_rotate,
    rpy_deg_from_quat,
)

IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


def _obs(pos=(0.4, 0.0, 0.3), quat=IDENTITY):
    return {"arm_pos": np.array(pos), "arm_quat": np.asarray(quat), "gripper_pos": 0.0}


def test_rpy_quat_roundtrip():
    for rpy in [(0, 0, 0), (10, -20, 30), (90, 0, 0), (0, 45, -60)]:
        back = rpy_deg_from_quat(quat_from_rpy_deg(rpy))
        assert np.allclose(back, rpy, atol=1e-6), (rpy, back)


def test_quat_rotate_matches_known_case():
    # 90 deg about z maps +x to +y
    q = quat_from_rpy_deg([0, 0, 90])
    assert np.allclose(quat_rotate(q, [1, 0, 0]), [0, 1, 0], atol=1e-9)


def test_quat_mul_is_composition():
    a, b = quat_from_rpy_deg([0, 0, 30]), quat_from_rpy_deg([0, 0, 40])
    assert np.allclose(rpy_deg_from_quat(quat_mul(a, b)), [0, 0, 70], atol=1e-6)


def test_relative_base_frame_translation():
    space = build_action_space("relative", frame="base")
    act = space.parse({"d_pos_cm": [5, 0, -2], "gripper": "close"}, _obs())
    assert np.allclose(act.arm_pos, [0.45, 0.0, 0.28])
    assert act.gripper_pos == GRIPPER_CLOSED


def test_relative_ee_frame_respects_current_rotation():
    """With the wrist yawed 90 deg, "forward" in the EE frame is +y in the base frame."""
    space = build_action_space("relative", frame="ee")
    obs = _obs(quat=quat_from_rpy_deg([0, 0, 90]))
    act = space.parse({"d_pos_cm": [10, 0, 0], "gripper": "open"}, obs)
    assert np.allclose(act.arm_pos, [0.4, 0.1, 0.3], atol=1e-9)
    assert act.gripper_pos == GRIPPER_OPEN


def test_relative_omitted_rotation_holds_orientation():
    space = build_action_space("relative")
    obs = _obs(quat=quat_from_rpy_deg([0, 30, 0]))
    act = space.parse({"d_pos_cm": [1, 1, 1], "gripper": 0.5}, obs)
    assert np.allclose(act.arm_quat, obs["arm_quat"], atol=1e-9)
    assert act.gripper_pos == 0.5


def test_absolute_parses_and_converts_rotation():
    space = build_action_space("absolute")
    act = space.parse(
        {"arm_pos_m": [0.45, 0.02, 0.31], "arm_rpy_deg": [0, 0, 20], "gripper": "open"},
        _obs(),
    )
    assert np.allclose(act.arm_pos, [0.45, 0.02, 0.31])
    assert np.allclose(rpy_deg_from_quat(act.arm_quat), [0, 0, 20], atol=1e-6)


def test_translation_is_clamped():
    """A 2 m jump must not reach the controller."""
    space = build_action_space("relative", max_step_m=0.15)
    act = space.parse({"d_pos_cm": [200, 0, 0], "gripper": "open"}, _obs())
    moved = np.linalg.norm(act.arm_pos - _obs()["arm_pos"])
    assert np.isclose(moved, 0.15)
    assert act.meta and "clamped_translation_m" in act.meta


def test_rotation_clamp_holds_current_orientation():
    space = build_action_space("relative", max_rot_deg=45)
    obs = _obs()
    act = space.parse({"d_pos_cm": [0, 0, 0], "d_rpy_deg": [0, 0, 170], "gripper": "open"}, obs)
    assert np.allclose(act.arm_quat, obs["arm_quat"])
    assert act.meta and "clamped_rotation_deg" in act.meta


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}


def test_to_controller_matches_controller_keys():
    space = build_action_space("relative")
    act = space.parse({"d_pos_cm": [1, 0, 0], "gripper": "close"}, _obs())
    cmd = act.to_controller()
    assert set(cmd) == {"arm_pos", "arm_quat", "gripper_pos"}
    assert cmd["arm_pos"].shape == (3,) and cmd["arm_quat"].shape == (4,)
    assert np.isclose(np.linalg.norm(cmd["arm_quat"]), 1.0)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"action: {len(fns)} tests passed")
