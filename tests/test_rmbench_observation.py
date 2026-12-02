"""Normalize only the public XPolicyLab observation contract."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from robomem.envs.rmbench_observation import (  # noqa: E402
    normalize_xpolicy_observation,
    validate_dual_franka_observation,
)


def camera(color: np.ndarray, depth: np.ndarray | None = None) -> dict:
    payload = {
        "color": color,
        "shape": tuple(color.shape[:2]),
        "intrinsic_matrix": np.array(
            [[100.0, 0.0, 1.0], [0.0, 120.0, 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
        "extrinsics_matrix": np.eye(4, dtype=np.float32),
    }
    if depth is not None:
        payload["depth"] = depth
    return payload


def public_observation() -> dict:
    head = np.zeros((2, 3, 3), dtype=np.uint8)
    head[0, 0] = [255, 0, 13]
    left = np.full((2, 3, 3), 31, dtype=np.uint8)
    right = np.full((2, 3, 3), 79, dtype=np.uint8)
    depth = np.array([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]], dtype=np.float32)
    return {
        "data_format_version": "v1.0",
        "instruction": "Pick up the object remembered before the wall appeared.",
        "instructions": ["Pick up the object remembered before the wall appeared."],
        "env_idx": 4,
        "vision": {
            "cam_head": camera(head, depth),
            "cam_left_wrist": camera(left, depth + 0.1),
            "cam_right_wrist": camera(right, depth + 0.2),
        },
        "state": {
            "left_arm_joint_state": np.arange(7, dtype=np.float32),
            "right_arm_joint_state": np.arange(10, 17, dtype=np.float32),
            "left_ee_joint_state": np.array([0.25], dtype=np.float32),
            "right_ee_joint_state": np.array([0.75], dtype=np.float32),
            "left_ee_pose": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
            "right_ee_pose": np.array([-0.1, -0.2, 0.4, 1.0, 0.0, 0.0, 0.0]),
            "left_tcp_pose": np.array([0.11, 0.22, 0.33, 1.0, 0.0, 0.0, 0.0]),
            "right_tcp_pose": np.array([-0.11, -0.22, 0.44, 1.0, 0.0, 0.0, 0.0]),
        },
        "additional_info": {"frequency": 25, "observation_step": 12},
    }


def test_preserves_rgb_calibration_instruction_and_frequency():
    raw = public_observation()
    obs = normalize_xpolicy_observation(raw, episode_id="episode-7", step=12)
    assert obs.episode_id == "episode-7" and obs.t == 12.0
    assert obs.lang.startswith("Pick up the object")
    assert obs.meta["frequency"] == 25 and obs.meta["env_idx"] == 4
    assert obs.views["head"][0, 0].tolist() == [255, 0, 13]
    assert obs.rgb is obs.views["head"]
    assert obs.wrist is obs.views["left_wrist"]
    assert np.array_equal(
        obs.camera["head"]["intrinsics"],
        raw["vision"]["cam_head"]["intrinsic_matrix"],
    )
    assert np.array_equal(
        obs.camera["head"]["extrinsics"],
        raw["vision"]["cam_head"]["extrinsics_matrix"],
    )


def test_left_and_right_robot_state_are_not_reordered():
    raw = public_observation()
    obs = normalize_xpolicy_observation(raw, episode_id="e", step=12)
    assert obs.state["left"]["joint_state"].tolist() == list(range(7))
    assert obs.state["right"]["joint_state"].tolist() == list(range(10, 17))
    assert obs.state["left"]["gripper"] == 0.25
    assert obs.state["right"]["gripper"] == 0.75
    assert obs.state["left"]["tcp_pose"][0] == 0.11
    assert obs.state["right"]["tcp_pose"][0] == -0.11
    assert obs.state["left"]["tcp_pose"][3:].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert validate_dual_franka_observation(obs) == []


def test_missing_depth_is_a_warning_and_grounding_validation_error():
    raw = public_observation()
    del raw["vision"]["cam_head"]["depth"]
    obs = normalize_xpolicy_observation(raw, episode_id="e", step=12)
    assert "head.depth missing" in obs.meta["warnings"]
    assert "head.depth missing" in validate_dual_franka_observation(obs)
    assert "head" not in obs.depth


def test_malformed_shapes_and_stale_step_are_reported():
    raw = public_observation()
    raw["vision"]["cam_head"]["shape"] = (99, 99)
    raw["vision"]["cam_head"]["depth"] = np.ones((1, 1), dtype=np.float32)
    raw["additional_info"]["observation_step"] = 11
    obs = normalize_xpolicy_observation(raw, episode_id="e", step=12)
    warnings = obs.meta["warnings"]
    assert "head.declared shape (99, 99) != rgb shape (2, 3)" in warnings
    assert "head.depth shape (1, 1) != rgb shape (2, 3)" in warnings
    assert "source observation step 11 != requested step 12" in warnings
    errors = validate_dual_franka_observation(obs)
    assert "head.depth shape (1, 1) != rgb shape (2, 3)" in errors


def test_single_arm_input_fails_dual_franka_validation():
    raw = public_observation()
    for key in list(raw["state"]):
        if key.startswith("right_"):
            del raw["state"][key]
    obs = normalize_xpolicy_observation(raw, episode_id="e", step=12)
    errors = validate_dual_franka_observation(obs)
    assert "right.joint_state missing" in errors
    assert "right.gripper missing" in errors
    assert "right.tcp_pose missing" in errors


def test_input_mapping_and_arrays_are_not_mutated():
    raw = public_observation()
    original = copy.deepcopy(raw)
    normalize_xpolicy_observation(raw, episode_id="e", step=12)
    assert raw.keys() == original.keys()
    assert np.array_equal(raw["vision"]["cam_head"]["color"], original["vision"]["cam_head"]["color"])
    assert np.array_equal(raw["state"]["left_tcp_pose"], original["state"]["left_tcp_pose"])


def test_sapien_3x4_extrinsics_are_normalized_to_homogeneous_4x4():
    raw = public_observation()
    extrinsics_3x4 = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.35],
            [1.0, 0.0, 0.0, 0.032],
        ],
        dtype=np.float32,
    )
    raw["vision"]["cam_head"]["extrinsics_matrix"] = extrinsics_3x4.copy()

    obs = normalize_xpolicy_observation(raw, episode_id="e", step=12)

    expected = np.vstack([extrinsics_3x4, [0.0, 0.0, 0.0, 1.0]])
    assert obs.camera["head"]["extrinsics"].shape == (4, 4)
    assert np.array_equal(obs.camera["head"]["extrinsics"], expected)
    assert np.array_equal(
        raw["vision"]["cam_head"]["extrinsics_matrix"], extrinsics_3x4
    )
    assert validate_dual_franka_observation(obs) == []


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"  ok  {test.__name__}")
    print(f"rmbench_observation: {len(tests)} tests passed")
