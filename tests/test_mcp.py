"""MCP tool-layer tests. No simulator, no hardware, no mcp package.

Run:  .venv/bin/python tests/test_mcp.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.mcp import tools  # noqa: E402
from robomem.mcp.backends import CameraModel, FakeBackend  # noqa: E402


def test_list_and_capture():
    b = FakeBackend()
    assert tools.list_cameras(b)["cameras"] == ["base", "wrist"]
    out = tools.get_image(b, "wrist")
    assert out["image_base64"] and max(out["width"], out["height"]) <= tools.DEFAULT_MAX_SIDE


def test_unknown_camera_raises():
    try:
        tools.get_image(FakeBackend(), "nope")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_backend_with_no_frames_yet_is_reported():
    try:
        tools.get_image(FakeBackend(ready=False), "base")
    except RuntimeError:
        return
    raise AssertionError("expected RuntimeError")


def test_image_at_reports_the_gap_not_the_request():
    """The frame lands where the buffer has one, not where it was asked for."""
    out = tools.get_image_at(FakeBackend(), "base", 100.01)
    assert out["requested"] == 100.01
    assert out["timestamp"] != 100.01
    assert out["timestamp_gap_s"] > 0.0


def test_depth_is_metres_and_bounds_checked():
    b = FakeBackend()
    assert tools.get_depth_at_pixel(b, "base", 10, 10)["depth_m"] == 0.5
    try:
        tools.get_depth_at_pixel(b, "base", 99999, 0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


# --- the geometry that replaces asking the model for coordinates ---

def test_pixel_to_3d_at_principal_point_is_straight_ahead():
    out = tools.pixel_to_3d(FakeBackend(), "base", 128, 128)   # cx, cy
    assert np.allclose(out["point_base_m"], [0.0, 0.0, 0.5], atol=1e-9)


def test_pixel_to_3d_offset_scales_with_depth_and_focal_length():
    """Half a focal length off-centre is half a depth-unit off-axis."""
    out = tools.pixel_to_3d(FakeBackend(), "base", 192, 128)   # cx + fx/2
    assert np.allclose(out["point_base_m"], [0.25, 0.0, 0.5], atol=1e-9)


def test_camera_model_applies_the_extrinsic():
    cam_to_base = np.eye(4)
    cam_to_base[:3, 3] = [1.0, 2.0, 3.0]
    model = CameraModel(fx=100.0, fy=100.0, cx=50.0, cy=50.0, cam_to_base=cam_to_base)
    assert np.allclose(model.pixel_to_base(50, 50, 2.0), [1.0, 2.0, 5.0])


def test_uncalibrated_camera_refuses_rather_than_guessing():
    try:
        tools.pixel_to_3d(FakeBackend(), "wrist", 10, 10)      # not in `calibrated`
    except NotImplementedError:
        return
    raise AssertionError("expected NotImplementedError for an uncalibrated camera")


# --- motion ---

def test_relative_move_in_base_frame():
    b = FakeBackend()
    out = tools.move_to(b, d_pos_cm=[5, 0, -2], gripper="close")
    assert np.allclose(out["arm_pos_m"], [0.45, 0.0, 0.28])
    assert out["gripper_pos"] == 1.0 and out["handle"].startswith("wp_")


def test_relative_move_in_ee_frame_uses_current_rotation():
    from robomem.core.action import quat_from_rpy_deg
    b = FakeBackend()
    b._state["arm_quat"] = quat_from_rpy_deg([0, 0, 90])
    out = tools.move_to(b, d_pos_cm=[10, 0, 0], frame="ee")
    assert np.allclose(out["arm_pos_m"], [0.4, 0.1, 0.3], atol=1e-6)


def test_move_is_clamped():
    b = FakeBackend()
    out = tools.move_to(b, d_pos_cm=[200, 0, 0])
    moved = np.linalg.norm(np.array(out["arm_pos_m"]) - np.array([0.4, 0.0, 0.3]))
    assert np.isclose(moved, tools.MAX_STEP_M) and "clamped_from_m" in out


def test_requires_exactly_one_target_form():
    for kwargs in ({}, {"arm_pos_m": [0.4, 0, 0.3], "d_pos_cm": [1, 0, 0]}):
        try:
            tools.move_to(FakeBackend(), **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def test_gripper_keep_holds_the_previous_value():
    b = FakeBackend()
    tools.move_to(b, d_pos_cm=[1, 0, 0], gripper="close")
    tools.move_to(b, d_pos_cm=[1, 0, 0], gripper="keep")
    assert b.get_state()["gripper_pos"] == 1.0


def test_stop_clears_queue_and_state_is_serializable():
    b = FakeBackend()
    tools.move_to(b, d_pos_cm=[1, 0, 0])
    assert tools.get_motion_status(b)["queued"] == 1
    tools.stop(b)
    assert tools.get_motion_status(b)["queued"] == 0
    json.dumps(tools.get_robot_state(b))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"mcp: {len(fns)} tests passed")
