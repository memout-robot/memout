"""Tests for the measured embodiment constants.

Run:  .venv/bin/python tests/test_robomme_embodiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.envs import robomme_embodiment as emb  # noqa: E402


def test_action_scale_matches_the_measurement():
    """Five steps of action 0.1 displaced the tool 19.3 mm."""
    assert np.isclose(emb.METRES_PER_UNIT_ACTION * 0.1 * 5, 0.0193)


def test_steps_for_a_typical_reach_is_sane():
    """Reaching 30 cm at the default clamp should take tens of steps, not hundreds."""
    n = emb.steps_for(0.30)
    assert 10 <= n <= 40, n


def test_quaternion_conversion_round_trips():
    wxyz = np.array([0.5, 0.5, -0.5, 0.5])
    assert np.allclose(emb.quat_xyzw_to_wxyz(emb.quat_wxyz_to_xyzw(wxyz)), wxyz)


def test_rest_pose_is_wxyz_with_unit_norm():
    q = emb.TCP_REST_QUAT_WXYZ
    assert np.isclose(np.linalg.norm(q), 1.0)
    # Pointing down: a half turn about x, which is x-dominant in wxyz.
    assert abs(q[1]) > abs(q[0])


def test_depth_scale_is_millimetres():
    """A reset frame ranged 298..2939, which is millimetres, not metres."""
    assert np.isclose(2939 * emb.DEPTH_SCALE, 2.939)


def test_camera_is_square_and_ninety_degrees():
    half = np.arctan2(emb.IMAGE_SIZE / 2, emb.CAMERA_FX)
    assert np.isclose(np.degrees(2 * half), 90.0, atol=0.1)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"robomme_embodiment: {len(fns)} tests passed")
