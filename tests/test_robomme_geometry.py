"""Round-trip tests for the RoboMME camera geometry.

The numbers come from a real reset frame printed by scripts/scene_probe.py, so
a change in convention breaks these rather than silently mirroring targets.

Run:  .venv/bin/python tests/test_robomme_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.envs.robomme_geometry import cam_to_world, lift, project  # noqa: E402

K = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
E = np.array([[0.0, 1.0, 0.0, 0.0],
              [0.8944, 0.0, -0.4472, -0.0894],
              [-0.4472, 0.0, -0.8944, 0.4919]])

# Ground truth from SwingXtimes seed 0, with the pixels the probe printed.
OBJECTS = {
    "target_cube": ([-0.0383, -0.0046, 0.02], (126.8, 93.4)),
    "target_left": ([-0.0763, 0.236, 0.005], (185.9, 88.8)),
    "target_right": ([-0.1053, -0.1841, 0.005], (83.9, 83.5)),
    "button": ([-0.2004, 0.1073, 0.0075], (151.9, 67.4)),
}


def test_camera_sits_where_the_probe_reported():
    assert np.allclose(cam_to_world(E)[:3, 3], [0.3, 0.0, 0.4], atol=1e-3)


def test_projection_matches_the_observed_pixels():
    for name, (p_world, (col, row)) in OBJECTS.items():
        c, r, _ = project(p_world, K, E)
        assert abs(c - col) < 0.5 and abs(r - row) < 0.5, (name, c, r)


def test_lift_inverts_projection():
    """Project to a pixel, lift back with the exact depth, land where you started.

    The tolerance is a millimetre rather than float precision because E above is
    transcribed to four decimals, so its rotation is not exactly orthonormal and
    the transpose is not exactly its inverse.
    """
    for name, (p_world, _) in OBJECTS.items():
        col, row, z = project(p_world, K, E)
        back = lift(col, row, z / 0.001, K, E)     # feed raw millimetres
        assert np.linalg.norm(back - np.array(p_world)) < 1e-3, name


def test_larger_column_is_larger_world_y():
    """The camera faces the robot, which is why "right-side" is the smaller column."""
    left_col, _, _ = project(OBJECTS["target_left"][0], K, E)
    right_col, _, _ = project(OBJECTS["target_right"][0], K, E)
    assert OBJECTS["target_left"][0][1] > OBJECTS["target_right"][0][1]
    assert left_col > right_col


def test_forgetting_the_millimetre_scale_collapses_onto_the_camera():
    """Feeding metres where raw millimetres are expected shrinks the ray by
    1000, so the point lands on the camera rather than on the object."""
    p_world, _ = OBJECTS["target_right"]
    col, row, z = project(p_world, K, E)
    wrong = lift(col, row, z, K, E)               # raw value already in metres
    camera = cam_to_world(E)[:3, 3]
    assert np.linalg.norm(wrong - camera) < 0.01
    assert np.linalg.norm(wrong - np.array(p_world)) > 0.5


def test_ray_to_plane_beats_depth_for_objects_with_height():
    """Depth hits the top face; intersecting the ray with the centre plane does not."""
    from robomem.envs.robomme_geometry import ray_to_plane

    truth = np.array(OBJECTS["target_cube"][0])
    col, row = 126.3, 92.7                 # the green blob's measured centroid
    by_depth = lift(col, row, 465.0, K, E)
    by_plane = ray_to_plane(col, row, K, E, z_plane=truth[2])

    assert np.linalg.norm(by_depth[:2] - truth[:2]) > 0.012
    assert np.linalg.norm(by_plane[:2] - truth[:2]) < 0.006
    assert np.isclose(by_plane[2], truth[2])


def test_ray_to_plane_matches_the_flat_targets():
    from robomem.envs.robomme_geometry import ray_to_plane

    for name, pixel in (("target_left", (186.0, 88.0)), ("target_right", (88.0, 83.0))):
        truth = np.array(OBJECTS[name][0])
        p = ray_to_plane(*pixel, K, E, z_plane=truth[2])
        assert np.linalg.norm(p[:2] - truth[:2]) < 0.02, (name, p)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"  ok  {fn.__name__}")
    print(f"robomme_geometry: {len(fns)} tests passed")
