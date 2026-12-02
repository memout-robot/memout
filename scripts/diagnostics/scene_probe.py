"""Check that lifting a pixel to 3D agrees with the simulator's ground truth.

This is the load-bearing piece of the whole approach. The policy is never asked
where something is in metres -- nothing in an image says that -- it points at a
pixel and depth plus calibration does the lift. If that lift is wrong, every
waypoint is wrong, and wrong in a way no test of the policy would localise.

So: find the red cube by colour, lift its pixel through the camera model, and
compare against the pose the simulator reports for the actual object.

    sbatch scripts/run_gpu.sbatch scripts/diagnostics/scene_probe.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.envs.robomme_control import as_np, make_env  # noqa: E402


# OpenCV hue ranges. The table is red-brown, so saturation carries the
# separation from the background rather than hue alone.
HUE_RANGES = {
    "red": [(0, 8), (172, 180)],
    "green": [(40, 85)],
    "blue": [(95, 135)],
}


def colour_centroid(rgb: np.ndarray, colour: str) -> tuple[float, float] | None:
    """Column, row of the largest saturated blob of the given colour."""
    import cv2 as cv

    hsv = cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    bands = HUE_RANGES.get(colour, HUE_RANGES["red"])
    hue_ok = np.zeros_like(h, dtype=bool)
    for lo, hi in bands:
        hue_ok |= (h >= lo) & (h <= hi)
    mask = (hue_ok & (s > 150) & (v > 80)).astype(np.uint8)
    if mask.sum() < 10:
        return None
    n, _, stats, cent = cv.connectedComponentsWithStats(mask, 8)
    best = max(range(1, n), key=lambda i: stats[i, cv.CC_STAT_AREA])
    return float(cent[best][0]), float(cent[best][1])


def project(p_world: np.ndarray, K: np.ndarray, E: np.ndarray) -> tuple[float, float, float]:
    """World point to pixel, using extrinsic_cv as the world-to-camera [R|t]."""
    p_cam = E[:, :3] @ np.asarray(p_world, dtype=float) + E[:, 3]
    col = K[0, 0] * p_cam[0] / p_cam[2] + K[0, 2]
    row = K[1, 1] * p_cam[1] / p_cam[2] + K[1, 2]
    return float(col), float(row), float(p_cam[2])


def lift(col: float, row: float, depth_m: float, K: np.ndarray,
         cam_to_world: np.ndarray) -> np.ndarray:
    """Pixel plus depth to a point in world coordinates, OpenCV camera axes."""
    x = (col - K[0, 2]) / K[0, 0] * depth_m
    y = (row - K[1, 2]) / K[1, 1] * depth_m
    p_cam = np.array([x, y, depth_m, 1.0])
    return (cam_to_world @ p_cam)[:3]


def main() -> None:
    env, obs, _ = make_env(seed=0)
    u = env.unwrapped

    print("=== ground truth object poses ===")
    truth = {}
    for name in ("target_cube", "target_left", "target_right", "button"):
        obj = getattr(u, name, None)
        if obj is None:
            continue
        p = as_np(obj.pose.p).astype(float).reshape(-1)
        truth[name] = p
        print(f"  {name:<14} p = {np.round(p, 4)}")
    print(f"  tcp            p = {np.round(as_np(u.agent.tcp.pose.p).astype(float), 4)}")

    cam = "base_camera"
    rgb = as_np(obs["sensor_data"][cam]["rgb"]).astype(np.uint8)
    depth = as_np(obs["sensor_data"][cam]["depth"]).astype(np.float32).squeeze()
    K = np.asarray(as_np(obs["sensor_param"][cam]["intrinsic_cv"])).reshape(3, 3)
    E = np.asarray(as_np(obs["sensor_param"][cam]["extrinsic_cv"])).reshape(3, 4)

    print(f"\n=== camera {cam} ===")
    print(f"  rgb {rgb.shape}  depth {depth.shape} dtype={depth.dtype} "
          f"min={depth.min():.4f} max={depth.max():.4f}")
    print(f"  K =\n{np.round(K, 3)}")
    print(f"  extrinsic_cv (world->cam) =\n{np.round(E, 4)}")

    # extrinsic_cv is world->camera as [R|t]; invert it to lift into world.
    R, t = E[:, :3], E[:, 3]
    cam_to_world = np.eye(4)
    cam_to_world[:3, :3] = R.T
    cam_to_world[:3, 3] = -R.T @ t
    print(f"  camera position in world = {np.round(cam_to_world[:3, 3], 4)}")

    # Forward check: project each known object into the image and read back the
    # depth there. This does not depend on colour detection working.
    print("\n=== project ground truth into the image ===")
    scale = 0.001 if depth.max() > 10 else 1.0
    print(f"  depth appears to be in {'millimetres' if scale == 0.001 else 'metres'}"
          f" (max {depth.max():.1f}); using scale {scale}")
    for name, p_world in truth.items():
        col, row, z_cam = project(p_world, K, E)
        inside = 0 <= col < rgb.shape[1] and 0 <= row < rgb.shape[0]
        line = f"  {name:<14} -> col={col:7.1f} row={row:7.1f} z_cam={z_cam:.4f}"
        if inside:
            d = float(depth[int(round(row)), int(round(col))]) * scale
            back = lift(col, row, d, K, cam_to_world)
            line += f"  depth={d:.4f}  lift error {np.linalg.norm(back - p_world) * 100:6.2f} cm"
        else:
            line += "  (outside frame)"
        print(line)

    colour = getattr(u, "target_color_name", "red")
    print(f"\n=== colour lift, target colour is {colour!r} ===")
    centroid = colour_centroid(rgb, colour)
    if centroid is None:
        print("  no blob found; falling back on the projection check above")
    else:
        col, row = centroid
        d = float(depth[int(round(row)), int(round(col))]) * scale
        p = lift(col, row, d, K, cam_to_world)
        err = np.linalg.norm(p - truth["target_cube"]) * 100 if "target_cube" in truth else float("nan")
        print(f"  blob at col={col:.1f} row={row:.1f} depth={d:.4f}")
        print(f"  lifted to {np.round(p, 4)}   error vs target_cube {err:.2f} cm")

    env.close()


if __name__ == "__main__":
    main()
