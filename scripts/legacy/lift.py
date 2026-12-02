"""Lift pixels from a saved session step into world coordinates, on the login node.

This is what the policy uses to turn "the green cube is about there in the
image" into a waypoint. It reads only the files the session wrote, so it sees
exactly what a vision model would: the frame, the depth, and the calibration.

    python scripts/legacy/lift.py runs/sessions/s01/step_0000 126 93
    python scripts/legacy/lift.py runs/sessions/s01/step_0000 --blob green
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.envs.robomme_geometry import lift_from_maps, ray_to_plane  # noqa: E402

HUE_RANGES = {
    "red": [(0, 8), (172, 180)],
    "green": [(40, 85)],
    "blue": [(95, 135)],
}


def blob_centroid(bgr, colour: str):
    """Largest saturated blob of a colour, as (col, row). The table is
    red-brown, so saturation rather than hue carries the separation."""
    import cv2 as cv

    hsv = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    ok = np.zeros_like(h, dtype=bool)
    for lo, hi in HUE_RANGES[colour]:
        ok |= (h >= lo) & (h <= hi)
    mask = (ok & (s > 150) & (v > 80)).astype(np.uint8)
    if mask.sum() < 8:
        return None, 0
    n, _, stats, cent = cv.connectedComponentsWithStats(mask, 8)
    best = max(range(1, n), key=lambda i: stats[i, cv.CC_STAT_AREA])
    return (float(cent[best][0]), float(cent[best][1])), int(stats[best, cv.CC_STAT_AREA])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step_dir")
    ap.add_argument("col", nargs="?", type=float)
    ap.add_argument("row", nargs="?", type=float)
    ap.add_argument("--blob", help="locate a colour blob instead of giving a pixel")
    ap.add_argument("--plane", type=float,
                    help="intersect the pixel ray with z=PLANE instead of using depth; "
                         "better whenever the object height is known, since depth hits "
                         "the visible surface")
    args = ap.parse_args()

    step = Path(args.step_dir)
    obs = json.loads((step / "obs.json").read_text())
    depth = np.load(step / "depth.npy")
    K = np.asarray(obs["camera"]["intrinsic_cv"])
    E = np.asarray(obs["camera"]["extrinsic_cv"])

    print(f"tcp = {obs['tcp_pos_m']}  gripper_qpos = {obs['gripper_qpos']}")
    print(f"swings {obs.get('swing_count')}/{obs.get('max_swings')}  "
          f"target colour {obs.get('target_color_name')}")

    if args.blob:
        import cv2 as cv
        centroid, area = blob_centroid(cv.imread(str(step / "base.png")), args.blob)
        if centroid is None:
            print(f"no {args.blob} blob found")
            return
        col, row = centroid
        print(f"{args.blob} blob: col={col:.1f} row={row:.1f} area={area}")
    else:
        if args.col is None or args.row is None:
            ap.error("give col and row, or --blob")
        col, row = args.col, args.row

    print(f"raw depth at pixel = {float(depth[int(round(row)), int(round(col))]):.1f} mm")
    if args.plane is not None:
        point = ray_to_plane(col, row, K, E, z_plane=args.plane)
        print(f"world point (ray to z={args.plane}) = "
              f"[{point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}]")
    else:
        point = lift_from_maps(col, row, depth, K, E)
        print(f"world point (by depth) = [{point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f}]")
        print("note: depth hits the visible surface, so this sits on top of the object")


if __name__ == "__main__":
    main()
