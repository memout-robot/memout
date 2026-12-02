"""Parse the SwingXtimes scene out of a camera frame, with no privileged state.

The point of the exercise is that the policy never receives an object pose. It
sees the frame, the depth map and the calibration, and everything else it
derives. So this module locates the cube, the two pads and the button, and it
uses only what a vision model would have.

Two geometric habits carry the accuracy:

  * Locate in pixels, then intersect the ray with the plane at the object's
    known height. Lifting by depth instead lands on the visible surface, which
    for the 4 cm cube is 1.5 cm toward the camera.
  * Tell the button from the pads by height, not by appearance. Lifting all
    three by depth puts the pads near z = 0.009 and the button near z = 0.026,
    because the button has a raised cap and the pads are flat.

And one naming trap: the task calls the -y pad the "right-side" target, while
the camera faces the robot, so it appears at the smaller column.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..envs.robomme_geometry import lift_from_maps, ray_to_plane

# OpenCV hue bands. The table is red-brown, so saturation separates the cube
# from the background rather than hue alone.
HUE_RANGES = {
    "red": [(0, 8), (172, 180)],
    "green": [(40, 85)],
    "blue": [(95, 135)],
}

CUBE_CENTRE_Z = 0.02       # half the 4 cm cube
PAD_Z = 0.005
BUTTON_Z = 0.0075
BUTTON_MIN_LIFT_Z = 0.015  # a pad lifts to ~0.009, the button to ~0.026
ROBOT_ROWS = 40            # the arm occupies the top of the frame at reset


@dataclass
class Scene:
    cube: np.ndarray            # world xyz of the cube centre
    right_target: np.ndarray    # the -y pad, which the task calls "right-side"
    left_target: np.ndarray     # the +y pad
    button: np.ndarray
    pixels: dict                # what was found where, for the trace


def _blob(mask, min_area: int = 8):
    import cv2 as cv

    n, _, stats, cent = cv.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    best, best_area = None, 0
    for i in range(1, n):
        area = int(stats[i, cv.CC_STAT_AREA])
        if area > best_area:
            best, best_area = (float(cent[i][0]), float(cent[i][1])), area
    return (best, best_area) if best_area >= min_area else (None, 0)


def find_cube(rgb: np.ndarray, colour: str):
    import cv2 as cv

    hsv = cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    hue_ok = np.zeros_like(h, dtype=bool)
    for lo, hi in HUE_RANGES[colour]:
        hue_ok |= (h >= lo) & (h <= hi)
    return _blob(hue_ok & (s > 150) & (v > 80))


def find_pads(rgb: np.ndarray, min_area: int = 25):
    """Light, desaturated patches: the two pads and the button cap."""
    import cv2 as cv

    hsv = cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    mask = ((s < 60) & (v > 110)).astype(np.uint8)
    mask[:ROBOT_ROWS, :] = 0
    n, _, stats, cent = cv.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        if int(stats[i, cv.CC_STAT_AREA]) >= min_area:
            out.append((float(cent[i][0]), float(cent[i][1]), int(stats[i, cv.CC_STAT_AREA])))
    return out


def offset_to_cube(rgb, depth, K, E, colour: str, tcp_xy, cube_z: float = CUBE_CENTRE_Z):
    """Where the cube is relative to the tool, in centimetres, from a camera view.

    A 30B model looking at a 256-pixel frame cannot judge two centimetres of
    lateral offset; it reports "slightly to the left" and then nudges by the
    wrong amount, or checks again forever. Measuring the offset turns a visual
    judgement it cannot make into a number it can drive to zero, which is what
    visual servoing has always been.

    Perception only: a colour blob, the depth map and the calibration. Returns
    None when the cube is not in view, which is itself worth telling the model.
    """
    import numpy as np

    centroid, area = find_cube(rgb, colour)
    if centroid is None:
        return None
    point = ray_to_plane(*centroid, K, E, z_plane=cube_z)
    return (np.asarray(point[:2]) - np.asarray(tcp_xy, dtype=float)) * 100.0


def parse_scene(rgb: np.ndarray, depth: np.ndarray, K, E, colour: str) -> Scene:
    cube_px, cube_area = find_cube(rgb, colour)
    if cube_px is None:
        raise RuntimeError(f"no {colour} cube found")

    candidates = find_pads(rgb)
    if len(candidates) < 3:
        raise RuntimeError(f"expected three light patches, found {len(candidates)}")

    pads, buttons = [], []
    for col, row, area in candidates:
        by_depth = lift_from_maps(col, row, depth, K, E)
        (buttons if by_depth[2] > BUTTON_MIN_LIFT_Z else pads).append((col, row, area))
    if len(pads) < 2 or not buttons:
        raise RuntimeError(f"could not separate pads from button: "
                           f"{len(pads)} pads, {len(buttons)} buttons")

    placed = [(ray_to_plane(c, r, K, E, PAD_Z), (c, r)) for c, r, _ in pads[:2]]
    placed.sort(key=lambda pr: pr[0][1])          # by world y: -y first
    right, left = placed[0], placed[1]

    bcol, brow, _ = buttons[0]
    return Scene(
        cube=ray_to_plane(*cube_px, K, E, CUBE_CENTRE_Z),
        right_target=right[0],
        left_target=left[0],
        button=ray_to_plane(bcol, brow, K, E, BUTTON_Z),
        pixels={"cube": cube_px, "cube_area": cube_area,
                "right_target": right[1], "left_target": left[1],
                "button": (bcol, brow)},
    )
