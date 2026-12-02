"""Measured facts about the RoboMME Panda, so nothing here is guessed.

Everything below was printed by scripts/probe_control.py on a GPU node rather
than read off documentation, because every API guess made in this project so
far turned into a silent bug.

Control modes the agent offers:

    pd_joint_delta_pos (default), pd_joint_pos,
    pd_ee_delta_pos, pd_ee_delta_pose, pd_ee_pose,
    pd_ee_target_delta_pos, pd_ee_target_delta_pose,
    pd_joint_vel, pd_joint_pos_vel, pd_joint_delta_pos_vel

We drive pd_ee_delta_pos. It takes [dx, dy, dz, gripper], all in [-1, 1], and a
servo loop that commands the remaining error each step moves the tool in a
straight Cartesian line. pd_ee_pose would accept an absolute target in one
shot, but then the path between here and there is whatever IK and the PD
controller produce, which hands path selection away -- the opposite of what
docs/DESIGN.md section 1.5 wants.

Orientation is left alone: the tool starts pointing down and stays there for
picking, swinging and pressing, so the 4-dimensional mode is enough.
"""

from __future__ import annotations

import numpy as np

CONTROL_MODE = "pd_ee_delta_pos"
ACTION_DIM = 4                      # [dx, dy, dz, gripper]

# Measured: five steps of action[0] = 0.1 displaced the tool 0.0193 m in x.
METRES_PER_UNIT_ACTION = 0.0193 / 5 / 0.1     # about 0.0386 m per full-scale step

# At reset, in the robot base frame.
TCP_REST_POS = np.array([-0.0605, 0.0, 0.5211])
TCP_REST_QUAT_WXYZ = np.array([0.0, 1.0, 0.0, 0.0])   # SAPIEN reports wxyz, not xyzw

GRIPPER_OPEN = 1.0
GRIPPER_CLOSE = -1.0

# Both cameras, 256x256. A 90 degree field of view.
CAMERA_FX = CAMERA_FY = 128.0
CAMERA_CX = CAMERA_CY = 128.0
IMAGE_SIZE = 256

# ManiSkill reports depth in MILLIMETRES, not metres: a reset frame ranges from
# 298 to 2939. Lifting a pixel without this scale puts every target a thousand
# times too far away.
DEPTH_SCALE = 0.001

# base_camera sits at [0.3, 0, 0.4] in the world frame and looks back at the
# origin, so a larger column is +y in the world. That is why the annotations
# call the -y target "right-side" while it appears on the left of the image.
BASE_CAMERA_POS = np.array([0.3, 0.0, 0.4])

# Depth is the distance to a visible surface, not to an object's centre, so a
# lift lands on top of what it hit. Measured at reset: about 0.5 cm for the flat
# targets, 2.7 cm for the 4 cm cube, 2.9 cm for the button.
LIFT_SURFACE_BIAS_M = 0.027


def steps_for(distance_m: float, step_clamp: float = 0.6) -> int:
    """Roughly how many sim steps a straight move of `distance_m` needs.

    Useful for budgeting a servo call rather than guessing at its step limit.
    """
    per_step = METRES_PER_UNIT_ACTION * step_clamp
    return max(1, int(np.ceil(distance_m / per_step)))


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    """SAPIEN reports wxyz; core/action.py and the rest of this repo use xyzw.

    Mixing them up rotates everything and nothing complains.
    """
    w, x, y, z = np.asarray(q, dtype=float).reshape(4)
    return np.array([x, y, z, w])


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=float).reshape(4)
    return np.array([w, x, y, z])
