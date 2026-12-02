"""Public observations and the numerical robot RPC contract."""

from __future__ import annotations

import ast
import re

import numpy as np


def extract_code(text: str) -> str:
    """Extract one Python program and check syntax without executing it."""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S)
    source = (max(blocks, key=len) if blocks else text).strip() + "\n"
    tree = ast.parse(source, filename="controller.py")
    if not any(isinstance(node, ast.FunctionDef) and node.name == "main"
               for node in tree.body):
        raise ValueError("Program must define main(robot, memory)")
    return source


def last(value):
    if isinstance(value, list):
        return value[-1] if value else None
    return value


def public_observation(obs: dict, info: dict, step: int) -> dict:
    """Copy a positive allowlist; never forward arbitrary nested simulator data."""
    mapping = {
        "front_rgb": "front_rgb_list", "wrist_rgb": "wrist_rgb_list",
        "front_depth": "front_depth_list", "wrist_depth": "wrist_depth_list",
        "front_extrinsic": "front_camera_extrinsic_list",
        "wrist_extrinsic": "wrist_camera_extrinsic_list",
        "eef": "eef_state_list", "joints": "joint_state_list",
        "fingers": "gripper_state_list",
    }
    result = {name: np.array(last(obs[key]), copy=True)
              for name, key in mapping.items() if last(obs.get(key)) is not None}
    for camera in ("front", "wrist"):
        value = last(info.get(f"{camera}_camera_intrinsic"))
        if value is not None:
            result[f"{camera}_intrinsic"] = np.array(value, copy=True)
    result["step"] = int(step)
    return result


def validate_call(operation: str, args: dict) -> dict:
    """Validate all worker requests on the host before dispatching robot motion."""
    allowed = {
        "observe": set(),
        "check_pose": {"position", "rpy"},
        "step_pose": {"position", "rpy", "gripper"},
        "move_pose": {"position", "rpy", "gripper", "max_steps", "tolerance"},
    }
    if operation not in allowed or not isinstance(args, dict):
        raise ValueError(f"Unsupported operation: {operation}")
    if set(args) - allowed[operation]:
        raise ValueError("Unknown numerical action arguments")
    if operation == "observe":
        return {}
    out = dict(args)
    p = np.asarray(args.get("position"), dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("position must contain three finite meters")
    if not ((p >= [-0.65, -0.65, -0.025]) & (p <= [0.65, 0.65, 0.8])).all():
        raise ValueError("Target exceeds the documented Cartesian workspace")
    out["position"] = p.tolist()
    if args.get("rpy") is not None:
        rpy = np.asarray(args["rpy"], dtype=float)
        if rpy.shape != (3,) or not np.isfinite(rpy).all():
            raise ValueError("rpy must contain three finite radians")
        out["rpy"] = rpy.tolist()
    if operation == "check_pose":
        if args.get("rpy") is None:
            raise ValueError("check_pose requires an explicit rpy")
        return out
    gripper = float(args.get("gripper", 1))
    if not np.isfinite(gripper) or not -1 <= gripper <= 1:
        raise ValueError("gripper must be in [-1,1]")
    out["gripper"] = gripper
    if operation == "move_pose":
        steps = args.get("max_steps", 80)
        tolerance = float(args.get("tolerance", 0.006))
        if not isinstance(steps, int) or not 1 <= steps <= 200:
            raise ValueError("max_steps must be an integer in [1,200]")
        if not np.isfinite(tolerance) or not 0.001 <= tolerance <= 0.03:
            raise ValueError("tolerance must be in [0.001,0.03] meters")
        out.update(max_steps=steps, tolerance=tolerance)
    return out
