"""Primitive-only probe for every embodiment; NOT an attempt to solve the task."""
import numpy as np
from public_skills import Skills, world_cloud


def main(robot, memory):
    skill = Skills(robot)
    checks = {}
    measurements = {}
    for camera in ("front", "wrist"):
        o = skill.obs
        xyz = world_cloud(o, camera)
        depth = np.asarray(o[camera+"_depth"]).squeeze()*0.001
        rows, cols = np.where((depth > 0.05) & np.isfinite(xyz).all(axis=2))
        if len(rows) < 5:
            raise RuntimeError("insufficient public depth for "+camera)
        indexes = np.linspace(0, len(rows)-1, 20).astype(int)
        row, col = rows[indexes], cols[indexes]
        ext = o[camera+"_extrinsic"]
        cam = xyz[row,col] @ ext[:, :3].T + ext[:, 3]
        projected = cam @ o[camera+"_intrinsic"].T
        pixel = projected[:, :2]/projected[:, 2:3]
        error = float(np.max(np.abs(pixel-np.stack((col,row),axis=1))))
        # Extrinsics are recorded in float32; this is a sub-pixel numerical
        # consistency check, not a claim of micron-accurate physical calibration.
        measurements[camera+"_reprojection_error_px"] = error
        checks[camera+"_calibration_roundtrip"] = error < 0.001
        print({"camera": camera, "reprojection_error_px": error}, flush=True)
    original = skill.obs["eef"].copy()
    hover = original[:3].copy()
    hover[2] = max(0.25, min(original[2], 0.35))
    skill.move(hover)
    offset = hover + [0.025, 0.025, 0.025]
    orientation = original[3:6].copy()
    orientation[2] += 0.20
    skill.move(offset, orientation)
    checks["free_space_translation"] = np.linalg.norm(skill.obs["eef"][:3]-offset) < 0.008
    angle_error = (skill.obs["eef"][3:6]-orientation+np.pi) % (2*np.pi)-np.pi
    checks["free_space_rotation"] = np.linalg.norm(angle_error) < 0.09
    skill.move(hover, original[3:6])
    checks["return_to_hover"] = np.linalg.norm(skill.obs["eef"][:3]-hover) < 0.008
    return {"primitive_only": True, "primitive_checks": checks,
            "measurements": measurements, "calibration_tolerance_px": 0.001,
            "skill_pass": all(checks.values()), "task_goal_attempted": False}
