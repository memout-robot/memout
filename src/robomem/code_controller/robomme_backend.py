"""RoboMME numerical IK adapter; no semantic actions or object-state access."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .contract import public_observation
from .sandbox import StopExecution


def interpolate_pose(current, position, rpy):
    current = np.asarray(current, dtype=float)
    delta = np.asarray(position, dtype=float)-current[:3]
    delta *= min(1.0, 0.015/max(float(np.linalg.norm(delta)), 1e-9))
    angle = (np.asarray(rpy)-current[3:6]+np.pi) % (2*np.pi)-np.pi
    angle *= min(1.0, 0.12/max(float(np.linalg.norm(angle)), 1e-9))
    return np.r_[current[:3]+delta, current[3:6]+angle]


class RoboMMEBackend:
    def __init__(self, env, obs, info, out: Path, max_steps=1300, timeout_s=180,
                 continuous_ik=False):
        self.env, self.obs, self.info = env, obs, info
        self.out, self.max_steps = Path(out), max_steps
        self.steps = 0
        self.ended = False
        self.motion = []
        self.started = time.monotonic()
        self.timeout_s = timeout_s
        self.ik_diagnostics = {}
        self.continuous_ik = continuous_ik
        if continuous_ik:
            from .numerical_ik import install_nearest_ik
            self.ik_diagnostics = install_nearest_ik(env)
        self.action_trace = (self.out / "actions.jsonl").open("w")

    def observe(self):
        return public_observation(self.obs, self.info, self.steps)

    def _step(self, position, rpy, gripper):
        if self.ended or self.steps >= self.max_steps:
            raise StopExecution("Episode ended or control step budget exhausted")
        if time.monotonic()-self.started >= self.timeout_s:
            raise StopExecution("Robot execution deadline exceeded")
        action = np.r_[position, rpy, gripper]
        obs, _, terminated, truncated, info = self.env.step(action)
        if info.get("status") == "error":
            error = info.get("error_message", "Numerical IK execution failed")
            self.action_trace.write(json.dumps({"step": self.steps, "action": action.tolist(),
                                               "executed": False, "error": error})+"\n")
            self.action_trace.flush()
            raise RuntimeError(error)
        self.steps += 1
        self.obs, self.info = obs, info
        public = self.observe()
        if "front_rgb" in public:
            self.motion.append(public["front_rgb"].copy())
        self.ended = bool(terminated) or bool(truncated)
        self.action_trace.write(json.dumps({"step": self.steps, "action": action.tolist(),
                                           "executed": True,
                                           "eef": public.get("eef", np.array([])).tolist(),
                                           "numerical_ik": dict(self.ik_diagnostics),
                                           # Host-only troubleshooting, never an RPC observation
                                           # or model prompt. The sandbox cannot read this file.
                                           "host_only_diagnostics": {
                                               key: str(value)[:1500] for key,value in info.items()
                                               if any(word in key for word in ("task", "subgoal", "fail", "status"))
                                           }})+"\n")
        self.action_trace.flush()
        return public

    def dispatch(self, operation, args):
        if self.ended:
            raise StopExecution("Episode ended")
        if operation == "observe":
            return self.observe()
        current = self.observe()["eef"]
        rpy = args.get("rpy") if args.get("rpy") is not None else current[3:6]
        if operation == "check_pose":
            if not self.continuous_ik:
                raise RuntimeError("check_pose requires the opt-in skill-library condition")
            angle=(np.asarray(rpy)-current[3:6]+np.pi)%(2*np.pi)-np.pi
            if np.linalg.norm(np.asarray(args["position"])-current[:3])<1e-5 and np.linalg.norm(angle)<1e-5:
                check=np.array([1.,0.])
            else:
                from .numerical_ik import check_robot_pose
                check=check_robot_pose(self.env,args["position"],rpy)
            return {**self.observe(),"pose_check":check}
        if operation == "step_pose":
            return self._step(args["position"], rpy, args["gripper"])
        result = self.observe()
        for index in range(args["max_steps"]):
            pose = interpolate_pose(result["eef"], args["position"], rpy)
            result = self._step(pose[:3], pose[3:6], args["gripper"])
            if self.ended:
                break
            distance = np.linalg.norm(result["eef"][:3]-args["position"])
            angles = (result["eef"][3:6]-rpy+np.pi) % (2*np.pi)-np.pi
            if index >= 7 and distance <= args["tolerance"] and np.linalg.norm(angles) < 0.08:
                break
        return result

    def close(self):
        self.action_trace.close()
