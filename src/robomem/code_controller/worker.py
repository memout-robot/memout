"""Standalone sandbox worker. Imports no harness or simulator modules."""

import contextlib
import json
import sys
import traceback

sys.path.extend(json.loads(sys.argv[1]))
import numpy as np


class Robot:
    def __init__(self):
        self._observation = None

    def _call(self, operation, arguments):
        print(json.dumps({"operation": operation, "arguments": arguments}),
              file=sys.__stdout__, flush=True)
        reply = json.loads(sys.stdin.readline())
        if "error" in reply:
            raise RuntimeError(reply["error"])
        with np.load(reply["snapshot"], allow_pickle=False) as data:
            self._observation = {key: data[key].copy() for key in data.files}
            return self._observation

    def observe(self):
        return self._call("observe", {})

    def check_pose(self, position, rpy):
        obs=self._call("check_pose",{"position":np.asarray(position).tolist(),
                                     "rpy":np.asarray(rpy).tolist()})
        return {"feasible":bool(obs["pose_check"][0]),"duration":float(obs["pose_check"][1])}

    def step_pose(self, position, rpy, gripper=1):
        return self._call("step_pose", {"position": np.asarray(position).tolist(),
                                      "rpy": np.asarray(rpy).tolist(),
                                      "gripper": float(gripper)})

    def move_pose(self, position, rpy=None, gripper=1, max_steps=80, tolerance=0.006):
        return self._call("move_pose", {"position": np.asarray(position).tolist(),
                                      "rpy": None if rpy is None else np.asarray(rpy).tolist(),
                                      "gripper": float(gripper), "max_steps": max_steps,
                                      "tolerance": tolerance})

    def pixel_to_world(self, col, row, camera="front", z_plane=None):
        obs = self._observation if self._observation is not None else self.observe()
        k = obs[camera + "_intrinsic"].reshape(3, 3)
        e = obs[camera + "_extrinsic"].reshape(3, 4)
        ray = np.array([(col-k[0, 2])/k[0, 0], (row-k[1, 2])/k[1, 1], 1.])
        if z_plane is None:
            depth = obs[camera + "_depth"].squeeze()
            r, c = int(round(row)), int(round(col))
            if not (0 <= r < depth.shape[0] and 0 <= c < depth.shape[1]):
                raise ValueError("pixel outside image")
            d = float(depth[r, c]) * 0.001
            if d <= 0:
                raise ValueError("invalid depth")
            return e[:, :3].T @ (ray*d-e[:, 3])
        origin = -e[:, :3].T @ e[:, 3]
        direction = e[:, :3].T @ ray
        if abs(direction[2]) < 1e-9:
            raise ValueError("ray parallel to requested plane")
        scale = (z_plane-origin[2])/direction[2]
        if scale <= 0:
            raise ValueError("plane behind camera")
        return origin + scale*direction


def main():
    try:
        with np.load("/inputs/memory.npz", allow_pickle=False) as data:
            memory = {key: data[key].copy() for key in data.files}
        namespace = {"__name__": "generated_controller", "__file__": "/inputs/controller.py"}
        with contextlib.redirect_stdout(sys.stderr):
            with open("/inputs/controller.py") as stream:
                exec(compile(stream.read(), "controller.py", "exec"), namespace)
            result = namespace["main"](Robot(), memory)
        print(json.dumps({"finished": True, "result": result}, default=lambda x: np.asarray(x).tolist()),
              file=sys.__stdout__, flush=True)
    except BaseException:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        print(json.dumps({"finished": True, "error": error}), file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    main()
