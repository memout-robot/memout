"""Cartesian servo control for RoboMME, shared by the scripts.

The policy commands waypoints; this drives the tool to them in a straight line
by commanding the remaining error every step. Keeping it here rather than in a
script means the smoke test and the session loop exercise the same code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .robomme_embodiment import CONTROL_MODE, GRIPPER_OPEN


def as_np(x: Any) -> np.ndarray:
    """ManiSkill returns batched torch tensors; take env 0 as plain numpy."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    return x[0] if x.ndim > 1 and x.shape[0] == 1 else x


def scalar_flag(info: dict | None, key: str) -> bool:
    if not info or key not in info:
        return False
    return bool(np.asarray(as_np(info[key])).reshape(-1)[0])


def make_env(env_id: str = "SwingXtimes", seed: int = 0,
             control_mode: str = CONTROL_MODE, **kwargs: Any):
    """Build a RoboMME env and reset it.

    The scene seed is a *constructor* argument of the RoboMME envs, not a reset
    argument: passing it only to reset() leaves the target colour, the repeat
    count and the object layout identical for every value, which silently turns
    a sweep into the same episode run N times. It goes to both.
    """
    import gymnasium as gym
    import robomme.robomme_env  # noqa: F401  registers the RoboMME envs

    env = gym.make(env_id, obs_mode="rgbd", render_mode="rgb_array",
                   control_mode=control_mode, seed=seed, **kwargs)
    obs, info = env.reset(seed=seed)
    return env, obs, info


def tcp_position(env) -> np.ndarray:
    return as_np(env.unwrapped.agent.tcp.pose.p).astype(float)


@dataclass
class ServoResult:
    reached: bool
    final_error_m: float
    steps_used: int
    stopped_early: str | None     # "fail" | "success" | None
    obs: Any = None
    info: dict | None = None


def servo_to(env, target_pos, gripper: float = GRIPPER_OPEN, max_steps: int = 80,
             gain: float = 8.0, step_clamp: float = 0.6,
             tol: float = 0.01, on_step=None, on_step_every: int = 1) -> ServoResult:
    """Drive the tool toward `target_pos` along a straight Cartesian line.

    Each step commands the remaining error, scaled by `gain` and clipped to
    `step_clamp`, so the correction always points along the error and the path
    does not wander. One unit of action is about 3.9 cm per step.

    Stops early on episode success or failure, which matters here: overshooting
    a swing is a failure, not a smaller success.

    `on_step` is called with (obs, step) as the motion happens, which is how a
    run captures the frames between decisions: saving only the frame a decision
    was made on shows where the arm went but never how it got there.
    """
    target = np.asarray(target_pos, dtype=float).reshape(3)
    dim = env.action_space.shape[-1]
    obs = info = None
    err = float(np.linalg.norm(target - tcp_position(env)))

    for step in range(max_steps):
        err_vec = target - tcp_position(env)
        err = float(np.linalg.norm(err_vec))
        if err < tol:
            return ServoResult(True, err, step, None, obs, info)

        action = np.zeros(dim, dtype=np.float32)
        action[:3] = np.clip(err_vec * gain, -step_clamp, step_clamp)
        action[-1] = gripper
        obs, _, _, _, info = env.step(action)
        if on_step is not None and step % on_step_every == 0:
            on_step(obs, step)                 # lets a caller record the motion itself

        if scalar_flag(info, "fail"):
            return ServoResult(False, err, step + 1, "fail", obs, info)
        if scalar_flag(info, "success"):
            return ServoResult(True, err, step + 1, "success", obs, info)

    return ServoResult(err < tol, err, max_steps, None, obs, info)


def hold(env, gripper: float, steps: int = 10):
    """Stay put while the gripper opens or closes."""
    dim = env.action_space.shape[-1]
    action = np.zeros(dim, dtype=np.float32)
    action[-1] = gripper
    obs = info = None
    for _ in range(steps):
        obs, _, _, _, info = env.step(action)
    return obs, info
