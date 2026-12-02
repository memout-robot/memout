"""Report what the SwingXtimes agent actually accepts, before anything is built on it.

Every guess made against an API that could not be run has cost a silent bug, so
this prints rather than assumes: available control modes, the action space of
each end-effector mode, the quaternion convention of the reported pose, and the
camera parameters that pixel_to_3d needs.

    sbatch scripts/run_gpu.sbatch scripts/diagnostics/probe_control.py
"""

from __future__ import annotations

import numpy as np


def show(label, fn):
    try:
        print(f"{label}: {fn()}")
    except Exception as e:                      # noqa: BLE001 - probing on purpose
        print(f"{label}: <{type(e).__name__}: {e}>")


def main() -> None:
    import gymnasium as gym
    import robomme.robomme_env  # noqa: F401

    print("=" * 70)
    env = gym.make("SwingXtimes", obs_mode="rgbd", render_mode="rgb_array")
    u = env.unwrapped
    agent = u.agent

    show("SUPPORTED_CONTROL_MODES", lambda: list(u.SUPPORTED_CONTROL_MODES))
    show("agent._controller_configs", lambda: list(agent._controller_configs.keys()))
    show("agent.controllers", lambda: list(agent.controllers.keys()))
    show("current control_mode", lambda: u.control_mode)
    show("action_space", lambda: env.action_space)
    env.close()

    for mode in ("pd_ee_delta_pose", "pd_ee_pose", "pd_ee_delta_pos"):
        print("=" * 70)
        print(f"control_mode = {mode}")
        try:
            env = gym.make("SwingXtimes", obs_mode="rgbd", render_mode="rgb_array",
                           control_mode=mode)
        except Exception as e:                  # noqa: BLE001
            print(f"  unavailable: {type(e).__name__}: {e}")
            continue
        u = env.unwrapped
        print(f"  action_space: {env.action_space}")
        obs, _ = env.reset(seed=0)

        tcp = u.agent.tcp.pose
        p = np.asarray(tcp.p).reshape(-1)
        q = np.asarray(tcp.q).reshape(-1)
        print(f"  tcp.p = {np.round(p, 4)}")
        print(f"  tcp.q = {np.round(q, 4)}  (sapien reports wxyz; |w| should dominate at rest)")

        # One small step along +x, to see what a unit of action means.
        a = np.zeros(env.action_space.shape[-1], dtype=np.float32)
        a[0] = 0.1
        for _ in range(5):
            obs, *_ = env.step(a)
        p2 = np.asarray(u.agent.tcp.pose.p).reshape(-1)
        print(f"  after 5 steps of action[0]=0.1 -> tcp.p = {np.round(p2, 4)}")
        print(f"  displacement = {np.round(p2 - p, 4)}")

        if "sensor_param" in obs:
            for cam, d in obs["sensor_param"].items():
                K = np.asarray(d["intrinsic_cv"]).reshape(3, 3)
                E = np.asarray(d["extrinsic_cv"]).reshape(3, 4)
                print(f"  {cam} intrinsic_cv fx={K[0,0]:.2f} fy={K[1,1]:.2f} "
                      f"cx={K[0,2]:.2f} cy={K[1,2]:.2f}")
                print(f"  {cam} extrinsic_cv t={np.round(E[:, 3], 4)}")
        env.close()


if __name__ == "__main__":
    main()
