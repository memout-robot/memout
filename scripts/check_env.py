"""Smoke check for the RoboMME simulator environment.

Run through the cross-machine environment wrapper:
    bash scripts/run_gpu.sbatch scripts/check_env.py
or on Slurm:
    sbatch scripts/run_gpu.sbatch scripts/check_env.py
"""

from __future__ import annotations

import sys


def main() -> int:
    import gymnasium as gym
    import mani_skill  # noqa: F401
    import sapien
    import torch

    print(f"mani_skill {mani_skill.__version__}  sapien {sapien.__version__}")
    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")

    # robomme/__init__.py is empty; the env modules do the gym registration.
    import robomme.robomme_env  # noqa: F401
    import robomme

    print("robomme from:", robomme.__file__)
    print("registered:", [k for k in gym.registry if "Swing" in k or "Pick" in k][:8])

    env = gym.make("SwingXtimes", obs_mode="rgbd", render_mode="rgb_array")
    print("control modes:", env.unwrapped.agent.controller.configs.keys()
          if hasattr(env.unwrapped.agent, "controller") else "n/a")
    print("supported control modes:", env.unwrapped.SUPPORTED_CONTROL_MODES
          if hasattr(env.unwrapped, "SUPPORTED_CONTROL_MODES") else "n/a")
    obs, info = env.reset(seed=0)
    print("obs keys:", sorted(obs.keys()))
    if "sensor_data" in obs:
        for cam, d in obs["sensor_data"].items():
            print(f"  camera {cam}: " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in d.items()))
    if "sensor_param" in obs:
        for cam, d in obs["sensor_param"].items():
            print(f"  param  {cam}: {sorted(d.keys())}")
    env.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
