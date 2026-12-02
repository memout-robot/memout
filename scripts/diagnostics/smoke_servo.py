"""Check the Cartesian servo actually reaches commanded waypoints.

Cheaper to debug than the interactive session, and it validates the one thing
everything else depends on: that a commanded end-effector target is reached,
and reached in a straight line.

    sbatch scripts/run_gpu.sbatch scripts/diagnostics/smoke_servo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.envs.robomme_control import make_env, servo_to, tcp_position  # noqa: E402
from robomem.envs.robomme_embodiment import GRIPPER_OPEN  # noqa: E402


def main() -> None:
    env, _, _ = make_env(seed=0)
    print(f"action_space={env.action_space}")
    start = tcp_position(env)
    print(f"start tcp = {np.round(start, 4)}")

    targets = [
        start + np.array([0.10, 0.00, 0.00]),
        start + np.array([0.10, 0.10, -0.10]),
        start + np.array([0.00, 0.00, -0.25]),
        start,
    ]

    for i, target in enumerate(targets):
        before = tcp_position(env)
        straight = float(np.linalg.norm(target - before))
        res = servo_to(env, target, gripper=GRIPPER_OPEN, max_steps=120)
        after = tcp_position(env)
        print(f"[{i}] target={np.round(target, 4)}")
        print(f"    reached={res.reached} err={res.final_error_m * 1000:.1f} mm "
              f"steps={res.steps_used} early={res.stopped_early}")
        print(f"    actual={np.round(after, 4)}  "
              f"straight-line distance was {straight * 100:.1f} cm")

    env.close()
    print("smoke servo finished")


if __name__ == "__main__":
    main()
