"""Confirm the scene actually varies with the seed before trusting a sweep.

A sweep over seeds that all produce the same scene is one episode reported N
times. The RoboMME envs take their scene seed in the constructor, so passing it
only to reset() gives exactly that.

    sbatch scripts/run_gpu.sbatch scripts/diagnostics/check_seed_variation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.envs.robomme_control import as_np, make_env  # noqa: E402


def main() -> None:
    rows = []
    for seed in range(8):
        env, obs, _ = make_env(seed=seed)
        u = env.unwrapped
        cube = np.round(as_np(u.target_cube.pose.p).astype(float).reshape(-1), 4)
        rows.append((seed, getattr(u, "target_color_name", "?"),
                     int(getattr(u, "num_repeats", -1)), tuple(cube)))
        print(f"seed {seed}  colour={rows[-1][1]:<6} repeats={rows[-1][2]}  "
              f"cube={rows[-1][3]}", flush=True)
        env.close()

    distinct = len({r[1:] for r in rows})
    print(f"\ndistinct scenes: {distinct} of {len(rows)}")
    if distinct == 1:
        print("WARNING: the seed changes nothing; a sweep over it is one episode")


if __name__ == "__main__":
    main()
