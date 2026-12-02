"""Run the SwingXtimes policy across seeds, with a choice of memory.

    sbatch scripts/run_gpu.sbatch scripts/legacy/run_swingx_policy.py \
        --seeds 0 1 2 3 4 --memory event_log --out results/swingx_event_log.json

The comparison this exists for: the policy's only non-trivial decision is which
side to swing to next and when to stop, and it answers that by querying the
memory store. event_log keeps every pass; summarising_log merges identical
events the way a summary does. Same policy, same perception, same controller.

The policy is given the scene through perception only -- it parses the frame,
the depth map and the calibration and never receives an object pose.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.envs.robomme_control import (  # noqa: E402
    as_np, hold, make_env, scalar_flag, servo_to, tcp_position,
)
from robomem.envs.robomme_embodiment import GRIPPER_CLOSE, GRIPPER_OPEN  # noqa: E402
from robomem.memory.event_log import EventLog, SummarisingLog  # noqa: E402
from robomem.policy.swingx_perception import parse_scene  # noqa: E402
from robomem.policy.swingx_policy import SwingXPolicy  # noqa: E402

MEMORIES = {"event_log": EventLog, "summarising_log": SummarisingLog}
GRIP = {"open": GRIPPER_OPEN, "close": GRIPPER_CLOSE}


def scene_from(obs):
    cam = obs["sensor_data"]["base_camera"]
    par = obs["sensor_param"]["base_camera"]
    return (as_np(cam["rgb"]).astype(np.uint8),
            as_np(cam["depth"]).squeeze(),
            np.asarray(as_np(par["intrinsic_cv"])).reshape(3, 3),
            np.asarray(as_np(par["extrinsic_cv"])).reshape(3, 4))


def run_episode(seed: int, memory_name: str, max_commands: int,
                n_repeats: int | None, servo_steps: int) -> dict:
    env, obs, info = make_env(seed=seed)
    u = env.unwrapped
    colour = getattr(u, "target_color_name", "red")
    # The instruction states the repeat count ("repeating this back and forth
    # motion three times"); the environment is read here as a stand-in for
    # parsing it, and --n-repeats overrides.
    repeats = n_repeats or int(getattr(u, "num_repeats", 2))

    result = {"seed": seed, "memory": memory_name, "target_colour": colour,
              "n_repeats": repeats, "commands": [], "t_start": time.time()}
    try:
        scene = parse_scene(*scene_from(obs), colour)
    except Exception as e:                       # noqa: BLE001 - report, do not crash the sweep
        result.update(error=f"perception: {type(e).__name__}: {e}",
                      success=False, fail=False)
        env.close()
        return result

    result["scene"] = {k: (np.asarray(v).round(4).tolist() if isinstance(v, np.ndarray) else v)
                       for k, v in vars(scene).items()}
    memory = MEMORIES[memory_name]()
    policy = SwingXPolicy(scene=scene, memory=memory, n_repeats=repeats)
    grip = GRIPPER_OPEN

    for i in range(max_commands):
        cmd = policy.next_command()
        if cmd is None:
            break
        if cmd.gripper != "keep":
            grip = GRIP[cmd.gripper]

        if cmd.kind == "grip":
            obs, info = hold(env, grip, steps=cmd.steps)
            note = f"grip {cmd.gripper}"
        else:
            res = servo_to(env, cmd.pos, gripper=grip, max_steps=servo_steps,
                           tol=cmd.tol)
            if res.obs is not None:
                obs, info = res.obs, res.info
            note = f"err={res.final_error_m * 1000:.1f}mm steps={res.steps_used}"

        policy.on_landed(cmd, t=float(as_np(u.elapsed_steps).reshape(-1)[0]))
        memory.flush()                            # background consolidation

        result["commands"].append({
            "i": i, "label": cmd.label, "note": note,
            "tcp": np.round(tcp_position(env), 4).tolist(),
            "swing_count": int(getattr(u, "swing_count", -1)),
            "memory_counts": memory.counts(),
        })
        if scalar_flag(info, "success") or scalar_flag(info, "fail"):
            break

    result.update(
        success=scalar_flag(info, "success"),
        fail=scalar_flag(info, "fail"),
        swing_count=int(getattr(u, "swing_count", -1)),
        max_swings=int(getattr(u, "max_swings", -1)),
        n_commands=len(result["commands"]),
        memory_counts=memory.counts(),
        seconds=round(time.time() - result.pop("t_start"), 1),
    )
    env.close()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--memory", choices=sorted(MEMORIES), default="event_log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-commands", type=int, default=40)
    ap.add_argument("--n-repeats", type=int)
    ap.add_argument("--servo-steps", type=int, default=80)
    args = ap.parse_args()

    rows = []
    for seed in args.seeds:
        row = run_episode(seed, args.memory, args.max_commands,
                          args.n_repeats, args.servo_steps)
        rows.append(row)
        print(f"seed {seed:>3}  success={row.get('success')} fail={row.get('fail')} "
              f"swings={row.get('swing_count')}/{row.get('max_swings')} "
              f"cmds={row.get('n_commands')} {row.get('error', '')}", flush=True)

    ok = sum(1 for r in rows if r.get("success"))
    summary = {"memory": args.memory, "n": len(rows), "success": ok,
               "success_rate": round(ok / max(1, len(rows)), 4), "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n{args.memory}: {ok}/{len(rows)} = {summary['success_rate']:.2%}  -> {out}")


if __name__ == "__main__":
    main()
