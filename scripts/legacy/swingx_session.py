"""Run SwingXtimes as a file exchange, so a policy outside the job can drive it.

The job owns the simulator and writes an observation; the policy writes back a
waypoint; the job servos there and writes the next observation. That lets a slow
deliberative policy drive a simulator that has to live on a GPU node, without
needing an API to call the policy through.

    sbatch scripts/run_gpu.sbatch scripts/legacy/swingx_session.py --session runs/sessions/s01

Per decision, under <session>/step_NNNN/:

    base.png, wrist.png   what the cameras see
    depth.npy             base camera depth, raw millimetres
    obs.json              tool pose, gripper, swing count, flags, camera model
    action.json           written by the policy; the job waits for this

The policy sees only what a vision model would: images, the calibration, and
its own proprioception. It is never handed object poses. To turn something it
has spotted into a target it lifts the pixel, which scripts/legacy/lift.py does on the
login node from the files above.

Waypoints, not per-step actions: the job servos in a straight Cartesian line, so
a sequence of waypoints is the path the policy chose.

SwingXtimes, before commanding anything:

  * A pass counts when the held cube is within 3 cm horizontally of a target
    *and below* z = 0.12 m. The subgoal says "move to the top of the target",
    but the check is `obj_pos[2] < z_threshold`, so the cube is swung down over
    the target rather than held above it.
  * Passes count on the rising edge of entering a target region, and exceeding
    num_repeats * 2 of them fails the episode. Overshooting is a failure.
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
from robomem.envs.robomme_embodiment import (  # noqa: E402
    CONTROL_MODE, GRIPPER_CLOSE, GRIPPER_OPEN, METRES_PER_UNIT_ACTION,
)

POLL_S = 1.0
GRIPPER_WORDS = {"open": GRIPPER_OPEN, "close": GRIPPER_CLOSE, "closed": GRIPPER_CLOSE}


def save_png(path: Path, rgb: np.ndarray) -> None:
    import cv2 as cv
    cv.imwrite(str(path), cv.cvtColor(rgb.astype(np.uint8), cv.COLOR_RGB2BGR))


def env_state(env) -> dict:
    """Whatever the env exposes about where it thinks it is in the task.

    Deliberately excludes object poses: the policy has to find those itself.
    """
    u = env.unwrapped
    out = {}
    for attr in ("swing_count", "max_swings", "swing_over_limit",
                 "num_repeats", "target_color_name"):
        if hasattr(u, attr):
            v = getattr(u, attr)
            out[attr] = as_np(v).tolist() if hasattr(v, "shape") else v
    return out


def write_observation(step_dir: Path, env, obs, info, decision: int) -> dict:
    step_dir.mkdir(parents=True, exist_ok=True)
    u = env.unwrapped
    sensors = obs.get("sensor_data", {})

    for cam, name in (("base_camera", "base.png"), ("hand_camera", "wrist.png")):
        if cam in sensors:
            save_png(step_dir / name, as_np(sensors[cam]["rgb"]))
    if "base_camera" in sensors:
        np.save(step_dir / "depth.npy", as_np(sensors["base_camera"]["depth"]).squeeze())

    record = {
        "decision": decision,
        "tcp_pos_m": [round(float(v), 5) for v in tcp_position(env)],
        "tcp_quat_wxyz": [round(float(v), 5) for v in as_np(u.agent.tcp.pose.q)],
        "gripper_qpos": [round(float(v), 5) for v in as_np(u.agent.robot.get_qpos())[-2:]],
        "elapsed_steps": int(as_np(u.elapsed_steps).reshape(-1)[0]),
        "success": scalar_flag(info, "success"),
        "fail": scalar_flag(info, "fail"),
        **env_state(env),
    }
    if "sensor_param" in obs:
        p = obs["sensor_param"]["base_camera"]
        record["camera"] = {
            "intrinsic_cv": np.asarray(as_np(p["intrinsic_cv"])).reshape(3, 3).round(4).tolist(),
            "extrinsic_cv": np.asarray(as_np(p["extrinsic_cv"])).reshape(3, 4).round(4).tolist(),
        }
    (step_dir / "obs.json").write_text(json.dumps(record, indent=2))
    return record


def wait_for_action(step_dir: Path, timeout_s: float) -> dict:
    path = step_dir / "action.json"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                time.sleep(0.2)          # still being written
                continue
        time.sleep(POLL_S)
    raise TimeoutError(f"no action.json in {step_dir} after {timeout_s:.0f}s")


def apply(env, action: dict, args) -> tuple:
    """Execute one policy command. Returns (obs, info, note)."""
    grip = action.get("gripper", "keep")
    if isinstance(grip, str) and grip != "keep":
        grip_cmd = GRIPPER_WORDS[grip]
    elif grip == "keep":
        grip_cmd = float(action.get("_last_gripper", 0.0))
    else:
        grip_cmd = float(grip)

    kind = action.get("type", "waypoint")
    if kind == "raw":
        a = np.asarray(action["action"], dtype=np.float32)
        obs, _, _, _, info = env.step(a)
        return obs, info, "raw"
    if kind == "grip":
        obs, info = hold(env, grip_cmd, steps=int(action.get("steps", 12)))
        return obs, info, f"grip {grip_cmd:+.1f}"

    cur = tcp_position(env)
    target = (cur + np.asarray(action["d_pos_m"], dtype=float) if kind == "delta"
              else np.asarray(action["pos_m"], dtype=float))
    res = servo_to(env, target, gripper=grip_cmd,
                   max_steps=int(action.get("max_steps", args.servo_steps)),
                   gain=args.gain, step_clamp=args.step_clamp,
                   tol=float(action.get("tol", args.tol)))
    note = (f"servo to {np.round(target, 4).tolist()} err={res.final_error_m * 1000:.1f}mm "
            f"steps={res.steps_used} early={res.stopped_early}")
    return res.obs, res.info, note


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--control-mode", default=CONTROL_MODE)
    ap.add_argument("--max-decisions", type=int, default=60)
    ap.add_argument("--wait-s", type=float, default=3600.0)
    ap.add_argument("--servo-steps", type=int, default=80)
    ap.add_argument("--gain", type=float, default=8.0)
    ap.add_argument("--step-clamp", type=float, default=0.6)
    ap.add_argument("--tol", type=float, default=0.01)
    args = ap.parse_args()

    session = Path(args.session)
    session.mkdir(parents=True, exist_ok=True)

    env, obs, info = make_env(seed=args.seed, control_mode=args.control_mode)
    (session / "meta.json").write_text(json.dumps({
        "control_mode": args.control_mode,
        "action_space": str(env.action_space),
        "seed": args.seed,
        "metres_per_unit_action": METRES_PER_UNIT_ACTION,
        "servo": {"steps": args.servo_steps, "gain": args.gain,
                  "clamp": args.step_clamp, "tol": args.tol},
    }, indent=2))

    trace = (session / "trace.jsonl").open("a")
    print(f"session {session}  action_space={env.action_space}", flush=True)
    last_gripper = GRIPPER_OPEN

    for decision in range(args.max_decisions):
        step_dir = session / f"step_{decision:04d}"
        record = write_observation(step_dir, env, obs, info, decision)
        print(f"[{decision}] tcp={record['tcp_pos_m']} grip={record['gripper_qpos']} "
              f"swings={record.get('swing_count')}/{record.get('max_swings')} "
              f"success={record['success']} fail={record['fail']}", flush=True)

        if record["success"] or record["fail"]:
            break

        action = wait_for_action(step_dir, args.wait_s)
        if action.get("stop"):
            print("policy asked to stop", flush=True)
            break
        action.setdefault("_last_gripper", last_gripper)

        new_obs, new_info, note = apply(env, action, args)
        if new_obs is not None:
            obs, info = new_obs, new_info
        if action.get("gripper", "keep") != "keep":
            g = action["gripper"]
            last_gripper = GRIPPER_WORDS[g] if isinstance(g, str) else float(g)
        print(f"    {note}", flush=True)

        trace.write(json.dumps({"decision": decision, "observation": record,
                                "action": action, "note": note}) + "\n")
        trace.flush()

    final = write_observation(session / "final", env, obs, info, -1)
    print(f"finished success={final['success']} fail={final['fail']} "
          f"swings={final.get('swing_count')}/{final.get('max_swings')}", flush=True)
    trace.close()
    env.close()


if __name__ == "__main__":
    main()
