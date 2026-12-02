"""Let a vision model drive a RoboMME episode, and record what it actually does.

    sbatch scripts/run_gpu.sbatch scripts/legacy/run_model_episode.py \
        --model qwen3-vl-30b-a3b-instruct --out runs/model/q01

Deliberately bare. By default nothing is injected as memory, because the first
question is what a model does on this task unaided -- whether it can see the
scene, whether its commands are well formed, where it goes wrong -- and any
scaffolding put in now would be scaffolding chosen before the failure is known.
Success is not the point of this run.

How a command becomes a waypoint: the model names a pixel and a height. The
pixel's ray is intersected with the table plane to get a spot on the table, and
the height is used directly, so "col 128, row 93, height 0.09" means nine
centimetres above that spot. The tool then travels there in a straight line.

Everything is written down -- every frame, every raw reply, every parse failure,
every resulting pose -- because the output of this run is a description of
behaviour, not a score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from robomem.core.cache import DiskCache  # noqa: E402
from robomem.core.model import build_model, provider  # noqa: E402
from robomem.core.runtime import load_env_file  # noqa: E402
from robomem.envs.robomme_control import (  # noqa: E402
    as_np, hold, make_env, scalar_flag, servo_to, tcp_position,
)
from robomem.envs.robomme_embodiment import GRIPPER_CLOSE, GRIPPER_OPEN  # noqa: E402
from robomem.envs.robomme_geometry import ray_to_plane  # noqa: E402
from robomem.policy.model_policy import (  # noqa: E402
    ask, parse_model_action, render_messages,
)
from robomem.policy.swingx_perception import offset_to_cube  # noqa: E402

TABLE_Z = 0.0
MAX_STEP_M = 0.15                  # one nudge, matching core/action.py's default
NO_MEMORY = "(no memory is being kept for this run)"


def apply_delta(tcp, d_pos_cm) -> tuple[np.ndarray, float | None]:
    """A nudge from where the tool actually is, not from where it was told to be.

    Anchoring on the real pose keeps the loop closed: a servo that lands 5 mm
    short is corrected by the next command rather than accumulating into drift.
    """
    delta = np.asarray(d_pos_cm, dtype=float) / 100.0
    asked = float(np.linalg.norm(delta))
    if asked > MAX_STEP_M:
        delta *= MAX_STEP_M / asked
        return np.asarray(tcp, dtype=float) + delta, asked * 100.0
    return np.asarray(tcp, dtype=float) + delta, None


def task_text(env) -> str:
    """The instruction, phrased as the dataset phrases it."""
    u = env.unwrapped
    colour = getattr(u, "target_color_name", "red")
    repeats = int(getattr(u, "num_repeats", 2))
    word = {1: "one time", 2: "two times", 3: "three times"}.get(repeats, f"{repeats} times")
    return (f"pick up the {colour} cube, move it to the top of the right-side target, "
            f"then move it to the top of the left-side target, repeating this back "
            f"and forth motion {word}, finally press the button to stop")


def frames_of(obs) -> dict:
    out = {}
    for cam, name in (("base_camera", "base"), ("hand_camera", "wrist")):
        if cam in obs.get("sensor_data", {}):
            out[name] = as_np(obs["sensor_data"][cam]["rgb"]).astype(np.uint8)
    return out


def finger_gap_cm(env) -> float:
    """How far apart the fingers are. Zero means they closed on nothing."""
    return float(np.sum(as_np(env.unwrapped.agent.robot.get_qpos())[-2:])) * 100.0


def wrist_offset(obs, env, colour):
    """How far the cube is from the tool, measured from the wrist view."""
    cam = obs.get("sensor_data", {}).get("hand_camera")
    par = obs.get("sensor_param", {}).get("hand_camera")
    if cam is None or par is None:
        return None
    try:
        return offset_to_cube(
            as_np(cam["rgb"]).astype(np.uint8), as_np(cam["depth"]).squeeze(),
            np.asarray(as_np(par["intrinsic_cv"])).reshape(3, 3),
            np.asarray(as_np(par["extrinsic_cv"])).reshape(3, 4),
            colour, tcp_position(env)[:2])
    except Exception:                             # noqa: BLE001 - absence is information
        return None


def camera_of(obs):
    p = obs["sensor_param"]["base_camera"]
    return (np.asarray(as_np(p["intrinsic_cv"])).reshape(3, 3),
            np.asarray(as_np(p["extrinsic_cv"])).reshape(3, 4))


def save_frames(step_dir: Path, frames: dict) -> None:
    import cv2 as cv
    step_dir.mkdir(parents=True, exist_ok=True)
    for name, rgb in frames.items():
        cv.imwrite(str(step_dir / f"{name}.png"), cv.cvtColor(rgb, cv.COLOR_RGB2BGR))


def save_motion(step_dir: Path, frames: list) -> None:
    """Frames captured while the arm was moving, for the video."""
    import cv2 as cv
    d = step_dir / "motion"
    d.mkdir(parents=True, exist_ok=True)
    for j, rgb in enumerate(frames):
        cv.imwrite(str(d / f"{j:03d}.png"), cv.cvtColor(rgb, cv.COLOR_RGB2BGR))


def render_video(out: Path, crf: int = 23) -> str:
    """Render after the run is safely on disk, without risking the episode."""
    import subprocess

    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "make_episode_video.py"),
         str(out), "--crf", str(crf)],
        capture_output=True,
        text=True,
    )
    video = out / "episode.mp4"
    if proc.returncode != 0 or not video.exists():
        (out / "video_error.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        return f"video FAILED; see {out / 'video_error.txt'}"
    details = proc.stdout.strip()
    return details or f"video: {video}"


def main() -> None:
    # Direct workstation runs and Slurm jobs consume the same external file.
    # Existing exported values win, so schedulers and one-off overrides remain useful.
    load_env_file()

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-decisions", type=int, default=25)
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--provider", default="auto",
                    help="hosted endpoint: auto, openrouter, or abaka")
    ap.add_argument("--servo-steps", type=int, default=80)
    ap.add_argument("--cache", default="")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--video-frames", action="store_true",
                    help="deprecated compatibility flag; video is now on by default")
    ap.add_argument("--no-video", action="store_true",
                    help="skip frame capture and episode.mp4 generation")
    ap.add_argument("--video-every", type=int, default=2)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--no-feedback", action="store_true",
                    help="withhold what the previous command achieved")
    args = ap.parse_args()
    args.video_frames = args.video_frames or not args.no_video
    args.save_frames = args.save_frames or args.video_frames

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env, obs, info = make_env(seed=args.seed)
    task = task_text(env)
    colour = getattr(env.unwrapped, "target_color_name", "red")
    if args.model == "file":
        # The policy is whoever writes reply.json. Same prompt, same parser,
        # same controller; only the source of the JSON changes.
        model = build_model("file", exchange_dir=out / "exchange")
        api_settings = None
    else:
        api_settings = provider(args.provider)
        model = build_model("api", model=args.model, max_tokens=args.max_tokens,
                            **api_settings)
    cache = DiskCache(args.cache) if args.cache else None

    print(f"model={args.model} seed={args.seed}\ntask: {task}", flush=True)
    if api_settings:
        print(f"api={api_settings['base_url']} key=${api_settings['key_env']}", flush=True)
    trace = (out / "trace.jsonl").open("w")
    gripper = GRIPPER_OPEN
    tokens_in = tokens_out = 0
    last_outcome: str | None = None
    stalled = 0                     # consecutive commands that achieved nothing
    termination = "max_decisions"

    for i in range(args.max_decisions):
        frames = frames_of(obs)
        if args.save_frames:
            save_frames(out / f"step_{i:03d}", frames)

        clear = float(tcp_position(env)[2]) * 100.0
        offset = wrist_offset(obs, env, colour)
        messages = render_messages(task, frames, tcp_position(env),
                                   gripper_open=gripper > 0, memory_text=NO_MEMORY,
                                   last_outcome=None if args.no_feedback else last_outcome,
                                   clearance_cm=None if args.no_feedback else clear,
                                   offset_cm=None if args.no_feedback else offset)
        t0 = time.time()
        try:
            resp = ask(model, messages, cache=cache)
        except Exception as e:                    # noqa: BLE001 - record and stop
            print(f"[{i}] model call failed: {type(e).__name__}: {e}", flush=True)
            trace.write(json.dumps({"i": i, "error": f"{type(e).__name__}: {e}"}) + "\n")
            trace.flush()
            termination = "model_error"
            break
        tokens_in += resp.tokens_in
        tokens_out += resp.tokens_out

        row = {"i": i, "clearance_cm": None if clear is None else round(clear, 2),
               "offset_cm": None if offset is None else np.round(offset, 1).tolist(),
               "latency_s": round(time.time() - t0, 2),
               "tokens": [resp.tokens_in, resp.tokens_out],
               "tcp_before": np.round(tcp_position(env), 4).tolist(),
               "raw": resp.text[:1200]}
        try:
            a = parse_model_action(resp.text, args.model)
        except Exception as e:                    # noqa: BLE001 - a parse failure is data
            row["parse_error"] = f"{type(e).__name__}: {e}"
            # Silently re-asking the same question got eight identical malformed
            # replies in a row. Handing the rejection back lets it correct.
            last_outcome = f"your previous reply was rejected: {e}. Send a valid one"
            print(f"[{i}] unparseable: {e}  raw={resp.text[:120]!r}", flush=True)
            trace.write(json.dumps(row) + "\n")
            trace.flush()
            continue

        row.update(action=a.action, pixel=[a.col, a.row], height_m=a.height_m,
                   gripper=a.gripper, record=a.record, see=a.see, recall=a.recall)

        if a.gripper in ("open", "close"):
            gripper = GRIPPER_OPEN if a.gripper == "open" else GRIPPER_CLOSE

        if a.action == "done":  # noqa: SIM102
            print(f"[{i}] model says done", flush=True)
            trace.write(json.dumps(row) + "\n")
            trace.flush()
            termination = "model_done"
            break
        before = tcp_position(env)
        if a.action in ("grasp", "release"):
            gripper = GRIPPER_CLOSE if a.action == "grasp" else GRIPPER_OPEN
            obs, info = hold(env, gripper, steps=20)
            if args.video_frames:
                save_motion(out / f"step_{i:03d}", [frames_of(obs)["base"]] * 6)
            row["note"] = f"{a.action} -> gripper {gripper:+.0f}"
            stalled = 0
            gap = finger_gap_cm(env)
            row["finger_gap_cm"] = round(gap, 2)
            if a.action == "grasp":
                # Fingers meeting means nothing is between them. Saying so is the
                # difference between one failed grasp and ten identical ones.
                last_outcome = (f"you grasped and are now holding something, "
                                f"fingers {gap:.1f} cm apart" if gap > 1.0 else
                                f"you grasped but the gripper closed on nothing -- "
                                f"the fingers met. You were {clear:.1f} cm above the "
                                f"table; get to about 2 cm with the cube underneath "
                                f"before grasping again")
            else:
                last_outcome = f"you released; fingers {gap:.1f} cm apart"
        else:
            trimmed = None
            if a.action == "move_delta":
                target, trimmed = apply_delta(before, a.d_pos_cm)
            else:
                K, E = camera_of(obs)
                spot = ray_to_plane(a.col, a.row, K, E, z_plane=TABLE_Z)
                target = np.array([spot[0], spot[1],
                                   a.height_m if a.height_m is not None else 0.1])
            motion = []
            capture = ((lambda o, _s: motion.append(frames_of(o)["base"]))
                       if args.video_frames else None)
            res = servo_to(env, target, gripper=gripper, max_steps=args.servo_steps,
                           on_step=capture, on_step_every=args.video_every)
            if motion:
                save_motion(out / f"step_{i:03d}", motion)
            if res.obs is not None:
                obs, info = res.obs, res.info
            moved = (tcp_position(env) - before) * 100.0
            row.update(target=np.round(target, 4).tolist(),
                       trimmed_from_cm=trimmed,
                       moved_cm=np.round(moved, 1).tolist(),
                       note=f"moved {np.round(moved, 1).tolist()} cm, "
                            f"err={res.final_error_m * 1000:.0f}mm")
            asked = (float(np.linalg.norm(np.asarray(a.d_pos_cm))) if a.d_pos_cm else 0.0)
            got = float(np.linalg.norm(moved))
            # Standing still counts as stalling whether the command was blocked or
            # was itself a no-op: a run once sent nineteen near-zero deltas in a
            # row and nothing flagged it, because only blocked commands were
            # being counted.
            stalled = stalled + 1 if got < 0.3 else 0
            last_outcome = (f"you asked to move {a.d_pos_cm} cm and actually moved "
                            f"{np.round(moved, 1).tolist()} cm"
                            if a.action == "move_delta" else
                            f"you moved to the named pixel; displacement "
                            f"{np.round(moved, 1).tolist()} cm")
            if trimmed:
                last_outcome += f" (your {trimmed:.0f} cm request was trimmed to {MAX_STEP_M*100:.0f} cm)"
            if stalled >= 2:
                # One step of feedback was not enough: the previous run repeated a
                # blocked command ten times, each time told only that the last one
                # had failed. Saying how many in a row makes the pattern visible.
                last_outcome += (f". That is {stalled} commands in a row that moved you "
                                 f"almost nowhere. Either you are blocked or you are "
                                 f"asking for nothing; either way, do something "
                                 f"different -- descend, or grasp")
            row["stalled"] = stalled

        row.update(tcp_after=np.round(tcp_position(env), 4).tolist(),
                   swing_count=int(getattr(env.unwrapped, "swing_count", -1)),
                   success=scalar_flag(info, "success"), fail=scalar_flag(info, "fail"))
        print(f"[{i}] {a.action} z={row['clearance_cm']}cm offset={row['offset_cm']} "
              f"-> {row.get('note', '')} swings={row['swing_count']} "
              f"success={row['success']} fail={row['fail']}", flush=True)
        print(f"     see: {a.see}", flush=True)
        trace.write(json.dumps(row) + "\n")
        trace.flush()

        if row["success"] or row["fail"]:
            termination = "success" if row["success"] else "environment_fail"
            break

    u = env.unwrapped
    summary = {"model": args.model, "seed": args.seed, "task": task,
               "success": scalar_flag(info, "success"), "fail": scalar_flag(info, "fail"),
               "swing_count": int(getattr(u, "swing_count", -1)),
               "max_swings": int(getattr(u, "max_swings", -1)),
               "tokens_in": tokens_in, "tokens_out": tokens_out,
               "termination": termination}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{json.dumps(summary)}", flush=True)
    # The video subprocess must see the complete trace.  In the old order an
    # unflushed final `done` or error row could be omitted from the video.
    trace.flush()
    trace.close()
    env.close()

    if not args.no_video:
        print(render_video(out, crf=args.crf), flush=True)


if __name__ == "__main__":
    main()
