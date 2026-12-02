"""Run one RoboMME episode with a vision model and the official skill planner.

The policy chooses one of ``available_multi_choices`` and, when required, a
front-camera pixel ``[row, col]``. RoboMME's multi-choice wrapper resolves that
pixel to a scene object and executes the corresponding motion-planning skill.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from robomem.core.model import PROVIDERS, build_model, provider  # noqa: E402
from robomem.perception.contact_sheet import render_contact_sheet  # noqa: E402
from robomem.policy.model_policy import encode_png  # noqa: E402


TASK_PROMPT_NOTES = {
    "SwingXtimes": (
        "RoboMME defines left and right in the robot/world frame, not from the "
        "viewer's perspective. In the fixed front-camera image, the world-right "
        "target appears on the IMAGE LEFT, and the world-left target appears on "
        "the IMAGE RIGHT. Each repetition must therefore visit image-left first "
        "and image-right second. After the final repetition, put the cube down "
        "before pressing the button."
    ),
    "InsertPeg": (
        "RoboMME defines the left/right insertion side in the robot/world frame, "
        "not from the viewer's perspective. In the fixed front-camera image, an "
        "insertion from world-left approaches the box from the IMAGE RIGHT, and "
        "an insertion from world-right approaches from the IMAGE LEFT. Infer the "
        "demonstrated peg and grasped end normally, but translate the visible "
        "approach side with this convention."
    ),
    "RouteStick": (
        "RoboMME defines a target's left/right side in the robot/world frame "
        "relative to the previous target, not from the viewer's perspective. In "
        "the fixed front-camera image, moving toward IMAGE LEFT is called right, "
        "and moving toward IMAGE RIGHT is called left. Apply this translation to "
        "the side word only; infer clockwise versus counterclockwise from the "
        "demonstrated arc without reversing it."
    ),
    "VideoPlaceOrder": (
        "The ordinal in the goal refers to the chronological order of cube "
        "placements in the demonstration, not to a spatial ordering of the "
        "targets. First pick the requested cube in the current image. For "
        "drop onto, point at the remembered target in the CURRENT image, not "
        "at the held cube. The benchmark wrapper will ground that target "
        "pixel and execute the placement."
    ),
}


def last(obs: dict, key: str, default=None):
    value = obs.get(key) if isinstance(obs, dict) else None
    if value is None:
        return default
    if isinstance(value, list):
        return value[-1] if value else default
    return value


def contact_sheet(frames, path: Path, cols: int = 6, rows: int = 4) -> np.ndarray:
    import cv2 as cv

    sheet = render_contact_sheet(frames, cols=cols, rows=rows)
    cv.imwrite(str(path), cv.cvtColor(sheet, cv.COLOR_RGB2BGR))
    return sheet
def render_episode(out: Path, demo, motion, every: int = 3) -> str:
    import cv2 as cv

    from make_episode_video import H264Writer

    def panel(rgb, title):
        image = cv.resize(np.asarray(rgb), (512, 512), interpolation=cv.INTER_NEAREST)
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR)
        cv.rectangle(image, (0, 0), (512, 36), (18, 18, 18), -1)
        cv.putText(image, title, (10, 25), cv.FONT_HERSHEY_SIMPLEX,
                   0.58, (255, 255, 255), 2)
        return np.ascontiguousarray(image)

    frames = []
    if len(demo) > 1:
        frames.extend(panel(frame, "DEMONSTRATION") for frame in demo[::every])
        frames.extend([frames[-1]] * 12)
    frames.extend(panel(frame, "CONTROL") for frame in motion)
    if not frames:
        return "no frames to render"

    video = out / "episode.mp4"
    writer = H264Writer(video, fps=20, size=(512, 512), crf=22)
    for frame in frames:
        writer.write(frame)
    writer.release()
    return f"video: {video} ({video.stat().st_size // 1024} KB, {len(frames)} frames)"


def parse_json(text: str) -> dict:
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="openai/gpt-6-astra")
    parser.add_argument("--provider", default="auto",
                        help=f"hosted endpoint: {sorted(PROVIDERS)}")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--max-decisions", type=int, default=30)
    parser.add_argument('--executor', choices=('oracle', 'verified-skills'), default='oracle',
                        help='Execution backend only; model prompts and memory are unchanged')
    parser.add_argument('--formal', action='store_true',
                        help='Explicit test authorization required for the new verified-skills backend')
    parser.add_argument('--task-notes-file',
                        help='Frozen existing task-note configuration, applied identically to both executors')
    parser.add_argument(
        "--reasoning", action="store_true",
        help="request provider-side reasoning (for example OpenRouter Opus)",
    )
    parser.add_argument(
        "--control-history", choices=("none", "contact-sheet"), default="none",
        help=("visual history ablation: none sends only the demonstration and "
              "current frame; contact-sheet also sends 24 uniformly sampled "
              "frames from all prior control motion"),
    )
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    if args.executor == 'verified-skills' and not args.formal:
        parser.error('Verified execution on test split requires explicit --formal; '
                     'use replay_multichoice_skills.py for zero-API development checks')
    task_notes = TASK_PROMPT_NOTES
    if args.task_notes_file:
        task_notes = json.loads(Path(args.task_notes_file).read_text())
        if (not isinstance(task_notes, dict) or
                any(not isinstance(k, str) or (v is not None and not isinstance(v, str))
                    for k, v in task_notes.items())):
            parser.error('--task-notes-file must contain a task-to-text/null mapping')

    import cv2 as cv
    import robomme.robomme_env  # noqa: F401
    from robomme.env_record_wrapper import BenchmarkEnvBuilder

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=args.executor == 'oracle')

    builder = BenchmarkEnvBuilder(
        env_id=args.task, dataset="test", action_space="multi_choice", max_steps=1300)
    extra_observations = ({'include_wrist_depth': True,
                           'include_wrist_camera_extrinsic': True,
                           'include_wrist_camera_intrinsic': True}
                          if args.executor == 'verified-skills' else {})
    env = builder.make_env_for_episode(
        args.episode, include_front_depth=True,
        include_front_camera_extrinsic=True, include_front_camera_intrinsic=True,
        **extra_observations)
    obs, info = env.reset()
    execution_hook = None
    if args.executor == 'verified-skills':
        from robomem.adapters.robomme_skill_executor import install_skill_executor
        execution_hook = install_skill_executor(env, obs, info, out, max_steps=1300)

    raw_goals = info.get("task_goal")
    goals = raw_goals if isinstance(raw_goals, list) else [raw_goals]
    goals = [str(item) for item in goals if item]
    goal = goals[0] if goals else ""
    demo = list(obs.get("front_rgb_list", []))
    has_demo = len(demo) > 1
    sheet_rgb = contact_sheet(demo, out / "demo_sheet.png") if has_demo else None
    model = build_model(
        "api", model=args.model, max_tokens=args.max_tokens,
        reasoning={"enabled": True} if args.reasoning else None,
        **provider(args.provider),
    )

    print(f"task={args.task} episode={args.episode} goal: {goal}")
    print(f"demonstration frames: {len(demo)}")
    print(f"options: {json.dumps(info.get('available_multi_choices'))}", flush=True)

    history = []
    motion = []
    initial_rgb = last(obs, "front_rgb_list")
    cached_rgb = np.asarray(initial_rgb) if initial_rgb is not None else np.array([])
    cost_usd = 0.0
    final = {"success": False, "fail": False, "status": info.get("status", "ongoing")}
    trace_path = out / "trace.jsonl"

    with trace_path.open("w") as trace:
        for decision in range(args.max_decisions):
            rgb_value = last(obs, "front_rgb_list")
            observation_stale = rgb_value is None
            if rgb_value is None:
                if cached_rgb.size == 0:
                    final["status"] = info.get("status", "missing_observation")
                    print(f"[{decision}] no current image; stopping", flush=True)
                    break
                rgb = cached_rgb
            else:
                rgb = np.asarray(rgb_value)
                cached_rgb = rgb
            cv.imwrite(str(out / f"step_{decision:03d}.png"),
                       cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
            options = info.get("available_multi_choices", [])
            state = {
                "decision": decision,
                "goal_variants": goals,
                "task_specific_note": task_notes.get(args.task),
                "image_size": {"rows": int(rgb.shape[0]), "cols": int(rgb.shape[1])},
                "available_actions": options,
                "action_history": history,
                "environment_status": info.get("status", "ongoing"),
                "current_observation_is_stale": observation_stale,
            }
            control_sheet_rgb = None
            if args.control_history == "contact-sheet" and motion:
                control_sheet_rgb = contact_sheet(
                    motion, out / f"control_sheet_{decision:03d}.png")
            prompt = (
                "Control this robot by choosing exactly one available high-level action. "
                "For an action with need_parameter=true, also select the intended object "
                "in the CURRENT image and return point=[row, col]. For false, omit point. "
                "Use ALL official goal variants together; one paraphrase may spell out a "
                "required cleanup or stopping step omitted by another. Use the action "
                "history to count repetitions and preserve task state. If an action added "
                "zero motion frames or made no visible progress, reconsider it instead of "
                "blindly repeating it. Follow task_specific_note when it is not null; it "
                "clarifies a fixed benchmark coordinate convention, not an episode answer. "
                + ("The first image is a sparse time-ordered contact sheet of the completed "
                   "demonstration (left-to-right, then top-to-bottom). " if has_demo else
                   "This task has no demonstration image. ")
                + "After the demonstration, an optional sparse time-ordered control-"
                  "history contact sheet may be present. If present, it summarizes "
                  "prior control frames; in every case the final image is the current "
                  "scene. "
                + "Do not invent an unavailable action.\n\n"
                + json.dumps(state, indent=2)
                + '\n\nReply only as JSON: {"choice":"a", "point":[row,col], '
                  '"reason":"one concise sentence"}.'
            )
            content = [{"type": "text", "text": prompt}]
            if has_demo:
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{encode_png(sheet_rgb)}"}})
            if control_sheet_rgb is not None:
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{encode_png(control_sheet_rgb)}"}})
            content.append({"type": "image_url", "image_url": {
                "url": f"data:image/png;base64,{encode_png(rgb)}"}})

            started = time.time()
            try:
                reply = model.generate([{"role": "user", "content": content}])
                command = parse_json(reply.text)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                trace.write(json.dumps({**state, "error": error}) + "\n")
                trace.flush()
                final["status"] = "model_error"
                print(f"[{decision}] {error}", flush=True)
                break

            cost_usd += reply.cost_usd
            choice = str(command.get("choice", "")).strip().lower()
            option = next((item for item in options if item.get("label") == choice), None)
            if option is None:
                error = f"invalid choice {choice!r}; available labels are " \
                        f"{[item.get('label') for item in options]}"
                trace.write(json.dumps({**state, "command": command, "error": error}) + "\n")
                trace.flush()
                final["status"] = "invalid_model_action"
                print(f"[{decision}] {error}", flush=True)
                break
            action = {"choice": choice}
            if option.get("need_parameter"):
                point = command.get("point")
                valid_point = (
                    isinstance(point, list) and len(point) == 2
                    and all(isinstance(value, (int, float)) for value in point)
                    and 0 <= point[0] < rgb.shape[0]
                    and 0 <= point[1] < rgb.shape[1]
                )
                if not valid_point:
                    error = (f"choice {choice!r} requires point=[row,col] inside "
                             f"a {rgb.shape[0]}x{rgb.shape[1]} image")
                    trace.write(json.dumps({**state, "command": command,
                                            "error": error}) + "\n")
                    trace.flush()
                    final["status"] = "invalid_model_action"
                    print(f"[{decision}] {error}", flush=True)
                    break
                action["point"] = point
            # A parameter-free action deliberately ignores a hallucinated point;
            # the official wrapper owns its execution under the public contract.
            print(f"[{decision}] action={json.dumps(action)} reason={command.get('reason')}",
                  flush=True)

            try:
                next_obs, _reward, terminated, truncated, next_info = env.step(action)
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                trace.write(json.dumps({**state, "command": action, "error": error}) + "\n")
                trace.flush()
                final["status"] = "runner_error"
                print(f"[{decision}] env step failed: {error}", flush=True)
                break

            step_frames = (next_obs.get("front_rgb_list", [])
                           if isinstance(next_obs, dict) else [])
            for frame in step_frames:
                motion.append(np.asarray(frame))
            success = bool(np.any(np.asarray(next_info.get("success", False))))
            fail = bool(np.any(np.asarray(next_info.get("fail", False))))
            status = next_info.get("status", "ongoing")
            ended = bool(np.any(np.asarray(terminated))) or bool(np.any(np.asarray(truncated)))
            history.append({
                "decision": decision, "choice": choice,
                "action": option.get("action", "unknown"), "point": action.get("point"),
                "result": status, "motion_frames": len(step_frames),
            })
            row = {
                **state, "control_history_mode": args.control_history,
                "command": action, "reason": command.get("reason"),
                "latency_s": round(time.time() - started, 1),
                "cost_usd": round(reply.cost_usd, 5),
                "reasoning": reply.reasoning,
                "reasoning_details": reply.reasoning_details,
                "reasoning_tokens": reply.reasoning_tokens,
                "tokens": [reply.tokens_in, reply.tokens_out],
                "success": success, "fail": fail, "status": status, "ended": ended,
            }
            trace.write(json.dumps(row) + "\n")
            trace.flush()
            print(f"     status={status} success={success} fail={fail} ended={ended}",
                  flush=True)
            obs, info = next_obs, next_info
            final = {"success": success, "fail": fail, "status": status}
            if success or fail or ended or status == "error":
                break

    summary = {
        "task": args.task, "episode": args.episode, "model": args.model,
        "action_space": "multi_choice", "control_history": args.control_history,
        "reasoning_enabled": args.reasoning,
        "goal": goal,
        "goal_variants": goals,
        "demo_frames": len(demo), "decisions": len(history),
        "cost_usd": round(cost_usd, 4), **final,
    }
    if execution_hook is not None:
        summary.update(executor='verified-skills',
                       grounding='retained_baseline_simulator_geometry',
                       stage='formal', steps=execution_hook.backend.steps)
    if args.task_notes_file:
        import hashlib
        summary.update(task_notes_file=str(Path(args.task_notes_file).resolve()),
                       task_notes_sha256=hashlib.sha256(Path(args.task_notes_file).read_bytes()).hexdigest())
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    if not args.no_video:
        try:
            # FailAwareWrapper can return an empty batch after partially executed
            # motion. Keep the authoritative full trajectory in the VIDEO only;
            # model requests, control history and action decisions stay unchanged.
            video_motion = execution_hook.backend.motion if execution_hook is not None else motion
            print(render_episode(out, demo, video_motion), flush=True)
        except Exception as exc:  # noqa: BLE001
            (out / "video_error.txt").write_text(f"{type(exc).__name__}: {exc}")
            print(f"video FAILED: {type(exc).__name__}: {exc}", flush=True)
    if execution_hook is not None:
        execution_hook.close()
        execution_hook.backend.close()


if __name__ == "__main__":
    main()
