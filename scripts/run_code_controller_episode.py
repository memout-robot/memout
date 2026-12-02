"""Generate and execute one frozen Astra controller; formal test requires --formal."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robomem.code_controller.contract import extract_code, public_observation
from robomem.code_controller.prompt import render_code_messages
from robomem.code_controller.skill_prompt import render_skill_messages
from robomem.code_controller.robomme_backend import RoboMMEBackend
from robomem.code_controller.sandbox import run_controller
from robomem.core.cache import DiskCache, cache_key
from robomem.core.model import build_model, provider
from robomem.core.runtime import load_env_file
from robomem.perception.contact_sheet import render_contact_sheet


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding="utf-8")


def bundle_local_program(path):
    """Freeze reusable public skills and a coding-agent rehearsal into one program."""
    return bundle_skill_program(Path(path).read_text())


def bundle_skill_program(program):
    """Expose only the frozen CPU skill module, not the harness or simulator."""
    skills = Path(__file__).resolve().parents[1] / "src/robomem/code_controller/skills.py"
    prelude = ("import sys as _sys, types as _types\n"
               "_skills = _types.ModuleType('public_skills')\n"
               "exec(compile(" + repr(skills.read_text()) +
               ", '<public_skills>', 'exec'), _skills.__dict__)\n"
               "_sys.modules['public_skills'] = _skills\n")
    return extract_code(prelude + extract_code(program))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True)
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--split", choices=("train", "val", "test"), default="val")
    ap.add_argument("--formal", action="store_true",
                    help="Authorized one-shot test; forbids feedback and replay")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/gpt-6-astra")
    ap.add_argument("--provider", default="auto")
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--max-steps", type=int,
                    help="Default: legacy 1300, verified skill-library 2000")
    ap.add_argument("--timeout", type=float,
                    help="Default: legacy 180s, verified skill-library 240s")
    ap.add_argument("--feedback-run", help="Prior development attempt; all inputs are retained")
    ap.add_argument("--replay-run", help="Replay frozen code after an infrastructure failure, without another API call")
    ap.add_argument("--diagnostic-replay", action="store_true",
                    help="Explicit test-scene regression replay, never a formal result or model call")
    ap.add_argument("--local-program", help="Coding-agent program, development only; never calls a model")
    ap.add_argument("--skill-library", action="store_true",
                    help="Use reusable public skills; test still requires explicit --formal")
    args = ap.parse_args(argv)
    if args.diagnostic_replay and (not args.replay_run or args.split!='test'
            or args.formal or args.feedback_run or args.local_program):
        ap.error("Diagnostic replay requires test and a frozen replay; forbids formal, feedback and local code")
    if args.local_program:
        if args.formal or args.split == "test" or args.feedback_run or args.replay_run:
            ap.error("Local programs are train/val development only; no feedback/replay")
        args.model = "local:codex-development"
        args.skill_library = True
    if args.max_steps is None:
        args.max_steps=2000 if args.skill_library else 1300
    if args.timeout is None:
        args.timeout=240 if args.skill_library else 180
    if args.formal:
        if args.split != "test" or args.feedback_run or args.replay_run:
            ap.error("Formal evaluation requires test and forbids feedback/replay")
    elif args.split == "test" and not args.diagnostic_replay:
        ap.error("Test split requires explicit --formal")
    args.stage = ("diagnostic_replay" if args.diagnostic_replay else
                  "formal" if args.formal else "development")
    return args


def main():
    args = parse_args()
    if not args.local_program and not args.replay_run:
        load_env_file()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = vars(args).copy()
    config.update(action_space="ee_pose", online_model_calls=0)
    write_json(out / "config.json", config)
    root = Path(__file__).resolve().parents[1]
    sources = list((root / "src/robomem/code_controller").glob("*.py")) + [Path(__file__)]
    write_json(out / "implementation.json", {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sources},
    })
    started = time.monotonic()
    summary = {**config, "success": False, "fail": False, "status": "setup_error"}
    env = backend = None
    demo = []
    try:
        import cv2 as cv
        import robomme.robomme_env  # noqa: F401
        from robomme.env_record_wrapper import BenchmarkEnvBuilder
        builder = BenchmarkEnvBuilder(args.task, dataset=args.split,
                                      action_space="ee_pose", max_steps=args.max_steps)
        summary["scene_seed"] = builder.resolve_episode(args.episode)[0]
        env = builder.make_env_for_episode(
            args.episode, include_front_depth=True, include_wrist_depth=True,
            include_front_camera_extrinsic=True, include_wrist_camera_extrinsic=True,
            include_front_camera_intrinsic=True, include_wrist_camera_intrinsic=True)
        obs, info = env.reset()
        goals = info.get("task_goal", [])
        goals = goals if isinstance(goals, list) else [goals]
        goals = [str(x) for x in goals if x]
        public = public_observation(obs, info, 0)
        np.savez_compressed(out / "initial_observation.npz", **public)
        cv.imwrite(str(out / "initial.png"), cv.cvtColor(public["front_rgb"], cv.COLOR_RGB2BGR))
        demo = list(obs.get("front_rgb_list", []))
        sheet = render_contact_sheet(demo) if len(demo) > 1 else None
        if sheet is not None:
            cv.imwrite(str(out / "demo_sheet.png"), cv.cvtColor(sheet, cv.COLOR_RGB2BGR))
        memory = {"goal_variants": np.asarray(goals)}
        if sheet is not None:
            memory["demonstration_sheet"] = sheet
        feedback = None
        feedback_image = None
        if args.feedback_run:
            previous = Path(args.feedback_run)
            previous_summary = json.loads((previous / "summary.json").read_text())
            if previous_summary.get("stage") != "development" or previous_summary.get("split") == "test":
                raise ValueError("Only development artifacts may supply feedback")
            feedback = json.dumps({
                "summary": previous_summary,
                "previous_code": (previous / "controller.py").read_text(),
                "last_robot_calls": (previous / "execution/rpc.jsonl").read_text().splitlines()[-10:],
            })
            if (previous / "final.png").exists():
                feedback_image = cv.cvtColor(cv.imread(str(previous / "final.png")), cv.COLOR_BGR2RGB)
        if args.skill_library:
            messages = render_skill_messages(args.task, goals, public, sheet, feedback, feedback_image,
                                             max_steps=args.max_steps,timeout_s=args.timeout)
        else:
            messages = render_code_messages(goals, public, sheet, feedback, feedback_image,
                                            max_steps=args.max_steps,timeout_s=args.timeout)
        write_json(out / "model_input.json", messages)
        generation_start = time.monotonic()
        if args.local_program:
            source = bundle_local_program(args.local_program)
            summary.update(model_calls=0, tokens_in=0, tokens_out=0, cost_usd=0,
                           generation_s=0, source_origin="coding-agent-development",
                           source_program=str(Path(args.local_program).resolve()))
        elif args.replay_run:
            previous = Path(args.replay_run)
            prior = json.loads((previous / "config.json").read_text())
            if any(prior.get(key) != config.get(key) for key in ("task", "split", "episode", "model")):
                raise ValueError("Infrastructure replay must use the same task, split, episode and model")
            source = extract_code((previous / "controller.py").read_text())
            summary.update(model_calls=0, tokens_in=0, tokens_out=0, cost_usd=0,
                           generation_s=0, source_generation_run=str(previous.resolve()))
        else:
            settings = provider(args.provider)
            model = build_model("api", model=args.model, max_tokens=args.max_tokens,
                                timeout_s=240, **settings)
            cache = DiskCache(out / "model_cache")
            key = cache_key(model=args.model, messages=messages, max_tokens=args.max_tokens)
            response = cache.get(key)
            cache_hit = response is not None
            if response is None:
                response = model.generate(messages)
                cache.put(key, response)
            summary.update(model_calls=0 if cache_hit else 1, cache_hit=cache_hit,
                           tokens_in=response.tokens_in, tokens_out=response.tokens_out,
                           cost_usd=response.cost_usd, generation_s=time.monotonic()-generation_start)
            write_json(out / "model_response.json", asdict(response))
            (out / "model_response.txt").write_text(response.text)
            source = extract_code(response.text)
            if args.skill_library:
                source = bundle_skill_program(source)
        (out / "controller.py").write_text(source)
        summary["controller_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        print(f"FROZEN task={args.task} split={args.split} episode={args.episode} "
              f"code={summary['controller_sha256'][:12]} tokens={summary['tokens_in']}+{summary['tokens_out']}",
              flush=True)
        backend = RoboMMEBackend(env, obs, info, out, args.max_steps, args.timeout,
                                continuous_ik=args.skill_library)
        result = run_controller(source, memory, backend.dispatch, out / "execution", args.timeout)
        summary.update(result)
        summary.update(steps=backend.steps, success=backend.info.get("status") == "success",
                       fail=backend.info.get("status") == "fail",
                       evaluator_status=backend.info.get("status", "unknown"))
        public_final = backend.observe()
        np.savez_compressed(out / "final_observation.npz", **public_final)
        cv.imwrite(str(out / "final.png"), cv.cvtColor(public_final["front_rgb"], cv.COLOR_RGB2BGR))
    except Exception as exc:
        import traceback
        summary.update(status="runner_error", error=f"{type(exc).__name__}: {exc}")
        (out / "runner_error.log").write_text(traceback.format_exc())
    finally:
        if backend is not None:
            backend.close()
        if env is not None:
            env.close()
        if backend is not None and backend.motion:
            try:
                from run_multichoice_episode import render_episode
                summary["video"] = render_episode(out, demo, backend.motion)
            except Exception as exc:
                summary["video_error"] = f"{type(exc).__name__}: {exc}"
        summary["wall_s"] = round(time.monotonic()-started, 3)
        write_json(out / "summary.json", summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
