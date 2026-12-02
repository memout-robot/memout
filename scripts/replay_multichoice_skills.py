"""Zero-API, explicitly NONFORMAL motion check of frozen multi-choice commands."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT/'scripts'))


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', required=True)
    ap.add_argument('--episode', type=int, required=True)
    ap.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    ap.add_argument('--diagnostic-replay', action='store_true')
    ap.add_argument('--commands-from', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-steps', type=int, default=1300)
    args = ap.parse_args(argv)
    if args.split == 'test' and not args.diagnostic_replay:
        ap.error('Test scenes require --diagnostic-replay; this is never formal evaluation')
    return args


def diagnostic_outcome(info):
    outcome = {'success': bool(info.get('success', False)), 'fail': bool(info.get('fail', False)),
               'status': info.get('status', 'ongoing')}
    if info.get('error_message'):
        outcome['error'] = str(info['error_message'])
    return outcome


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = Path(args.commands_from).resolve()
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    commands = [row.get('command', row) for row in rows]
    if not commands or any(not isinstance(c, dict) or 'choice' not in c for c in commands):
        raise ValueError('Replay requires frozen choice/point commands')
    def write(name, value):
        (out/name).write_text(json.dumps(value, indent=2, default=lambda x: np.asarray(x).tolist()))
    files = [ROOT/'scripts/run_multichoice_episode.py', Path(__file__)]
    files += sorted((ROOT/'src/robomem/adapters').glob('robomme_skill*.py'))
    files += sorted((ROOT/'src/robomem/code_controller').glob('*.py'))
    write('manifest.json', {'stage': 'diagnostic_replay_not_model_evaluation',
        'source_commands': str(source), 'source_commands_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'commands': commands, 'model_calls': 0, 'cost_usd': 0,
        'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        'grounding': 'original_simulator_geometry_retained; NOT end-to-end oracle-free'})
    summary = {**vars(args), 'stage': 'diagnostic_replay', 'formal': False,
               'model_calls': 0, 'cost_usd': 0., 'success': False, 'status': 'setup_error'}
    env = hook = None
    demo = []
    started = time.monotonic()
    try:
        import cv2
        import robomme.robomme_env  # noqa: F401
        from robomme.env_record_wrapper import BenchmarkEnvBuilder
        from robomem.adapters.robomme_skill_executor import install_skill_executor
        from robomem.code_controller.contract import public_observation
        from robomem.perception.contact_sheet import render_contact_sheet
        builder = BenchmarkEnvBuilder(args.task, dataset=args.split, action_space='multi_choice',
                                       max_steps=args.max_steps)
        env = builder.make_env_for_episode(args.episode, include_front_depth=True,
            include_wrist_depth=True, include_front_camera_extrinsic=True,
            include_wrist_camera_extrinsic=True, include_front_camera_intrinsic=True,
            include_wrist_camera_intrinsic=True)
        obs, info = env.reset()
        demo = list(obs.get('front_rgb_list', []))
        if len(demo) > 1:
            cv2.imwrite(str(out/'demo_sheet.png'), cv2.cvtColor(render_contact_sheet(demo), cv2.COLOR_RGB2BGR))
        initial = public_observation(obs, info, 0)
        np.savez_compressed(out/'initial_observation.npz', **initial)
        cv2.imwrite(str(out/'initial.png'), cv2.cvtColor(initial['front_rgb'], cv2.COLOR_RGB2BGR))
        hook = install_skill_executor(env, obs, info, out, max_steps=args.max_steps)
        write('initial_options.json', info['available_multi_choices'])
        for index, command in enumerate(commands):
            print(index, command, flush=True)
            obs, reward, terminated, truncated, info = env.step(command)
            summary.update(**diagnostic_outcome(info), commands_executed=index+1)
            print(summary['status'], summary['success'], flush=True)
            if terminated or truncated or summary['success'] or summary['fail'] or summary['status'] == 'error':
                break
        final = hook.backend.observe()
        np.savez_compressed(out/'final_observation.npz', **final)
        cv2.imwrite(str(out/'final.png'), cv2.cvtColor(final['front_rgb'], cv2.COLOR_RGB2BGR))
    except BaseException as exc:
        summary.update(status='diagnostic_error', error=f'{type(exc).__name__}: {exc}')
        import traceback
        (out/'error.txt').write_text(traceback.format_exc())
        print(summary['error'], flush=True)
    finally:
        if hook is not None:
            summary['steps'] = hook.backend.steps
            from run_multichoice_episode import render_episode
            try:
                summary['video'] = render_episode(out, demo, hook.backend.motion)
            except Exception as exc:
                summary['video_error'] = str(exc)
            hook.close()
            hook.backend.close()
        if env is not None:
            env.close()
        summary['wall_s'] = round(time.monotonic()-started, 3)
        write('summary.json', summary)
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
