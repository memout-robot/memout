"""Portable paired evaluation using the unchanged multi-choice episode runner.

Dry runs require no simulator or credentials. Real runs preserve every attempt,
never automatically retry an episode, and require explicit test authorization.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from _robomme_tasks import TASKS


def read_json(path):
    try:
        value = json.loads(Path(path).read_text())
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_plan(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-root', required=True, type=Path)
    parser.add_argument('--tasks', default=','.join(TASKS))
    parser.add_argument('--episode-start', type=int, default=0)
    parser.add_argument('--num-episodes', type=int, default=10)
    parser.add_argument('--control-history', choices=['both', 'none', 'contact-sheet'], default='both')
    parser.add_argument('--model', default='openai/gpt-6-astra')
    parser.add_argument('--provider', choices=['openrouter', 'abaka'], default='openrouter')
    parser.add_argument('--reasoning', action='store_true')
    parser.add_argument('--executor', choices=['verified-skills', 'oracle'], default='verified-skills')
    parser.add_argument('--task-notes-file', type=Path,
                        default=ROOT / 'configs/robomme/repaired_prompt_notes_20261012.json')
    parser.add_argument('--max-tokens', type=int, default=3000)
    parser.add_argument('--max-decisions', type=int, default=30)
    parser.add_argument('--cell-timeout', type=int, default=3600)
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    tasks = [task.strip() for task in args.tasks.split(',')]
    if not tasks or len(set(tasks)) != len(tasks) or any(t not in TASKS for t in tasks):
        parser.error('--tasks must contain unique official RoboMME task names')
    if args.episode_start < 0 or min(args.num_episodes, args.max_tokens,
                                     args.max_decisions, args.cell_timeout) < 1:
        parser.error('episode start must be nonnegative and counts/budgets positive')
    if not args.dry_run and args.executor == 'verified-skills' and not args.formal:
        parser.error('verified-skills test execution requires --formal; use --dry-run to inspect')
    notes = read_json(args.task_notes_file)
    if notes is None or any(not isinstance(k, str) or (v is not None and not isinstance(v, str))
                            for k, v in notes.items()):
        parser.error('--task-notes-file must be a JSON task-to-text/null mapping')
    modes = ['contact-sheet', 'none'] if args.control_history == 'both' else [args.control_history]
    episodes = list(range(args.episode_start, args.episode_start + args.num_episodes))
    out = args.out_root.resolve()
    protocol = dict(model=args.model, provider=args.provider, reasoning_enabled=args.reasoning,
        executor=args.executor, tasks=tasks, episodes=episodes, modes=modes,
        max_tokens=args.max_tokens, max_decisions=args.max_decisions, max_steps=1300,
        cell_timeout_s=args.cell_timeout, task_notes_sha256=sha(args.task_notes_file),
        automatic_episode_retries=False)
    cells = []
    for task in tasks:
        for episode in episodes:
            for mode in modes:
                case = out / task / f'test{episode:03d}' / mode
                command = [sys.executable, '-u', str(ROOT / 'scripts/run_multichoice_episode.py'),
                    '--task', task, '--episode', str(episode), '--out', str(case),
                    '--model', args.model, '--provider', args.provider,
                    '--control-history', mode, '--executor', args.executor,
                    '--task-notes-file', str(args.task_notes_file.resolve()),
                    '--max-tokens', str(args.max_tokens), '--max-decisions', str(args.max_decisions)]
                if args.reasoning:
                    command.append('--reasoning')
                if args.formal:
                    command.append('--formal')
                cells.append(dict(task=task, episode=episode, control_history=mode,
                                  out=str(case), command=command))
    sources = sorted((ROOT / 'src/robomem').rglob('*.py')) + [
        ROOT / 'scripts/run_multichoice_episode.py', ROOT / 'scripts/_robomme_tasks.py',
        ROOT / 'scripts/make_episode_video.py',
        Path(__file__).resolve()]
    return dict(out_root=str(out), protocol=protocol, cells=cells, dry_run=args.dry_run,
                notes_file=str(args.task_notes_file.resolve()),
                source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources})


def check_connection(plan):
    # Use the native resolver, but forbid silently overriding the frozen route.
    # Only real execution reads credential presence; dry runs remain key-free.
    sys.path.insert(0, str(ROOT / 'src'))
    from robomem.core.model import PROVIDERS, provider

    selected = plan['protocol']['provider']
    settings = provider(selected)
    if settings['base_url'].rstrip('/') != PROVIDERS[selected]['base_url'].rstrip('/'):
        raise ValueError('Environment routing overrides the planned provider; '
                         'unset ROBOMEM_BASE_URL/ROBOMEM_PROVIDER or choose that provider')
    if not os.environ.get(settings['key_env']):
        raise ValueError(f"Export ${settings['key_env']} before real execution; "
                         'see docs/REPRODUCING.md for loading the credential file')


def run_plan(plan):
    check_connection(plan)
    root = Path(plan['out_root'])
    if root.exists() and any(root.iterdir()) and not (root / 'manifest.json').is_file():
        raise ValueError('Refusing unmanaged nonempty output root; choose a new --out-root')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.sweep.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {k: plan[k] for k in ['protocol', 'source_sha256']}
        existing = read_json(root / 'manifest.json')
        if (root / 'manifest.json').exists() and existing != manifest:
            raise ValueError('Refusing incompatible experiment resume; choose a new --out-root')
        if existing is None:
            write_json(root / 'manifest.json', manifest)
        rows = []
        for cell in plan['cells']:
            check_connection(plan)
            drift = [p for p, digest in plan['source_sha256'].items() if sha(ROOT / p) != digest]
            if drift or sha(plan['notes_file']) != plan['protocol']['task_notes_sha256']:
                raise RuntimeError('Frozen method or task notes changed during evaluation')
            case = Path(cell['out'])
            summary_path = case / 'summary.json'
            log_path, attempt_path = case.with_suffix('.log'), case.with_suffix('.attempt.json')
            process_path = case.with_suffix('.process.json')
            summary = read_json(summary_path)
            attempted = case.exists() or log_path.exists() or attempt_path.exists() or process_path.exists()
            if not attempted:
                case.parent.mkdir(parents=True, exist_ok=True)
                write_json(attempt_path, dict(command=cell['command'],
                    started_at=datetime.now(timezone.utc).isoformat()))
                started = time.monotonic()
                print('RUN', cell['task'], cell['episode'], cell['control_history'], flush=True)
                try:
                    with log_path.open('x') as log:
                        process = subprocess.run(cell['command'], cwd=ROOT, stdout=log,
                            stderr=subprocess.STDOUT, timeout=plan['protocol']['cell_timeout_s'])
                    result = dict(returncode=process.returncode)
                except subprocess.TimeoutExpired:
                    result = dict(returncode=124, error='episode process timeout')
                except OSError as exc:
                    result = dict(returncode=None, error=f'{type(exc).__name__}: {exc}')
                result['wall_s'] = time.monotonic() - started
                write_json(process_path, result)
                summary = read_json(summary_path)
            identity = {k: cell[k] for k in ['task', 'episode', 'control_history']}
            if summary is not None:
                expected = dict(identity, **{k: plan['protocol'][k] for k in
                    ['model', 'executor', 'reasoning_enabled']},
                    task_notes_sha256=plan['protocol']['task_notes_sha256'])
                if any(k in summary and summary[k] != v for k, v in expected.items()):
                    raise ValueError('Episode summary identity does not match its planned cell')
                row = dict(summary, **identity)
            else:
                row = dict(identity, status='runner_process_error', success=False,
                           cost_usd=0, cost_scope='Missing native summary; charges may be unrecorded')
            row['process'] = read_json(process_path)
            rows.append(row)
            result = dict(total=len(plan['cells']), completed=len(rows),
                successes=sum(bool(r.get('success')) for r in rows),
                cost_usd=sum(float(r.get('cost_usd') or 0) for r in rows), cells=rows,
                state='complete' if len(rows) == len(plan['cells']) else 'running')
            write_json(root / 'summary.json', result)
        return result


if __name__ == '__main__':
    plan = build_plan()
    if plan['dry_run']:
        print(json.dumps(plan, indent=2))
    else:
        print(json.dumps(run_plan(plan), indent=2))
