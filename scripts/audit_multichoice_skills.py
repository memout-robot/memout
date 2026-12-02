"""Independently audit NONFORMAL motion controls; never rescore raw outcomes."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def trace_sanity(trace, initial_eef, expected_steps):
    executed = [r for r in trace if r.get('executed')]
    points = np.array([np.asarray(initial_eef)[:3], *[r['eef'][:3] for r in executed]], dtype=float)
    max_eef = float(np.max(np.linalg.norm(np.diff(points, axis=0), axis=1))) if len(points)>1 else 0.
    joint = [float(r.get('numerical_ik', {}).get('selected_delta', float('nan'))) for r in executed]
    max_joint = max(joint, default=float('inf'))
    checks = {
        'nonempty': bool(executed),
        'no_rejected_actuation': len(trace) == len(executed),
        'complete_steps': len(trace) == expected_steps and
                          [r['step'] for r in trace] == list(range(1, expected_steps+1)),
        'finite': np.isfinite(points).all() and np.isfinite(joint).all() and
                  all(np.isfinite(r['action']).all() and np.isfinite(r['eef']).all() for r in executed),
        'eef_continuity': max_eef <= .04,
        'joint_continuity': max_joint <= .25,
    }
    return {'pass': all(bool(x) for x in checks.values()),
            'checks': {k: bool(v) for k, v in checks.items()},
            'max_eef_step_m': max_eef, 'max_ik_delta_norm_rad': max_joint}


def audit_cohort(root):
    root = Path(root)
    manifest = json.loads((root/'manifest.json').read_text())
    progress = json.loads((root/'progress.json').read_text())
    expected = {(j['task'], j['episode']) for j in manifest['jobs']}
    actual = {(j['task'], j['episode']) for j in progress['results']}
    results = []
    operations, grid, route, manners = set(), set(), set(), set()
    public_keys = {'front_rgb','wrist_rgb','front_depth','wrist_depth','front_intrinsic',
                   'wrist_intrinsic','front_extrinsic','wrist_extrinsic','eef','joints','fingers','step'}
    for job in progress['results']:
        d = root/job['task']/f"test{job['episode']:03}"
        summary = json.loads((d/'summary.json').read_text())
        case = json.loads((d/'manifest.json').read_text())
        actions = [json.loads(x) for x in (d/'actions.jsonl').read_text().splitlines()]
        calls = [json.loads(x) for x in (d/'skill_actions.jsonl').read_text().splitlines()]
        with np.load(d/'initial_observation.npz', allow_pickle=False) as initial:
            physical = trace_sanity(actions, initial['eef'], summary['steps'])
            public_initial = set(initial.files) <= public_keys
        with np.load(d/'final_observation.npz', allow_pickle=False) as final:
            public_final = set(final.files) <= public_keys and int(final['step']) == summary['steps']
        capture = cv2.VideoCapture(str(d/'episode.mp4'))
        frames, fps = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.get(cv2.CAP_PROP_FPS)
        capture.release()
        checks = {
            'native_success': summary['success'] is True,
            'explicit_nonformal': summary['stage'] == 'diagnostic_replay' and summary['formal'] is False,
            'zero_api': summary['model_calls'] == 0 and summary['cost_usd'] == 0,
            'physical_sanity': physical['pass'],
            'source_frozen': all(manifest['source_sha256'].get(k) == h for k,h in case['source_sha256'].items()),
            'public_snapshots_only': public_initial and public_final,
            'dispatch_complete': bool(calls) and calls[-1]['end_step'] == summary['steps'] and
                                 all(c['oracle_solve_called'] is False and 'error' not in c for c in calls),
            'command_choices_preserved': [c['choice'] for c in calls] ==
                                        [c['choice'] for c in case['commands'][:len(calls)]],
            'continuous_video': frames >= summary['steps'] and abs(fps-20) < .01,
            'images_exist': (d/'initial.png').exists() and (d/'final.png').exists(),
        }
        original = Path(case['source_commands'])
        checks['original_commands_unchanged'] = (original.exists() and
            hashlib.sha256(original.read_bytes()).hexdigest() == case['source_commands_sha256'])
        for c in calls:
            operations.add(c['operation'])
            if job['task'] == 'PatternLock': grid.add(c['choice'])
            if job['task'] == 'RouteStick': route.add(c['choice'])
            if job['task'] == 'MoveCube': manners.add(c['choice'])
        results.append({'task': job['task'], 'episode': job['episode'], 'kind': job['kind'],
                        'pass': all(checks.values()), 'checks': checks, 'physical': physical,
                        'steps': summary['steps'], 'video_frames': frames})
    drift = [f for f,h in manifest['source_sha256'].items()
             if not (ROOT/f).exists() or hashlib.sha256((ROOT/f).read_bytes()).hexdigest() != h]
    counts = dict(Counter(r['task'] for r in results))
    report = {
        'audited_at': datetime.now(timezone.utc).isoformat(),
        'audit_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'stage': 'developer_control_acceptance_NOT_model_success_rate',
        'expected': len(expected), 'completed': len(results), 'coverage_exact': expected == actual,
        'evidence_passes': sum(r['pass'] for r in results), 'source_drift': drift,
        'model_calls': 0, 'cost_usd': 0, 'task_counts': counts,
        'physics_steps': sum(r['steps'] for r in results),
        'video_frames': sum(r['video_frames'] for r in results),
        'max_eef_step_m': max((r['physical']['max_eef_step_m'] for r in results), default=0),
        'max_ik_delta_norm_rad': max((r['physical']['max_ik_delta_norm_rad'] for r in results), default=0),
        'numeric_operations': sorted(operations), 'pattern_direction_labels': sorted(grid),
        'route_action_labels': sorted(route), 'movecube_action_labels': sorted(manners),
        'results': results,
    }
    report['audit_pass'] = (progress['state'] == 'complete' and report['coverage_exact'] and
        len(results) == len(expected) and all(r['pass'] for r in results) and not drift and
        len(counts) == 16 and min(counts.values()) >= 2 and len(operations) == 15 and
        grid == set('abcdefgh') and route == set('abcd') and manners == set('abcde'))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--out')
    args = parser.parse_args()
    report = audit_cohort(args.root)
    destination = Path(args.out) if args.out else Path(args.root)/'audit.json'
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != 'results'}, indent=2))
    raise SystemExit(0 if report['audit_pass'] else 1)


if __name__ == '__main__':
    main()
