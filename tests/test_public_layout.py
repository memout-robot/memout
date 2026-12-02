"""Relocated tools must work from a source checkout without paid calls."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / 'scripts/legacy'


@pytest.mark.parametrize('name', [
    'run_skill_acceptance.py', 'audit_skill_acceptance.py',
    'run_code_controller_episode.py', 'run_code_controller_sweep.py',
    'replay_multichoice_skills.py', 'audit_multichoice_skills.py',
    'run_robomme_sweep.py', 'run_multichoice_episode.py',
    'run_rmbench_eval.py', 'run_rmbench_sweep.py', 'run_rmbench_offline_probe.py',
    'check_rmbench_env.py', 'install_rmbench_integration.py',
    'build_task_pack.py', 'check_api.py',
])
def test_current_cli_help_in_fresh_process_does_not_depend_on_legacy_imports(tmp_path, name):
    env = {k: v for k, v in os.environ.items() if 'KEY' not in k and k != 'PYTHONPATH'}
    env['ROBOMEM_SECRETS'] = str(tmp_path / 'absent')
    result = subprocess.run([sys.executable, str(ROOT / 'scripts' / name), '--help'],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('name', [
    'lift.py', 'probe_decision.py', 'swingx_session.py', 'run_model_episode.py',
    'run_swingx_policy.py', 'run_control_history_ablation.py',
    'run_full_control_history_ablation.py', 'summarize_control_history_ablation.py',
])
def test_legacy_cli_help_from_outside_the_checkout_needs_no_simulator_or_key(tmp_path, name):
    env = {k: v for k, v in os.environ.items() if 'KEY' not in k and k != 'PYTHONPATH'}
    env['ROBOMEM_SECRETS'] = str(tmp_path / 'absent')
    result = subprocess.run([sys.executable, str(LEGACY / name), '--help'],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('name', ['run_control_history_ablation.py',
                                 'run_full_control_history_ablation.py'])
def test_relocated_legacy_sweep_dispatches_the_root_episode_runner(tmp_path, name):
    # Run the real orchestration in a miniature source checkout. Its native
    # episode replacement records invocations and cannot contact a model/sim.
    checkout = tmp_path / 'checkout'
    folder = checkout / 'scripts/legacy'; folder.mkdir(parents=True)
    shutil.copyfile(LEGACY / name, folder / name)
    shutil.copyfile(ROOT / 'scripts/_robomme_tasks.py', checkout / 'scripts/_robomme_tasks.py')
    (checkout / 'scripts/run_multichoice_episode.py').write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--task')
p.add_argument('--control-history');p.add_argument('--episode',type=int)
a,unused=p.parse_known_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
(out/'summary.json').write_text(json.dumps(dict(task=a.task,episode=a.episode,
    control_history=a.control_history,status='fail',success=False,fail=True,
    model='offline',decisions=1,cost_usd=0)))
''')
    out = tmp_path / 'output'
    args = [sys.executable, str(folder / name), '--out-root', str(out)]
    if name.startswith('run_full'):
        args.extend(['--num-episodes', '1'])
    result = subprocess.run(args, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    episodes = [json.loads(path.read_text()) for path in out.rglob('summary.json')
                if path.parent != out]
    assert len(episodes) == 32
    assert all(row['status'] == 'fail' for row in episodes)
    assert {row['control_history'] for row in episodes} == {'none', 'contact-sheet'}


def test_public_sweep_does_not_import_legacy_code_and_hashes_shared_task_metadata(tmp_path):
    script = ROOT / 'scripts/run_robomme_sweep.py'
    code = '''import importlib.util,json,sys
spec=importlib.util.spec_from_file_location('release',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=m.build_plan(['--out-root',sys.argv[2],'--dry-run'])
assert 'run_control_history_ablation' not in sys.modules
assert 'scripts/_robomme_tasks.py' in p['source_sha256']
assert 'scripts/make_episode_video.py' in p['source_sha256']
assert p['protocol']['tasks']==['VideoUnmask','VideoUnmaskSwap','VideoRepick',
    'VideoPlaceButton','VideoPlaceOrder','BinFill','PickXtimes','MoveCube',
    'SwingXtimes','ButtonUnmask','ButtonUnmaskSwap','PickHighlight','InsertPeg',
    'RouteStick','PatternLock','StopCube']
print(len(p['cells']))
'''
    result = subprocess.run([sys.executable, '-c', code, str(script), str(tmp_path / 'run')],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == '320'
    assert not (tmp_path / 'run').exists()


def test_generated_code_sweep_includes_video_helper_in_its_frozen_sources(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location('code_sweep_sources',
                                                ROOT / 'scripts/run_code_controller_sweep.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    sources = []
    monkeypatch.setattr(module, 'run_sweep', lambda out, protocol, command, files: sources.extend(files))
    monkeypatch.setattr(sys, 'argv', ['sweep', '--out', str(tmp_path / 'absent'),
                                    '--tasks', 'MoveCube', '--episodes', '1'])
    module.main()
    assert ROOT / 'scripts/make_episode_video.py' in sources
    assert not (tmp_path / 'absent').exists()


def test_relocated_model_pilot_renders_a_decodable_video_outside_checkout_cwd(tmp_path):
    import cv2
    import numpy as np

    out = tmp_path / 'episode'; out.mkdir()
    (out / 'trace.jsonl').write_text('{"i":0}\n{"i":1}\n')
    for index in range(2):
        folder = out / f'step_{index:03d}'; folder.mkdir()
        image = np.full((32, 32, 3), 60 + index * 100, dtype=np.uint8)
        assert cv2.imwrite(str(folder / 'base.png'), image)
        assert cv2.imwrite(str(folder / 'wrist.png'), image)
    code = '''import importlib.util,sys
from pathlib import Path
spec=importlib.util.spec_from_file_location('pilot',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
print(m.render_video(Path(sys.argv[2]),crf=35))
'''
    result = subprocess.run([sys.executable, '-c', code,
                            str(LEGACY / 'run_model_episode.py'), str(out)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not (out / 'video_error.txt').exists(), result.stdout
    capture = cv2.VideoCapture(str(out / 'episode.mp4'))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 36
        assert capture.read()[0]
    finally:
        capture.release()
