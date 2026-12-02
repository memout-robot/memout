"""Portable sweep contracts: no hidden calls, destructive resumes, or defaults."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'scripts/run_robomme_sweep.py'


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch):
    for key in ['ROBOMEM_BASE_URL', 'ROBOMEM_PROVIDER', 'ROBOMEM_KEY_ENV']:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('OPEN_ROUTER_KEY', 'offline-test-placeholder')


def module():
    assert SCRIPT.exists(), 'portable RoboMME sweep is missing'
    spec = importlib.util.spec_from_file_location('release_sweep', SCRIPT)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def plan(tmp_path, *extra):
    return module().build_plan(['--out-root', str(tmp_path / 'run'),
                               '--tasks', 'VideoUnmask', '--num-episodes', '1',
                               '--control-history', 'none', '--formal', *extra])


def install_fake_episode(plan, tmp_path):
    fake = tmp_path / 'episode.py'
    fake.write_text('''import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out');a=p.parse_args()
out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
(out/'summary.json').write_text(json.dumps({'success':False,'fail':True,'status':'fail','cost_usd':0}))
''')
    for cell in plan['cells']:
        cell['command'] = [sys.executable, str(fake), '--out', cell['out']]


def test_heldout_dry_run_needs_no_credentials_simulator_or_output_directory(tmp_path):
    module()
    out = tmp_path / 'absent'
    env = {k:v for k,v in os.environ.items() if 'KEY' not in k and k != 'ROBOMEM_SECRETS'}
    process = subprocess.run([sys.executable, str(SCRIPT), '--out-root', str(out),
        '--episode-start', '10', '--num-episodes', '10', '--dry-run'],
        env=env, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert len(result['cells']) == 320
    assert result['protocol']['episodes'] == list(range(10, 20))
    assert len(result['protocol']['tasks']) == 16
    assert not out.exists()
    for cell in result['cells']:
        command = cell['command']
        assert command[command.index('--executor') + 1] == 'verified-skills'
        assert command[command.index('--max-decisions') + 1] == '30'
        assert command[command.index('--max-tokens') + 1] == '3000'
        assert command[command.index('--task-notes-file') + 1].endswith('repaired_prompt_notes_20261012.json')


def test_opus_reasoning_and_single_condition_are_forwarded_explicitly(tmp_path):
    p = plan(tmp_path, '--model', 'anthropic/claude-opus-5.5', '--reasoning')
    assert len(p['cells']) == 1
    assert '--reasoning' in p['cells'][0]['command']
    assert '--formal' in p['cells'][0]['command']
    assert p['protocol']['reasoning_enabled'] is True


@pytest.mark.parametrize('extra', [
    ['--episode-start', '-1'], ['--num-episodes', '0'], ['--tasks', 'Unknown'],
    ['--tasks', 'VideoUnmask,VideoUnmask'], ['--cell-timeout', '0'],
])
def test_invalid_plans_are_rejected_before_writes(tmp_path, extra):
    with pytest.raises(SystemExit):
        plan(tmp_path, *extra)
    assert not (tmp_path / 'run').exists()


def test_native_failure_is_preserved_on_resume_without_another_process(tmp_path):
    m = module(); p = plan(tmp_path); install_fake_episode(p, tmp_path)
    first = m.run_plan(p)
    assert first['completed'] == 1 and first['successes'] == 0
    summary = Path(p['cells'][0]['out']) / 'summary.json'
    original = summary.read_bytes()
    # A resumed call must not execute this now-invalid command.
    p['cells'][0]['command'] = ['/not/a/real/program']
    second = m.run_plan(p)
    assert second['completed'] == 1 and second['successes'] == 0
    assert summary.read_bytes() == original


def test_incomplete_attempt_is_retained_in_denominator_and_never_retried(tmp_path):
    m = module(); p = plan(tmp_path)
    case = Path(p['cells'][0]['out'])
    interrupted = tmp_path / 'interrupted.py'
    interrupted.write_text("print('interrupted prior attempt')\nraise SystemExit(7)\n")
    p['cells'][0]['command'] = [sys.executable, str(interrupted)]
    first = m.run_plan(p)
    assert first['cells'][0]['status'] == 'runner_process_error'
    log = case.with_suffix('.log')
    process = case.with_suffix('.process.json').read_bytes()
    p['cells'][0]['command'] = ['/not/a/real/program']
    result = m.run_plan(p)
    assert result['completed'] == 1 and result['successes'] == 0
    assert result['cells'][0]['status'] == 'runner_process_error'
    assert log.read_text() == 'interrupted prior attempt\n'
    assert case.with_suffix('.process.json').read_bytes() == process
    assert not (case / 'summary.json').exists()


def test_unmanaged_nonempty_output_root_is_refused_without_changing_any_files(tmp_path):
    m = module(); p = plan(tmp_path)
    root = Path(p['out_root']); root.mkdir()
    (root / 'summary.json').write_text('{"success":true,"legacy":true}')
    case = Path(p['cells'][0]['out']); case.mkdir(parents=True)
    (case / 'summary.json').write_text('{"success":true}')
    before = {str(path.relative_to(root)): path.read_bytes()
              for path in root.rglob('*') if path.is_file()}
    with pytest.raises(ValueError, match='unmanaged'):
        m.run_plan(p)
    after = {str(path.relative_to(root)): path.read_bytes()
             for path in root.rglob('*') if path.is_file()}
    assert after == before


def test_resume_rejects_changed_model_or_notes_before_execution(tmp_path):
    m = module(); p = plan(tmp_path); install_fake_episode(p, tmp_path)
    m.run_plan(p)
    changed = plan(tmp_path, '--model', 'different-model')
    with pytest.raises(ValueError, match='incompatible'):
        m.run_plan(changed)
    notes = tmp_path / 'notes.json'; notes.write_text('{"VideoUnmask":"changed guidance"}')
    changed = plan(tmp_path, '--task-notes-file', str(notes))
    with pytest.raises(ValueError, match='incompatible'):
        m.run_plan(changed)


def test_verified_execution_requires_formal_authorization_before_writes(tmp_path):
    module()
    out = tmp_path / 'run'
    result = subprocess.run([sys.executable, str(SCRIPT), '--out-root', str(out)],
                            capture_output=True, text=True)
    assert result.returncode != 0 and '--formal' in result.stderr
    assert not out.exists()


def test_resume_rejects_a_native_summary_from_a_different_model(tmp_path):
    m = module(); p = plan(tmp_path); install_fake_episode(p, tmp_path)
    m.run_plan(p)
    summary = Path(p['cells'][0]['out']) / 'summary.json'
    data = json.loads(summary.read_text()); data['model'] = 'wrong-model'
    summary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='identity'):
        m.run_plan(p)


@pytest.mark.parametrize('key,value', [
    ('ROBOMEM_BASE_URL', 'https://different.example.invalid/v1'),
    ('ROBOMEM_PROVIDER', 'abaka'),
])
def test_real_run_rejects_endpoint_overrides_before_writes(tmp_path, monkeypatch, key, value):
    m = module(); p = plan(tmp_path); install_fake_episode(p, tmp_path)
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match='routing'):
        m.run_plan(p)
    assert not Path(p['out_root']).exists()


def test_missing_exported_credential_fails_before_attempting_any_cell(tmp_path, monkeypatch):
    m = module(); p = plan(tmp_path); install_fake_episode(p, tmp_path)
    monkeypatch.delenv('OPEN_ROUTER_KEY')
    with pytest.raises(ValueError, match='OPEN_ROUTER_KEY'):
        m.run_plan(p)
    assert not Path(p['out_root']).exists()


def test_sweep_requires_a_named_provider_instead_of_auto(tmp_path):
    with pytest.raises(SystemExit):
        plan(tmp_path, '--provider', 'auto')
    assert not (tmp_path / 'run').exists()
