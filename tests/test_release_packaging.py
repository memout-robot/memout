"""Offline test discovery must not import archived experiment artifacts."""
from pathlib import Path
import subprocess
import sys


def test_default_pytest_discovery_excludes_raw_runs(tmp_path):
    root = Path(__file__).resolve().parents[1]
    (tmp_path / 'pyproject.toml').write_bytes((root / 'pyproject.toml').read_bytes())
    (tmp_path / 'tests').mkdir()
    (tmp_path / 'tests/test_unit.py').write_text('def test_ok():\n    pass\n')
    (tmp_path / 'runs').mkdir()
    (tmp_path / 'runs/test_artifact.py').write_text("raise RuntimeError('do not import raw runs')\n")
    process = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q'],
                             cwd=tmp_path, capture_output=True, text=True)
    assert process.returncode == 0, process.stdout + process.stderr
    assert '1 test collected' in process.stdout
