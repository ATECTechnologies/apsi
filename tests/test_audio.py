"""use audio: WAV files with markers and tags, 8/16/24-bit and float, resampling, the mixer's 3D gains and
reach - the same with apsi run and a native build."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tests", "audio")


def _want():
    with open(os.path.join(D, "basic.expected"), encoding="utf-8") as fh:
        return fh.read()


def test_basic_apsi_run(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", os.path.join(D, "basic.apsi")],
                       capture_output=True, text=True, encoding="utf-8", timeout=600, cwd=str(tmp_path), env=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout == _want()


def test_basic_native(tmp_path):
    from apsi.aot.build import build
    exe = build(os.path.join(D, "basic.apsi"), str(tmp_path / "basic"), perms=15)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert r.returncode == 0 and r.stdout == _want()
