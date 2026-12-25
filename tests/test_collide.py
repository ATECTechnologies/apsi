"""use collide: fitted hit boxes, contacts, rays, sweeps, sliding - the same with apsi run and a native build, and
the trees against testing every pair and every body."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "tests", "collide")


def _run(path):
    return subprocess.run([sys.executable, "-m", "apsi", "run", "--python", path], capture_output=True, text=True,
                          encoding="utf-8", timeout=600, cwd=ROOT)


def test_basic_apsi_run():
    with open(os.path.join(D, "basic.expected"), encoding="utf-8") as fh:
        want = fh.read()
    r = _run(os.path.join(D, "basic.apsi"))
    assert r.returncode == 0, r.stderr
    assert r.stdout == want


def test_basic_native(tmp_path):
    from apsi.aot.build import build
    with open(os.path.join(D, "basic.expected"), encoding="utf-8") as fh:
        want = fh.read()
    exe = build(os.path.join(D, "basic.apsi"), str(tmp_path / "basic"), perms=15)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout == want


def test_against_brute_force():
    r = _run(os.path.join(D, "brute.apsi"))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("200 rays: 0 wrong"), r.stdout
