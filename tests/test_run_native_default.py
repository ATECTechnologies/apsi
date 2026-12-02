"""`apsi run --aot` (or APSI_RUN=aot) uses Apsi's own runtime: the program is compiled to machine code once (cached), its output is
what the Python host prints, arguments reach it, a change rebuilds it, and a program that needs Python itself
(pyimport) runs on the host without an error."""
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cc():
    try:
        from apsi.aot.build import find_cc
        return find_cc()
    except Exception:                                          # noqa: BLE001
        return None


pytestmark = pytest.mark.skipif(not _cc(), reason="no C compiler")


def run(d, *args, mode=None):
    env = dict(os.environ, PYTHONPATH=ROOT, HOME=d, USERPROFILE=d, APSI_NATIVE_QUIET="1")
    env.pop("APSI_RUN", None)
    if mode:
        env["APSI_RUN"] = mode
    return subprocess.run([sys.executable, "-m", "apsi", "run", *args], capture_output=True, text=True, cwd=d,
                          env=env, timeout=600)


def test_aot_is_native_and_cached():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "app.apsi")
        open(p, "w").write('let a = args()\nprint("hi", a)\nlet g = 9.81[m/s^2]\nprint(0.5 * g * (2.5[s]) ** 2)\n')
        r1 = run(d, p, "x", "y", mode="aot")
        assert r1.returncode == 0, r1.stderr
        host = run(d, p, "x", "y", mode="python")
        assert r1.stdout == host.stdout == 'hi ["x", "y"]\n30.65625 m\n'
        aot = os.path.join(d, ".apsi", "cache", "compiled", "aot")
        assert os.path.isdir(aot) and os.listdir(aot), "the native program is cached"
        open(p, "a").write('print("changed")\n')
        r2 = run(d, p, mode="aot")
        assert r2.stdout.endswith("changed\n"), r2.stdout
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_python_libraries_fall_back_to_the_host():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "py.apsi")
        open(p, "w").write('let m = pyimport("math")\nprint(m.sqrt(4.0))\n')
        r = run(d, p, "--allow-python", mode="aot")
        assert r.returncode == 0 and r.stdout.strip() == "2.0", (r.stdout, r.stderr)
    finally:
        shutil.rmtree(d, ignore_errors=True)
