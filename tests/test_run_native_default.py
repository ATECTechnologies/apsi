"""`apsi run` uses Apsi's own runtime by default (and `--aot` / APSI_RUN=aot waits for its build): the program is
compiled to machine code once (cached), its output is what the Python host prints, arguments reach it, a change
rebuilds it, and a program that needs Python itself (pyimport) runs on the host without an error. A first run whose
build takes longer than APSI_BUILD_WAIT runs on the host while the build goes on. Apsi Guard and --timeout apply on
both engines."""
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


def run(d, *args, mode=None, **extra):
    env = dict(os.environ, PYTHONPATH=ROOT, HOME=d, USERPROFILE=d, APSI_NATIVE_QUIET="1", **extra)
    env.pop("APSI_RUN", None)
    env.pop("APSI_CACHE", None)
    env.pop("APSI_HOME", None)             # (the cache goes under HOME, as on a fresh machine)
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


def _aot_dirs(d):
    aot = os.path.join(d, ".apsi", "cache", "compiled", "aot")
    return [os.path.join(aot, x) for x in os.listdir(aot)] if os.path.isdir(aot) else []


def _wait_for_program(d, seconds=600):
    import time
    end = time.time() + seconds
    while time.time() < end:
        if any(os.path.exists(os.path.join(x, "program" + (".exe" if os.name == "nt" else ""))) and
               not os.path.exists(os.path.join(x, "building")) for x in _aot_dirs(d)):
            return True
        time.sleep(0.2)
    return False


def test_default_is_the_own_runtime():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "app.apsi")
        open(p, "w").write('let a = args()\nprint("hi", a)\n')
        r = run(d, p, "x", APSI_BUILD_WAIT="600")              # waits for the build: the program runs natively
        assert r.returncode == 0 and r.stdout == 'hi ["x"]\n', (r.stdout, r.stderr)
        assert _wait_for_program(d), "no native program was built"
        open(p, "a").write('print(1 / 0)\n')                  # an error: the same report as the host
        r = run(d, "app.apsi", APSI_BUILD_WAIT="600")
        host = run(d, "app.apsi", mode="python")
        assert (r.returncode, r.stdout, r.stderr) == (host.returncode, host.stdout, host.stderr)
        assert "app.apsi:3:9: ZeroDivisionError: division by zero" in r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_a_long_first_build_runs_on_the_host_meanwhile():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "app.apsi")
        open(p, "w").write('print("same")\n')
        r = run(d, p, APSI_BUILD_WAIT="0")                     # no waiting: the host runs it, the build goes on
        assert r.returncode == 0 and r.stdout == "same\n", r.stderr
        assert _wait_for_program(d), "the build did not go on in the background"
        r = run(d, p, APSI_BUILD_WAIT="0")
        assert r.returncode == 0 and r.stdout == "same\n", r.stderr
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_python_libraries_run_on_the_host_by_default():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "py.apsi")
        open(p, "w").write('let m = pyimport("math")\nprint(m.sqrt(4.0))\n')
        r = run(d, p, "--allow-python", APSI_BUILD_WAIT="600")
        assert r.returncode == 0 and r.stdout.strip() == "2.0" and r.stderr == "", (r.stdout, r.stderr)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_timeout_stops_the_native_program():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "spin.apsi")
        open(p, "w").write('var i = 0\nwhile true:\n    i += 1\n')
        r = run(d, p, "--timeout", "2s", mode="aot")
        assert r.returncode == 124 and "time limit of 2 s exceeded" in r.stderr, (r.returncode, r.stderr)
        assert _aot_dirs(d), "it did not run natively"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_guard_scans_before_the_native_run():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "bad.apsi")
        open(p, "w").write('print("stratum+tcp://pool:3333")\n')
        r = run(d, p, APSI_BUILD_WAIT="600")
        host = run(d, p, mode="python")
        assert r.returncode == host.returncode == 3 and "Apsi Guard blocked" in r.stderr, (r.returncode, r.stderr)
        assert not _aot_dirs(d), "a blocked program was built"
    finally:
        shutil.rmtree(d, ignore_errors=True)
