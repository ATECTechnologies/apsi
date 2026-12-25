"""apsi convert of C (apsi/cconvert.py): each program in tests/cconvert prints the same and ends with the same exit
code as the C compiler's build, on `apsi run` and as a native program; what it cannot say is refused by line."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests", "cconvert")
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
ENV = {**os.environ, "PYTHONPATH": ROOT}


def apsi(*args, cwd=None):
    return subprocess.run([sys.executable, "-m", "apsi", *args], capture_output=True, text=True, cwd=cwd or ROOT,
                          env=ENV, timeout=1200)


@pytest.mark.skipif(CC is None, reason="no C compiler to compare with")
@pytest.mark.parametrize("name", ["numeric", "algo"])
def test_c_program_as_apsi(tmp_path, name):
    src = os.path.join(HERE, name + ".c")
    exe = tmp_path / "ref"
    subprocess.run([CC, "-O1", "-w", src, "-o", str(exe), "-lm"], check=True)
    want = subprocess.run([str(exe)], capture_output=True, text=True)
    out = tmp_path / (name + ".apsi")
    r = apsi("convert", src, "-o", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    text = out.read_text(encoding="utf-8")
    assert "use pycompat" not in text and "NOTE" not in text
    got = apsi("run", str(out), cwd=str(tmp_path))
    assert (got.stdout, got.returncode) == (want.stdout, want.returncode), got.stderr[-2000:]
    b = apsi("build", "--native", str(out), "-o", str(tmp_path / "bin"))
    assert b.returncode == 0, b.stdout[-2000:] + b.stderr[-2000:]
    nat = subprocess.run([str(tmp_path / "bin" / name)], capture_output=True, text=True)
    assert (nat.stdout, nat.returncode) == (want.stdout, want.returncode), nat.stderr[-2000:]


def test_c_goto_is_refused_by_line(tmp_path):
    r = apsi("convert", os.path.join(HERE, "unsupported.c"), "-o", str(tmp_path / "u.apsi"))
    assert r.returncode == 1
    assert "goto" in r.stderr and ("line 3" in r.stderr or "line 5" in r.stderr), r.stderr
