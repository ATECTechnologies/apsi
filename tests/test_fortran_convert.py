"""apsi convert for Fortran: free and fixed form, modules, functions and subroutines (arguments they change given
back), arrays from 1, select case, integer division and mod as Fortran; the programs of tests/fortran_corpus give
their .expected output in apsi run and a native build. What it cannot say is refused with the line."""
import glob
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = sorted(glob.glob(os.path.join(ROOT, "tests", "fortran_corpus", "*.f*")))


def _apsi(*a, cwd=None):
    return subprocess.run([sys.executable, "-m", "apsi", *a], cwd=cwd or ROOT, capture_output=True, text=True,
                          timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))


@pytest.mark.parametrize("src", CORPUS, ids=[os.path.basename(p) for p in CORPUS])
def test_corpus(src, tmp_path):
    want = open(os.path.splitext(src)[0] + ".expected").read()
    dst = tmp_path / (os.path.splitext(os.path.basename(src))[0] + ".apsi")
    c = _apsi("convert", src, "-o", str(dst), "--force")
    assert c.returncode == 0, c.stdout + c.stderr
    r = _apsi("run", "--python", str(dst))
    assert r.returncode == 0, r.stderr
    assert r.stdout == want
    b = _apsi("build", "--native", str(dst), "-o", str(tmp_path / "out"))
    assert b.returncode == 0, b.stderr[-2000:]
    n = subprocess.run([str(tmp_path / "out" / dst.stem)], capture_output=True, text=True, timeout=120)
    assert n.stdout == want, n.stderr


@pytest.mark.parametrize("body,why", [
    ("      goto 10\n10    continue\n", "goto"),
    ("      common /blk/ a, b\n", "common"),
    ("      equivalence (a, b)\n", "equivalence"),
    ("      write(10, *) 1\n", "unit 10"),
])
def test_refused_with_the_line(body, why, tmp_path):
    f = tmp_path / "x.f90"
    f.write_text("program x\n" + body + "end program x\n")
    r = _apsi("convert", str(f), "--stdout")
    assert r.returncode != 0 and why in r.stderr and "line" in r.stderr, r.stderr
