"""apsi export --to c: the C project builds with a plain C compiler and prints what apsi run --python prints."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
PROG = os.path.join(HERE, "native_aot", "untyped_machine_code.apsi")


@pytest.mark.skipif(CC is None or os.name == "nt", reason="needs a C compiler and sh")
def test_export_c_builds_and_matches(tmp_path):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), CC=CC)
    out = tmp_path / "proj"
    r = subprocess.run([sys.executable, "-m", "apsi", "export", PROG, "-o", str(out)], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0, r.stderr
    assert (out / "program.c").exists() and (out / "build.bat").exists()
    r = subprocess.run(["sh", str(out / "build.sh")], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    got = subprocess.run([str(out / "untyped_machine_code")], capture_output=True, text=True).stdout
    want = open(os.path.splitext(PROG)[0] + ".expected", encoding="utf-8").read()
    assert got == want
