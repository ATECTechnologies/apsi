"""Loop passes of ANX (apsi/native/x64opt.py): LICM keeps a value moved into an inner loop's new preheader in the
outer loop (anx_c/licm_preheader.c), tail duplication leaves a loop whose header takes a value made around it
(anx_c/taildup_loop.c). Each prints the same as the C compiler's build"""
import os
import platform
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CC = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")

pytestmark = pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64") or not CC or
                                sys.platform.startswith("win"), reason="x86-64 Linux / macOS with a C compiler")

BUILD = ("import sys; sys.path.insert(0, sys.argv[3]); from apsi.anxc import compile_file; "
         "from apsi.native import x64; m = compile_file(sys.argv[1]); "
         "ex = {f.name: f.name for f in m.functions if f.blocks and f.linkage not in ('internal', 'private')}; "
         "open(sys.argv[2], 'wb').write(x64.compile_module(m, ex, fmt='elf', c_code=True))")


@pytest.mark.parametrize("name", ["licm_preheader", "taildup_loop"])
def test_anx_loop_passes(tmp_path, name):
    SRC = os.path.join(HERE, "anx_c", name + ".c")
    ref = tmp_path / "ref"
    subprocess.run([CC, "-O1", SRC, "-o", str(ref)], check=True)
    want = subprocess.run([str(ref)], capture_output=True, text=True, check=True).stdout
    obj, exe = tmp_path / "f.o", tmp_path / "f"
    env = dict(os.environ, APSI_X64_FNCACHE="0")
    subprocess.run([sys.executable, "-c", BUILD, SRC, str(obj), ROOT], check=True, env=env)
    subprocess.run([CC, str(obj), "-o", str(exe)], check=True)
    got = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    assert got == want and got.count("\n") >= 9
