"""ANX's ELF linker converted to Apsi and built as a native program links the same bytes as the Python linker
(a step toward builds with no Python: APSI_ANX_LD)."""
import os
import platform
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not (sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64")),
                                reason="the ELF x86-64 linker")


def apsi(*args, env=None):
    r = subprocess.run([sys.executable, "-m", "apsi", *args], cwd=ROOT, capture_output=True, text=True,
                       env=env, timeout=1800)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_native_linker_links_identical_bytes():
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "anxld")
        shutil.copytree(os.path.join(ROOT, "apsi", "anxld"), src, ignore=shutil.ignore_patterns("__pycache__"))
        conv = os.path.join(tmp, "conv")
        apsi("convert", src, "-o", conv, "--force")
        shutil.copy(os.path.join(ROOT, "apsi", "anxld", "apsi_ld.apsi"), conv)
        apsi("build", "--native", os.path.join(conv, "apsi_ld.apsi"), "-o", os.path.join(tmp, "ld"), "--allow-python=all")
        tool = os.path.join(tmp, "ld", "apsi_ld")
        assert os.path.isfile(tool)
        prog = os.path.join(tmp, "hello.apsi")
        with open(prog, "w") as fh:
            fh.write('let xs = [k * k for k in range(5)]\nprint("hello", sum(xs), {"a": 1})\n')
        apsi("build", "--native", prog, "-o", os.path.join(tmp, "py"))
        env = dict(os.environ, APSI_ANX_LD=tool)
        apsi("build", "--native", prog, "-o", os.path.join(tmp, "nat"), env=env)
        a, b = os.path.join(tmp, "py", "hello"), os.path.join(tmp, "nat", "hello")
        with open(a, "rb") as fa, open(b, "rb") as fb:
            assert fa.read() == fb.read()
        out = subprocess.run([b], capture_output=True, text=True).stdout
        assert out.startswith("hello 30 ") and out == subprocess.run([a], capture_output=True, text=True).stdout


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("cc") is None, reason="built with a C compiler (faster)")
def test_native_c_compiler_writes_identical_objects():
    """ANX's C compiler (anxc + llvmlite_ir + x64) converted and built natively compiles C to the same bytes"""
    sys.path.insert(0, ROOT)
    from apsi.anxc import compile_file
    from apsi.native import x64
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "native_anx.py"), "-o", tmp, "--only", "cc",
                            "--backend", "c"], cwd=ROOT, capture_output=True, text=True, timeout=3600)
        assert r.returncode == 0, r.stdout + r.stderr
        tool = os.path.join(tmp, "bin", "anx_cc")
        rt = os.path.join(ROOT, "apsi", "aot", "rt")
        for src in (os.path.join(ROOT, "apsi", "anxc", "support", "anx_support.c"), os.path.join(rt, "apsi_gemm.c")):
            m = compile_file(src, include_dirs=[rt, os.path.dirname(src)])
            ex = {f.name: f.name for f in m.functions if f.blocks and f.linkage not in ("internal", "private")}
            want = x64.compile_module(m, ex, fmt="elf", c_code=True)
            out = os.path.join(tmp, "out.o")
            r = subprocess.run([tool, src, out, rt], capture_output=True, text=True, timeout=1200)
            assert r.returncode == 0, r.stdout + r.stderr
            with open(out, "rb") as fh:
                assert fh.read() == want, src
