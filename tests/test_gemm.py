"""The own runtime's CPU matrix product (apsi/aot/rt/apsi_gemm.c) against a plain triple loop: float64 and float32,
every path (packed, a row or a column, thin inner size, a few columns), transposed and strided A and B, strided C,
C += A @ B, one core and all cores, and batches of products of mixed sizes (tests/native_gemm_check.c)."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.join(os.path.dirname(HERE), "apsi", "aot", "rt", "apsi_gemm.c")
CC = shutil.which("clang") or shutil.which("gcc")


@pytest.mark.skipif(CC is None or sys.platform == "win32", reason="needs clang or gcc (POSIX threads)")
def test_gemm_matches_the_triple_loop(tmp_path):
    exe = str(tmp_path / "check")
    r = subprocess.run([CC, "-O2", "-march=native", "-o", exe, os.path.join(HERE, "native_gemm_check.c"), RT,
                        "-lpthread", "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([exe], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and ", 0 bad" in r.stdout, r.stdout[-2000:]


@pytest.mark.skipif(CC is None or sys.platform == "win32", reason="needs clang or gcc (POSIX threads)")
@pytest.mark.parametrize("avx512", ["1", "0"])
def test_gemm_anx_kernels(tmp_path, avx512):
    """the same cases with apsi_gemm.c built by ANX: its own AVX2 kernels, and the AVX-512 ones where the processor
    has them (APSI_AVX512=0: the AVX2 ones only)"""
    sys.path.insert(0, os.path.dirname(HERE))
    from apsi.aot import anx_build
    from apsi.native import x64
    if not x64.has_avx():
        pytest.skip("ANX's kernels need AVX")
    obj, chk, exe = str(tmp_path / "g.o"), str(tmp_path / "c.o"), str(tmp_path / "check")
    anx_build.compile_c_file(RT, obj)
    r = subprocess.run([CC, "-O2", "-c", "-o", chk, os.path.join(HERE, "native_gemm_check.c")], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([CC, "-o", exe, chk, obj, "-lpthread", "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([exe], capture_output=True, text=True, timeout=900, env=dict(os.environ, APSI_AVX512=avx512))
    assert r.returncode == 0 and ", 0 bad" in r.stdout, r.stdout[-2000:]
