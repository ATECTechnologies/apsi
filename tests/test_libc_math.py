"""Apsi's C library (apsi/aot/rt/libc/math.c): the fast way of each common function gives the same bits as its
double-double way (correctly rounded), on random arguments over each function's ranges; built and run by ANX."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIBC = os.path.join(ROOT, "apsi", "aot", "rt", "libc")

PROGRAM = r"""
#include <stdio.h>
#include <math.h>
void __anx_math_set_slow(int on);
static unsigned long long s = 88172645463325252ULL;
static double rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (double)(s >> 11) / 9007199254740992.0; }
static long bad;
#define CHK1(name, f, gen) { long b = 0; for (long i = 0; i < N; i++) { double x = gen; __anx_math_set_slow(0); double u = f(x); \
    __anx_math_set_slow(1); double v = f(x); if (u != v && !(u != u && v != v)) { if (b < 3) printf("%s(%.17g): %.17g, not %.17g\n", name, x, u, v); b++; } } \
    printf("%s %ld\n", name, b); bad += b; }
#define CHK2(name, f, g1, g2) { long b = 0; for (long i = 0; i < N; i++) { double x = g1, y = g2; __anx_math_set_slow(0); double u = f(x, y); \
    __anx_math_set_slow(1); double v = f(x, y); if (u != v && !(u != u && v != v)) { if (b < 3) printf("%s(%.17g, %.17g): %.17g, not %.17g\n", name, x, y, u, v); b++; } } \
    printf("%s %ld\n", name, b); bad += b; }
int main(void) {
    long N = 20000;
    CHK1("exp", exp, (rnd() - 0.5) * (rnd() < 0.5 ? 2 : 1500))
    CHK1("exp2", exp2, (rnd() - 0.5) * (rnd() < 0.5 ? 2 : 2100))
    CHK1("expm1", expm1, (rnd() - 0.5) * (rnd() < 0.5 ? 0.3 : 100))
    CHK1("log", log, rnd() * (rnd() < 0.3 ? 2 : rnd() < 0.5 ? 0.03 + 0.985 : 1e300))
    CHK1("log2", log2, rnd() * (rnd() < 0.5 ? 2 : 1e300))
    CHK1("log10", log10, rnd() * (rnd() < 0.5 ? 2 : 1e30))
    CHK1("log1p", log1p, (rnd() - 0.3) * (rnd() < 0.5 ? 0.05 : 100))
    CHK2("pow", pow, rnd() * (rnd() < 0.5 ? 3 : 1e5), (rnd() - 0.5) * (rnd() < 0.5 ? 8 : 300))
    CHK1("sin", sin, (rnd() - 0.5) * (rnd() < 0.3 ? 2 : rnd() < 0.5 ? 200 : 1e6))
    CHK1("cos", cos, (rnd() - 0.5) * (rnd() < 0.3 ? 2 : rnd() < 0.5 ? 200 : 1e6))
    CHK1("tan", tan, (rnd() - 0.5) * (rnd() < 0.3 ? 2 : 200))
    CHK1("atan", atan, (rnd() - 0.5) * (rnd() < 0.5 ? 2 : 1e5))
    CHK2("atan2", atan2, (rnd() - 0.5) * 20, (rnd() - 0.5) * 20)
    CHK1("asin", asin, (rnd() - 0.5) * 2)
    CHK1("acos", acos, (rnd() - 0.5) * 2)
    CHK1("sinh", sinh, (rnd() - 0.5) * (rnd() < 0.5 ? 0.3 : 1400))
    CHK1("cosh", cosh, (rnd() - 0.5) * (rnd() < 0.5 ? 0.3 : 1400))
    CHK1("tanh", tanh, (rnd() - 0.5) * (rnd() < 0.5 ? 0.2 : 40))
    CHK1("erf", erf, (rnd() - 0.5) * (rnd() < 0.3 ? 0.1 : 13))
    printf("bad %ld\n", bad);
    return bad != 0;
}
"""


@pytest.mark.skipif(sys.platform != "linux", reason="Apsi's own C library is linked statically on Linux x86-64")
def test_fast_ways_are_the_double_double_results(tmp_path):
    from apsi.aot.anx_build import compile_c_file
    from apsi.anxld import elf_static, startobj
    src = tmp_path / "m.c"
    src.write_text(PROGRAM)
    objs = [str(tmp_path / "m.o")]
    compile_c_file(str(src), objs[0])
    for f in sorted(os.listdir(LIBC)):
        if f.endswith(".c") and not f.startswith(("win_", "wasm_")):
            o = str(tmp_path / ("libc_" + f[:-2] + ".o"))
            compile_c_file(os.path.join(LIBC, f), o)
            objs.append(o)
    exe = str(tmp_path / "m")
    elf_static.link(objs + [("start.o", startobj.object_bytes())], exe)
    os.chmod(exe, 0o755)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and r.stdout.strip().endswith("bad 0"), r.stdout + r.stderr
