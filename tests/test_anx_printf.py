"""ANX's own printf (apsi/anxc/support/anx_printf.c, Windows programs use it): the same digits as Python's % (C's
rounding: a decimal tie rounds to even), and the in-process loader (apsi/anxld/inproc.py) that runs it here."""
import ctypes
import os
import random
import struct

import pytest

from apsi.anxld.inproc import load_c, usable

pytestmark = pytest.mark.skipif(not usable(), reason="ANX code runs in an x86-64 Python")

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "..", "apsi", "anxc", "support", "anx_printf.c")


@pytest.fixture(scope="module")
def fmt(tmp_path_factory):
    d = tmp_path_factory.mktemp("pf")
    c = d / "pf.c"
    c.write_text('#include "' + os.path.abspath(SRC).replace("\\", "/") + '"\n'
                 "static int anx_fmt(char *b, size_t n, const char *f, ...) {\n"
                 "    va_list ap; va_start(ap, f); int r = anx_vsnprintf(b, n, f, ap); va_end(ap); return r; }\n"
                 "int pf_d(char *b, int n, const char *f, double v) { return anx_fmt(b, (size_t)n, f, v); }\n"
                 "int pf_i(char *b, int n, const char *f, long long v) { return anx_fmt(b, (size_t)n, f, v); }\n",
                 encoding="utf-8")
    lib = load_c(str(c), cache_root=str(d))
    lib.pf_d.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_double]
    lib.pf_i.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_longlong]
    buf = ctypes.create_string_buffer(2048)

    def run(f, v):
        if isinstance(v, int):
            n = lib.pf_i(buf, 2048, f.encode(), v)
        else:
            n = lib.pf_d(buf, 2048, f.encode(), v)
        assert n == len(buf.value)
        return buf.value.decode()
    return run


FLOATS = ["%f", "%.2f", "%.0f", "%e", "%.3e", "%g", "%.10g", "%.17g", "%10.3f", "%-12.4e|", "%+g", "% .1f", "%#.0f",
          "%#g", "%012.3f", "%G", "%E", "%.20f", "%.0e", "%.7g", "%.4f"]


def test_ties_round_to_even(fmt):
    assert fmt("%.2f", 0.125) == "0.12"
    assert fmt("%.4f", 0.40625) == "0.4062"
    assert fmt("%.7g", -0.33203125) == "-0.3320312"
    assert fmt("%.0f", 2.5) == "2" and fmt("%.0f", 3.5) == "4"


def test_floats_match_python(fmt):
    rnd = random.Random(7)
    vals = [0.0, -0.0, 0.1, 1 / 3, 1e300, 1e-300, 5e-324, 123456789.125, 99.5, 1e16, 1e21, -2.675, 4.35,
            float("inf"), float("-inf"), float("nan")]
    for _ in range(3000):
        b = rnd.getrandbits(64)
        v = struct.unpack("<d", struct.pack("<Q", b))[0]
        if v == v:
            vals.append(v)
        vals.append(rnd.randrange(10 ** 6) / 1000)
    for v in vals:
        for f in FLOATS:
            if (v != v and f[1:2] in ("+", " ")) or (v - v != 0 and "%0" in f):
                continue                                 # (Python: a NaN's sign, zeros before inf; C: neither)
            assert fmt(f, v) == f % v, (f, v)


def test_integers_match_python(fmt):
    for f in ["%lld", "%5lld", "%-5lld|", "%05lld", "%+lld", "%llx", "%llX", "%llo", "%#llx", "%.5lld"]:
        for v in [0, 1, -1, 42, -42, 255, 2 ** 40, -(2 ** 63), 2 ** 63 - 1]:
            if (v < 0 and f[-1] in "xXo") or (v == 0 and "#" in f):   # (C: no 0x before a 0)
                continue
            assert fmt(f, v) == f.replace("ll", "") % v, (f, v)
