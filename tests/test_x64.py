"""Apsi's own x86-64 back end (apsi/native/x64.py, APSI_NATIVE_OBJ=apsi): the machine code it writes without LLVM
gives what the ordinary body and clang's code give, bit for bit (random integer and float functions)."""
import os
import platform
import random
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

pytestmark = pytest.mark.skipif(platform.machine().lower() not in ("x86_64", "amd64") or not (
    shutil.which("clang") or shutil.which("gcc") or shutil.which("cc")), reason="x86-64 with a C compiler")


def _expr(rng, depth, names, fl):
    if depth == 0 or rng.random() < 0.3:
        if rng.random() < 0.5:
            return rng.choice(names)
        return repr(rng.choice([0.5, 1.25, -2.0, 3.0, 0.1])) if fl else str(rng.choice([0, 1, 2, 3, 7, -5, 1000003,
                                                                                            2 ** 40]))
    a, b = _expr(rng, depth - 1, names, fl), _expr(rng, depth - 1, names, fl)
    ops = ["+", "-", "*"] + (["/"] if fl else ["//", "%"])
    op = rng.choice(ops)
    if op in ("//", "%", "/"):
        b = f"({b} if {b} != 0 else 3)"
    return f"({a} {op} {b})"


def _program(seed, n=24, depth=3, calls=False):
    rng = random.Random(seed)
    out = ["use pycompat"]
    calls = []
    for k in range(n):
        fl = k % 2 == 1
        e1, e2 = _expr(rng, depth, ["a", "b", "s"], fl), _expr(rng, depth - 1, ["a", "b", "i"], fl)
        if calls and k >= 2:                          # calls of an earlier function (inlined by the back end)
            e1 = f"({e1} + f{k - 2}(b, a))"
        cmp = rng.choice(["<", "<=", ">", ">=", "==", "!="])
        z = "0.0" if fl else "0"
        out += [f"fn f{k}(a, b):",
                f"    var s = {z}",
                "    for i in range(5):",
                f"        if {e2} {cmp} s:",
                f"            s = s + {e1}",
                "        else:",
                f"            s = s - {e2}",
                "    return s"]
        args = [(rng.uniform(-9, 9), rng.uniform(-9, 9)) if fl else (rng.randint(-99, 99), rng.randint(-99, 99))
                for _ in range(3)]
        for x, y in args:
            calls.append(f"print(f{k}({x!r}, {y!r}))" if fl else f"print(f{k}({x}, {y}))")
        calls.append(f"print(f{k}(2 ** 61, 3))" if not fl else f"print(f{k}(1e308, -1e308))")
    return "\n".join(out + calls) + "\n"


def _build_run(src, tmp, obj):
    p = tmp / f"prog_{obj}.apsi"
    p.write_text(src)
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_NATIVE_OBJ=obj)
    out = tmp / f"o_{obj}"
    r = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", str(p), "-o", str(out)],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    exe = next(x for x in out.iterdir() if x.is_file() and os.access(x, os.X_OK))
    return subprocess.run([str(exe)], capture_output=True, text=True, timeout=120).stdout


@pytest.mark.parametrize("seed,depth,calls", [(1, 3, False), (2, 3, False), (3, 3, False), (4, 3, False),
                                              (5, 6, False), (6, 6, False), (7, 3, True), (8, 4, True)])
def test_x64_matches_clang_and_python(tmp_path, seed, depth, calls):
    src = _program(seed, depth=depth, calls=calls)
    mine = _build_run(src, tmp_path, "apsi")
    theirs = _build_run(src, tmp_path, "clang")
    assert mine == theirs
    p = tmp_path / "host.apsi"
    p.write_text(src)
    host = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(p)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=ROOT)).stdout
    assert mine == host


def test_x64_object_links_and_runs(tmp_path):
    """the object file itself (ELF here) links with the system compiler and computes what Python does"""
    if os.name == "nt":
        pytest.skip("ELF test")
    sys.path.insert(0, ROOT)
    from apsi.aot.cgen import _own_parse
    from apsi.aot import llvm_native as L
    from apsi import ast as A
    os.environ["APSI_NATIVE_OBJ"] = "apsi"
    try:
        src = "fn g(n):\n    var t = 0\n    for i in range(n):\n        t += i * i % 7\n    return t\nprint(g(10))\n"
        prog = _own_parse(src)
        fd = [s for s in prog.body if isinstance(s, A.FnDef)][0]
        nat = L.compile_function(fd, str(tmp_path), auto=True, table=L.program_table(prog.body),
                                 guess=L.guess_kinds(fd, prog.body))
    finally:
        os.environ.pop("APSI_NATIVE_OBJ", None)
    assert nat is not None
    c = tmp_path / "main.c"
    c.write_text('#include <stdio.h>\n#include <stdint.h>\nint64_t apsi_err[8];\n'
                 f'int64_t {nat["sym"]}(int64_t);\nint main(void) {{ printf("%lld\\n", (long long){nat["sym"]}(1000)); '
                 'return 0; }\n')
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    exe = tmp_path / "m"
    r = subprocess.run([cc, str(c), nat["obj"], "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    want = sum(i * i % 7 for i in range(1000))
    assert subprocess.run([str(exe)], capture_output=True, text=True).stdout.strip() == str(want)


@pytest.mark.skipif(not shutil.which("x86_64-w64-mingw32-gcc"), reason="MinGW gcc to link a Windows program")
def test_x64_coff_links_with_mingw(tmp_path):
    """the Windows object file (COFF) links into a Windows program (it is not run here)"""
    sys.path.insert(0, ROOT)
    from apsi.aot.cgen import _own_parse
    from apsi.aot import llvm_native as L
    from apsi import ast as A
    os.environ.update(APSI_NATIVE_OBJ="apsi", APSI_X64_FORMAT="coff")
    try:
        src = "fn g(n):\n    var t = 0.0\n    for i in range(n):\n        t += (i * 0.5) ** 0.5\n    return t\n"
        prog = _own_parse(src)
        fd = [s for s in prog.body if isinstance(s, A.FnDef)][0]
        nat = L.compile_function(fd, str(tmp_path), auto=True, table=L.program_table(prog.body),
                                 guess=L.guess_kinds(fd, prog.body))
    finally:
        os.environ.pop("APSI_NATIVE_OBJ", None)
        os.environ.pop("APSI_X64_FORMAT", None)
    assert nat is not None
    c = tmp_path / "main.c"
    c.write_text('#include <stdio.h>\n#include <stdint.h>\nint64_t apsi_err[8];\n'
                 f'double {nat["sym"]}(int64_t);\nint main(void) {{ printf("%f\\n", {nat["sym"]}(10)); return 0; }}\n')
    r = subprocess.run(["x86_64-w64-mingw32-gcc", str(c), nat["obj"], "-o", str(tmp_path / "m.exe")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_x64_division_by_powers_of_two(tmp_path):
    """x // 2^k and x % 2^k with negative x: shifts with Python's floor rounding"""
    src = ("fn h(n):\n    var t = 0\n    for i in range(n):\n        let x = i - 37\n"
           "        t = t * 3 + x // 4 + x % 8 - x // 2 + x % 2 + (x * 1000003) // 64 % 16\n"
           "        t = t % 1000000007\n    return t\nprint(h(75))\nprint(h(1000))\n")
    mine = _build_run(src, tmp_path, "apsi")
    p = tmp_path / "h.apsi"
    p.write_text(src)
    host = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(p)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=ROOT)).stdout
    assert mine == host and mine.strip()


def test_x64_floats_across_calls(tmp_path):
    """Float values computed between two calls of a function returning a tuple (Runge-Kutta style)"""
    src = ("fn vdp(x, v):\n    return (v, 1.0 * (1.0 - x * x) * v - x)\n\n"
           "fn rk(steps):\n    var x = 2.0\n    var v = 0.0\n    let dt = 0.001\n    for _ in range(steps):\n"
           "        var k1x, k1v = vdp(x, v)\n        var k2x, k2v = vdp(x + 0.5 * dt * k1x, v + 0.5 * dt * k1v)\n"
           "        var k3x, k3v = vdp(x + 0.5 * dt * k2x, v + 0.5 * dt * k2v)\n"
           "        var k4x, k4v = vdp(x + dt * k3x, v + dt * k3v)\n"
           "        x += dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x) / 6.0\n"
           "        v += dt * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0\n    return x + v\n"
           "print(rk(1))\nprint(rk(1000))\nprint(rk(20000))\n")
    mine = _build_run(src, tmp_path, "apsi")
    theirs = _build_run(src, tmp_path, "clang")
    assert mine == theirs and mine.strip()


def test_x64_lists(tmp_path):
    """lists of floats made inside the function and read in place: n-body and Jacobi style loops"""
    src = ("fn nbody(n, steps):\n    let x = [i * 37 % 101 / 10.0 for i in range(n)]\n"
           "    let m = [1.0 + i % 5 * 0.5 for i in range(n)]\n    var vx = [0.0] * n\n"
           "    for _ in range(steps):\n        for i in range(n):\n            var ax = 0.0\n"
           "            for j in range(n):\n                if i != j:\n                    var dx = x[j] - x[i]\n"
           "                    var d2 = dx * dx + 0.01\n                    ax += m[j] * dx / (d2 * d2 ** 0.5)\n"
           "            vx[i] += ax * 0.001\n        for i in range(n):\n            x[i] += vx[i] * 0.001\n"
           "    var e = 0.0\n    for i in range(n):\n        e += m[i] * vx[i] * vx[i]\n    return e\n\n"
           "fn jacobi(n, iters):\n    var g = [[0.0] * n for _ in range(n)]\n    var h = [[0.0] * n for _ in range(n)]\n"
           "    for i in range(n):\n        g[0][i] = 100.0\n        h[0][i] = 100.0\n"
           "    for _ in range(iters):\n        for i in range(1, n - 1):\n            for j in range(1, n - 1):\n"
           "                h[i][j] = 0.25 * (g[i - 1][j] + g[i + 1][j] + g[i][j - 1] + g[i][j + 1])\n"
           "        (g, h) = (h, g)\n    var s = 0.0\n    for row in g:\n        for v in row:\n            s += v\n"
           "    return s\n\nfn total(xs):\n    var s = 0.0\n    for v in xs:\n        s += v * v\n    return s\n\n"
           "print(nbody(30, 40))\nprint(jacobi(40, 30))\nprint(total([i * 0.5 for i in range(1000)]))\n")
    mine = _build_run(src, tmp_path, "apsi")
    theirs = _build_run(src, tmp_path, "clang")
    assert mine == theirs and len(mine.split()) == 3


def test_x64_vector_loops_and_overlap(tmp_path):
    """map loops done two elements at a time (SSE2) give the plain loop's bits; a loop whose element j reads
    the element j - 1 it just wrote keeps the plain order"""
    src = ("fn shift(n):\n    var a = [i * 0.5 for i in range(n)]\n    for j in range(1, n):\n"
           "        a[j] = a[j - 1] + 1.0\n    var b = [i * 0.25 for i in range(n)]\n    for j in range(0, n - 1):\n"
           "        b[j] = b[j + 1] * 2.0\n    var c = [i * 1.5 for i in range(n)]\n    for j in range(0, n):\n"
           "        c[j] = c[j] * c[j] - 0.5\n    var s = 0.0\n    for j in range(n):\n"
           "        s += a[j] * 3.0 + b[j] * 5.0 + c[j]\n    return s\nprint(shift(11))\nprint(shift(1000))\n")
    mine = _build_run(src, tmp_path, "apsi")
    assert mine == "1175.75\n751623373.75\n"
