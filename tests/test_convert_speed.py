"""Converted C, C++ and Fortran run at machine speed (apsi/convert_tune.py and the converters):
number functions are @native("unchecked") (C's rules: no overflow, index or zero-division checks), fixed-size
arrays are tensors (flags: one byte each), C's / and % are quot / rem, exact divisions are shifts, and the outermost
loop runs on every core when its iterations are provably independent. The results stay those of the original
(checked against the expected output, and against gcc / g++ when they are installed); loops that are not
independent stay one loop."""
import os
import re
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests", "convert_speed")
sys.path.insert(0, ROOT)


def _apsi(*a, timeout=900):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "apsi", *a], cwd=ROOT, capture_output=True, text=True,
                          timeout=timeout, env=env)


def _convert(name, tmp_path):
    dst = tmp_path / (os.path.splitext(name)[0] + ".apsi")
    r = _apsi("convert", os.path.join(HERE, name), "-o", str(dst))
    assert r.returncode == 0, r.stdout + r.stderr
    return dst, dst.read_text()


@pytest.mark.parametrize("name", ["bench.c", "bench.cpp", "bench.f90"])
def test_numbers_become_machine_code_on_every_core(name, tmp_path):
    dst, text = _convert(name, tmp_path)
    assert text.count('@native("unchecked")') >= 3, text
    assert re.search(r"zeros\(.*dtype=bool\)", text), "the sieve's flags: a one-byte tensor"
    assert re.search(r"var \w+ = zeros\(", text)
    assert "parallel for s in" in text, "collatz: independent iterations, a maximum"
    assert re.search(r"\w+ = max\(\w+, \w+\)", text)
    assert "parallel for i" in text, "matmul: each i writes its own row"
    assert "isinstance(" not in text.split("fn collatz")[1].split("\nfn ")[0]
    want = open(os.path.join(HERE, "bench.expected")).read().split()
    r = _apsi("run", str(dst))
    assert r.returncode == 0, r.stderr
    got = r.stdout.split()
    assert [float(x) for x in got] == [float(x) for x in want]
    b = _apsi("build", "--native", str(dst), "-o", str(tmp_path / "o"))
    assert b.returncode == 0, b.stderr[-2000:]
    exe = tmp_path / "o" / dst.stem
    n = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    assert n.returncode == 0, n.stderr
    assert [float(x) for x in n.stdout.split()] == [float(x) for x in want]


def test_loops_that_depend_on_each_other_stay_one_loop(tmp_path):
    dst, text = _convert("not_parallel.c", tmp_path)
    assert "parallel for" not in text, text          # prefix sum, histogram, float sum, a call given the array, x after
    want = open(os.path.join(HERE, "not_parallel.expected")).read().strip()
    r = _apsi("run", str(dst))
    assert r.returncode == 0 and r.stdout.strip() == want, r.stdout + r.stderr
    if shutil.which("gcc"):
        exe = tmp_path / "np"
        subprocess.run(["gcc", "-O2", os.path.join(HERE, "not_parallel.c"), "-o", str(exe)], check=True)
        assert subprocess.run([str(exe)], capture_output=True, text=True).stdout.strip() == want


def test_parallelizer_rules():
    from apsi.convert_tune import tune
    src = "\n".join([
        "fn rows(n: Int) -> Int:",
        "    var t = [0] * (n * n)",
        "    var total = 0",
        "    for i in range(0, n):",
        "        for j in range(0, n):",
        "            t[i * n + j] = i + j",
        "            total += j",
        "    return total + t[n]",
        "",
        "fn shifted(n: Int) -> Int:",
        "    var t = [0] * (n + 1)",
        "    for i in range(0, n):",
        "        for j in range(0, 2):",
        "            t[i + 1] = t[i] + j",
        "    return t[n]",
        ""])
    out = tune(src)
    rows = out.split("fn shifted")[0]
    assert "parallel for i in range(0, n):" in rows and "zeros((n * n), dtype=int)" in rows
    assert "parallel" not in out.split("fn shifted")[1]           # t[i + 1] = t[i]: one iteration feeds the next


def test_quot_and_rem_are_c_division(tmp_path):
    p = tmp_path / "q.apsi"
    p.write_text("\n".join([
        "print(quot(-7, 2), rem(-7, 2), quot(7, -2), rem(7, -2), quot(-7.5, 2.0), rem(-7.5, 2.0))",
        "print(quot(10 ^ 30, -7), rem(-(10 ^ 30), 7))",
        "@native(\"unchecked\")",
        "fn f(n: Int) -> Int:",
        "    var s = 0",
        "    for i in range(-n, n):",
        "        s += quot(i, 3) + rem(i, 7)",
        "    return s",
        "@native",
        "fn g(a: Int, b: Int) -> Int = quot(a, b) * 100 + rem(a, b)",
        "print(f(1000), g(-17, 5))",
        ""]))
    want = "-3 -1 -3 1 -3.0 -1.5\n-142857142857142857142857142857 -1\n-339 -302\n"
    for engine in (["run"], ["run", "--python"]):
        r = _apsi(*engine, str(p))
        assert r.returncode == 0 and r.stdout == want, (engine, r.stdout, r.stderr)
    b = _apsi("build", "--native", str(p), "-o", str(tmp_path / "o"))
    assert b.returncode == 0, b.stderr[-2000:]
    assert subprocess.run([str(tmp_path / "o" / "q")], capture_output=True, text=True).stdout == want


def test_native_option_on_a_function_that_falls_back(tmp_path):
    """@native("fast") / @native("unchecked") on a function the native compiler cannot take: it still runs"""
    p = tmp_path / "fb.apsi"
    p.write_text("@native(\"unchecked\")\nfn f(n: Int) -> Int:\n    let d = {\"a\": 1}\n    var s = 0\n"
                 "    for i in range(n):\n        s += len(str(i)) + d[\"a\"]\n    return s\nprint(f(100))\n")
    r = _apsi("run", str(p))
    assert r.returncode == 0 and r.stdout.strip() == "290", r.stderr


def test_fortran_lower_bounds_and_typed_functions(tmp_path):
    src = tmp_path / "lb.f90"
    src.write_text("\n".join([
        "program lb",
        "  implicit none",
        "  integer :: a(0:4), b(-2:2), i",
        "  do i = 0, 4",
        "    a(i) = i * 10",
        "  end do",
        "  do i = -2, 2",
        "    b(i) = i",
        "  end do",
        "  print *, a(0), a(4), b(-2), b(2), total(a), half(7)",
        "contains",
        "  integer function total(x)",
        "    integer, intent(in) :: x(0:4)",
        "    integer :: k",
        "    total = 0",
        "    do k = 0, 4",
        "      total = total + x(k)",
        "    end do",
        "  end function",
        "  real(8) function half(n)",
        "    integer, intent(in) :: n",
        "    half = n / 2.0d0",
        "  end function",
        "end program", ""]))
    dst = tmp_path / "lb.apsi"
    r = _apsi("convert", str(src), "-o", str(dst))
    assert r.returncode == 0, r.stdout + r.stderr
    r = _apsi("run", str(dst))
    assert r.returncode == 0, r.stderr + dst.read_text()
    assert r.stdout.split() == ["0", "40", "-2", "2", "100", "3.5"], r.stdout
