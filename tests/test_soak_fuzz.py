"""Hidden bugs: memory that grows in a long run (a native program creating and dropping objects, lists, dicts,
strings, tensors and closures a million times over), and fuzzing: mutated programs, JSX, Fortran and C++ never
crash the front end (a clean error or a result, never a Python exception of the tool itself)."""
import glob
import os
import random
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

SOAK = """
class Node:
    fn __init__(self, v, nxt):
        self.v = v
        self.nxt = nxt

fn rss_mb():
    let parts = read_text("/proc/self/statm").split()
    return int(parts[1]) * 4096 / 1048576.0

fn churn(n):
    var total = 0
    for i in range(n):
        var head = none
        for k in range(20):
            head = Node(k, head)
        let d = {"a": i, "b": [i, i + 1, str(i)]}
        let s = f"{i}-{d['a']}" + "x" * (i % 7)
        let t = tensor([float(i), 2.0, 3.0]) * 2.0
        let f = fn(x) => x + i
        total += head.v + len(s) + int(float(sum(t))) + f(1) + len(d["b"])
    return total

churn(20000)
let before = rss_mb()
var check = 0
for round in range(8):
    check += churn(20000)
let after = rss_mb()
print(check > 0, after - before < 24.0, round(after - before, 1))
"""


@pytest.mark.skipif(not os.path.exists("/proc/self/statm"), reason="Linux /proc")
def test_soak_memory_does_not_grow(tmp_path):
    p = tmp_path / "soak.apsi"
    p.write_text(SOAK)
    env = dict(os.environ, PYTHONPATH=ROOT)
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", str(p), "-o",
                        str(tmp_path / "o")], cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert b.returncode == 0, b.stderr[-2000:]
    r = subprocess.run([str(tmp_path / "o" / "soak")], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    ok, flat, grew = r.stdout.split()
    assert ok == "true" and flat == "true", f"memory grew by {grew} MB over 160,000 rounds"


def _mutations(text, rnd, n):
    toks = ["(", ")", "[", "]", "{", "}", ":", ",", "=", "fn", "let", "var", "if", "else", "for", "in", "while",
            "return", "class", "\n", "    ", '"', "'", "1e999", "0x", "@", "|", "=>", "..", "#", "\\", "match",
            "case", "::", ";", "->", "not", "and", "lambda", "\t", "\x00", "\u00e9", "${", "}}", "^", "**"]
    for _ in range(n):
        s = list(text)
        for _k in range(rnd.randint(1, 6)):
            pos = rnd.randrange(len(s) + 1)
            op = rnd.random()
            if op < 0.4:
                s.insert(pos, rnd.choice(toks))
            elif op < 0.7 and s:
                del s[min(pos, len(s) - 1)]
            elif s:
                j = rnd.randrange(len(s))
                s[min(pos, len(s) - 1)], s[j] = s[j], s[min(pos, len(s) - 1)]
        yield "".join(s)


def test_fuzz_parser_and_checker_never_crash():
    from apsi.parser import parse
    from apsi.checker import Checker
    from apsi.errors import ApsiError
    from apsi.interpreter import Interpreter
    it = Interpreter()
    rnd = random.Random(1234)
    files = sorted(glob.glob(os.path.join(ROOT, "examples", "*.apsi")))[:25]
    crashes = []
    count = 0
    for f in files:
        text = open(f, encoding="utf-8").read()[:3000]
        for m in _mutations(text, rnd, 24):
            count += 1
            try:
                prog = parse(m)
                Checker(it, os.path.join(ROOT, "examples")).check(prog)
            except (ApsiError, RecursionError):
                pass
            except Exception as e:                            # noqa: BLE001 - the bug this test looks for
                crashes.append(f"{os.path.basename(f)}: {type(e).__name__}: {e}"[:300])
    assert count >= 500
    assert not crashes, f"{len(crashes)} crashes of {count}:\n" + "\n".join(crashes[:10])


def test_fuzz_jsx_fortran_cxx_converters():
    from apsi.jsx import transform, JSXError
    from apsi.fconvert import Converter, FortranError
    from apsi.cxxconvert import Conv, CxxError
    rnd = random.Random(99)
    here = os.path.dirname(os.path.abspath(__file__))
    cases = [(open(os.path.join(here, "jsx_sample.jsx")).read(), lambda t: transform(t), (JSXError,))]
    for f in sorted(glob.glob(os.path.join(here, "fortran_corpus", "*.f90"))):
        cases.append((open(f).read(), lambda t: Converter(t, False, "x.f90").run(), (FortranError,)))
    for f in sorted(glob.glob(os.path.join(here, "cxx_corpus", "*.cpp"))):
        cases.append((open(f).read(), lambda t: Conv(t, "x.cpp").run(), (CxxError,)))
    crashes = []
    for text, fn, ok in cases:
        for m in _mutations(text, rnd, 60):
            try:
                fn(m)
            except ok:
                pass
            except (RecursionError,):
                pass
            except Exception as e:                            # noqa: BLE001
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-1]
                crashes.append(f"{type(e).__name__}: {e} at {os.path.basename(tb.filename)}:{tb.lineno}"[:200])
    assert len(crashes) == 0, f"{len(crashes)} crashes:\n" + "\n".join(crashes[:10])


@pytest.mark.skipif(not os.path.exists("/proc/self/statm") or not __import__("shutil").which("valgrind"),
                    reason="Linux with valgrind")
def test_native_runtime_memcheck_clean(tmp_path):
    """no invalid read, write or free in the runtime while objects, dicts, strings, tensors and closures churn"""
    p = tmp_path / "small.apsi"
    p.write_text(SOAK.replace("range(8)", "range(1)").replace("churn(20000)", "churn(300)"))
    env = dict(os.environ, PYTHONPATH=ROOT)
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", str(p), "-o",
                        str(tmp_path / "o")], cwd=ROOT, capture_output=True, text=True, timeout=900, env=env)
    assert b.returncode == 0, b.stderr[-2000:]
    r = subprocess.run(["valgrind", "--error-exitcode=9", "--leak-check=no", "-q", str(tmp_path / "o" / "small")],
                       capture_output=True, text=True, timeout=500)
    assert r.returncode == 0, r.stderr[-3000:]
