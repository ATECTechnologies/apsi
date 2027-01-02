"""Warnings (apsi/lint.py): each code fires on its pattern and stays quiet on the look-alikes that are fine."""
import json
import os
import subprocess
import sys

import pytest

from apsi.lint import lint_source

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def codes(src):
    return [w.code for w in lint_source(src)]


FIRES = [
    ("W101", "fn f():\n    return 1\n    print(2)\n"),
    ("W101", "for i in range(3):\n    break\n    print(i)\n"),
    ("W101", "fn f():\n    raise ValueError('x')\n    let y = 2\n"),
    ("W102", "fn f(x: Int) -> Int:\n    if x > 0:\n        return 1\n"),
    ("W102", "fn f(x) -> Str:\n    print(x)\n"),
    ("W103", "var n = 0\nwhile n < 3:\n    print(n)\n"),
    ("W104", "let s = 'a' + 1\n"),
    ("W104", "let s = 1 + 'a'\n"),
    ("W104", "let s = 'a' * 'b'\n"),
    ("W104", "let s = 'a' - 'b'\n"),
    ("W104", "let t = 5 / 0\n"),
    ("W104", "let t = 5.0 // 0\n"),
    ("W104", "let t = none + 1\n"),
    ("W105", "use pycompat\ndef f(a=[]):\n    a.append(1)\n"),
    ("W106", "let s = ' a '\ns.strip()\n"),
    ("W106", "let s = 'a'\ns.upper()\n"),
    ("W106", "sorted([3, 1])\n"),
    ("W107", "let x = 3\nlet q = x is 1\n"),
    ("W107", "let x = 'a'\nlet q = x is not 'a'\n"),
    ("W108", "let d = {'a': 1, 'a': 2}\n"),
    ("W109", "var n = 1\nn = n\n"),
    ("W111", "try:\n    print(1)\nexcept:\n    pass\n"),
]


@pytest.mark.parametrize("code,src", FIRES)
def test_fires(code, src):
    assert code in codes(src), (code, codes(src))


QUIET = [
    "fn f():\n    return 1\n",
    "fn f(x: Int) -> Int:\n    if x > 0:\n        return 1\n    else:\n        return 2\n",
    "fn f(x: Int) -> Int:\n    if x > 0:\n        return 1\n    raise ValueError('neg')\n",
    "fn f(x: Int) -> Int:\n    while true:\n        x += 1\n        if x > 9:\n            return x\n",
    "fn f(x: Int) -> Int:\n    match x:\n        case 0: return 1\n        case _: return 2\n",
    "fn f(x: Int) -> Int = x + 1\n",
    "fn f(n: Int) -> Int:\n    yield n\n",
    "fn f() -> none:\n    print(1)\n",
    "var n = 0\nwhile n < 3:\n    n += 1\n",
    "var n = 0\nwhile n < 3:\n    if n: break\n    print(n)\n",
    "var n = 0\nfn bump():\n    global n\n    n += 1\nwhile n < 3:\n    bump()\n",
    "let q = [1]\nwhile q:\n    q.pop()\n",
    "let s = 'a' * 3\n",
    "let s = 'a%d' % 3\n",
    "let s = 'a' + 'b'\n",
    "let t = tensor([1.0]) / 0\n",
    "try:\n    let t = 1 / 0\nexcept ZeroDivisionError:\n    print('ok')\n",
    "fn f(a=[]):\n    a.append(1)\n",                  # Apsi makes a new list for each call
    "let s = ' a '\nlet t = s.strip()\n",
    "win.title('my window')\n",
    "let x = 3\nlet q = x is none\n",
    "let d = {'a': 1, 'b': 2}\n",
    "try:\n    print(1)\nexcept ValueError:\n    pass\n",
    "try:\n    print(1)\nexcept:\n    print('failed')\n",
]


@pytest.mark.parametrize("src", QUIET)
def test_quiet(src):
    assert codes(src) == [], codes(src)


def test_allow_comment_and_env(monkeypatch):
    assert codes("let t = 5 / 0   # apsi: allow W104\n") == []
    assert codes("# apsi: allow W104\nlet t = 5 / 0\nlet u = 1 / 0\n") == []
    monkeypatch.setenv("APSI_ALLOW", "W104")
    assert codes("let t = 5 / 0\n") == []


def test_check_prints_warnings_and_json(tmp_path):
    f = tmp_path / "w.apsi"
    f.write_text("fn f():\n    return 1\n    print(2)\n")
    r = subprocess.run([sys.executable, "-m", "apsi", "check", str(f)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "warning: this line never runs" in r.stderr and "1 warning" in r.stdout
    r = subprocess.run([sys.executable, "-m", "apsi", "check", "--strict", str(f)], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 1
    r = subprocess.run([sys.executable, "-m", "apsi", "check", "--json", str(f)], cwd=ROOT, capture_output=True,
                       text=True)
    d = json.loads(r.stdout)
    assert d["warnings"] == 1 and d["diagnostics"][0]["code"] == "W101"


ERROR_KINDS = [
    ("let xs = [1, 2]\nprint(xs[5])\n", "IndexError: index out of range"),
    ("print(1 / 0)\n", "ZeroDivisionError: division by zero"),
    ("let d = {'a': 1}\nprint(d['b'])\n", "KeyError: key not found"),
    ("print('a' * 'b')\n", "TypeError: can't multiply"),
    ("let xs = [1]\nprint(xs.lenght)\n", "AttributeError: List has no attribute 'lenght'"),
    ("raise ValueError('speed must be positive')\n", "ValueError: speed must be positive"),
    ("fn f(n): return f(n + 1)\nf(0)\n", "RecursionError: maximum recursion depth exceeded"),
]


@pytest.mark.parametrize("src,want", ERROR_KINDS)
def test_error_report_names_the_kind(tmp_path, src, want):
    f = tmp_path / "e.apsi"
    f.write_text(src)
    r = subprocess.run([sys.executable, "-m", "apsi", "run", str(f)], cwd=ROOT, capture_output=True, text=True,
                       env=dict(os.environ, APSI_RUN="python"), timeout=600)
    assert r.returncode != 0 and want in r.stderr, r.stderr
