"""Every "did you mean" names something that exists in that exact place and works there (A5 of 3.07.2): the
program with the suggestion applied runs. Checked on each suggestion path, on both engines."""
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (program with one wrong name, the wrong name)
CASES = [
    ("fn add(a, b) = a + b\nprint(ad(1, 2))\n", "ad"),                                     # a global name
    ("use python\nprint(python.pyimprt(\"math\").sqrt(4.0))\n", "pyimprt"),              # a module member
    ("use math\nprint(math.sqroot(4.0))\n", "sqroot"),
    ("let r = record(width=2.0)\nprint(r.widht)\n", "widht"),                            # a record field
    ("struct P:\n    x: Float\n    fn norm(self) = abs(self.x)\nprint(P(-2.0).nrom())\n", "nrom"),   # a method
    ("struct P:\n    speed: Float\nprint(P(1.0).sped)\n", "sped"),                        # a struct field
    ("class Dog:\n    fn __init__(self, name):\n        self.name = name\nprint(Dog(\"a\").nmae)\n", "nmae"),
    ("let s = \"abc\"\nprint(s.uppr())\n", "uppr"),                                     # a method of a text
    ("let xs = [3, 1]\nxs.apend(2)\nprint(xs)\n", "apend"),
    ("from math import sqr\nprint(sqr(4.0))\n", "sqr"),                                  # a public name
    ("let t = tensor([1.0, 2.0])\nprint(t.sum())\nprint(lenn(t))\n", "lenn"),
    ("let d = {\"a\": 1}\nprint(d.kyes())\n", "kyes"),
]


def run(tmp_path, src, *flags):
    p = tmp_path / "p.apsi"
    p.write_text(src, encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "apsi", "run", *flags, str(p)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)


@pytest.mark.parametrize("i", range(len(CASES)))
@pytest.mark.parametrize("engine", [["--python"], ["--python", "--no-check"], ["--engine", "interp", "--no-check"]])
def test_suggestion_works_where_it_is_made(i, engine, tmp_path):
    src, wrong = CASES[i]
    r = run(tmp_path, src, *engine)
    assert r.returncode != 0
    m = re.search(r"did you mean '([^']+)'", r.stderr)
    assert m, r.stderr
    fixed = re.sub(rf"\b{re.escape(wrong)}\b", m.group(1), src)
    r2 = run(tmp_path, fixed, *engine)
    assert r2.returncode == 0, (m.group(1), r2.stderr)


def test_blocked_attributes_are_never_suggested(tmp_path):
    r = run(tmp_path, "let t = tensor([1.0])\nprint(t.tofil(\"x\"))\n")
    assert r.returncode != 0 and "did you mean" not in r.stderr, r.stderr


def test_cli_and_repl_command_suggestions_exist():
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "apsi", "tset"], capture_output=True, text=True, env=env, timeout=60)
    sugg = re.search(r"did you mean: (.*)", r.stderr).group(1).split(", ")
    for s in sugg:
        h = subprocess.run([sys.executable, "-m", "apsi", s, "--help"], capture_output=True, text=True, env=env,
                           timeout=60)
        assert h.returncode == 0, s
    r = subprocess.run([sys.executable, "-m", "apsi", "repl"], input=":dco len\n", capture_output=True, text=True,
                       env=env, timeout=60)
    assert "did you mean :doc?" in r.stdout
