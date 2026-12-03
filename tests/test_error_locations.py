"""Errors point at the exact place: the line and column of the expression that failed, inside f-strings too and
for the one call of several on a line that failed. Checked on the host (compiled), the interpreter engine and the
own runtime (a native build)."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (program, (line, col) the checker reports or None when the checker passes it, (line, col) at run time)
CASES = [
    ("let a = 1\nlet b = 2\n\n\nlet c = 3\nprint(f\"value: {a + b} and {now()}\")\n", (6, 29), (6, 29)),
    ("let x = 5m\nlet y = 2s\n\n\n\nprint(f\"bad {x + y}\")\n", (6, 16), (6, 16)),
    ("let g = record(n=5)\nlet a = 1\n\n\nprint(f\"value: {a + 1} and {len(g.n)}\")\n", None, (5, 29)),
    ("let links = [1, 2]\nlet g3 = record(edges=5)\nprint(\"edges:\", len(links), \"...\", len(g3.edges))\n",
     None, (3, 36)),
    ("let a = [1]\nlet b = 7\nprint(len(a), len(a), len(b))\n", None, (3, 23)),
    ("let s = \"abc\"\nlet n = 3\nprint(f\"\"\"x\n{s.upper()} {n.upper()}\"\"\")\n", None, (4, 16)),
    # destructuring: a wrong number of elements at the pattern that does not fit
    ("let q = 1\nlet (u, [v, w]) = (1, [2, 3, 4])\n", None, (2, 9)),
    ("let a = 1\nlet {zz} = record(a=1)\n", None, (2, 5)),
    ("for (i, x) in [(1, 2, 3)]:\n    print(i)\n", None, (1, 5)),
    ("let a, b = [1, 2, 3]\n", None, (1, 5)),
    ("let h, *t, z = [1]\n", None, (1, 5)),
]


def _loc(text, name):
    m = re.search(re.escape(name) + r":(\d+):(\d+):", text)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _run(args, cwd):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "apsi"] + args, capture_output=True, text=True, cwd=cwd, env=env,
                          timeout=300)


@pytest.mark.parametrize("i", range(len(CASES)))
def test_host_and_interpreter(i, tmp_path):
    src, at_check, at_run = CASES[i]
    (tmp_path / "p.apsi").write_text(src, encoding="utf-8")
    if at_check is not None:
        r = _run(["run", "--python", "p.apsi"], tmp_path)
        assert _loc(r.stderr, "p.apsi") == at_check, r.stderr
    for extra in (["--python"], ["--engine", "interp"]):
        r = _run(["run", "--no-check"] + extra + ["p.apsi"], tmp_path)
        assert r.returncode != 0
        assert _loc(r.stderr, "p.apsi") == at_run, (extra, r.stderr)


def _cc():
    try:
        from apsi.aot.build import find_cc
        return find_cc()
    except Exception:
        return shutil.which("clang") or shutil.which("gcc")


@pytest.mark.skipif(_cc() is None, reason="no C compiler")
def test_own_runtime():
    from apsi.aot.build import build
    d = tempfile.mkdtemp()
    for i, (src, at_check, at_run) in enumerate(CASES):
        if at_check is not None:
            continue                                    # the checker stops these before a build
        p = os.path.join(d, f"p{i}.apsi")
        with open(p, "w", encoding="utf-8") as f:
            f.write(src)
        exe = build(p, os.path.join(d, f"p{i}"))
        r = subprocess.run([exe], capture_output=True, text=True, cwd=d, timeout=60)
        assert r.returncode != 0
        assert _loc(r.stderr, f"p{i}.apsi") == at_run, r.stderr
