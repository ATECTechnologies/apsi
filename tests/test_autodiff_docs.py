"""Every autodiff function documents itself fully (A3 of 3.07.2), and the examples in that documentation run and
print what the documentation says they print."""
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
NAMES = ["grad", "value_and_grad", "derivative", "jacobian", "hessian", "laplace", "stop_gradient"]


def _doc(name):
    from apsi import stdlib
    return getattr(stdlib, name).__doc__


@pytest.mark.parametrize("name", NAMES)
def test_full_documentation(name):
    d = _doc(name)
    assert d.startswith(name + "(")
    for part in ("Parameters", "Returns", "Example", "Module:", "See also:"):
        assert part in d, (name, part)


@pytest.mark.parametrize("name", NAMES)
def test_examples_print_what_they_say(name, tmp_path):
    d = _doc(name)
    block = d.split("Example", 1)[1].split("Module:", 1)[0]
    lines = [ln[6:] if ln.startswith("      ") else ln.strip() for ln in block.splitlines() if ln.strip()]
    code = "\n".join(lines) + "\n"
    want = [ln.split("#", 1)[1].strip() for ln in lines if ln.startswith("print(") and "#" in ln]
    (tmp_path / "ex.apsi").write_text(code, encoding="utf-8")
    for engine in (["--python"], ["--engine", "interp"]):
        r = subprocess.run([sys.executable, "-m", "apsi", "run", *engine, str(tmp_path / "ex.apsi")],
                           capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
        assert r.returncode == 0, r.stderr
        got = re.split(r"\n(?! )", r.stdout.strip())          # a printed matrix continues on lines with a space
        got = [" ".join(g.split()) for g in got]
        assert len(got) == len(want), (got, want)
        for g, w in zip(got, want):
            assert w.startswith(g), (name, g, w)


def test_repl_doc_value_and_grad_shows_the_description():
    r = subprocess.run([sys.executable, "-m", "apsi", "repl"], input=":doc value_and_grad\n:doc len\n",
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
    assert "value and its gradient in one pass" in r.stdout
    assert "the 1-D tensor [1.]" in r.stdout and "[[-2.]]" in r.stdout
    assert "_len" not in r.stdout
