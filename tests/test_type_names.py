"""Every type that :type and :vars print parses back as an annotation meaning the same type (A1 of 3.07.2)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

EXPRS = ["1", "1.5", "true", '"s"', "none", "3m", "2.0m/1s", "tensor([1.0, 2.0])", "tensor([[1, 2], [3, 4]])",
         "tensor([true, false])", "tensor([1.0, 2.0]) * 1kg", "tensor(3.0)", "[1]", "(1, 2)", '{"a": 1}',
         "record(a=1)", "0..3", "math", "fn(x) => x", "Pt(1.0)", 'b"x"', "{1, 2}", 'bytearray(b"x")',
         'tensor([1.0], "float32")', 'tensor([1], "int32")', 'tensor([1.0], "bfloat16")', 'tensor([1.0], "float16")',
         "tensor([[1.0]]) * 1m", "1.0 +- 0.1", "zeros(2, 3, 4)"]
PRE = "use math\nstruct Pt:\n    x: Float\n"


def _type_of(expr):
    from apsi.interpreter import Interpreter
    from apsi.fmt import type_name
    env = Interpreter().run(PRE + f"let vv = {expr}\n", "<t>")
    return type_name(env.vars["vv"])


@pytest.mark.parametrize("expr", EXPRS)
def test_printed_type_parses_back(expr, tmp_path):
    t = _type_of(expr)
    p = tmp_path / "t.apsi"
    p.write_text(PRE + f"let x: {t} = {expr}\nfn f(a: {t}) -> {t}:\n    return a\nprint(type(f(x)) == type(x))\n",
                 encoding="utf-8")
    for engine in (["--python"], ["--engine", "interp"]):
        r = subprocess.run([sys.executable, "-m", "apsi", "run", *engine, str(p)], capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
        assert r.returncode == 0, (t, engine, r.stderr)
        assert r.stdout.strip().endswith("true"), (t, engine, r.stdout)


def test_shape_suffix_only_in_types(tmp_path):
    p = tmp_path / "t.apsi"
    p.write_text("let a = 2x3\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "apsi", "run", str(p)], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
    assert r.returncode != 0 and "unknown unit 'x3'" in r.stderr
