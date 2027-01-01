"""x == none for an object whose class has no __eq__ (a tree's links): no attribute lookup, the answer is false;
a class with __eq__, and one given __eq__ later, still decide (own runtime and bytecode engine agree)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = """class A:
    fn __init__(self, v):
        self.v = v
class B:
    fn __init__(self, v):
        self.v = v
    fn __eq__(self, o):
        return o == none or (isinstance(o, B) and o.v == self.v)
class C(B):
    pass
print(A(1) == none, none == A(1), A(1) == 3, A(1) != none, B(1) == none, none == B(2), B(1) == B(1), B(1) == 5)
print(C(1) == none, C(2) == C(2))
A.__eq__ = fn(self, o) => true
print(A(1) == none, A(1) == 3)
"""
WANT = "false false false true true true true false\ntrue true\ntrue true\n"


@pytest.mark.parametrize("engine", [["run"], ["run", "--python"]], ids=["own", "bytecode"])
def test_eq_with_and_without_eq_method(engine, tmp_path):
    p = tmp_path / "eq.apsi"
    p.write_text(SRC)
    r = subprocess.run([sys.executable, "-m", "apsi", *engine, str(p)], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.stdout == WANT, r.stdout + r.stderr
