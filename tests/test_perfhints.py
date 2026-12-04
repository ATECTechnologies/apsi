"""Speed hints (apsi/perfhints.py): loops that compute what a built-in function does get one hint line; loops the
compiler replaces, loops in @native / @gpu functions and ordinary physics loops get none."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from apsi.parser import parse  # noqa: E402
from apsi.perfhints import hints, SOFTMAX, LAYERNORM, CONV, REDUCE  # noqa: E402


def test_each_kind_of_loop_gets_its_hint():
    src = open(os.path.join(HERE, "perfhints", "loops.apsi"), encoding="utf-8").read()
    got = [(ln, msg) for ln, _, msg in hints(parse(src))]
    assert got == [(3, SOFTMAX), (12, LAYERNORM), (25, CONV), (31, REDUCE)]


def test_compiled_functions_and_data_loops_get_none():
    src = ("@native\nfn f(n: Int) -> Float:\n    let x = zeros(n)\n    var s = 0.0\n    for i in 0..n:\n"
           "        s += x[i]\n    return s\n"
           "var rows = 0\nfor b in [[1, 2], [3]]:\n    rows += len(b)\n")
    assert hints(parse(src)) == []
