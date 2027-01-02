"""The case matrix (tests/matrix_cases.py): about 1,900 generated programs with the output Python's semantics give,
each run on the bytecode engine (in this process) and on Apsi's own runtime (machine code; the cases go in batches
of 320, one program each, so the whole matrix costs a few builds). One test per case and engine."""
import contextlib
import io
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matrix_cases import all_cases  # noqa: E402

from tiers import sample  # noqa: E402
CASES = sample(all_cases(), "matrix")                # (APSI_TEST_TIER: tests/tiers.py)
BATCH = 320
INDEX = {cid: k for k, (cid, _s, _w) in enumerate(CASES)}


@pytest.mark.parametrize("cid,src,want", CASES, ids=[c[0] for c in CASES])
def test_bytecode_engine(cid, src, want):
    from apsi.interpreter import Interpreter
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        Interpreter().run(src, f"<{cid}>")
    assert buf.getvalue().strip() == want.strip(), src


def _batch_source(cs):
    out = []
    for k, (cid, src, _want) in enumerate(cs):
        body = "\n".join("        " + ln for ln in src.split("\n"))
        out.append(f"fn __case_{k}():\n    print(\"@@{cid}\")\n    try:\n{body}\n    except Exception as e:\n"
                   f"        print(\"EXC\", type(e))\n__case_{k}()\n")
    return "\n".join(out)


_RESULTS = {}


def _own_runtime(b, tmp_dir):
    if b not in _RESULTS:
        cs = CASES[b * BATCH:(b + 1) * BATCH]
        p = os.path.join(tmp_dir, f"matrix_{len(CASES)}_{b}.apsi")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(_batch_source(cs))
        env = dict(os.environ, PYTHONPATH=ROOT)
        r = subprocess.run([sys.executable, "-m", "apsi", "run", p], capture_output=True, text=True, timeout=1500,
                           env=env, cwd=tmp_dir)
        got, cur = {}, None
        for ln in r.stdout.splitlines():
            if ln.startswith("@@"):
                cur = ln[2:]
                got[cur] = []
            elif cur is not None:
                got[cur].append(ln)
        _RESULTS[b] = (got, r.returncode, r.stderr[-2000:])
    return _RESULTS[b]


@pytest.fixture(scope="session")
def matrix_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("matrix"))


@pytest.mark.parametrize("cid,src,want", CASES, ids=[c[0] for c in CASES])
def test_own_runtime(cid, src, want, matrix_dir):
    got, rc, err = _own_runtime(INDEX[cid] // BATCH, matrix_dir)
    assert cid in got, f"the batch stopped before this case (exit {rc}): {err}"
    assert "\n".join(got[cid]).strip() == want.strip(), src
