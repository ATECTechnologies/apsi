"""17,673 more generated cases (tests/matrix_extra.py) on the bytecode engine and on the own runtime (batches of
1,000 cases, one program each). The same checks as tests/test_matrix.py, wider: eight times the numbers, strings,
lists and dicts with another seed, and tensors, derivatives, units, sets, generators, number formats, nested data
and training loops."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_matrix as M  # noqa: E402
from matrix_extra import extra_cases  # noqa: E402

from tiers import sample  # noqa: E402
CASES = sample(extra_cases(), "matrix_extra")        # (APSI_TEST_TIER: tests/tiers.py)
BATCH = 1000
INDEX = {cid: k for k, (cid, _s, _w) in enumerate(CASES)}
_RESULTS = {}


@pytest.mark.parametrize("cid,src,want", CASES, ids=[c[0] for c in CASES])
def test_bytecode_engine(cid, src, want):
    M.test_bytecode_engine(cid, src, want)


@pytest.fixture(scope="session")
def extra_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("matrix_extra"))


@pytest.mark.parametrize("cid,src,want", CASES, ids=[c[0] for c in CASES])
def test_own_runtime(cid, src, want, extra_dir):
    b = INDEX[cid] // BATCH
    if b not in _RESULTS:
        saved = (M.CASES, M.BATCH, M._RESULTS)
        try:
            M.CASES, M.BATCH, M._RESULTS = CASES, BATCH, {}
            _RESULTS[b] = M._own_runtime(b, extra_dir)
        finally:
            M.CASES, M.BATCH, M._RESULTS = saved
    got, rc, err = _RESULTS[b]
    assert cid in got, f"the batch stopped before this case (exit {rc}): {err}"
    assert "\n".join(got[cid]).strip() == want.strip(), src
