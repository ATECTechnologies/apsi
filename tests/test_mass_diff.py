"""10,000 generated programs (tests/mass_gen.py): each must print the same with `apsi run` and with a native build.

Long (about 2 minutes a batch of 500 cases on a 2-core machine, 20 batches): the full tier (the default) runs the
first 2,000, the all tier every one, the main tier none (tests/tiers.py). APSI_MASS_CASES=N runs the first N cases. Each case is its own test: a
failure names the case, and `python tests/mass_gen.py START 1` prints its program."""
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mass_gen  # noqa: E402

BATCH = 500
from tiers import tier, BUDGET  # noqa: E402
# how many: APSI_MASS_CASES, else the tier's share (tests/tiers.py: none in main, 2,000 in full, all in all);
# APSI_MASS_TESTS=0 turns them off, =1 turns them on in the main tier too
_T = tier()
N = int(os.environ.get("APSI_MASS_CASES") or (10000 if _T == "all" else BUDGET[_T]["mass_diff"] or
                                               (10000 if os.environ.get("APSI_MASS_TESTS") == "1" else 0)))
pytestmark = pytest.mark.skipif(os.environ.get("APSI_MASS_TESTS") == "0" or N == 0,
                                reason="none in this tier (APSI_TEST_TIER=full runs 2,000; APSI_MASS_TESTS=1 turns them on)")

_done = {}


def _lines(text):
    out = {}
    for ln in text.splitlines():
        k, _, rest = ln.partition(" ")
        if k.isdigit():
            out[int(k)] = rest
    return out


def _batch(b, tmp):
    if b in _done:
        return _done[b]
    from apsi.aot.build import build
    start = b * BATCH
    path = os.path.join(tmp, f"mass{b}.apsi")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(mass_gen.program(start, min(BATCH, N - start)))
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    ref = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", path], capture_output=True, text=True,
                         encoding="utf-8", timeout=600, cwd=ROOT, env=env)
    try:
        exe = build(path, os.path.join(tmp, f"mass{b}"), perms=15)
        got = subprocess.run([exe], capture_output=True, text=True, encoding="utf-8", timeout=600).stdout
    except Exception as e:                     # noqa: BLE001 - the whole batch fails, each case says why
        got = None
        err = f"the native build failed: {e}"[:2000]
    _done[b] = (_lines(ref.stdout), _lines(got) if got is not None else err)
    return _done[b]


@pytest.fixture(scope="module")
def mass_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("mass"))


@pytest.mark.parametrize("case", range(N))
def test_case(case, mass_dir):
    ref, got = _batch(case // BATCH, mass_dir)
    assert not isinstance(got, str), got
    assert case in ref, f"apsi run printed nothing for case {case}"
    assert got.get(case) == ref[case], f"case {case} (python tests/mass_gen.py {case} 1)"
