"""How many generated cases a test run takes (APSI_TEST_TIER):

  main   about 2,500 tests in all: every hand-written test and a spread sample of the generated ones
  full   up to about 22,000 (the default): the generated suites sampled evenly to fit
  all    every generated case (about 50,000)

The sample is deterministic (every k-th case, over the whole list), so a case keeps its id and a failure can be
run again alone: pytest tests/test_matrix_extra.py -k x_int_123."""
import os

# the share each generated suite gets, per tier (cases; a suite with two tests per case counts each case once)
BUDGET = {
    "main": {"matrix": 300, "matrix_extra": 250, "mass_diff": 0},
    "full": {"matrix": 3784, "matrix_extra": 6000, "mass_diff": 2000},
}


def tier():
    t = (os.environ.get("APSI_TEST_TIER") or "full").strip().lower()
    return t if t in ("main", "full", "all") else "full"


def sample(cases, suite):
    """cases of the generated suite `suite`, thinned evenly to this tier's budget"""
    t = tier()
    if t == "all":
        return list(cases)
    n = BUDGET[t].get(suite)
    if n is None or len(cases) <= n:
        return list(cases)
    if n <= 0:
        return []
    step = len(cases) / n
    return [cases[int(k * step)] for k in range(n)]
