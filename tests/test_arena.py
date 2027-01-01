"""use arena: memory managed by hand, safely (bounds, capacity, use after reset), the same on both engines."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("engine", [["run"], ["run", "--python"]], ids=["own", "bytecode"])
def test_arena(engine):
    r = subprocess.run([sys.executable, "-m", "apsi", *engine, os.path.join(ROOT, "tests", "arena_case.apsi")],
                       capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.stdout == open(os.path.join(ROOT, "tests", "arena_case.expected")).read(), r.stderr
