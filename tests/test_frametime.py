"""use frametime: average fps, 1% / 0.1% lows (the slowest frames' average), p99 / p99.9, hitches and a histogram;
the same numbers on both engines."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests")


@pytest.mark.parametrize("engine", [["run"], ["run", "--python"]], ids=["own", "bytecode"])
def test_frame_stats(engine):
    r = subprocess.run([sys.executable, "-m", "apsi", *engine, os.path.join(HERE, "frametime_case.apsi")],
                       capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.stdout == open(os.path.join(HERE, "frametime_case.expected")).read(), r.stderr
