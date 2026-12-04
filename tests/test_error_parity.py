"""A program that stops on an error prints the same report under `apsi run` (the Python host) and under Apsi's own
runtime (`apsi run --aot`): the same file name as given, line, column, words, caret and call trace. Caught errors
(`except KeyError as e: print(e)`) print the same text too. Each program in tests/error_parity is run both ways."""
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASES = os.path.join(HERE, "error_parity")
PROGRAMS = sorted(f for f in os.listdir(CASES) if f.endswith(".apsi"))

pytestmark = pytest.mark.skipif(not (shutil.which("clang") or shutil.which("gcc")), reason="no C compiler")


def _run(flag, name, tmp):
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_CACHE=str(tmp / "cache"), NO_COLOR="1")
    env.pop("APSI_RUN", None)
    p = subprocess.run([sys.executable, "-m", "apsi", "run", flag, name], cwd=CASES, env=env,
                       capture_output=True, text=True, timeout=600)
    text = p.stdout + p.stderr
    return p.returncode, re.sub(r"\[\d+ nested calls\]", "[N nested calls]", text)   # stack depth differs


@pytest.mark.parametrize("name", PROGRAMS)
def test_same_error_report(name, tmp_path_factory):
    tmp = tmp_path_factory.getbasetemp()
    host = _run("--python", name, tmp)
    own = _run("--aot", name, tmp)
    assert "needs the Python host" not in own[1], own[1]
    assert own == host, f"\n--- apsi run\n{host[1]}\n--- own runtime\n{own[1]}"
