"""async fn / await on every engine: the compiled host, the interpreter (--engine interp) and the own runtime use
Apsi's own asyncio and print the same, with no --allow-python."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = os.path.join(ROOT, "tests", "native_aot", "async_with_for_tasks.apsi")
COOK = os.path.join(ROOT, "examples", "cookbook", "13_async.apsi")


def _run(*args):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "apsi", "run", *args], capture_output=True, text=True, env=env,
                          timeout=120)


@pytest.mark.parametrize("engine", [["--python"], ["--engine", "interp"]])
def test_async_program(engine):
    with open(PROG[:-5] + ".expected", encoding="utf-8") as f:
        want = f.read()
    r = _run(*engine, PROG)
    assert r.returncode == 0, r.stderr
    assert r.stdout == want


@pytest.mark.parametrize("engine", [["--python"], ["--engine", "interp"]])
def test_cookbook_async_needs_no_python(engine):
    r = _run(*engine, COOK)
    assert r.returncode == 0, r.stderr
    assert r.stdout == '["a done", "b done"]\n'
    assert "Guard" not in r.stderr


def test_await_outside_async_fn_is_a_clear_error():
    import tempfile
    d = tempfile.mkdtemp()
    p = os.path.join(d, "a.apsi")
    with open(p, "w", encoding="utf-8") as f:
        f.write("import asyncio\nasync fn f():\n    return 1\nlet t = asyncio.create_task(f())\n")
    r = _run("--engine", "interp", p)
    assert r.returncode != 0
    assert "no running event loop: start one with asyncio.run(main())" in r.stderr
