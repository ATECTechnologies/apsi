"""`python` is a real, fully documented module whose members work under the permission rules; a use of Python
without the needed permission names the exact flag (A4 of 3.07.2)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEMBERS = ["pyimport", "import_", "pyfrom", "get", "call", "eval", "pymodule", "version", "to_torch", "from_torch",
           "to_py", "from_py"]


def run(tmp_path, src, *flags):
    p = tmp_path / "p.apsi"
    p.write_text(src, encoding="utf-8")
    return subprocess.run([sys.executable, "-m", "apsi", "run", *flags, str(p)], capture_output=True, text=True,
                          env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)


def test_members_work(tmp_path):
    r = run(tmp_path, 'import python\nprint(python.call("math", "gcd", 12, 18))\nprint(python.get("collections", '
                      '"Counter")("abca")["a"])\nprint(python.import_("json").dumps([1]))\nprint(len(python.version) > 2)\n'
                      'print(python.from_py({"value": 2.0, "unit": "m"}))\n')
    assert r.returncode == 0, r.stderr
    assert r.stdout.split("\n")[:5] == ["6", "2", "[1]", "true", "2.0 m"]


def test_eval_needs_allow_python_all(tmp_path):
    src = 'use python\nprint(python.eval("2 ** 10"))\n'
    for flags in ((), ("--allow-python",)):
        r = run(tmp_path, src, *flags)
        assert r.returncode != 0 and "python.eval() " in r.stderr and "--allow-python=all" in r.stderr, r.stderr
    r = run(tmp_path, src, "--allow-python=all")
    assert r.returncode == 0 and r.stdout == "1024\n", r.stderr


@pytest.mark.parametrize("module,flag", [("toml_not_installed_x", "--allow-python"), ("os", "--allow-python=all"),
                                         ("subprocess", "--allow-python=all")])
def test_missing_permission_names_the_exact_flag(tmp_path, module, flag):
    r = run(tmp_path, f'let m = pyimport("{module}")\n')
    assert r.returncode != 0
    assert f"needs {flag} (or --allow-all)" in r.stderr, r.stderr


def test_every_member_is_documented():
    from apsi.interpreter import Interpreter
    from apsi.repl import _docstring
    mods = Interpreter().modules["python"]
    for name in MEMBERS:
        assert name in mods, name
        if callable(mods[name]):
            d = _docstring(mods[name])
            assert d and len(d) > 40, name


def test_doc_python_lists_members_and_use_without_import_says_how(tmp_path):
    r = subprocess.run([sys.executable, "-m", "apsi", "repl"], input="import python\n:doc python\n",
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
    for name in MEMBERS:
        assert f"    {name} " in r.stdout, name
    r = run(tmp_path, 'print(python.eval("1+1"))\n')
    assert "'python' is a module: write `use python` (or `import python`) first" in r.stderr
