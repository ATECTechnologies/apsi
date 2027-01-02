"""apsi check --json: every diagnostic as data (file, line, column, kind, message, the line, suggestion / fix /
hint when there is one), for editors, CI and AI tools; exit 1 when there are errors, 0 when none."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _check(p):
    r = subprocess.run([sys.executable, "-m", "apsi", "check", "--json", str(p)], capture_output=True, text=True,
                       timeout=120, env=dict(os.environ, PYTHONPATH=ROOT))
    return r.returncode, json.loads(r.stdout)


def test_errors_as_data(tmp_path):
    p = tmp_path / "e.apsi"
    p.write_text("let x = lenn([1])\nprint(undefined_name)\nfn f(a: Int) -> Int = a\nprint(f(1, 2))\nprint(env)\n")
    rc, d = _check(p)
    assert rc == 1 and d["errors"] == 4
    a, b, c, e = d["diagnostics"]
    assert (a["line"], a["column"], a["kind"], a["suggestion"], a["source"]) == (1, 9, "NameError", "len",
                                                                               "let x = lenn([1])")
    assert b["kind"] == "NameError" and "suggestion" not in b
    assert c["kind"] == "TypeError" and c["line"] == 4
    assert e["fix"] == "use env"


def test_clean_file(tmp_path):
    p = tmp_path / "ok.apsi"
    p.write_text("print(1 + 2)\n")
    assert _check(p) == (0, {"files": 1, "errors": 0, "warnings": 0, "diagnostics": []})
