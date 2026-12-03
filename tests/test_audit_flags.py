"""apsi audit prints the exact flags a program needs (A6 of 3.07.2): with them the program runs, and without any
one of them it does not. Constant arguments are evaluated; a value only known at run time is named with its line."""
import http.server
import os
import re
import subprocess
import sys
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, PYTHONPATH=ROOT, HOME=os.environ.get("HOME", "/tmp"), NO_COLOR="1")

PROGRAMS = {
    "os": 'let os = pyimport("os")\nprint(os.getcwd() != "")\n',
    "numpy": 'let np = pyimport("numpy")\nprint(np.ones(2).sum())\n',
    "import": 'import subprocess\nprint(subprocess != none)\n',
    "env": 'let h = getenv("HOME")\nprint(h != none)\n',
    "eval": 'use python\nprint(python.eval("2 ** 5"))\n',
    "const": 'let name = "o" + "s"\nlet m = pyimport(name)\nlet v = "HO" + "ME"\nprint(m.sep != "", getenv(v) != none)\n',
    "mixed": 'let os = pyimport("os")\nlet j = pyimport("json")\nlet t = read_text("p.apsi")\n'
             'let page = http_get(f"http://127.0.0.1:{PORT}/x")\nprint(len(t) > 0, page, getenv("HOME") != none)\n',
}


@pytest.fixture(scope="module")
def server():
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv.server_address[1]
    srv.shutdown()


def _audit(path):
    r = subprocess.run([sys.executable, "-m", "apsi", "audit", str(path)], capture_output=True, text=True, env=ENV,
                       timeout=120)
    m = re.search(r"minimal flags: (.*)", r.stdout)
    assert m, r.stdout + r.stderr
    return [] if m.group(1).startswith("none") else m.group(1).split(), r.stdout


def _run(path, flags):
    return subprocess.run([sys.executable, "-m", "apsi", "run", *flags, str(path)], capture_output=True, text=True,
                          env=ENV, timeout=120, cwd=os.path.dirname(path))


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_flags_are_exact(name, tmp_path, server):
    p = tmp_path / "p.apsi"
    p.write_text(PROGRAMS[name].replace("{PORT}", str(server)), encoding="utf-8")
    flags, out = _audit(p)
    assert flags, out
    r = _run(str(p), flags)
    assert r.returncode == 0, (flags, r.stderr)
    for i in range(len(flags)):
        less = flags[:i] + flags[i + 1:]
        assert _run(str(p), less).returncode != 0, (name, flags[i], "is not needed")
    if flags[0] == "--allow-python=all":                      # =all is needed, not only --allow-python
        assert _run(str(p), ["--allow-python"] + flags[1:]).returncode != 0


def test_reading_files_needs_no_flag(tmp_path):
    p = tmp_path / "p.apsi"
    p.write_text('print(len(read_text("p.apsi")) > 0)\n', encoding="utf-8")
    flags, out = _audit(p)
    assert flags == [] and "allowed by the standard profile" in out


def test_run_time_values_are_named_with_their_line(tmp_path):
    p = tmp_path / "p.apsi"
    p.write_text('let m = args()[0] if len(args()) > 0 else "os"\nlet x = pyimport(m)\n', encoding="utf-8")
    flags, out = _audit(p)
    assert "line    2: not known before running" in out and "--allow-python=all covers it" in out
    assert flags == ["--allow-python=all"]
