"""Security that does not get in the way: every refusal says which flag allows it and which command lifts it for
every run, a name that does not resolve is a ConnectionError (not a refusal), and `use net` has the same
members (get, post, request, HTTPError) on the bytecode engine and on the own runtime."""
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES = [["run"], ["run", "--python"]]


def _apsi(*a, cwd=None):
    env = dict(os.environ, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-m", "apsi", *a], cwd=cwd or ROOT, capture_output=True, text=True,
                          timeout=600, env=env)


@pytest.mark.parametrize("engine", ENGINES, ids=["own", "bytecode"])
def test_refusals_name_the_flag_and_the_command(engine, tmp_path):
    cases = [
        ("use net\nnet.get(\"https://127.0.0.1:9/\")\n", ["--allow-net", "apsi security unlock net"]),
        ("use env\nprint(env.get(\"HOME\"))\n", ["--allow-env", "apsi security unlock env"]),
    ]
    for k, (src, words) in enumerate(cases):
        p = tmp_path / f"c{k}.apsi"
        p.write_text(src)
        r = _apsi(*engine, "--profile", "strict", str(p))
        assert r.returncode != 0
        assert "PermissionError" in r.stderr, r.stderr
        for w in words:
            assert w in r.stderr, (src, r.stderr)


@pytest.mark.parametrize("engine", ENGINES, ids=["own", "bytecode"])
def test_unknown_host_is_a_connection_error(engine, tmp_path):
    p = tmp_path / "dns.apsi"
    p.write_text("use net\ntry:\n    net.get(\"http://no-such-host.invalid/\")\nexcept PermissionError:\n"
                 "    print(\"refused\")\nexcept ConnectionError as e:\n    print(\"connection\")\n")
    r = _apsi(*engine, "--allow-net", str(p))
    assert r.stdout.strip() == "connection", r.stdout + r.stderr


class _H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/hello":
            b = b"hi"
            self.send_response(200)
            self.send_header("X-T", "7")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    def do_POST(self):
        b = self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(201)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture(scope="module")
def server():
    s = HTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s.server_address[1]
    s.shutdown()


@pytest.mark.parametrize("engine", ENGINES, ids=["own", "bytecode"])
def test_net_module_same_on_both_engines(engine, tmp_path, server):
    p = tmp_path / "n.apsi"
    p.write_text("\n".join([
        "use net",
        f"let r = net.get(\"http://127.0.0.1:{server}/hello\")",
        "print(r.status, r.text(), r.headers[\"X-T\"])",
        f"let q = net.post(\"http://127.0.0.1:{server}/echo\", \"abc\", {{\"Content-Type\": \"text/plain\"}})",
        "print(q.status, q.body)",
        "try:",
        f"    net.get(\"http://127.0.0.1:{server}/missing\")",
        "except net.HTTPError as e:",
        "    print(\"http error\", e.code)", ""]))
    r = _apsi(*engine, "--allow-net=127.0.0.1", str(p))
    assert r.stdout == "200 hi 7\n201 b'abc'\nhttp error 404\n", r.stdout + r.stderr
