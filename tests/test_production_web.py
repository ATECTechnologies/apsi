"""app.production() on both engines (the domain from APSI_DOMAIN, https enforced, Cloudflare's ranges believed,
gzip, /health), PORT for app.run(), and `apsi loadtest` against a real server: percentiles and a histogram."""
import json
import os
import socket
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROD = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_production.apsi")).read() \
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_production.apsi")) else None


@pytest.mark.parametrize("engine", [["run"], ["run", "--python"]], ids=["own", "bytecode"])
def test_production(engine, tmp_path):
    p = tmp_path / "prod.apsi"
    p.write_text(PROD)
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_DOMAIN="example.com")
    r = subprocess.run([sys.executable, "-m", "apsi", *engine, str(p)], capture_output=True, text=True, timeout=900,
                       env=env)
    lines = r.stdout.splitlines()
    assert lines[:4] == ["308 https://example.com/", '200 {"client": "198.51.100.7", "scheme": "https"} true', "421",
                         "308 https://www.example.com/"], r.stdout + r.stderr
    assert lines[4].startswith("200 gzip")
    assert lines[5:] == ['200 {"client": "2001:db8::1", "scheme": "https"}', "200"]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_port_from_env_and_loadtest(tmp_path):
    p = tmp_path / "srv.apsi"
    p.write_text("use web\nlet app = server(name=\"b\", log=false)\napp.get(\"/\", fn(req) => {\"ok\": true})\napp.run()\n")
    port = _free_port()
    env = dict(os.environ, PYTHONPATH=ROOT, PORT=str(port))
    srv = subprocess.Popen([sys.executable, "-m", "apsi", "run", f"--allow-net=:{port}", str(p)], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        t0 = time.time()
        while time.time() - t0 < 600:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if srv.poll() is not None:
                    pytest.fail(srv.stderr.read().decode())
                time.sleep(0.5)
        r = subprocess.run([sys.executable, "-m", "apsi", "loadtest", f"http://127.0.0.1:{port}/", "-c", "8", "-d",
                            "1.5", "-p", "1", "--json"], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, PYTHONPATH=ROOT))
        res = json.loads(r.stdout)
        assert res["requests"] > 100 and res["status"] == {"200": res["requests"]} and not res["errors"]
        lm = res["latency_ms"]
        assert lm["min"] <= lm["p50"] <= lm["p99"] <= lm["p99.9"] <= lm["max"]
        assert sum(c for _e, c in res["histogram"]) == res["requests"]
    finally:
        srv.terminate()
        srv.wait(timeout=30)
