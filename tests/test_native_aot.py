"""The native backend (apsi build --native): each program prints exactly what `apsi run` prints."""
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = os.path.dirname(__file__)
PROGS = sorted(glob.glob(os.path.join(HERE, "native_aot", "*.apsi")))
def _cc():
    try:
        from apsi.aot.build import find_cc
        return find_cc()                 # the bundled / fetched toolchain on Windows, clang or gcc elsewhere
    except Exception:
        return shutil.which("clang") or shutil.which("gcc")


CC = _cc()


@pytest.mark.skipif(CC is None, reason="no C compiler")
@pytest.mark.parametrize("prog", PROGS, ids=[os.path.basename(p) for p in PROGS])
def test_native_matches_run(prog, tmp_path):
    from apsi.aot.build import build
    exe = build(prog, str(tmp_path / "prog"))
    env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", prog], capture_output=True, text=True,
                          cwd=str(tmp_path), env=env)                 # files a program writes stay in tmp_path
    got = subprocess.run([exe], capture_output=True, text=True, cwd=str(tmp_path))
    assert got.stdout == want.stdout
    assert got.returncode == want.returncode
    expected = os.path.splitext(prog)[0] + ".expected"      # what a program must print, on both backends
    if os.path.exists(expected):
        with open(expected, encoding="utf-8") as f:
            assert got.stdout == f.read()


@pytest.mark.skipif(CC is None or os.name == "nt", reason="the emulated card runs on POSIX threads (a real card is "
                                                         "tested by tests/native_win/gpu_check.apsi)")
def test_gpu_kernels_emulated(tmp_path, monkeypatch):
    """The card's kernels and the runtime's GPU path, run on host threads (APSI_GPU_EMU)."""
    from apsi.aot.build import build
    monkeypatch.setenv("APSI_GPU_EMU_BUILD", "1")
    exe = build(os.path.join(HERE, "native_aot_gpu.apsi"), str(tmp_path / "gpu"))
    got = subprocess.run([exe], capture_output=True, text=True, env=dict(os.environ, APSI_GPU_EMU="1"))
    assert got.returncode == 0, got.stderr
    lines = got.stdout.splitlines()
    assert lines[0] == "true" and lines[1].startswith("gpu [[6., 6.],")
    assert lines[-1] == "true"
    assert lines[-2].startswith("0.0002282") and lines[-2].endswith("gpu")


@pytest.mark.skipif(CC is None or os.name == "nt", reason="the emulated card runs on POSIX threads")
def test_rt_background_on_emulated_card(tmp_path, monkeypatch):
    """rt.background(device="gpu"): the card's kernels give the processor's masks and objects on every frame."""
    from apsi.aot.build import build
    monkeypatch.setenv("APSI_GPU_EMU_BUILD", "1")
    exe = build(os.path.join(HERE, "native_aot_gpu_rt.apsi"), str(tmp_path / "gpurt"))
    got = subprocess.run([exe], capture_output=True, text=True, env=dict(os.environ, APSI_GPU_EMU="1"))
    assert got.returncode == 0, got.stderr
    assert got.stdout.strip() == "true same masks 56 same objects 56 of 56, pixels apart 0"


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_c_and_cpp_sources(tmp_path):
    """cload("x.c") / cload("y.cpp"): built into a native program, and built once for apsi run."""
    from apsi.aot.build import build
    prog = os.path.join(HERE, "native_ffi", "app.apsi")
    exe = build(prog, str(tmp_path / "app"), perms=15)
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", prog, "--allow-ffi"], capture_output=True, text=True,
                          cwd=os.path.dirname(HERE))
    got = subprocess.run([exe], capture_output=True, text=True)
    assert got.stdout == want.stdout == "32.0\n[10., 20., 30.]\n5\n3.0\n5.0\n"


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_ffi_module(tmp_path):
    """use ffi: ffi.cload and ffi.f64 / ffi.ptr_f64 / ... are the built-in C interface."""
    from apsi.aot.build import build
    prog = os.path.join(HERE, "native_ffi", "app_module.apsi")
    exe = build(prog, str(tmp_path / "app_module"), perms=15)
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", prog, "--allow-ffi"], capture_output=True, text=True,
                          cwd=os.path.dirname(HERE))
    got = subprocess.run([exe], capture_output=True, text=True)
    assert got.stdout == want.stdout == "32.0\n[10., 20., 30.]\n5\n3.0\n5.0\n"


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_async_event_loop(tmp_path):
    """async fn / await with the native asyncio: the same output as Python's asyncio under apsi run."""
    from apsi.aot.build import build
    exe = build(os.path.join(HERE, "native_async", "tasks.apsi"), str(tmp_path / "tasks"))
    got = subprocess.run([exe], capture_output=True, text=True, timeout=60)
    assert got.returncode == 0, got.stderr
    assert got.stdout == ('done b\ndone c\ndone a\n["a!", "b!", "c!"]\ndone d\nd!\ncaught bad\ntimeout\n3\n42\n')


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_http_server_native(tmp_path):
    """The native HTTP server: routing, JSON, pipelining, limits and the header timeout."""
    import socket
    import time
    from apsi.aot.build import build
    src = tmp_path / "srv.apsi"
    src.write_text('use web\nlet app = server(log=false, header_timeout=1.0)\n'
                   'app.get("/hi/{n}", fn(req) => {"hi": req.params["n"], "q": req.query})\n'
                   'app.post("/sum", fn(req) => {"sum": sum(req.json()["xs"])})\n'
                   'app.run(port=int(getenv("PORT")))\n')
    exe = build(str(src), str(tmp_path / "srv"), perms=15)
    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
    proc = subprocess.Popen([exe], env=dict(os.environ, PORT=str(port)), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                c = socket.create_connection(("127.0.0.1", port), timeout=5)
                break
            except OSError:
                time.sleep(0.05)

        def ask(raw):
            c.sendall(raw)
            buf = b""
            while b"\r\n\r\n" not in buf:
                buf += c.recv(65536)
            head, _, body = buf.partition(b"\r\n\r\n")
            n = int([h for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")][0].split(b":")[1])
            while len(body) < n:
                body += c.recv(65536)
            return head.split(b"\r\n")[0], body
        line, body = ask(b"GET /hi/x%20y?a=1 HTTP/1.1\r\nHost: t\r\n\r\n")
        assert line == b"HTTP/1.1 200 OK" and body == b'{"hi": "x y", "q": {"a": "1"}}'
        line, body = ask(b"POST /sum HTTP/1.1\r\nHost: t\r\nContent-Length: 14\r\n\r\n{\"xs\":[1,2,3]}")
        assert body == b'{"sum": 6}'
        line, body = ask(b"POST /sum HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n"
                         b"6\r\n{\"xs\":\r\n8;ext=1\r\n[1,2,3]}\r\n0\r\nX-T: 1\r\n\r\n")
        assert body == b'{"sum": 6}'
        line, _ = ask(b"POST /sum HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: gzip\r\n\r\n")
        assert line.startswith(b"HTTP/1.1 501")
        c.close()
        slow = socket.create_connection(("127.0.0.1", port), timeout=5)
        slow.sendall(b"GET / HTTP/1.1\r\n")
        assert slow.recv(100).startswith(b"HTTP/1.1 408")
        slow.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_http2_server_native(tmp_path):
    """HTTP/2 with prior knowledge on the native server: several streams at once, bodies in pieces, a large answer
    under flow control, and garbage frames that end only their own connection."""
    h2c = pytest.importorskip("h2.connection")
    import random
    import socket
    import time
    import h2.config
    import h2.events
    from apsi.aot.build import build
    src = tmp_path / "srv.apsi"
    src.write_text('use web\nlet app = server(log=false)\n'
                   'app.post("/sum", fn(req) => {"sum": sum(req.json()["xs"])})\n'
                   'app.get("/big", fn(req) => "x" * 200000)\n'
                   'app.run(port=int(getenv("PORT")))\n')
    exe = build(str(src), str(tmp_path / "srv"), perms=15)
    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
    proc = subprocess.Popen([exe], env=dict(os.environ, PORT=str(port)), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=10)
                break
            except OSError:
                time.sleep(0.05)
        for junk in range(3):                       # garbage after the preface: that connection only
            g = socket.create_connection(("127.0.0.1", port), timeout=5)
            g.sendall(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n" + bytes(random.Random(junk).getrandbits(8) for _ in range(3000)))
            try:
                while g.recv(65536):
                    pass
            except OSError:
                pass
            g.close()
        c = h2c.H2Connection(h2.config.H2Configuration(client_side=True))
        c.initiate_connection()
        for sid in (1, 3, 5):
            c.send_headers(sid, [(":method", "POST"), (":path", "/sum"), (":scheme", "http"), (":authority", "t")])
            c.send_data(sid, b'{"xs":[1,')
        for sid in (1, 3, 5):
            c.send_data(sid, f"{sid},3]}}".encode(), end_stream=True)
        c.send_headers(7, [(":method", "GET"), (":path", "/big"), (":scheme", "http"), (":authority", "t")], end_stream=True)
        s.sendall(c.data_to_send())
        got, ended = {}, set()
        while len(ended) < 4:
            data = s.recv(65536)
            assert data, "the server closed the connection"
            for ev in c.receive_data(data):
                if isinstance(ev, h2.events.DataReceived):
                    got[ev.stream_id] = got.get(ev.stream_id, b"") + ev.data
                    c.acknowledge_received_data(ev.flow_controlled_length, ev.stream_id)
                elif isinstance(ev, h2.events.StreamEnded):
                    ended.add(ev.stream_id)
            s.sendall(c.data_to_send())
        assert got[1] == b'{"sum": 5}' and got[3] == b'{"sum": 7}' and got[5] == b'{"sum": 9}'
        assert got[7] == b"x" * 200000
        s.close()
        # floods (PING, rapid reset): the server sends GOAWAY ENHANCE_YOUR_CALM and closes that connection only
        for flood in ("ping", "rapid_reset"):
            f = socket.create_connection(("127.0.0.1", port), timeout=10)
            fc = h2c.H2Connection(h2.config.H2Configuration(client_side=True))
            fc.initiate_connection()
            if flood == "ping":
                for k in range(3000):
                    fc.ping(k.to_bytes(8, "big"))
            else:
                for k in range(600):
                    sid = 1 + 2 * k
                    fc.send_headers(sid, [(":method", "GET"), (":path", "/big"), (":scheme", "http"),
                                          (":authority", "t")], end_stream=True)
                    fc.reset_stream(sid)
            try:
                f.sendall(fc.data_to_send())
            except OSError:
                pass
            codes = []
            try:
                while True:
                    data = f.recv(65536)
                    if not data:
                        break
                    try:
                        evs = fc.receive_data(data)
                    except Exception:                  # noqa: BLE001 - frames after our resets: only GOAWAY matters
                        break
                    codes += [e.error_code for e in evs if isinstance(e, h2.events.ConnectionTerminated)]
                    if codes:
                        break
            except OSError:
                pass
            f.close()
            assert codes and int(codes[0]) == 11, (flood, codes)
        s = socket.create_connection(("127.0.0.1", port), timeout=10)   # other clients are still served
        s.sendall(b"GET /big HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
        assert s.recv(12).startswith(b"HTTP/1.1 200")
        s.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_websocket_native(tmp_path):
    """Native WebSocket routes (message mode, rooms, on_close) and the native client, ws:// end to end."""
    import socket
    import time
    from apsi.aot.build import build
    srv = tmp_path / "wsrv.apsi"
    srv.write_text('use web\nlet app = server(log=false)\n'
                   'fn echo(ws, msg):\n    ws.send("echo:" + msg)\n'
                   'fn chat(ws, msg):\n    ws.join("lobby")\n    app.room("lobby").send({"from": ws.params["name"], "text": msg})\n'
                   'app.websocket("/echo", echo)\n'
                   'app.websocket("/chat/{name}", chat, on_close=fn(ws) => print("closed", ws.params["name"], flush=true))\n'
                   'app.run(port=int(getenv("PORT")))\n')
    cli = tmp_path / "wcli.apsi"
    cli.write_text('use web\nlet u = "ws://127.0.0.1:" + getenv("PORT")\n'
                   'let c = web.websocket_connect(u + "/echo")\nc.send("hello")\nprint(c.receive())\n'
                   'c.send("x" * 70000)\nprint(len(c.receive()))\n'
                   'let a = web.websocket_connect(u + "/chat/ann")\nlet b = web.websocket_connect(u + "/chat/bob")\n'
                   'b.send("hi from bob")\nprint(b.receive())\na.send("hi from ann")\n'
                   'print(a.receive_json()["from"], b.receive_json()["text"])\nc.close()\na.close()\nb.close()\n')
    exe = build(str(srv), str(tmp_path / "wsrv"), perms=15)
    cexe = build(str(cli), str(tmp_path / "wcli"), perms=15)
    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
    env = dict(os.environ, PORT=str(port))
    proc = subprocess.Popen([exe], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=5).close()
                break
            except OSError:
                time.sleep(0.05)
        got = subprocess.run([cexe], env=env, capture_output=True, text=True, timeout=60)
        assert got.stdout == ('echo:hello\n70005\n{"from": "bob", "text": "hi from bob"}\nann hi from ann\n'), got.stderr
        # an unmasked client frame is a protocol error: the server closes with 1002
        r = socket.create_connection(("127.0.0.1", port), timeout=5)
        r.sendall(b"GET /echo HTTP/1.1\r\nHost: t\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                  b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n")
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += r.recv(4096)
        assert buf.startswith(b"HTTP/1.1 101") and b"s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" in buf
        r.sendall(b"\x81\x02hi")
        frame = r.recv(64)
        assert frame[0] == 0x88 and frame[2:4] == b"\x03\xea"
        r.close()
    finally:
        proc.terminate()
        out, _ = proc.communicate(timeout=10)
    assert b"closed ann" in out and b"closed bob" in out


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("openssl"), reason="needs OpenSSL (POSIX)")
def test_tls_server_native(tmp_path):
    """The native server over TLS: HTTPS and wss://, with the native client checking the certificate."""
    import socket
    import time
    from apsi.aot.build import build
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(tmp_path / "key.pem"),
                    "-out", str(tmp_path / "cert.pem"), "-days", "2", "-subj", "/CN=localhost",
                    "-addext", "subjectAltName=DNS:localhost"], check=True, capture_output=True)
    srv = tmp_path / "tsrv.apsi"
    srv.write_text('use web\nlet app = server(log=false)\napp.get("/", fn(req) => {"secure": true})\n'
                   'fn echo(ws, msg):\n    ws.send("echo:" + msg)\napp.websocket("/echo", echo)\n'
                   f'app.run(port=int(getenv("PORT")), tls_cert="{tmp_path / "cert.pem"}", tls_key="{tmp_path / "key.pem"}")\n')
    cli = tmp_path / "tcli.apsi"
    cli.write_text('use web\nuse net\nlet c = web.websocket_connect("wss://localhost:" + getenv("PORT") + "/echo")\n'
                   'c.send("over tls")\nprint(c.receive())\nc.close()\n'
                   'print(net.get("https://localhost:" + getenv("PORT") + "/").json())\n')
    exe = build(str(srv), str(tmp_path / "tsrv"), perms=15)
    cexe = build(str(cli), str(tmp_path / "tcli"), perms=15)
    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
    env = dict(os.environ, PORT=str(port), APSI_CA_FILE=str(tmp_path / "cert.pem"))
    proc = subprocess.Popen([exe], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=5).close()
                break
            except OSError:
                time.sleep(0.05)
        got = subprocess.run([cexe], env=env, capture_output=True, text=True, timeout=60)
        assert got.stdout == 'echo:over tls\n{"secure": true}\n', got.stderr
        # a TLS 1.2 client (Apsi's own TLS speaks 1.2 too)
        old = subprocess.run(["openssl", "s_client", "-connect", f"127.0.0.1:{port}", "-tls1_2", "-quiet", "-ign_eof"],
                             input=b"GET / HTTP/1.0\r\nHost: localhost\r\n\r\n", capture_output=True, timeout=60)
        assert b'{"secure": true}' in old.stdout, old.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_mysql_native(tmp_path):
    """db.mysql natively against a small MySQL protocol server: three ways of logging in (native password,
    caching_sha2 with RSA, an authentication switch), placeholders, typed rows, OK packets, errors; the same output
    as apsi run."""
    pytest.importorskip("cryptography")
    import socket
    sys.path.insert(0, HERE)
    import fake_mysql
    from apsi.aot.build import build
    prog = os.path.join(HERE, "native_net", "mysql_client.apsi")
    exe = build(prog, str(tmp_path / "my"), perms=15)
    outs = []
    for mode in ["native", "sha2", "switch"]:
        with socket.socket() as s0:
            s0.bind(("127.0.0.1", 0))
            port = s0.getsockname()[1]
        fake_mysql.serve(port, mode, "s3cret")
        got = subprocess.run([exe], env=dict(os.environ, PORT=str(port)), capture_output=True, text=True, timeout=60)
        assert got.returncode == 0, got.stderr
        outs.append(got.stdout)
    assert outs[0] == outs[1] == outs[2]
    assert "error: MySQL error 1064" in outs[0] and "42 2.5 héllo none" in outs[0]
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", "--allow-net", "--allow-env", prog], capture_output=True,
                          text=True, timeout=120, env=dict(os.environ, PORT=str(port), PYTHONPATH=os.path.dirname(os.path.abspath(HERE))))
    assert want.stdout == outs[0], want.stderr


def test_mongo_native(tmp_path):
    """db.mongo natively against a small OP_MSG server: SCRAM-SHA-256 and SCRAM-SHA-1 logins, BSON both ways,
    cursors with getMore, updates, upserts, deletes, aggregation, write errors; the same output as apsi run."""
    import socket
    sys.path.insert(0, HERE)
    import fake_mongo
    from apsi.aot.build import build
    prog = os.path.join(HERE, "native_net", "mongo_client.apsi")
    exe = build(prog, str(tmp_path / "mg"), perms=15)

    def port():
        with socket.socket() as s0:
            s0.bind(("127.0.0.1", 0))
            return s0.getsockname()[1]
    outs = []
    for mech in ["SCRAM-SHA-256", "SCRAM-SHA-1"]:
        p = port()
        fake_mongo.serve(p, mech=mech)
        got = subprocess.run([exe], env=dict(os.environ, PORT=str(p)), capture_output=True, text=True, timeout=60)
        assert got.returncode == 0, got.stderr
        outs.append(got.stdout)
    assert outs[0] == outs[1] and "error: MongoDB: E11000" in outs[0]
    p = port()
    fake_mongo.serve(p, password="other")
    bad = subprocess.run([exe], env=dict(os.environ, PORT=str(p)), capture_output=True, text=True, timeout=60)
    assert bad.returncode != 0 and "Authentication failed" in bad.stderr
    p = port()
    fake_mongo.serve(p)
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", "--allow-net", "--allow-env", prog], capture_output=True,
                          text=True, timeout=120, env=dict(os.environ, PORT=str(p), PYTHONPATH=os.path.dirname(os.path.abspath(HERE))))
    assert want.stdout == outs[0], want.stderr


def test_runtime_version_matches():
    import re
    import apsi
    src = (Path(apsi.__file__).parent / "aot" / "rt" / "apsi_lib.c").read_text(encoding="utf-8")
    assert re.search(r'#define APSI_VERSION "([^"]+)"', src).group(1) == apsi.__version__


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_http_client_native(tmp_path):
    """http_get / http_post_json / redirects / errors against a local server (HTTPS is checked by the Windows test)."""
    import http.server
    import json
    import threading

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, extra=()):
            self.send_response(code)
            for k, v in extra:
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/redir":
                return self._send(302, b"", [("Location", "/hello?x=1")])
            if self.path.startswith("/hello"):
                return self._send(200, ("héllo " + self.path).encode())
            return self._send(404, b"no")

        def do_POST(self):
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self._send(200, json.dumps({"got": d}).encode())

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    src = tmp_path / "client.apsi"
    src.write_text(f'''let base = "http://127.0.0.1:{port}"
print(http_get(base + "/hello"))
print(http_get(base + "/redir"))
print(http_post_json(base + "/p", {{"a": [1, 2]}}))
try:
    http_get(base + "/missing")
except Exception as e:
    print("error:", e)
''', encoding="utf-8")
    from apsi.aot.build import build
    exe = build(str(src), str(tmp_path / "client"), perms=15)
    got = subprocess.run([exe], capture_output=True, text=True, encoding="utf-8", timeout=60)
    srv.shutdown()
    assert got.returncode == 0, got.stderr
    assert got.stdout.splitlines() == ["héllo /hello", "héllo /hello?x=1", '{"got": {"a": [1, 2]}}',
                                       "error: HTTP Error 404: Not Found"]


def _native_matches_host(tmp_path, src_text, name):
    from apsi.aot.build import build
    src = tmp_path / f"{name}.apsi"
    src.write_text(src_text, encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", "--allow-net", "--allow-env", str(src)], capture_output=True,
                          text=True, cwd=str(tmp_path), env=env, timeout=120)
    exe = build(str(src), str(tmp_path / name), perms=15)
    got = subprocess.run([exe], capture_output=True, text=True, cwd=str(tmp_path), timeout=120)
    assert got.stdout == want.stdout, (got.stdout, got.stderr, want.stderr)


@pytest.mark.skipif(CC is None or shutil.which("redis-server") is None, reason="needs redis-server")
def test_redis_native(tmp_path):
    import socket
    import time
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    srv = subprocess.Popen(["redis-server", "--port", str(port), "--save", "", "--appendonly", "no", "--requirepass", "sekret"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(0.5)
        prog = open(os.path.join(HERE, "native_net", "redis.apsi"), encoding="utf-8").read().replace("PORT", str(port))
        _native_matches_host(tmp_path, prog, "redis_client")
    finally:
        srv.terminate()


@pytest.mark.skipif(CC is None or not os.environ.get("APSI_TEST_PG_URL"), reason="set APSI_TEST_PG_URL to a PostgreSQL server")
def test_postgres_native(tmp_path):
    prog = open(os.path.join(HERE, "native_net", "postgres.apsi"), encoding="utf-8").read().replace("PG_URL", os.environ["APSI_TEST_PG_URL"])
    _native_matches_host(tmp_path, prog, "pg_client")


def _dicom_bytes(rows, cols, pixels, z=0.0, inst=1, signed=True):
    """A small uncompressed DICOM file (explicit VR little endian), as scanners write them."""
    import struct

    def el(g, e, vr, val):
        if isinstance(val, str):
            val = val.encode("latin-1")
            if len(val) % 2:
                val += b" "
        if vr in (b"OB", b"OW", b"SQ", b"UN", b"UT"):
            return struct.pack("<HH", g, e) + vr + b"\0\0" + struct.pack("<I", len(val)) + val
        return struct.pack("<HH", g, e) + vr + struct.pack("<H", len(val)) + val
    ts = el(0x0002, 0x0010, b"UI", "1.2.840.10008.1.2.1\0")
    meta = el(0x0002, 0x0000, b"UL", struct.pack("<I", len(ts))) + ts
    body = (el(0x0008, 0x0060, b"CS", "CT") + el(0x0010, 0x0010, b"PN", "Doe^Jane") +
            el(0x0018, 0x0050, b"DS", "2.5") + el(0x0020, 0x0013, b"IS", str(inst)) +
            el(0x0020, 0x0032, b"DS", f"0\\0\\{z}") + el(0x0020, 0x0037, b"DS", "1\\0\\0\\0\\1\\0") +
            el(0x0028, 0x0002, b"US", struct.pack("<H", 1)) + el(0x0028, 0x0010, b"US", struct.pack("<H", rows)) +
            el(0x0028, 0x0011, b"US", struct.pack("<H", cols)) + el(0x0028, 0x0030, b"DS", "0.7\\0.7") +
            el(0x0028, 0x0100, b"US", struct.pack("<H", 16)) + el(0x0028, 0x0101, b"US", struct.pack("<H", 12)) +
            el(0x0028, 0x0103, b"US", struct.pack("<H", 1 if signed else 0)) +
            el(0x0028, 0x1050, b"DS", "40") + el(0x0028, 0x1051, b"DS", "400") +
            el(0x0028, 0x1052, b"DS", "-1024") + el(0x0028, 0x1053, b"DS", "1") +
            el(0x7FE0, 0x0010, b"OW", struct.pack("<%dh" % len(pixels), *pixels)))
    return b"\0" * 128 + b"DICM" + meta + body


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_dicom_native(tmp_path):
    (tmp_path / "one.dcm").write_bytes(_dicom_bytes(3, 4, [0, 100, 2047, -2048, 5, 6, 7, 8, 1000, 1100, 1200, 4095]))
    series = tmp_path / "series"
    series.mkdir()
    for k, z in enumerate([5.0, 0.0, 2.5]):
        (series / f"s{k}.dcm").write_bytes(_dicom_bytes(2, 2, [k, k + 1, k + 2, k + 3], z=z, inst=k + 1))
    prog = f'''use medical as m
let d = m.read_dicom("{(tmp_path / 'one.dcm').as_posix()}")
print(d.rows, d.columns, d.modality, d.pixel_spacing, d.slice_thickness, d.window_center, d.rescale_intercept, d.bits_stored)
print(d.pixels)
let d2 = m.read_dicom("{(tmp_path / 'one.dcm').as_posix()}", include_identifiers=true)
print(d2.patient_name)
let s = m.read_dicom_series("{series.as_posix()}")
print(s.count, s.spacing, s.positions, s.volume[:, 0, 0])
print(m.window_level(d.pixels, 40, 400))
'''
    _native_matches_host(tmp_path, prog, "dicom")


@pytest.mark.skipif(CC is None, reason="no C compiler")
@pytest.mark.parametrize("name", ["classes", "stdlib", "program", "text", "random_exact", "modules", "regex", "speed"])
def test_converted_python_native(tmp_path, name):
    """A Python program, converted by apsi convert (use pycompat) and built natively, prints what Python prints."""
    import shutil
    from apsi.aot.build import build
    src = os.path.join(HERE, "native_py", name + ".py")
    shutil.copy(src, tmp_path / (name + ".py"))
    conv = subprocess.run([sys.executable, "-m", "apsi", "convert", str(tmp_path / (name + ".py")), "-o",
                           str(tmp_path / (name + ".apsi"))], capture_output=True, text=True, cwd=os.path.dirname(HERE))
    assert conv.returncode == 0, conv.stderr
    want = subprocess.run([sys.executable, src], capture_output=True, text=True, cwd=tmp_path)
    exe = build(str(tmp_path / (name + ".apsi")), str(tmp_path / name))
    got = subprocess.run([exe, "--allow-env"], capture_output=True, text=True, cwd=tmp_path)   # (Python reads it freely)
    assert got.stdout == want.stdout, got.stderr


@pytest.mark.skipif(CC is None, reason="no C compiler")
def test_native_permissions(tmp_path):
    """A native program has apsi run's permissions: files and the internet by default (not the local network); the
    local network, the environment and C libraries only with --allow-* (given to apsi build --native, or on its own
    command line, which args() never sees)."""
    from apsi.aot.build import build
    prog = tmp_path / "perm.apsi"
    prog.write_text('print(permissions(), args())\n'
                    'try:\n    print(getenv("PATH") != none)\nexcept PermissionError as e:\n    print("refused:", e)\n'
                    'try:\n    http_get("http://127.0.0.1:9/")\nexcept PermissionError as e:\n    print("refused:", e)\n'
                    'except Exception as e:\n    print("network tried")\n')
    exe = build(str(prog), str(tmp_path / "perm"))
    out = subprocess.run([exe, "x"], capture_output=True, text=True, cwd=tmp_path).stdout.splitlines()
    assert out[0] == '["fs", "net"] ["x"]'
    assert out[1].startswith("refused: reading environment variable 'PATH' needs --allow-env")
    assert out[2].startswith("refused:") and "local network" in out[2]
    out = subprocess.run([exe, "--allow-env", "--allow-net", "y"], capture_output=True, text=True,
                         cwd=tmp_path).stdout.splitlines()
    assert out[0] == '["env", "fs", "net"] ["y"]' and out[1] == "true" and out[2] == "network tried"
    out = subprocess.run([exe, "--sandbox"], capture_output=True, text=True, cwd=tmp_path).stdout.splitlines()
    assert out[0] == "[] []"
    exe2 = build(str(prog), str(tmp_path / "perm2"), perms=15)           # apsi build --native --allow-all
    out = subprocess.run([exe2], capture_output=True, text=True, cwd=tmp_path).stdout.splitlines()
    assert out[0] == '["env", "ffi", "fs", "net"] []'


def _mingw_cc():
    """A clang that targets Windows (llvm-mingw) on this machine, or None: APSI_MINGW_CC names one."""
    cc = os.environ.get("APSI_MINGW_CC")
    return cc if cc and os.path.exists(cc) else None


@pytest.mark.skipif(os.name == "nt" or _mingw_cc() is None, reason="set APSI_MINGW_CC to an llvm-mingw clang to "
                    "check the Windows build from here")
def test_windows_cross_build(tmp_path, monkeypatch):
    """The runtime and a program compile and link for Windows: Windows-only code is checked on every machine that
    has llvm-mingw, not only when the Windows test file runs."""
    from apsi.aot.build import build
    monkeypatch.setenv("APSI_CC", _mingw_cc())
    for prog in ("hello.apsi", "deep_recursion.apsi", "token_focus.apsi"):
        exe = build(os.path.join(HERE, "native_aot", prog), str(tmp_path / prog[:-5]), target="x86_64-w64-mingw32")
        assert exe.endswith(".exe") and os.path.getsize(exe) > 100000


@pytest.mark.skipif(os.name == "nt", reason="the Windows build is checked on Windows itself")
def test_windows_build_with_anx(tmp_path, monkeypatch):
    """ANX builds the runtime and programs for Windows (PE) from here: Windows-only code (processes, the speakers,
    the program's own path) compiles on every machine, with ANX's own headers."""
    from apsi.aot.build import build
    from apsi.aot import anx_build as AB
    monkeypatch.setenv("APSI_BACKEND", "anx")
    host = AB.TARGET
    for prog in ("hello.apsi", "audio_device.apsi"):
        exe = build(os.path.join(HERE, "native_aot", prog), str(tmp_path / prog[:-5]), target="x86_64-windows-gnu")
        with open(exe, "rb") as fh:
            assert exe.endswith(".exe") and fh.read(2) == b"MZ"
    assert AB.TARGET == host and "APSI_TARGET" not in os.environ      # a cross build leaves the process as it was


@pytest.mark.skipif(CC is None or not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")
def test_rt_stream_and_camera_native(tmp_path):
    """rt.stream (a file, every frame) and rt.camera (an ffmpeg test pattern, paced live) natively, as apsi run."""
    from apsi.aot.build import build
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30",
                    "-t", "2", "-pix_fmt", "yuv420p", str(clip)], check=True)
    src = tmp_path / "cam.apsi"
    src.write_text(
        "use rt\n"
        f"let s = rt.stream({str(clip)!r}, realtime=false)\n"
        "print(s.width, s.height, round(s.fps))\n"
        "let bg = rt.background()\nvar n = [0]\nvar seen = [0]\n"
        "fn proc(frame, info):\n    n[0] = n[0] + 1\n    if bg.update(frame).moving:\n        seen[0] = seen[0] + 1\n"
        "let r = rt.video(s, proc, warmup=0)\n"
        "print(n[0], r.frames, r.dropped, seen[0] > 20)\n"
        f"let f = rt.stream({str(clip)!r}, width=160, height=120).read()\n"
        "print(shape(f), float(f[0, 0, 0]) >= 0)\n"
        "let cam = rt.camera(\"lavfi:testsrc=size=320x240:rate=50\")\n"
        "let r2 = rt.video(cam, proc, seconds=1.0)\n"
        "print(cam.width, cam.height, r2.fps > 40 and r2.fps < 60, r2.latency_p50_ms < 30)\n")
    exe = build(str(src), str(tmp_path / "cam"), perms=15)
    env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(src), "--allow-ffi"], capture_output=True,
                          text=True, env=env, timeout=120)
    got = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr
    assert got.stdout == want.stdout
    assert got.stdout.splitlines()[:2] == ["320 240 30", "60 60 0 true"]
    assert got.stdout.splitlines()[-1] == "320 240 true true"
    denied = subprocess.run([exe, "--sandbox"], capture_output=True, text=True, timeout=60)
    assert "needs permission 'ffi'" in denied.stderr
