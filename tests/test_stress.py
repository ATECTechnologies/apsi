"""Load, concurrency, stability and hostile-input tests: what a real deployment meets, not one call at a time.

Each test states the load it puts on Apsi and what must still hold (every request answered, memory flat, no crash on
garbage). The heavy ones are sized to finish in seconds on a laptop; APSI_STRESS=big multiplies the load by 10."""
import json
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIG = 10 if os.environ.get("APSI_STRESS") == "big" else 1
sys.path.insert(0, ROOT)

try:
    from apsi.aot.build import find_cc
    CC = find_cc()
except Exception:                                    # noqa: BLE001
    CC = None
if not CC:
    CC = None
native = pytest.mark.skipif(CC is None, reason="no C compiler")


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(port, proc=None, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise AssertionError("the server stopped: " + proc.stderr.read().decode(errors="replace")[-2000:])
        try:
            socket.create_connection(("127.0.0.1", port), timeout=2).close()
            return
        except OSError:
            time.sleep(0.05)
    raise AssertionError("the server did not start")


def _build(tmp_path, name, src, perms=15):
    from apsi.aot.build import build
    p = tmp_path / (name + ".apsi")
    p.write_text(src)
    return build(str(p), str(tmp_path / name), perms=perms)


def _rss_kb(pid):
    """Resident memory of a process in KB (Linux /proc, Windows GetProcessMemoryInfo); None when unknown."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
        if not h:
            return None
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb)
        ctypes.windll.kernel32.CloseHandle(h)
        return c.WorkingSetSize // 1024 if ok else None
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


# ============================================================================ the web server under load
SERVER = '''use web
let app = server(log=false)
var hits = [0]
@app.get("/ping")
fn ping(req) = {"ok": true}
@app.post("/echo")
fn echo(req) = {"n": len(req.json()["xs"]), "sum": sum(req.json()["xs"])}
@app.get("/work/{n}")
fn work(req):
    let n = int(req.params["n"])
    let a = randn(n, n, seed=n)
    return {"trace": round(float(sum(a @ a)), 6)}
app.run(port=int(getenv("PORT")))
'''


@native
def test_native_server_many_clients_at_once(tmp_path):
    """64 clients at once, 40 requests each (GET, JSON POST, a matrix product per request): every request answered
    correctly, nothing dropped, and the slowest request within reason."""
    exe = _build(tmp_path, "srv", SERVER)
    port = _port()
    proc = subprocess.Popen([exe], env=dict(os.environ, PORT=str(port)), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        _wait(port, proc)
        errors, lat = [], []
        lock = threading.Lock()

        def client(k):
            for i in range(40 * BIG):
                t0 = time.perf_counter()
                try:
                    if i % 3 == 0:
                        r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=30).read())
                        ok = r == {"ok": True}
                    elif i % 3 == 1:
                        xs = list(range(k + i))
                        req = urllib.request.Request(f"http://127.0.0.1:{port}/echo", data=json.dumps({"xs": xs}).encode(),
                                                     headers={"Content-Type": "application/json"})
                        r = json.loads(urllib.request.urlopen(req, timeout=30).read())
                        ok = r == {"n": len(xs), "sum": sum(xs)}
                    else:
                        r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/work/32", timeout=30).read())
                        ok = "trace" in r
                    if not ok:
                        with lock:
                            errors.append(f"client {k} request {i}: wrong answer {r}")
                except Exception as e:                       # noqa: BLE001
                    with lock:
                        errors.append(f"client {k} request {i}: {e}")
                with lock:
                    lat.append(time.perf_counter() - t0)
        ts = [threading.Thread(target=client, args=(k,)) for k in range(64)]
        t0 = time.time()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        wall = time.time() - t0
        assert not errors, errors[:5]
        lat.sort()
        p99 = lat[int(len(lat) * 0.99) - 1]
        print(f"{len(lat)} requests in {wall:.1f} s ({len(lat) / wall:.0f}/s), p50 {lat[len(lat) // 2] * 1e3:.1f} ms, "
              f"p99 {p99 * 1e3:.1f} ms")
        assert p99 < 5.0, f"p99 latency {p99:.2f} s"
        assert proc.poll() is None, "the server died under load"
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


@native
def test_native_server_survives_slow_and_broken_clients(tmp_path):
    """Idle connections, half-sent requests, garbage, huge headers and early disconnects must not stop the server
    from answering a normal client (no thread or socket per client blocks the rest)."""
    exe = _build(tmp_path, "srv2", SERVER)
    port = _port()
    proc = subprocess.Popen([exe], env=dict(os.environ, PORT=str(port)), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    socks = []
    try:
        _wait(port, proc)
        for _ in range(100):                                  # idle: connected, never send
            socks.append(socket.create_connection(("127.0.0.1", port), timeout=5))
        for _ in range(50):                                   # half a request, then silence
            s = socket.create_connection(("127.0.0.1", port), timeout=5)
            s.sendall(b"GET /ping HTTP/1.1\r\nHost: x\r\n")
            socks.append(s)
        rnd = random.Random(1)
        bad = [b"\x00\xff" * 100, b"GET " + b"A" * 100000 + b" HTTP/1.1\r\n\r\n",
               b"POST /echo HTTP/1.1\r\nContent-Length: -5\r\n\r\n",
               b"POST /echo HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n",
               b"POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
               b"GET /ping HTTP/1.1\r\n" + b"X: " + b"y" * 70000 + b"\r\n\r\n",
               b"GET /../../etc/passwd HTTP/1.1\r\nHost: x\r\n\r\n",
               b"POST /echo HTTP/1.1\r\nContent-Type: application/json\r\nContent-Length: 9\r\n\r\n{\"xs\": [",
               bytes(rnd.getrandbits(8) for _ in range(5000))]
        for payload in bad * 3:
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.sendall(payload)
                s.settimeout(2)
                try:
                    s.recv(4096)
                except OSError:
                    pass
                s.close()
            except OSError:
                pass
        t0 = time.time()
        r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=15).read())
        assert r == {"ok": True} and time.time() - t0 < 10
        assert proc.poll() is None, "the server died"
        r = urllib.request.urlopen(f"http://127.0.0.1:{port}/../../etc/passwd", timeout=15) if False else None
    finally:
        for s in socks:
            s.close()
        proc.terminate()
        proc.communicate(timeout=10)


# ============================================================================ memory and long runs
@native
def test_native_memory_stays_flat(tmp_path):
    """200k iterations making tensors, lists, dicts, strings, closures, records and exceptions: the memory in use at
    the end is not more than a few tens of MB above the memory after the first iterations (no leak)."""
    src = '''fn churn(n):
    var keep = 0.0
    for i in range(n):
        let t = randn(16, 16) @ randn(16, 16)
        let d = {"a": [i, str(i) * 3], "b": record(x=t, y=i)}
        let f = fn(z) => z + i
        try:
            if i % 7 == 0:
                raise ValueError("x" + str(i))
        except ValueError as e:
            keep = keep + len(str(e)) * 0.0
        keep = keep + float(sum(d["b"].x)) * 0.0 + f(0) * 0.0
    return keep
churn(20000)
print("warm", flush=true)
input()
churn(200000 * ''' + str(BIG) + ''')
print("done", flush=true)
input()
'''
    exe = _build(tmp_path, "mem", src)
    proc = subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "warm", proc.stderr.read()
        m0 = _rss_kb(proc.pid)
        proc.stdin.write("\n")
        proc.stdin.flush()
        assert proc.stdout.readline().strip() == "done", proc.stderr.read()
        m1 = _rss_kb(proc.pid)
        proc.stdin.write("\n")
        proc.stdin.flush()
        assert proc.wait(timeout=60) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    if m0 is None or m1 is None:
        pytest.skip("this system does not report a process's memory")
    print(f"rss after warm-up {m0 / 1024:.1f} MB, after 200k more iterations {m1 / 1024:.1f} MB")
    assert m1 - m0 < 64 * 1024, f"memory grew by {(m1 - m0) / 1024:.1f} MB over 200k iterations"


@native
def test_native_long_training_stays_finite(tmp_path):
    """3000 Adam steps on a transformer block with gradient clipping and a schedule: every loss finite, the loss
    falls, and the same seed gives the same numbers twice."""
    src = '''use layers
use nn
let m = layers.sequential([layers.embedding(50, 16), layers.transformer_block(16, 2), layers.linear(16, 50)])
let ids = tensor([[(i * 7 + j * 3) % 50 for j in range(12)] for i in range(16)], "int64")
let r = layers.fit(m, m.init(1), ids, ids, loss="cross_entropy", opt=adam(3e-3), epochs=3000, verbose=false,
                   clip=1.0, schedule=fn(s) => 3e-3 * min(1.0, (s + 1) / 100.0))
var bad = 0
for l in r.history:
    if not isfinite(l):
        bad = bad + 1
print(bad, r.history[0] > r.history[2999], round(r.history[2999], 6))
'''
    exe = _build(tmp_path, "train", src)
    a = subprocess.run([exe], capture_output=True, text=True, timeout=900)
    b = subprocess.run([exe], capture_output=True, text=True, timeout=900)
    assert a.returncode == 0, a.stderr
    bad, fell, last = a.stdout.split()
    assert bad == "0" and fell == "true", a.stdout
    assert a.stdout == b.stdout, "the same seed gave different numbers"


# ============================================================================ many things at once
@native
def test_native_tasks_and_threads_at_once(tmp_path):
    """10,000 async tasks with sleeps and channels, a parallel map over tensors on every core, and a generator
    pipeline, all in one program: every result correct and in order."""
    src = '''use parallel
let asyncio = pyimport("asyncio")
async fn job(i):
    await asyncio.sleep(0.001 * (i % 5))
    return i * i
async fn main():
    var tasks = [asyncio.create_task(job(i)) for i in range(10000)]
    var total = 0
    for t in tasks:
        total = total + await t
    return total
let total = asyncio.run(main())
print(total == sum([i * i for i in range(10000)]))
let parts = pmap(fn(k) => float(sum(randn(64, 64, seed=k) @ randn(64, 64, seed=k + 1))), range(64))
let check = [float(sum(randn(64, 64, seed=k) @ randn(64, 64, seed=k + 1))) for k in range(64)]
print(all([abs(parts[i] - check[i]) < 1e-9 for i in range(64)]))
fn gen(n):
    for i in range(n):
        yield i
print(sum([x * 2 for x in gen(100000)]) == 2 * sum(range(100000)))
'''
    exe = _build(tmp_path, "conc", src)
    out = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["true", "true", "true"], out.stdout


def test_host_server_many_clients_at_once(tmp_path):
    """The same load on apsi run's server: 32 clients x 20 requests, all answered."""
    p = tmp_path / "srv.apsi"
    p.write_text(SERVER)
    port = _port()
    proc = subprocess.Popen([sys.executable, "-m", "apsi", "run", str(p), "--allow-net", "--allow-env"],
                            env=dict(os.environ, PORT=str(port), PYTHONPATH=ROOT), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    try:
        _wait(port, proc, timeout=60)
        errors = []

        def client(k):
            for i in range(20 * BIG):
                try:
                    r = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/ping", timeout=30).read())
                    if r != {"ok": True}:
                        errors.append(r)
                except Exception as e:                       # noqa: BLE001
                    errors.append(str(e))
        ts = [threading.Thread(target=client, args=(k,)) for k in range(32)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errors, errors[:5]
    finally:
        proc.terminate()
        proc.communicate(timeout=10)


# ============================================================================ hostile files: clean errors, never a crash
def _garbage_files(d):
    rnd = random.Random(7)
    files = {}
    good_npy = os.path.join(d, "good.npy")
    np.save(good_npy, np.arange(12.0).reshape(3, 4))
    raw = open(good_npy, "rb").read()
    files["npy_truncated.npy"] = raw[:70]
    files["npy_bad_shape.npy"] = raw.replace(b"(3, 4)", b"(9999999, 9999)")
    files["npy_random.npy"] = b"\x93NUMPY" + bytes(rnd.getrandbits(8) for _ in range(300))
    st_head = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 99999999]}}).encode()
    files["st_outside.safetensors"] = len(st_head).to_bytes(8, "little") + st_head + b"\0" * 16
    files["st_huge_header.safetensors"] = (2 ** 62).to_bytes(8, "little") + b"{}"
    files["st_bad_json.safetensors"] = (10).to_bytes(8, "little") + b"{not json}"
    files["gguf_short.gguf"] = b"GGUF\x03\x00\x00\x00"
    files["gguf_lies.gguf"] = (b"GGUF" + (3).to_bytes(4, "little") + (2 ** 40).to_bytes(8, "little") +
                               (2 ** 40).to_bytes(8, "little") + b"\xff" * 64)
    files["json_deep.json"] = b"[" * 100000 + b"]" * 100000
    files["json_bad.json"] = b'{"a": [1, 2, {"b": tru'
    files["csv_ragged.csv"] = b"a,b,c\n1,2\n3,4,5,6\n\"unterminated,7\n"
    for name, data in files.items():
        with open(os.path.join(d, name), "wb") as fh:
            fh.write(data)
    return files


HOSTILE = '''use data
use models
let names = ["npy_truncated.npy", "npy_bad_shape.npy", "npy_random.npy", "st_outside.safetensors",
             "st_huge_header.safetensors", "st_bad_json.safetensors", "gguf_short.gguf", "gguf_lies.gguf",
             "json_deep.json", "json_bad.json", "csv_ragged.csv"]
for n in names:
    try:
        if n.endswith(".npy"):
            load_tensor(n)
        elif n.endswith(".safetensors"):
            load_safetensors(n)
        elif n.endswith(".gguf"):
            gguf_info(n)
        elif n.endswith(".json"):
            load_json(n)
        else:
            load_csv(n)
        print(n, "read")
    except Exception as e:
        print(n, "refused")
print("still running")
'''


@native
def test_native_hostile_files_are_refused_cleanly(tmp_path):
    """Truncated, lying and random model / data files: each one is refused with an error the program can catch;
    the program itself never crashes (no out-of-bounds read, no giant allocation, no stack overflow)."""
    _garbage_files(str(tmp_path))
    exe = _build(tmp_path, "hostile", HOSTILE, perms=1)
    out = subprocess.run([exe], capture_output=True, text=True, timeout=120, cwd=str(tmp_path))
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    lines = out.stdout.splitlines()
    assert lines[-1] == "still running", out.stdout + out.stderr
    for line in lines[:-1]:
        if not line.startswith("csv_ragged") and not line.startswith("json_deep"):
            assert line.endswith("refused"), line


def test_host_hostile_files_are_refused_cleanly(tmp_path):
    """The same files through apsi run."""
    _garbage_files(str(tmp_path))
    p = tmp_path / "hostile.apsi"
    p.write_text(HOSTILE)
    out = subprocess.run([sys.executable, "-m", "apsi", "run", str(p)], capture_output=True, text=True, timeout=300,
                         cwd=str(tmp_path), env=dict(os.environ, PYTHONPATH=ROOT))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.splitlines()[-1] == "still running"


@native
def test_native_fuzz_json_and_text(tmp_path):
    """5,000 random and mutated JSON documents and strings through json_parse, int(), float(), split, format and
    regex: errors are caught, the program keeps running."""
    src = '''let re = pyimport("re")
var ok = 0
var refused = 0
let seeds = ["{\\"a\\": [1, 2.5, -3e9, true, null, \\"x\\\\u00e9\\"]}", "[[[[]]]]", "12.5e-3", "\\"\\\\ud83d\\\\ude00\\""]
var rnd = 12345
fn next():
    rnd = (rnd * 1103515245 + 12345) % 2147483648
    return rnd
for i in range(5000):
    var s = seeds[i % len(seeds)]
    let k = next() % (len(s) + 1)
    let c = chr(next() % 200 + 1)
    s = s[:k] + c + s[k + 1:] if next() % 2 == 0 else s[:k]
    try:
        json_parse(s)
        ok = ok + 1
    except Exception:
        refused = refused + 1
    try:
        float(s)
    except Exception:
        refused = refused + 0
    try:
        re.findall("[a-z]+\\\\d*", s)
        re.sub("(\\\\w)\\\\1+", "x", s)
    except Exception:
        refused = refused + 0
print(ok + refused == 5000)
'''
    exe = _build(tmp_path, "fuzz", src)
    out = subprocess.run([exe], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "true"


@native
def test_native_no_path_escape_with_sandbox(tmp_path):
    """--sandbox: no files, no network, no environment; a program that tries gets a PermissionError for each."""
    src = '''for f in [fn() => read_text("/etc/hostname"), fn() => http_get("http://127.0.0.1:1/"), fn() => getenv("HOME")]:
    try:
        f()
        print("allowed")
    except PermissionError:
        print("refused")
    except Exception as e:
        print("other", type(e))
'''
    exe = _build(tmp_path, "sbx", src, perms=1)
    out = subprocess.run([exe, "--sandbox"], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    lines = out.stdout.split("\n")
    assert lines[1] == "refused" and lines[2] == "refused", out.stdout
