"""`apsi loadtest URL`: an HTTP load test with the numbers that matter for a server: requests per second, every
percentile up to p99.9, the slowest request, errors by kind, and a latency histogram.

  apsi loadtest http://127.0.0.1:8080/ -c 64 -d 10        # 64 keep-alive connections for 10 s
  apsi loadtest http://127.0.0.1:8080/api -m POST -b '{"a": 1}' -H "Content-Type: application/json"
  apsi loadtest http://127.0.0.1:8080/ --json              # the same as JSON (CI, comparisons)

Connections are spread over worker processes (-p, default: every CPU), each driving its share without threads
(non-blocking sockets), one request in flight per connection, as wrk and hey do. Plain http only (put a TLS
proxy's plain side under test, or the server's own port). Run it on another machine than the server for numbers
that are the server's alone: on one machine both share the CPUs."""
import json
import multiprocessing as mp
import os
import selectors
import socket
import sys
import time
from urllib.parse import urlsplit

import numpy as np


def _request_bytes(u, method, body, headers):
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    hs = {"Host": u.netloc, "User-Agent": "apsi-loadtest", "Connection": "keep-alive"}
    for h in headers:
        k, _, v = h.partition(":")
        hs[k.strip()] = v.strip()
    data = body.encode() if body else b""
    if data or method in ("POST", "PUT", "PATCH"):
        hs["Content-Length"] = str(len(data))
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hs.items()) + "\r\n"
    return head.encode() + data


class _Conn:
    __slots__ = ("sock", "buf", "t0", "need", "status", "chunked", "hdr_end")

    def __init__(self, sock):
        self.sock, self.buf, self.t0, self.need, self.status, self.chunked, self.hdr_end = sock, b"", 0, None, 0, False, -1


def _complete(c):
    """the length of the first full response in c.buf, or 0"""
    if c.hdr_end < 0:
        i = c.buf.find(b"\r\n\r\n")
        if i < 0:
            return 0
        c.hdr_end = i + 4
        head = c.buf[:i].decode("latin-1").split("\r\n")
        try:
            c.status = int(head[0].split()[1])
        except (IndexError, ValueError):
            c.status = -1
        c.need, c.chunked = 0, False
        for ln in head[1:]:
            k, _, v = ln.partition(":")
            k = k.strip().lower()
            if k == "content-length":
                c.need = int(v.strip())
            elif k == "transfer-encoding" and "chunked" in v.lower():
                c.chunked = True
    if c.chunked:
        end = c.buf.find(b"\r\n0\r\n\r\n", c.hdr_end - 2)
        return end + 7 if end >= 0 else 0
    total = c.hdr_end + c.need
    return total if len(c.buf) >= total else 0


def _worker(args):
    host, port, req, nconn, duration, q = args
    sel = selectors.DefaultSelector()
    lat, statuses, errors, nbytes = [], {}, {}, 0

    def open_one():
        s = socket.create_connection((host, port), timeout=5)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.setblocking(False)
        c = _Conn(s)
        sel.register(s, selectors.EVENT_READ, c)
        return c

    conns = []
    for _ in range(nconn):
        try:
            conns.append(open_one())
        except OSError as e:
            errors[f"connect: {type(e).__name__}"] = errors.get(f"connect: {type(e).__name__}", 0) + 1
    end = time.perf_counter() + duration

    def send(c):
        c.buf, c.hdr_end = b"", -1
        c.t0 = time.perf_counter_ns()
        try:
            c.sock.sendall(req)
        except OSError as e:
            return e
        return None

    for c in conns:
        send(c)
    while conns and time.perf_counter() < end:
        for key, _ev in sel.select(timeout=0.05):
            c = key.data
            try:
                chunk = c.sock.recv(262144)
            except BlockingIOError:
                continue
            except OSError as e:
                chunk, err = b"", e
            else:
                err = None
            if not chunk:
                k = "closed by server" if err is None else f"read: {type(err).__name__}"
                errors[k] = errors.get(k, 0) + 1
                sel.unregister(c.sock)
                c.sock.close()
                conns.remove(c)
                try:
                    nc = open_one()
                    conns.append(nc)
                    send(nc)
                except OSError:
                    pass
                continue
            c.buf += chunk
            n = _complete(c)
            if n:
                lat.append(time.perf_counter_ns() - c.t0)
                statuses[c.status] = statuses.get(c.status, 0) + 1
                nbytes += n
                if time.perf_counter() < end:
                    e = send(c)
                    if e is not None:
                        errors[f"write: {type(e).__name__}"] = errors.get(f"write: {type(e).__name__}", 0) + 1
    for c in conns:
        c.sock.close()
    q.put((np.array(lat, dtype=np.int64), statuses, errors, nbytes))


def run(url, connections=64, duration=10.0, processes=None, method="GET", body=None, headers=()):
    u = urlsplit(url)
    if u.scheme != "http":
        raise SystemExit("apsi loadtest: plain http:// URLs only (test the server's own port or a proxy's plain side)")
    host, port = u.hostname, u.port or 80
    req = _request_bytes(u, method.upper(), body, headers)
    procs = max(1, min(int(processes or os.cpu_count() or 1), connections))
    per = [connections // procs + (1 if k < connections % procs else 0) for k in range(procs)]
    ctx = mp.get_context("spawn" if os.name == "nt" else "fork")
    q = ctx.Queue()
    ps = [ctx.Process(target=_worker, args=((host, port, req, n, float(duration), q),)) for n in per]
    t0 = time.perf_counter()
    for p in ps:
        p.start()
    parts = [q.get() for _ in ps]
    for p in ps:
        p.join()
    wall = time.perf_counter() - t0
    lat = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0, np.int64)
    statuses, errors, nbytes = {}, {}, 0
    for _l, st, er, nb in parts:
        for k, v in st.items():
            statuses[k] = statuses.get(k, 0) + v
        for k, v in er.items():
            errors[k] = errors.get(k, 0) + v
        nbytes += nb
    ms = lat / 1e6
    pct = {}
    for p in (50, 75, 90, 95, 99, 99.9, 99.99):
        pct[f"p{p:g}"] = float(np.percentile(ms, p)) if ms.size else 0.0
    res = {"url": url, "connections": connections, "processes": procs, "seconds": round(float(duration), 3),
           "requests": int(ms.size), "requests_per_s": round(ms.size / float(duration), 1) if duration else 0.0,
           "bytes_per_s": round(nbytes / float(duration)) if duration else 0, "status": {str(k): v for k, v in sorted(statuses.items())},
           "errors": errors, "latency_ms": dict(pct, mean=float(ms.mean()) if ms.size else 0.0,
                                                 stdev=float(ms.std()) if ms.size else 0.0,
                                                 min=float(ms.min()) if ms.size else 0.0,
                                                 max=float(ms.max()) if ms.size else 0.0),
           "histogram": _histogram(ms), "wall_s": round(wall, 3)}
    return res


def _histogram(ms):
    """[upper bound in ms, count] on a log scale: 0.05 ms to 10 s"""
    if ms.size == 0:
        return []
    edges = [0.05 * 2 ** k for k in range(18)]
    counts, lo = [], 0.0
    for e in edges:
        counts.append([e, int(((ms > lo) & (ms <= e)).sum()) + (int((ms <= 0).sum()) if lo == 0.0 else 0)])
        lo = e
    counts.append([float("inf"), int((ms > lo).sum())])
    while counts and counts[-1][1] == 0:
        counts.pop()
    k = 0
    while k < len(counts) and counts[k][1] == 0:
        k += 1
    return counts[max(0, k - 1):]


def report(res):
    lm = res["latency_ms"]
    out = [f"{res['url']}: {res['connections']} connections, {res['processes']} processes, {res['seconds']} s",
           f"  requests      {res['requests']}  ({res['requests_per_s']:.0f}/s, "
           f"{res['bytes_per_s'] / 1e6:.2f} MB/s)",
           "  status        " + ", ".join(f"{k}: {v}" for k, v in res["status"].items()),
           "  errors        " + (", ".join(f"{k}: {v}" for k, v in res["errors"].items()) or "none"),
           f"  latency ms    mean {lm['mean']:.3f}  stdev {lm['stdev']:.3f}  min {lm['min']:.3f}  max {lm['max']:.3f}",
           "                " + "  ".join(f"{k} {lm[k]:.3f}" for k in ("p50", "p75", "p90", "p95", "p99", "p99.9",
                                                                      "p99.99")),
           "  histogram (ms, requests)"]
    total = max(1, res["requests"])
    top = max([c for _e, c in res["histogram"]] or [1])
    lo = 0.0
    for e, c in res["histogram"]:
        label = f"> {lo:.3g}" if e == float("inf") else f"{lo:.3g} - {e:.3g}"
        out.append(f"  {label:>16}  {c:>9}  {100 * c / total:6.2f}%  " + "#" * int(round(40 * c / top)))
        lo = e
    if res["requests"] == 0:
        out.append("  no answers: is the server running at that address?")
    return "\n".join(out)


def cmd_loadtest(args):
    res = run(args.url, args.connections, args.duration, args.processes, args.method, args.body, args.header or [])
    if args.json:
        print(json.dumps(res, default=lambda x: "inf" if x == float("inf") else x))
    else:
        print(report(res))
    return 0 if res["requests"] else 1


def register(sub):
    p = sub.add_parser("loadtest", help="HTTP load test: requests/s, p50 ... p99.99, the slowest request, a "
                                        "latency histogram")
    p.add_argument("url")
    p.add_argument("-c", "--connections", type=int, default=64)
    p.add_argument("-d", "--duration", type=float, default=10.0, help="seconds (default 10)")
    p.add_argument("-p", "--processes", type=int, default=None, help="worker processes (default: every CPU)")
    p.add_argument("-m", "--method", default="GET")
    p.add_argument("-b", "--body", default=None)
    p.add_argument("-H", "--header", action="append", help="'Name: value' (repeatable)")
    p.add_argument("--json", action="store_true", help="the results as JSON")
    p.set_defaults(fn=cmd_loadtest)
    return p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    register(ap.add_subparsers())
    a = ap.parse_args(["loadtest"] + sys.argv[1:])
    sys.exit(a.fn(a))
