"""Many concurrent keep-alive connections against an Apsi server (the 10,000-connection target of 3.07.2).

    python tools/c10k.py http://127.0.0.1:8080/hello --connections 10000 --requests 5
    python tools/c10k.py ws://127.0.0.1:8080/ws --connections 1000 --requests 5      (WebSocket: echo messages)

Every connection is opened first and kept open, then each sends its requests one after another (keep-alive), all
connections at once. Prints the connections that opened, requests answered, errors, requests/s and p50 / p99
latency. Exit code 1 when any connection or request failed."""
import argparse
import asyncio
import base64
import os
import struct
import sys
import time
from urllib.parse import urlparse


def _raise_fd_limit(n):
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = min(hard, max(soft, n + 256)) if hard != resource.RLIM_INFINITY else max(soft, n + 256)
        if want > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        return resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    except (ImportError, ValueError, OSError):
        return None


async def _http(host, port, path, n, lat, errs, opened, start):
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(host, port), 60)
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"connect: {type(e).__name__}")
        return
    opened.append(1)
    await start.wait()
    req = f"GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode()
    try:
        for _ in range(n):
            t0 = time.perf_counter()
            w.write(req)
            await w.drain()
            head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 60)
            status = int(head.split(b" ", 2)[1])
            length = 0
            for line in head.split(b"\r\n"):
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":")[1])
            if length:
                await r.readexactly(length)
            lat.append(time.perf_counter() - t0)
            if status >= 400:
                errs.append(f"HTTP {status}")
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"request: {type(e).__name__}")
    finally:
        w.close()


def _ws_frame(payload):
    mask = os.urandom(4)
    data = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    n = len(payload)
    head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else bytes([0x80 | 126]) + struct.pack(">H", n))
    return head + mask + data


async def _ws(host, port, path, n, lat, errs, opened, start):
    try:
        r, w = await asyncio.wait_for(asyncio.open_connection(host, port), 60)
        key = base64.b64encode(os.urandom(16)).decode()
        w.write((f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        await w.drain()
        head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 60)
        if b" 101 " not in head.split(b"\r\n")[0]:
            errs.append("upgrade refused")
            w.close()
            return
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"connect: {type(e).__name__}")
        return
    opened.append(1)
    await start.wait()
    try:
        for i in range(n):
            msg = f"hello {i}".encode()
            t0 = time.perf_counter()
            w.write(_ws_frame(msg))
            await w.drain()
            b0, b1 = await asyncio.wait_for(r.readexactly(2), 60)
            ln = b1 & 0x7F
            if ln == 126:
                ln = struct.unpack(">H", await r.readexactly(2))[0]
            elif ln == 127:
                ln = struct.unpack(">Q", await r.readexactly(8))[0]
            await r.readexactly(ln)
            lat.append(time.perf_counter() - t0)
    except Exception as e:                                         # noqa: BLE001
        errs.append(f"message: {type(e).__name__}")
    finally:
        w.close()


async def main(url, conns, n):
    u = urlparse(url)
    host, port, path = u.hostname, u.port or 80, u.path or "/"
    lat, errs, opened = [], [], []
    start = asyncio.Event()
    fn = _ws if u.scheme == "ws" else _http
    tasks = []
    t_open = time.perf_counter()
    for i in range(conns):                       # open in waves, as clients arrive (and the backlog allows)
        tasks.append(asyncio.ensure_future(fn(host, port, path, n, lat, errs, opened, start)))
        if i % 200 == 199:
            await asyncio.sleep(0.05)
    while len(opened) + sum(1 for e in errs if e.startswith(("connect", "upgrade"))) < conns:
        await asyncio.sleep(0.05)
    t_opened = time.perf_counter() - t_open
    t0 = time.perf_counter()
    start.set()
    await asyncio.gather(*tasks)
    wall = time.perf_counter() - t0
    lat.sort()
    p = (lambda q: 1000 * lat[min(len(lat) - 1, int(q * len(lat)))]) if lat else (lambda q: float("nan"))
    print(f"{len(opened)} of {conns} connections open (in {t_opened:.1f} s), {len(lat)} of {conns * n} "
          f"{'messages' if fn is _ws else 'requests'} answered in {wall:.1f} s ({len(lat) / wall:,.0f}/s), "
          f"p50 {p(0.5):.1f} ms, p99 {p(0.99):.1f} ms, {len(errs)} errors"
          + (f" ({', '.join(sorted(set(errs))[:5])})" if errs else ""))
    return 1 if errs or len(opened) < conns else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--connections", type=int, default=10000)
    ap.add_argument("--requests", type=int, default=5, help="requests (or messages) per connection")
    a = ap.parse_args()
    lim = _raise_fd_limit(a.connections)
    if lim is not None and lim < a.connections + 64:
        print(f"note: this process may open only {lim} files (ulimit -n); raise it for {a.connections} connections",
              file=sys.stderr)
    try:
        import uvloop
        uvloop.install()
    except ImportError:
        pass
    sys.exit(asyncio.run(main(a.url, a.connections, a.requests)))
