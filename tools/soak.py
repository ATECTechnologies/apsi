"""Soak test: a steady mixed load on a running server for a long time, watching its memory (the 24-hour target of
3.07.2: no memory growth and no failed requests).

    python tools/soak.py http://127.0.0.1:8080/hello --pid 12345 --hours 24
    python tools/soak.py http://127.0.0.1:8080/hello --pid 12345 --minutes 5 --ws ws://127.0.0.1:8080/ws

The load: keep-alive connections that each send requests one after another, connections that open, send a few
requests and close (churn), and with --ws WebSocket clients that send messages. Every --every seconds a line with the
requests so far, the errors and the server's resident memory (from /proc, or psutil on Windows and macOS). At the end:
the memory of the first and the last quarter of the run (the growth), the errors, and the exit code 1 when any request
failed or the memory of the last quarter is more than --grow (default 10 %) above the first quarter's."""
import argparse
import asyncio
import os
import sys
import time
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from c10k import _ws_frame, _raise_fd_limit                    # noqa: E402


def rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss // 1024
    except Exception:                                          # noqa: BLE001
        return None


class Stats:
    def __init__(self):
        self.ok = 0
        self.errors = {}

    def err(self, what):
        self.errors[what] = self.errors.get(what, 0) + 1


async def _get(r, w, host, path):
    w.write(f"GET {path} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode())
    await w.drain()
    head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 30)
    status = int(head.split(b" ", 2)[1])
    for line in head.split(b"\r\n"):
        if line.lower().startswith(b"content-length:"):
            await r.readexactly(int(line.split(b":")[1]))
    return status


async def keepalive(host, port, path, st, stop):
    while not stop.is_set():
        try:
            r, w = await asyncio.open_connection(host, port)
            while not stop.is_set():
                s = await _get(r, w, host, path)
                if s >= 400:
                    st.err(f"HTTP {s}")
                else:
                    st.ok += 1
            w.close()
        except Exception as e:                                  # noqa: BLE001
            st.err(type(e).__name__)
            await asyncio.sleep(0.1)


async def churn(host, port, path, st, stop, wait):
    while not stop.is_set():
        await asyncio.sleep(wait)               # (closed connections wait in TIME_WAIT: Windows keeps 4 minutes of them)
        try:
            r, w = await asyncio.open_connection(host, port)
            for _ in range(3):
                s = await _get(r, w, host, path)
                if s >= 400:
                    st.err(f"HTTP {s}")
                else:
                    st.ok += 1
            w.close()
            await w.wait_closed()
        except Exception as e:                                  # noqa: BLE001
            st.err(type(e).__name__)
            await asyncio.sleep(0.1)


async def ws_client(url, st, stop):
    import base64
    u = urlparse(url)
    while not stop.is_set():
        try:
            r, w = await asyncio.open_connection(u.hostname, u.port or 80)
            key = base64.b64encode(os.urandom(16)).decode()
            w.write((f"GET {u.path} HTTP/1.1\r\nHost: {u.hostname}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                     f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            await w.drain()
            await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), 30)
            for i in range(200):
                if stop.is_set():
                    break
                w.write(_ws_frame(f"soak {i}".encode()))
                await w.drain()
                _, b1 = await asyncio.wait_for(r.readexactly(2), 30)
                await r.readexactly(b1 & 0x7F)
                st.ok += 1
            w.close()
        except Exception as e:                                  # noqa: BLE001
            st.err("ws " + type(e).__name__)
            await asyncio.sleep(0.1)


async def main(a):
    u = urlparse(a.url)
    host, port, path = u.hostname, u.port or 80, u.path or "/"
    st, stop = Stats(), asyncio.Event()
    secs = a.hours * 3600 + a.minutes * 60
    tasks = [asyncio.ensure_future(keepalive(host, port, path, st, stop)) for _ in range(a.keepalive)]
    tasks += [asyncio.ensure_future(churn(host, port, path, st, stop, a.churn_wait)) for _ in range(a.churn)]
    if a.ws:
        tasks += [asyncio.ensure_future(ws_client(a.ws, st, stop)) for _ in range(a.ws_clients)]
    t0 = time.monotonic()
    samples = []
    while time.monotonic() - t0 < secs:
        await asyncio.sleep(min(a.every, max(0.1, secs - (time.monotonic() - t0))))
        mem = rss_kb(a.pid) if a.pid else None
        samples.append((time.monotonic() - t0, mem))
        print(f"{time.monotonic() - t0:8.0f} s  {st.ok:>12,} answered  {sum(st.errors.values()):>6} errors  "
              f"server memory {mem / 1024:.1f} MB" if mem else
              f"{time.monotonic() - t0:8.0f} s  {st.ok:>12,} answered  {sum(st.errors.values()):>6} errors", flush=True)
    stop.set()
    await asyncio.gather(*tasks, return_exceptions=True)
    wall = time.monotonic() - t0
    mems = [m for _, m in samples if m]
    rc = 1 if st.errors else 0
    print(f"\n{st.ok:,} answered in {wall:.0f} s ({st.ok / wall:,.0f}/s), {sum(st.errors.values())} errors"
          + (f" {st.errors}" if st.errors else ""))
    if len(mems) >= 4:
        q = max(1, len(mems) // 4)
        first, last = sum(mems[:q]) / q, sum(mems[-q:]) / q
        growth = 100 * (last - first) / first
        print(f"server memory: {first / 1024:.1f} MB in the first quarter, {last / 1024:.1f} MB in the last "
              f"({growth:+.1f} %), peak {max(mems) / 1024:.1f} MB")
        if growth > a.grow:
            rc = 1
    return rc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--pid", type=int, help="the server's process id (its memory is watched)")
    ap.add_argument("--hours", type=float, default=0)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--keepalive", type=int, default=64, help="keep-alive connections (default 64)")
    ap.add_argument("--churn", type=int, default=16, help="connections that open, send 3 requests and close")
    ap.add_argument("--churn-wait", type=float, default=1.0, help="seconds each churn client waits between connections")
    ap.add_argument("--ws", help="a WebSocket echo URL to load too")
    ap.add_argument("--ws-clients", type=int, default=16)
    ap.add_argument("--every", type=float, default=60, help="seconds between report lines")
    ap.add_argument("--grow", type=float, default=10, help="allowed memory growth, percent (default 10)")
    a = ap.parse_args()
    if not a.hours and not a.minutes:
        a.hours = 24
    _raise_fd_limit(a.keepalive + a.churn + a.ws_clients + 64)
    sys.exit(asyncio.run(main(a)))
