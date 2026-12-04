"""A realistic web server test: the shop API of app.apsi (SQLite lookups, a search, an HTML page, a static file) under
the load of real visitors, Apsi (its own runtime, one process and one per core, and the Python host) against the same
server in Node.js (node_app.js).

    python benchmarks/web/realistic/run.py [--rounds 3] [--pause 20] [--out DIR]

Every request is drawn from the same mix: 60 % item lookups, 20 % searches, 15 % HTML pages, 5 % a 40 KB script.

* normal load: requests arrive on a fixed schedule (200, 1,000 and 3,000 a second, 32 connections); the latency is
  counted from the moment each request was due, so a server that falls behind shows it (p50 / p99 / p99.9)
* full load: 64 and 256 connections send as fast as the answers come back (the most the machine serves)

Each case runs --rounds times with --pause seconds of rest between rounds; the median round is reported. Needs Go
(the load generator in loadmix/) and Node.js 22 or newer.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MIX = "60:/api/item/{n},20:/api/search?cat={cat},15:/page/{n},5:/static/app.js"
LINE = re.compile(r"= (\d+) req/s, p50 ([\d.]+) ms, p90 ([\d.]+) ms, p99 ([\d.]+) ms, p99\.9 ([\d.]+) ms, "
                  r"([\d.]+) MB/s, errors (\d+), non-2xx (\d+)")


def wait(port, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/item/1", timeout=2).read()
            return True
        except Exception:                                      # noqa: BLE001
            time.sleep(0.3)
    return False


def load(tool, port, conns, secs, rate=None):
    args = [tool, f"127.0.0.1:{port}", MIX, str(conns), str(secs)] + ([str(rate)] if rate else [])
    out = subprocess.run(args, capture_output=True, text=True, timeout=secs + 120).stdout
    m = LINE.search(out)
    if not m:
        return {"raw": out.strip()}
    keys = ("rps", "p50", "p90", "p99", "p999", "mbps", "errors", "non2xx")
    return dict(zip(keys, (float(x) for x in m.groups())), raw=out.strip())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--pause", type=float, default=20)
    ap.add_argument("--secs", type=int, default=10)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="apsi-web-")
    tool = os.path.join(tmp, "loadmix")
    subprocess.run(["go", "build", "-o", tool, "."], cwd=os.path.join(HERE, "loadmix"), check=True)
    auto = os.path.join(HERE, "app_auto.apsi")
    open(auto, "w").write(open(os.path.join(HERE, "app.apsi")).read().replace("app.run(port=PORT)",
                                                                             'app.run(port=PORT, processes="auto")'))
    exes = {}
    for src in ("app.apsi", "app_auto.apsi"):              # Apsi's own runtime: built once, then run as a program
        name = src[:-5]
        subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-net", "--allow-read", src, "-o", tmp,
                        "--name", name], cwd=HERE, check=True, env=dict(os.environ, PYTHONPATH=ROOT),
                       stdout=subprocess.DEVNULL)
        exes[name] = os.path.join(tmp, name + (".exe" if os.name == "nt" else ""))
    servers = [
        ("Apsi, one process", [exes["app"]], 58190),
        ("Apsi, one process per core", [exes["app_auto"]], 58190),
        ("Apsi on the Python host", [sys.executable, "-m", "apsi", "run", "--python", "app.apsi", "--allow-net",
                                     "--allow-read"], 58190),
        ("Node.js", ["node", "node_app.js"], 58192),
    ]
    cases = [("normal", 32, r) for r in (200, 1000, 3000)] + [("full", c, None) for c in (64, 256)]
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_NATIVE_QUIET="1")
    results = {}
    try:
        for rnd in range(a.rounds):
            for name, cmd, port in servers:
                p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    if not wait(port):
                        print(f"{name}: did not start", flush=True)
                        continue
                    load(tool, port, 32, 2)                            # warm up
                    for kind, conns, rate in cases:
                        r = load(tool, port, conns, a.secs, rate)
                        results.setdefault((name, kind, conns, rate), []).append(r)
                        print(f"round {rnd + 1} {name:28s} {kind:6s} {conns:3d} conns "
                              f"{('%d/s' % rate) if rate else 'max':>6}: {r.get('raw')}", flush=True)
                finally:
                    p.terminate()
                    try:
                        p.wait(10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                    time.sleep(2)
            if rnd + 1 < a.rounds:
                time.sleep(a.pause)
    finally:
        os.remove(auto)
        shutil.rmtree(tmp, ignore_errors=True)
    rows = []
    for (name, kind, conns, rate), rs in results.items():
        rs = [r for r in rs if "rps" in r]
        if not rs:
            continue
        rs.sort(key=lambda r: r["rps"] if kind == "full" else r["p99"])
        med = rs[len(rs) // 2]
        rows.append({"server": name, "load": kind, "conns": conns, "rate": rate, **{k: med[k] for k in
                     ("rps", "p50", "p90", "p99", "p999", "mbps", "errors", "non2xx")},
                     "rounds": [r["rps"] if kind == "full" else r["p99"] for r in rs]})
    os.makedirs(a.out, exist_ok=True)
    json.dump({"mix": MIX, "rounds": a.rounds, "pause_s": a.pause, "secs": a.secs, "cpus": os.cpu_count(),
               "rows": rows}, open(os.path.join(a.out, "web_realistic.json"), "w"), indent=1)
    for r in rows:
        print(f"{r['server']:28s} {r['load']:6s} {r['conns']:3d} {('%d/s' % r['rate']) if r['rate'] else 'max':>6} "
              f"{r['rps']:8.0f} req/s  p50 {r['p50']:6.2f}  p99 {r['p99']:7.2f}  p99.9 {r['p999']:7.2f} ms  "
              f"errors {int(r['errors'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
