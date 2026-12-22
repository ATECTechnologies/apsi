"""Every benchmark section of apsi.dev/benchmarks on this machine, in one run, for the current Apsi version only (no comparison
with earlier versions): raw output of every command kept, one results file for the website.

    python benchmarks/bench_all.py [--out DIR] [--rounds 3] [--only SECTION,...] [--skip SECTION,...]

Sections (the website's tabs):
  ownrt      Apsi's own runtime against the Python host: benchmarks/versions/programs.apsi, both ways
  native     native programs: tests/speed (start-up, loops, calls, lists, dicts, strings, objects, text, tensors)
  realtime   rt loops at 1000 / 2000 / 4000 Hz (deadline misses and jitter); rt vision per frame size
  web        the web server: requests per second, latency (benchmarks/web/srv.apsi under a load generator)
  webreal    the shop API under a real mix of requests (benchmarks/web/realistic), Node.js beside it when installed
  tables     data frames (benchmarks/dataframe)
  matmul     matrix multiply (benchmarks/matmul/mm.apsi), NumPy beside it when installed
  python     Python programs converted to Apsi against CPython (benchmarks/python)
  ai         three small models trained from scratch on the processor (benchmarks/ai/learn.apsi)
  gpu        the GPU trainer: 127 M and 10.9 M GPTs, 3 whole runs each (apsi gpu bench); needs an NVIDIA card
  cpu        the heavy CPU programs in Apsi and every other language installed (benchmarks/heavy/run.py)

Every section that cannot run here (no card, no compiler, no Node.js) is listed as not measured with the reason.
Results: DIR/results-<version>.json (read by the website's import script), DIR/RESULTS.md, DIR/logs/*.log.
"""
import argparse
import json
import os
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from apsi import __version__ as VERSION      # (this source tree's Apsi)
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
PY = sys.executable
SECTIONS = ["ownrt", "native", "realtime", "web", "webreal", "tables", "matmul", "python", "ai", "gpu", "cpu"]


class Run:
    def __init__(self, out, rounds):
        self.out = out
        self.rounds = rounds
        self.logs = os.path.join(out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.results = {"version": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine(),
                        "sections": {}, "not_measured": {}}
        self.env = {**os.environ, "PYTHONPATH": ROOT, "APSI_NATIVE_QUIET": "1", "PYTHONIOENCODING": "utf-8"}

    def sh(self, section, args, cwd=ROOT, timeout=1800, env=None, check=False):
        """run a command, its output appended to logs/SECTION.log; returns (code, output, seconds)"""
        t = time.time()
        try:
            r = subprocess.run(args, cwd=cwd, env=env or self.env, capture_output=True, text=True, timeout=timeout,
                               encoding="utf-8", errors="replace")
            code, out = r.returncode, (r.stdout or "") + (r.stderr or "")
        except subprocess.TimeoutExpired as e:
            code, out = -1, f"TIMEOUT after {timeout} s\n{e.stdout or ''}"
        except OSError as e:
            code, out = -2, f"could not start: {e}"
        sec = time.time() - t
        with open(os.path.join(self.logs, section + ".log"), "a", encoding="utf-8") as fh:
            fh.write(f"### {' '.join(map(str, args))}   (exit {code}, {sec:.1f} s)\n{out}\n")
        if check and code != 0:
            raise RuntimeError(f"{' '.join(map(str, args))[:120]} failed (exit {code}): {_last(out)}")
        return code, out, sec

    def apsi(self, section, *a, **kw):
        return self.sh(section, [PY, "-m", "apsi", *a], **kw)

    def put(self, section, data):
        self.results["sections"][section] = data
        self.save()

    def skip(self, section, why):
        self.results["not_measured"][section] = why
        self.save()
        print(f"   not measured: {why}", flush=True)

    def save(self):
        with open(os.path.join(self.out, f"results-{VERSION}.json"), "w", encoding="utf-8") as fh:
            json.dump(self.results, fh, indent=1)


def _last(text, n=200):
    lines = [x for x in str(text).strip().splitlines() if x.strip()]
    return lines[-1][:n] if lines else ""


def machine():
    m = {"os": platform.platform(), "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
         "cores": os.cpu_count()}
    try:
        if WIN:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                               capture_output=True, text=True, timeout=30)
            lines = [x.strip() for x in r.stdout.splitlines() if x.strip()]
            if lines:
                m["cpu"] = lines[0]
            if len(lines) > 1 and lines[1].isdigit():
                m["memory_gb"] = round(int(lines[1]) / 1024 ** 3)
        else:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        m["cpu"] = line.split(":", 1)[1].strip()
                        break
    except Exception:                                      # noqa: BLE001 - the machine line is informative only
        pass
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
            m["gpu"] = r.stdout.strip().splitlines()[0]
        except Exception:                                  # noqa: BLE001
            pass
    return m


def best_of(rows):
    """{name: [ms, ...]} -> {name: {"best": ms, "median": ms, "runs": n}}"""
    return {k: {"best": min(v), "median": statistics.median(v), "runs": len(v)} for k, v in rows.items() if v}


TIMING = re.compile(r"^(.+?):\s+([0-9.]+) ms(?: \[check (.+)\])?\s*$")


def parse_timings(text):
    out = {}
    for line in text.splitlines():
        m = TIMING.match(line.strip())
        if m:
            out[m.group(1)] = (float(m.group(2)), m.group(3))
    return out


# ------------------------------------------------------------------ sections
def s_ownrt(r):
    src = os.path.join(HERE, "versions", "programs.apsi")
    exe_dir = os.path.join(r.out, "bin_ownrt")
    code, out, _ = r.apsi("ownrt", "build", "--native", src, "-o", exe_dir, timeout=3600)
    if code != 0:
        return r.skip("ownrt", "the native build failed: " + _last(out))
    exe = os.path.join(exe_dir, "programs" + EXE)
    host, own, checks_ok = {}, {}, True
    for _ in range(r.rounds):
        c1, o1, _ = r.apsi("ownrt", "run", "--python", src, timeout=3600)
        c2, o2, _ = r.sh("ownrt", [exe], timeout=3600)
        t1, t2 = parse_timings(o1), parse_timings(o2)
        for k, (ms, chk) in t1.items():
            host.setdefault(k, []).append(ms)
        for k, (ms, chk) in t2.items():
            own.setdefault(k, []).append(ms)
            if k in t1 and t1[k][1] != chk:
                checks_ok = False
    h, o = best_of(host), best_of(own)
    rows = [{"program": k, "host_ms": h[k]["best"], "own_ms": o[k]["best"], "speedup": h[k]["best"] / o[k]["best"]}
            for k in h if k in o and o[k]["best"] > 0]
    r.put("ownrt", {"title": "Own runtime against the Python host", "rows": rows, "same_results": checks_ok,
                    "how": f"benchmarks/versions/programs.apsi: apsi run --python and the program built with apsi build --native, {r.rounds} rounds, best of each"})


def s_native(r):
    out_dir = os.path.join(r.out, "speed")
    code, out, _ = r.sh("native", [PY, os.path.join(ROOT, "tests", "run_all.py"), "--only", "speed", "--out", out_dir], timeout=7200)
    summ = os.path.join(out_dir, "SUMMARY.txt")
    if not os.path.isfile(summ):
        return r.skip("native", "tests/run_all.py --only speed wrote no summary: " + _last(out))
    rows = []
    text = open(summ, encoding="utf-8", errors="replace").read()
    for line in text.splitlines():
        m = re.match(r"^(PASS|FAIL)\s+speed\s+(\S+)\s+([0-9.]+)s?\s*(.*)$", line.strip())
        if m:
            rows.append({"program": m.group(2), "status": m.group(1), "seconds": float(m.group(3)), "note": m.group(4)})
    g = re.search(r"native is ([0-9.]+)x apsi run's speed", text)
    r.put("native", {"title": "Native programs", "rows": rows, "geomean_speedup": float(g.group(1)) if g else None,
                     "how": "tests/run_all.py --only speed: each program of tests/speed built with ANX and run against apsi run --python"})


RT_LINE = re.compile(r"(\d+) ticks at ([0-9.]+) Hz \(target (\d+) Hz\), lateness p50 ([0-9.]+) µs / p99 ([0-9.]+) µs / max ([0-9.]+) µs, missed (\d+)")


def parse_rt(text):
    m = RT_LINE.search(text)
    if not m:
        return None
    return {"ticks": int(m.group(1)), "hz": float(m.group(2)), "p50_us": float(m.group(4)), "p99_us": float(m.group(5)),
            "max_us": float(m.group(6)), "missed": int(m.group(7))}


def s_realtime(r):
    rows = []
    for hz in (1000, 2000, 4000):
        prog = os.path.join(r.out, f"rt_{hz}.apsi")
        with open(prog, "w") as fh:
            fh.write(f"use rt\nfn f(t, x):\n    pass\nlet s = rt.loop({hz}, f, seconds=5)\nprint(s)\n")
        best = None
        for _ in range(r.rounds):
            code, out, _ = r.apsi("realtime", "run", prog, timeout=600)
            m = parse_rt(out)
            if code == 0 and m:
                if best is None or m.get("missed", 0) < best.get("missed", 1e9):
                    best = m
        rows.append({"hz": hz, "stats": best, "raw": _last(out, 400)})
    vision = []
    code, out, _ = r.apsi("realtime", "run", os.path.join(HERE, "rt", "bench_rt.apsi"), timeout=1800)
    for line in out.splitlines():
        if "ms" in line and "x" in line:
            vision.append(line.strip())
    r.put("realtime", {"title": "Real time", "loops": rows, "vision": vision,
                       "how": "rt.loop at 1000, 2000 and 4000 Hz for 5 s each (best round of three); rt vision per frame size"})


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _wait_port(port, secs=120):
    end = time.time() + secs
    while time.time() < end:
        try:
            socket.create_connection(("127.0.0.1", port), 0.3).close()
            return True
        except OSError:
            time.sleep(0.2)
    return False


def _load(port, path, conns, seconds):
    """a closed-loop load generator in this Python process (threads, keep-alive): requests per second and latency
    percentiles. Used where Go's generator is not installed; the same for every server it measures."""
    import http.client
    import threading
    lat, count, stop = [], [0], time.time() + seconds
    lock = threading.Lock()

    def worker():
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        mine = []
        n = 0
        while time.time() < stop:
            t = time.perf_counter()
            try:
                c.request("GET", path)
                c.getresponse().read()
            except Exception:                              # noqa: BLE001 - a dropped connection: open another
                c.close()
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                continue
            mine.append(time.perf_counter() - t)
            n += 1
        with lock:
            lat.extend(mine)
            count[0] += n

    ths = [threading.Thread(target=worker, daemon=True) for _ in range(conns)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    el = time.time() - t0
    lat.sort()
    q = lambda p: lat[min(len(lat) - 1, int(p * len(lat)))] * 1000 if lat else None
    return {"requests_per_s": count[0] / el, "p50_ms": q(0.5), "p99_ms": q(0.99), "requests": count[0]}


def s_web(r):
    src = open(os.path.join(HERE, "web", "srv.apsi"), encoding="utf-8").read()
    rows = []
    for label, procs in (("one process", None), ("one process per core", '"auto"')):
        port = _free_port()
        text = re.sub(r"app\.run\(port=\d+\)", f"app.run(port={port}" + (f", processes={procs})" if procs else ")"), src)
        prog = os.path.join(r.out, f"web_{port}.apsi")
        open(prog, "w", encoding="utf-8").write(text)
        p = subprocess.Popen([PY, "-m", "apsi", "run", prog, "--allow-net"], cwd=ROOT, env=r.env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not _wait_port(port, 300):
                rows.append({"server": label, "error": "the server did not start"})
                continue
            _load(port, "/hello", 8, 2)
            for conns in (64, 256):
                runs = [_load(port, "/hello", conns, 5) for _ in range(r.rounds)]
                med = sorted(runs, key=lambda x: x["requests_per_s"])[len(runs) // 2]
                rows.append({"server": label, "connections": conns, **med})
                with open(os.path.join(r.logs, "web.log"), "a") as fh:
                    fh.write(f"{label} {conns}: {json.dumps(runs)}\n")
        finally:
            p.terminate()
            try:
                p.wait(20)
            except Exception:                              # noqa: BLE001
                p.kill()
    r.put("web", {"title": "Web server", "rows": rows,
                  "how": f"benchmarks/web/srv.apsi (/hello) under apsi run; a closed-loop load generator with 64 and 256 keep-alive connections, 5 s, median of {r.rounds}"})


def s_webreal(r):
    if not shutil.which("go"):
        return r.skip("webreal", "Go is not installed (the load generator of benchmarks/web/realistic is written in Go)")
    out_dir = os.path.join(r.out, "webreal")
    code, out, _ = r.sh("webreal", [PY, os.path.join(HERE, "web", "realistic", "run.py"), "--rounds", str(r.rounds),
                                    "--pause", "10", "--out", out_dir], timeout=7200)
    res = os.path.join(out_dir, "web_realistic.json")
    if code != 0 or not os.path.isfile(res):
        return r.skip("webreal", "benchmarks/web/realistic/run.py failed: " + _last(out))
    r.put("webreal", {"title": "Web, real load", "results": json.load(open(res, encoding="utf-8")),
                      "how": "benchmarks/web/realistic: 60 % item lookups, 20 % searches, 15 % pages, 5 % a 40 KB file"})


def s_tables(r):
    # (-P: the script's folder holds a csv.py of its own, which must not hide the standard csv module from pandas)
    code, out, _ = r.sh("tables", [PY, "-P", os.path.join(HERE, "dataframe", "run.py")], timeout=3600)
    if code != 0:
        return r.skip("tables", "benchmarks/dataframe/run.py failed (needs pandas and NumPy): " + _last(out))
    rows = []
    for line in out.splitlines():
        m = re.match(r"^\s*(.+?)\s{2,}([0-9.]+)\s*ms\s+([0-9.]+)\s*ms", line)
        if m:
            rows.append({"operation": m.group(1).strip(), "pandas_ms": float(m.group(2)), "apsi_ms": float(m.group(3))})
    r.put("tables", {"title": "Tables", "rows": rows, "raw": out[-4000:], "how": "benchmarks/dataframe/run.py, 2 M rows"})


def s_matmul(r):
    runs = []
    for _ in range(r.rounds):
        code, out, _ = r.apsi("matmul", "run", os.path.join(HERE, "matmul", "mm.apsi"), "--allow-env", timeout=1800)
        runs.append(out)
        if code != 0:
            return r.skip("matmul", "mm.apsi failed: " + _last(out))
    py = []
    try:
        import numpy  # noqa: F401
        for _ in range(r.rounds):
            py.append(r.sh("matmul", [PY, os.path.join(HERE, "matmul", "mm.py")], timeout=1800)[1])
    except ImportError:
        pass
    r.put("matmul", {"title": "Matrix multiply", "apsi": runs, "numpy": py,
                     "how": f"benchmarks/matmul/mm.apsi (loops, dot form, @) and mm.py with NumPy, {r.rounds} rounds"})


def s_python(r):
    rows = []
    d = os.path.join(HERE, "python")
    for f in ("nbody", "objs", "strs"):
        cp, ap = [], []
        r.apsi("python", "run", f + ".apsi", cwd=d, timeout=1800)       # (first run: the build, not measured)
        for _ in range(r.rounds):
            _, _, s1 = r.sh("python", [PY, f + ".py"], cwd=d, timeout=1800)
            c2, o2, s2 = r.apsi("python", "run", f + ".apsi", cwd=d, timeout=1800)
            cp.append(s1)
            if c2 == 0:
                ap.append(s2)
        if ap:
            rows.append({"program": f, "cpython_s": min(cp), "apsi_s": min(ap), "speedup": min(cp) / min(ap)})
    r.put("python", {"title": "Python", "rows": rows,
                     "how": f"benchmarks/python: the same program in CPython and converted to Apsi (apsi run, whole process time after one run that builds it), best of {r.rounds}"})


def s_ai(r):
    code, out, sec = r.apsi("ai", "run", os.path.join(HERE, "ai", "learn.apsi"), "--allow-python", timeout=3600)
    if code != 0:
        return r.skip("ai", "benchmarks/ai/learn.apsi failed: " + _last(out))
    r.put("ai", {"title": "AI", "output": out[-3000:], "seconds": sec, "how": "benchmarks/ai/learn.apsi: three models trained from scratch on the processor"})


def s_gpu(r):
    if not shutil.which("nvidia-smi"):
        return r.skip("gpu", "no NVIDIA card (nvidia-smi not found)")
    rows = []
    for model in ("127m", "11m"):
        for i in range(3):
            code, out, sec = r.apsi("gpu", "gpu", "bench", *([] if model == "127m" else [model]), timeout=7200)
            tok = re.findall(r"([0-9][0-9,]*)\s*tokens/s", out)
            temp = re.findall(r"([0-9]+)\s*°?C", out)
            rows.append({"model": model, "run": i + 1, "exit": code, "tokens_per_s": tok[-1].replace(",", "") if tok else None,
                         "max_temp_c": max(map(int, temp)) if temp else None,
                         "temperature_control": "hold the temperature" in out, "seconds": sec, "tail": _last(out, 300)})
            r.put("gpu", {"title": "Desktop GPU training", "rows": rows,
                          "how": "apsi gpu bench (127 M GPT) and apsi gpu bench 11m: whole 2-epoch trainings, 3 runs each"})
            time.sleep(20)


def s_cpu(r):
    out_dir = os.path.join(r.out, "cpu")
    os.makedirs(out_dir, exist_ok=True)
    code, out, _ = r.sh("cpu", [PY, os.path.join(HERE, "heavy", "run.py")], timeout=10800)
    res = os.path.join(HERE, "heavy", "results.json")
    if code != 0 or not os.path.isfile(res):
        return r.skip("cpu", "benchmarks/heavy/run.py failed: " + _last(out))
    shutil.copy(res, os.path.join(out_dir, "results.json"))
    md = os.path.join(HERE, "heavy", "results.md")
    if os.path.isfile(md):
        shutil.copy(md, os.path.join(out_dir, "results.md"))
    r.put("cpu", {"title": "CPU against other languages", "results": json.load(open(res, encoding="utf-8")),
                  "how": "benchmarks/heavy/run.py: the same programs in every language installed; missing ones are listed"})


def write_md(r):
    lines = [f"# Apsi {VERSION} benchmarks", "", f"Machine: {json.dumps(r.results['machine'])}", ""]
    for name, sec in r.results["sections"].items():
        lines.append(f"## {sec.get('title', name)}")
        lines.append(f"_{sec.get('how', '')}_")
        for row in sec.get("rows", []):
            lines.append("- " + ", ".join(f"{k}: {round(v, 3) if isinstance(v, float) else v}" for k, v in row.items()))
        lines.append("")
    if r.results["not_measured"]:
        lines.append("## Not measured")
        for k, v in r.results["not_measured"].items():
            lines.append(f"- {k}: {v}")
    with open(os.path.join(r.out, "RESULTS.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "bench-" + VERSION))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip", default="")
    a = ap.parse_args()
    r = Run(os.path.abspath(a.out), a.rounds)
    only = [x for x in a.only.split(",") if x]
    skip = {x for x in a.skip.split(",") if x}
    for name in only or SECTIONS:
        if name in skip:
            r.skip(name, "left out with --skip")
            continue
        print(f"== {name}  [{time.strftime('%H:%M:%S')}]", flush=True)
        t = time.time()
        try:
            globals()["s_" + name](r)
        except Exception as e:                             # noqa: BLE001 - one section failing never stops the others
            r.skip(name, f"{type(e).__name__}: {e}")
        print(f"   {time.time() - t:.0f} s", flush=True)
    r.results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    r.save()
    write_md(r)
    print(f"results: {os.path.join(r.out, 'results-' + VERSION + '.json')}  and RESULTS.md; raw output in {r.logs}")


if __name__ == "__main__":
    main()
