"""The version programs (programs.apsi) as an Apsi native program, against the same file under apsi run.

    python benchmarks/versions/native.py [--rounds 5] [--pause 20] [--out DIR]

`apsi build --native` compiles programs.apsi to C and machine code with Apsi's own runtime (no Python inside); every
round runs the executable and `apsi run` once each, in turns, with --pause seconds of rest between rounds. Each row
is the median of the rounds; the printed checks must be the same both ways. Writes native.json.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LINE = re.compile(r"^(.+?): ([0-9.]+) ms\s*\[check (.+?)\s*\]$")


def rows(out):
    res = {}
    for ln in out.splitlines():
        m = LINE.match(ln.strip())
        if m:
            res[m.group(1)] = (float(m.group(2)), m.group(3))
    return res


def med(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--pause", type=float, default=20)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="apsi-native-")
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_NATIVE_QUIET="1")
    src = os.path.join(tmp, "programs.apsi")
    shutil.copy(os.path.join(HERE, "programs.apsi"), src)
    t = time.perf_counter()
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", src, "-o", tmp, "--name", "programs"],
                       env=env, capture_output=True, text=True, cwd=ROOT)
    build_s = time.perf_counter() - t
    exe = os.path.join(tmp, "programs.exe" if os.name == "nt" else "programs")
    if b.returncode != 0 or not os.path.exists(exe):
        print(b.stdout[-2000:], b.stderr[-3000:])
        return 1
    print(f"built in {build_s:.1f} s", flush=True)
    nat, run, chk_n, chk_r = {}, {}, {}, {}
    for rnd in range(a.rounds):
        for kind in (("native", "run") if rnd % 2 == 0 else ("run", "native")):
            cmd = [exe] if kind == "native" else [sys.executable, "-m", "apsi", "run", "--python", src]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=tmp, timeout=3600)
            for name, (ms, chk) in rows(r.stdout).items():
                (nat if kind == "native" else run).setdefault(name, []).append(ms)
                (chk_n if kind == "native" else chk_r)[name] = chk
        print(f"round {rnd + 1}/{a.rounds}", flush=True)
        if rnd + 1 < a.rounds:
            time.sleep(a.pause)
    out = []
    for name in run:
        n, r = nat.get(name), run[name]
        out.append({"name": name, "native_ms": med(n) if n else None, "run_ms": med(r),
                    "same_result": chk_n.get(name) == chk_r.get(name), "native_rounds": n or [], "run_rounds": r})
        print(f"{name:45s} apsi run {med(r):9.2f} ms   native {med(n) if n else float('nan'):9.2f} ms   "
              f"{(med(r) / med(n)) if n else float('nan'):6.1f}x   {'same' if chk_n.get(name) == chk_r.get(name) else 'DIFFERENT'}")
    os.makedirs(a.out, exist_ok=True)
    json.dump({"build_s": round(build_s, 1), "rounds": a.rounds, "pause_s": a.pause, "rows": out},
              open(os.path.join(a.out, "native.json"), "w"), indent=1)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
