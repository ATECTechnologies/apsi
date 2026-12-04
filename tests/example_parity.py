"""Every example in examples/: run with `apsi run --python` (the Python host), run with plain `apsi run` (Apsi's own
runtime by default; a program it cannot take runs on the host), built with `apsi build --native` and run again; the
outputs are compared with the host's. Numbers may differ in their last digits (sums in another order: relative 1e-7); lines that time something
(seconds, ms, fps, per second) and the interpreter's own notes are not compared.

    python tests/example_parity.py                 # every example
    python tests/example_parity.py 19 25           # the examples whose names start with these
    python tests/example_parity.py --out DIR       # keep the outputs and executables in DIR

An example can say how it is run in its first lines:
    # parity: flags --allow-python --allow-ffi                               (given to both runs)
    # parity: skip <reason>                                                  (not compared, reported as skipped)
    # parity: run-only <reason>                                              (apsi run only: no native build)
    # parity: ignore <regex>                                                 (lines that differ every run: random)
    # parity: rel 1e-3                                (chaotic systems: rounding grows; numbers compared to this)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EX = os.path.join(ROOT, "examples")
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
TIMED = re.compile(r"(\d[\d.,]*\s*(?:s|ms|µs|us|ns|fps|batches/s|steps/s|tokens/s|it/s|x faster|×)\b)|"
                   r"\b(in|took|time|elapsed|speed|faster|slower|throughput|per second|latency|p50|p99)\b", re.I)


def header(path):
    flags, mode, why, ignore, rel = [], "both", "", [], 1e-7
    with open(path, encoding="utf-8") as f:
        for _ in range(8):
            line = f.readline()
            if not line.startswith("#"):
                continue
            m = re.search(r"#\s*parity:\s*flags\s+(.*)$", line)
            if m:
                flags = m.group(1).split()
            m = re.search(r"#\s*parity:\s*rel\s+(\S+)", line)
            if m:
                rel = float(m.group(1))
            m = re.search(r"#\s*parity:\s*ignore\s+(.*)$", line)
            if m:
                ignore.append(re.compile(m.group(1).strip()))
            m = re.search(r"#\s*parity:\s*(skip|run-only)\s*(.*)$", line)
            if m:
                mode, why = m.group(1), m.group(2).strip()
    return flags, mode, why, ignore, rel


def _clean(text, ignore=()):
    out = []
    for line in text.replace("\r\n", "\n").splitlines():
        if line.startswith("apsi: note:") or line.startswith("apsi: warning: the native compiler"):
            continue
        if any(rx.search(line) for rx in ignore):
            continue
        out.append(line.rstrip())
    return out


def same_line(a, b, rel=1e-7):
    if a == b:
        return True
    if TIMED.search(a) and TIMED.search(b) and " ".join(NUM.sub("#", a).split()) == " ".join(NUM.sub("#", b).split()):
        return True                                       # a time (its width may differ too)
    if NUM.sub("#", a) != NUM.sub("#", b):
        return False
    for x, y in zip(NUM.findall(a), NUM.findall(b)):
        fx, fy = float(x), float(y)
        if fx == fy:
            continue
        if abs(fx - fy) > rel * max(abs(fx), abs(fy)) and abs(fx - fy) > 1e-12:
            return False
    return True


def compare(run_out, nat_out, ignore=(), rel=1e-7):
    a, b = _clean(run_out, ignore), _clean(nat_out, ignore)
    if len(a) != len(b):
        return False, f"{len(b)} lines natively, {len(a)} with apsi run"
    for i, (x, y) in enumerate(zip(a, b)):
        if not same_line(x, y, rel):
            return False, f"line {i + 1}: apsi run: {x!r}\n        native  : {y!r}"
    return True, ""


def run_example(path, out_dir, py=sys.executable, timeout=300):
    name = os.path.splitext(os.path.basename(path))[0]
    flags, mode, why, ignore, rel = header(path)
    if mode == "skip":
        return "SKIP", why, 0.0
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", APSI_DEVICE="cpu")     # the same device for both engines: the card's own
    env.pop("APSI_RUN", None)                                  # logs are checked by run_all's gpu stage
    t0 = time.time()
    try:
        r = subprocess.run([py, "-m", "apsi", "run", "--python", path] + flags, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=os.path.dirname(path), env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "FAIL", f"apsi run took over {timeout} s", time.time() - t0
    if r.returncode != 0:
        return "FAIL", "apsi run failed:\n" + (r.stderr or r.stdout)[-1500:], time.time() - t0
    run_out = r.stdout
    try:                                                   # the default engine: what `apsi run` users get
        d = subprocess.run([py, "-m", "apsi", "run", path] + flags, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", cwd=os.path.dirname(path), env=dict(env, APSI_BUILD_WAIT="3600"), timeout=timeout * 3)
    except subprocess.TimeoutExpired:
        return "FAIL", f"apsi run (default engine) took over {timeout * 3} s", time.time() - t0
    if d.returncode != 0:
        return "FAIL", "apsi run (default engine) failed:\n" + (d.stderr or d.stdout)[-1500:], time.time() - t0
    ok, diff = compare(run_out, d.stdout, ignore, rel)
    if not ok:
        return "FAIL", "apsi run (default engine): " + diff, time.time() - t0
    if mode == "run-only":
        return "PASS", f"apsi run only ({why})", time.time() - t0
    exe_dir = os.path.join(out_dir, name)
    b = subprocess.run([py, "-m", "apsi", "build", "--native", path, "-o", exe_dir], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=ROOT, env=env, timeout=timeout)
    exe = os.path.join(exe_dir, name + (".exe" if os.name == "nt" else ""))
    if b.returncode != 0 or not os.path.exists(exe):
        return "FAIL", "native build failed:\n" + (b.stderr or b.stdout)[-1500:], time.time() - t0
    try:
        n = subprocess.run([exe] + flags, capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=os.path.dirname(path),
                           env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "FAIL", f"the native program took over {timeout} s", time.time() - t0
    if n.returncode != 0:
        return "FAIL", "the native program failed:\n" + (n.stderr or n.stdout)[-1500:], time.time() - t0
    ok, why = compare(run_out, n.stdout, ignore, rel)
    return ("PASS" if ok else "FAIL"), why, time.time() - t0


def main(argv):
    out_dir = None
    if "--out" in argv:
        i = argv.index("--out")
        out_dir = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    keep = out_dir is not None
    out_dir = out_dir or tempfile.mkdtemp(prefix="apsi-examples-")
    os.makedirs(out_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(EX) if f.endswith(".apsi"))
    cook = os.path.join(EX, "cookbook")                     # the cookbook's recipes too
    files += sorted(os.path.join("cookbook", f) for f in os.listdir(cook) if f.endswith(".apsi")) \
        if os.path.isdir(cook) else []
    if argv:
        files = [f for f in files if any(f.startswith(a) for a in argv)]
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    # several examples at a time (APSI_TEST_JOBS, default: half the processor's threads); lines in the usual order.
    # Examples that train, time or serve something run alone afterwards, so a busy machine cannot change them.
    from concurrent.futures import ThreadPoolExecutor
    jobs = max(1, int(os.environ.get("APSI_TEST_JOBS") or max(1, (os.cpu_count() or 2) // 2)))
    alone = {f for f in files if re.search(r"gpu|speed|server|serving|api|web|train|llm", f, re.I)}
    res = {}
    with ThreadPoolExecutor(jobs) as pool:
        futs = {f: pool.submit(run_example, os.path.join(EX, f), out_dir) for f in files if f not in alone}
        for f in files:
            if f not in alone:
                res[f] = futs[f].result()
    for f in files:
        if f in alone:
            res[f] = run_example(os.path.join(EX, f), out_dir)
    for i, f in enumerate(files, 1):
        st, why, sec = res[f]
        counts[st] += 1
        print(f"[{i}/{len(files)}] {st}  {f}  ({sec:.1f} s)" + (f"\n        {why}" if why and st != "PASS" else ""),
              flush=True)
    print(f"examples: {counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped")
    if not keep:
        shutil.rmtree(out_dir, ignore_errors=True)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
