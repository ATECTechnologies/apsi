"""Runs Apsi's tests with every core but one busy, the GPU tests alone on the card, and the time of every test
kept.

    python tools/run_tests.py                     the full tier (up to about 22,000 tests; tests/tiers.py)
    python tools/run_tests.py --tier main         about 2,500 tests
    python tools/run_tests.py --tier all          every generated case too (about 50,000)
    python tools/run_tests.py --workers 10        test files at once (default: logical processors - 2, so one
                                                  core of a 6-core / 12-thread Ryzen 5 5500 stays free: 10)
    python tools/run_tests.py -k collide          only tests whose names match (any pytest option after --)
    python tools/run_tests.py --no-gpu            leave out the tests that need a card

How it runs: each test file is one pytest process (a file's shared builds, such as the case matrix's batches, are
made once), the longest files first (the times of the last run, test_results/durations.json), as many at once as
there are workers. Each worker's own builds use one processor (APSI_ANX_PROCS=1, APSI_X64_JOBS=1,
APSI_NATIVE_JOBS=1), so the machine is busy without being oversubscribed. The files that use the GPU run after the
rest, one at a time, with the card to themselves.

What it writes, in test_results/ next to the README:
    summary.txt      passed / failed / skipped per file, the failures, the slowest tests, the time per area
    results.json     the same as data (per test: outcome and seconds)
    durations.json   per file seconds (the order of the next run)
    logs/FILE.txt    each file's whole pytest output
The exit code is 0 only when nothing failed.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
OUT = os.path.join(ROOT, "test_results")

# the files that use a card (CUDA / NPTX, Vulkan): run after the others, one at a time
GPU_FILES = {"test_gpu_real.py", "test_gpu_suite.py", "test_gpu_tensor.py", "test_gpu_train.py", "test_gpu_choice.py",
             "test_gpu_helper.py", "test_gemm_variant_cache.py", "test_hub_models.py", "test_hub_quant.py",
             "test_lowbit.py", "test_auto_precision.py", "test_training_modes.py", "test_thermal.py", "test_shader.py",
             "test_vulkan_defs.py", "test_gfx.py", "test_canvas.py", "test_nptx.py", "test_native_f16.py",
             "test_scale.py", "test_step_replay.py", "test_steps_resume.py", "test_perfhints.py"}

# areas, for the time per area in the summary (the first pattern that matches the file name)
AREAS = [("generated cases", r"matrix|mass_diff"), ("native / AOT", r"native|aot|anx|libc|selfhost|nptx|x64|a64"),
         ("GPU", r"gpu|cuda|vulkan|shader|gfx|canvas|hub|lowbit|precision|thermal|train"),
         ("tools / CLI / editors", r"cli|lsp|editor|fmt|doctor|bundle|iso|installer|wine|toolchain"),
         ("language", r"language|parser|checker|type|error|python|compat|suggest"), ("other", r".")]


def area_of(name):
    for a, pat in AREAS:
        if re.search(pat, name):
            return a
    return "other"


def test_files(selected):
    if selected:
        return [os.path.join(TESTS, f if f.endswith(".py") else f + ".py") for f in selected]
    return sorted(os.path.join(TESTS, f) for f in os.listdir(TESTS) if f.startswith("test_") and f.endswith(".py"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", choices=("main", "full", "all"), default=os.environ.get("APSI_TEST_TIER", "full"))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("APSI_TEST_WORKERS", "0") or 0))
    ap.add_argument("--no-gpu", action="store_true", help="leave out the files that use a card")
    ap.add_argument("--files", nargs="*", help="only these test files (names in tests/)")
    ap.add_argument("-k", help="only tests whose names match (pytest -k)")
    ap.add_argument("rest", nargs="*", help="after --: more pytest options")
    a = ap.parse_args(argv)
    threads = os.cpu_count() or 2
    workers = a.workers or max(1, threads - 2)              # (one core, two threads, left free)
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    try:
        with open(os.path.join(OUT, "durations.json"), encoding="utf-8") as fh:
            last = json.load(fh)
    except (OSError, ValueError):
        last = {}
    files = test_files(a.files)
    cpu = [f for f in files if os.path.basename(f) not in GPU_FILES]
    gpu = [] if a.no_gpu else [f for f in files if os.path.basename(f) in GPU_FILES]
    cpu.sort(key=lambda f: -last.get(os.path.basename(f), 60.0))           # the longest first
    env = dict(os.environ, APSI_TEST_TIER=a.tier, PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    one = dict(env, APSI_ANX_PROCS="1", APSI_X64_JOBS="1", APSI_NATIVE_JOBS="1")    # (a worker's builds: one processor)
    extra = (["-k", a.k] if a.k else []) + list(a.rest)
    print(f"Apsi tests: tier {a.tier}, {len(cpu)} files on {workers} workers ({threads} logical processors), "
          f"then {len(gpu)} GPU files alone", flush=True)
    t0 = time.time()
    results = {}

    def start(f, e):
        base = os.path.basename(f)
        xml = os.path.join(OUT, "logs", base[:-3] + ".xml")
        log = open(os.path.join(OUT, "logs", base[:-3] + ".txt"), "w", encoding="utf-8")
        cmd = [sys.executable, "-m", "pytest", f, "-q", "-p", "no:cacheprovider", "-rfE", f"--junitxml={xml}"] + extra
        return subprocess.Popen(cmd, cwd=ROOT, env=e, stdout=log, stderr=subprocess.STDOUT), log, time.time(), xml

    def finish(f, p, log, st, xml):
        log.close()
        results[os.path.basename(f)] = {"seconds": round(time.time() - st, 1), "exit": p.returncode, "xml": xml}
        r = results[os.path.basename(f)]
        print(f"  {os.path.basename(f):42} {r['seconds']:8.1f} s  exit {p.returncode}", flush=True)

    queue, running = list(cpu), []
    while queue or running:
        while queue and len(running) < workers:
            f = queue.pop(0)
            running.append((f,) + start(f, one))
        time.sleep(0.2)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                finish(*item)
    for f in gpu:                                           # the card to itself, and the whole machine
        item = (f,) + start(f, env)
        item[1].wait()
        finish(*item)
    wall = time.time() - t0
    return report(results, wall, a.tier, workers)


def report(results, wall, tier, workers):
    tests, failures = [], []
    for base, r in results.items():
        try:
            root = ET.parse(r["xml"]).getroot()
        except (OSError, ET.ParseError):
            failures.append((base, "(no report: the file did not run to the end; see logs/%s.txt)" % base[:-3]))
            r.update(passed=0, failed=1, skipped=0)
            continue
        p = fl = sk = 0
        for tc in root.iter("testcase"):
            name = f"{base}::{tc.get('name')}"
            secs = float(tc.get("time") or 0)
            kids = {c.tag for c in tc}
            if "failure" in kids or "error" in kids:
                outcome = "failed"
                fl += 1
                msg = next((c.get("message") or "" for c in tc if c.tag in ("failure", "error")), "")
                failures.append((name, msg[:300]))
            elif "skipped" in kids:
                outcome = "skipped"
                sk += 1
            else:
                outcome = "passed"
                p += 1
            tests.append({"test": name, "outcome": outcome, "seconds": secs, "area": area_of(base)})
        if r["exit"] not in (0, 1, 5) and fl == 0:            # (pytest itself failed: usage, an internal error)
            failures.append((base, f"pytest exit code {r['exit']}: see logs/{base[:-3]}.txt"))
            fl = 1
        r.update(passed=p, failed=fl, skipped=sk)
    with open(os.path.join(OUT, "durations.json"), "w", encoding="utf-8") as fh:
        json.dump({b: r["seconds"] for b, r in results.items()}, fh, indent=1)
    with open(os.path.join(OUT, "results.json"), "w", encoding="utf-8") as fh:
        json.dump({"tier": tier, "workers": workers, "wall_seconds": round(wall, 1), "files": results,
                   "tests": tests}, fh, indent=1)
    tot = {k: sum(r.get(k, 0) for r in results.values()) for k in ("passed", "failed", "skipped")}
    areas = {}
    for t in tests:
        areas[t["area"]] = areas.get(t["area"], 0.0) + t["seconds"]
    lines = [f"Apsi tests, tier {tier}: {tot['passed']} passed, {tot['failed']} failed, {tot['skipped']} skipped, "
             f"in {wall / 60:.1f} minutes on {workers} workers", "", "per file (seconds, passed / failed / skipped):"]
    for b, r in sorted(results.items(), key=lambda kv: -kv[1]["seconds"]):
        lines.append(f"  {b:42} {r['seconds']:8.1f}  {r.get('passed', 0):6} / {r.get('failed', 0)} / {r.get('skipped', 0)}")
    lines += ["", "time per area (test seconds, summed over the tests):"]
    for k, v in sorted(areas.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {k:24} {v:9.1f}")
    lines += ["", "the slowest tests:"]
    for t in sorted(tests, key=lambda t: -t["seconds"])[:30]:
        lines.append(f"  {t['seconds']:8.1f}  {t['test']}")
    if failures:
        lines += ["", f"failures ({len(failures)}):"]
        lines += [f"  {n}\n      {m}" for n, m in failures]
    text = "\n".join(lines) + "\n"
    with open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    print("\n" + text)
    print("ALL PASSED" if tot["failed"] == 0 else "SOME TESTS FAILED: send test_results/summary.txt")
    return 0 if tot["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
