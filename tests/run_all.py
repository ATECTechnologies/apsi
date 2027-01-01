"""Every test of Apsi, item by item, in one run: python tests/run_all.py [--out DIR] [--only STAGE,...] [--skip ...]
[-j N: N test files at once]

Stages (in this order; each one runs even when an earlier one failed):

  env        Python, NumPy, the operating system, the processor, the card (nvidia-smi)
  toolchain  the C toolchain for native programs (fetched once when missing)
  handoff    every point of the 3.09.5 work list, one PASS / FAIL / SKIP line each (tests/handoff_check.py)
  host       every test file of apsi run, one pytest per file
  native     every native test: each program built to an executable must print what apsi run prints
  anx        ANX itself: x86-64 code, its printf, the in-process loader, one program built for Linux (ELF),
             Windows (PE) and macOS (Mach-O) from this machine, each checked (and run where this machine can)
  examples   every example under apsi run and as a native program: the same output
  stress     many clients and tasks at once, memory over long runs, hostile files, fuzzing, the sandbox
  speed      tests/speed/*.apsi: start-up, integer loops, calls, lists, dicts and strings, objects, text, tensors,
             native against apsi run (the same output, then the time of each, best of three)
  pythons    every other Python 3.11-3.14 installed here: Apsi imports, runs a program, builds one with ANX
  security   permissions, signed packages, the servers, file formats, the fuzzers
  gpu        apsi cuda, the GPU test files, the card from a native program (exact, own kernels, tf32, bf16),
             the GPU examples, speed against apsi run

Writes DIR/SUMMARY.txt (one line per item: PASS / FAIL / SKIP, seconds, counts) and DIR/ALL_LOGS.txt (every log,
to send back). Exit code 1 when anything failed."""
import importlib
import os
import platform
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
WIN = os.name == "nt"
EXE = ".exe" if WIN else ""

STAGES = ["env", "toolchain", "handoff", "host", "native", "anx", "examples", "stress", "speed", "servers", "security",
          "pythons", "gpu"]
SECURITY = ["test_security.py", "test_modelpack.py", "test_ai_server.py", "test_web.py", "test_websocket.py",
            "test_native_fuzz.py", "test_venv.py"]
OWN_STAGE = {"test_native_aot.py", "test_stress.py"} | set(SECURITY)
TIMEOUT = {"test_native_aot.py": 3600, "test_stress.py": 1800, "test_matrix_extra.py": 7200}   # seconds; the rest: 1200
GPU_EXAMPLES = ["30_gpu_training.apsi", "32_gpu.apsi", "43_gpu_video.apsi"]


class Run:
    def __init__(self, out):
        self.out = out
        self.logs = os.path.join(out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.summary = os.path.join(out, "SUMMARY.txt")
        self.order = []                                   # log files in the order they were written
        self.counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
        self.env = dict(os.environ, APSI_UNBUFFERED="1", PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1", PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
                        PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        # "apsi run" in these tests runs on the own runtime (the default); the checks of the host say --python

    def line(self, text):
        print(text, flush=True)
        with open(self.summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def log_path(self, name):
        p = os.path.join(self.logs, re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".txt")
        if p not in self.order:
            self.order.append(p)
        return p

    def sh(self, cmd, log, timeout=1200, env=None, cwd=ROOT, append=False):
        """Run cmd with its output in `log`; (exit code or None on timeout, seconds). A timeout ends the whole
        process tree, so a hung test cannot hold the run."""
        t0 = time.time()
        with open(log, "a" if append else "w", encoding="utf-8", errors="replace") as fh:
            fh.write("$ " + " ".join(str(c) for c in cmd) + "\n")
            fh.flush()
            try:
                p = subprocess.Popen([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, cwd=cwd,
                                     env=env or self.env, stdin=subprocess.DEVNULL,
                                     **({"creationflags": 0x00000200} if WIN else {"start_new_session": True}))
            except OSError as e:
                fh.write(f"could not start: {e}\n")
                return 127, time.time() - t0
            try:
                rc = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(p)
                fh.write(f"\n*** stopped after {timeout} s ***\n")
                rc = None
        return rc, time.time() - t0

    def item(self, stage, name, status, sec, note=""):
        self.counts[status] += 1
        self.line(f"{status:4}  {stage:9} {name:44} {sec:7.1f} s  {note}".rstrip())

    def pytest(self, stage, path, timeout=1200):
        self.report_pytest(stage, path, *self.run_pytest(stage, path, timeout))

    def run_pytest(self, stage, path, timeout=1200):
        name = os.path.basename(path)
        log = self.log_path(f"{stage}_{name}")
        cmd = [PY, "-m", "pytest", "-v", "-p", "no:cacheprovider", "-o", "console_output_style=classic", path]
        if _has("pytest_timeout"):
            cmd[4:4] = ["--timeout=600"]
        rc, sec = self.sh(cmd, log, timeout=TIMEOUT.get(name, timeout))
        return rc, sec, log

    def report_pytest(self, stage, path, rc, sec, log):
        name = os.path.basename(path)
        text = _read(log)
        tail = _pytest_tail(text)
        if rc is None:
            self.item(stage, name, "FAIL", sec, "timed out; " + tail)
        elif rc == 5 or (rc == 0 and " passed" not in tail and " skipped" in tail):
            self.item(stage, name, "SKIP", sec, tail or "no tests collected")
        else:
            self.item(stage, name, "PASS" if rc == 0 else "FAIL", sec, tail)
        for ln in text.splitlines():                       # which tests failed, so SUMMARY alone says what to fix
            if re.search(r" (FAILED|ERROR)( |$)", ln) and "::" in ln:
                self.line("        " + ln.strip()[:160])


# ------------------------------------------------------------------ the stages
def stage_env(r):
    log = r.log_path("env")
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"python {sys.version}\nexecutable {PY}\nplatform {platform.platform()}\n"
                 f"machine {platform.machine()}  processor {platform.processor()}  cores {os.cpu_count()}\n")
        try:
            import numpy
            fh.write(f"numpy {numpy.__version__}\n")
        except Exception as e:                              # noqa: BLE001
            fh.write(f"numpy missing: {e}\n")
        try:
            sys.path.insert(0, ROOT)
            import apsi
            fh.write(f"apsi {apsi.__version__} from {os.path.dirname(apsi.__file__)}\n")
        except Exception as e:                              # noqa: BLE001
            fh.write(f"apsi import failed: {e}\n")
    if shutil.which("nvidia-smi"):
        r.sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,temperature.gpu,power.limit",
              "--format=csv,noheader"], log, timeout=60, append=True)
    for ln in _read(log).splitlines():
        if not ln.startswith("$"):
            r.line("      " + ln)
    r.item("env", "environment", "PASS", 0.0)


def stage_toolchain(r):
    log = r.log_path("toolchain")
    rc, sec = r.sh([PY, "-m", "apsi", "toolchain"], log, timeout=1800)
    r.item("toolchain", "C toolchain", "PASS" if rc == 0 else "FAIL", sec, _last(log))


def _test_files():
    return sorted(f for f in os.listdir(HERE) if f.startswith("test_") and f.endswith(".py"))


def stage_handoff(r):
    """Every point of the 3.09.5 work list, one line each (tests/handoff_check.py)."""
    log = r.log_path("handoff")
    rc, sec = r.sh([PY, os.path.join(HERE, "handoff_check.py"), "--out", r.out], log, timeout=10800)
    for line in open(os.path.join(r.out, "HANDOFF_CHECK.txt"), encoding="utf-8") if os.path.exists(
            os.path.join(r.out, "HANDOFF_CHECK.txt")) else []:
        m = re.match(r"(PASS|FAIL|SKIP)\s+(\S+)\s+(.*)", line.rstrip())
        if m:
            r.item("handoff", m.group(2), m.group(1), 0.0, m.group(3)[:300])
    if rc is None:
        r.item("handoff", "all", "FAIL", sec, "timed out")


# files that measure time or load the machine run alone, after the others
ALONE = {"test_rt.py", "test_idioms.py", "test_web.py", "test_toolchain.py", "test_run_native_default.py",
         "test_production_web.py", "test_cross_module_speed.py", "test_convert_speed.py"}


def stage_host(r):
    """One pytest per test file; JOBS files at a time (APSI_TEST_JOBS, default: half the processor's threads), the
    lines in file order. Files that measure time run alone at the end."""
    from concurrent.futures import ThreadPoolExecutor
    files = [f for f in _test_files() if f not in OWN_STAGE and not f.startswith("test_gpu")]
    together = [f for f in files if f not in ALONE]
    jobs = max(1, int(os.environ.get("APSI_TEST_JOBS") or max(1, (os.cpu_count() or 2) // 2)))
    with ThreadPoolExecutor(jobs) as pool:
        futs = [(f, pool.submit(r.run_pytest, "host", os.path.join(HERE, f))) for f in together]
        for f, fu in futs:
            r.report_pytest("host", os.path.join(HERE, f), *fu.result())
    for f in files:
        if f in ALONE:
            r.pytest("host", os.path.join(HERE, f))


def stage_native(r):
    r.pytest("native", os.path.join(HERE, "test_native_aot.py"))


def stage_anx(r):
    """one program built for each system ANX writes, from this machine: Linux (ELF), Windows (PE), macOS (Mach-O)"""
    prog = os.path.join(ROOT, "examples", "01_hello.apsi")
    want = subprocess.run([PY, "-m", "apsi", "run", "--python", prog], capture_output=True, text=True, timeout=600,
                          env=r.env, cwd=ROOT).stdout
    here = "windows" if WIN else "macos" if sys.platform == "darwin" else "linux"
    x64 = platform.machine().lower() in ("x86_64", "amd64")
    for system, target, magic in (("linux", "x86_64-linux-gnu", b"\x7fELF"), ("windows", "x86_64-windows-gnu", b"MZ"),
                                  ("macos", "x86_64-apple-darwin", b"\xcf\xfa\xed\xfe")):
        log = r.log_path("anx_" + system)
        out = os.path.join(r.out, "anx_" + system)
        env = dict(r.env, APSI_BACKEND="anx")
        rc, sec = r.sh([PY, "-m", "apsi", "build", "--native", prog, "-o", out, "--name", "hello", "--target", target],
                       log, timeout=1800, env=env)
        exe = os.path.join(out, "hello" + (".exe" if system == "windows" else ""))
        if rc != 0 or not os.path.exists(exe):
            r.item("anx", f"build for {system}", "FAIL", sec, _last(log))
            continue
        with open(exe, "rb") as fh:
            head = fh.read(4)
        if not head.startswith(magic):
            r.item("anx", f"build for {system}", "FAIL", sec, f"not a {system} program: {head!r}")
            continue
        runner = None
        if system == here and x64:
            runner = [exe]
        elif system == "macos" and here == "linux" and x64:
            runner = [PY, os.path.join(HERE, "macho_run.py"), exe]          # (loaded as dyld would)
        elif system == "macos" and here == "macos":
            runner = [exe]                                                   # (Rosetta 2 on Apple silicon)
        if runner is None:
            r.item("anx", f"build for {system}", "PASS", sec, "built and checked (runs on that system)")
            continue
        got = subprocess.run(runner, capture_output=True, text=True, timeout=600, cwd=out)
        ok = got.returncode == 0 and got.stdout == want
        r.item("anx", f"build for {system} and run", "PASS" if ok else "FAIL", sec,
               "the same output as apsi run --python" if ok else f"printed {got.stdout[:80]!r} {got.stderr[-200:]!r}")


def _pythons():
    """other Pythons 3.11-3.14 on this machine: [(version, path)]"""
    found, seen = [], set()
    for v in ("3.11", "3.12", "3.13", "3.14"):
        cands = [["py", "-" + v]] if WIN else [["python" + v]]
        for c in cands:
            if not shutil.which(c[0]):
                continue
            try:
                p = subprocess.run(c + ["-c", "import sys; print(sys.executable)"], capture_output=True, text=True,
                                   timeout=60)
            except (OSError, subprocess.SubprocessError):
                continue
            exe = p.stdout.strip()
            if p.returncode == 0 and exe and os.path.realpath(exe) not in seen:
                seen.add(os.path.realpath(exe))
                found.append((v, exe))
    return found


def stage_pythons(r):
    pys = _pythons()
    if not pys:
        r.item("pythons", "Python 3.11-3.14", "SKIP", 0.0, "no other Python found (py launcher / python3.X)")
        return
    prog = os.path.join(ROOT, "examples", "01_hello.apsi")
    for v, exe in pys:
        log = r.log_path("python_" + v)
        env = dict(r.env)
        rc1, s1 = r.sh([exe, "-c", "import apsi, sys; print(apsi.__version__, sys.version)"], log, env=env, timeout=300)
        rc2, s2 = r.sh([exe, "-m", "apsi", "run", prog], log, env=dict(env, APSI_BUILD_WAIT="900"), timeout=1800,
                       append=True)
        out = os.path.join(r.out, "py" + v.replace(".", ""))
        rc3, s3 = r.sh([exe, "-m", "apsi", "build", "--native", prog, "-o", out], log, env=env, timeout=1800,
                       append=True)
        ok = rc1 == 0 and rc2 == 0 and rc3 == 0
        r.item("pythons", f"Python {v}", "PASS" if ok else "FAIL", s1 + s2 + s3,
               f"{exe}: import, apsi run, apsi build (ANX)" if ok else _last(log))


def stage_examples(r):
    log = r.log_path("examples")
    rc, sec = r.sh([PY, os.path.join(HERE, "example_parity.py"), "--out", os.path.join(r.out, "examples_built")],
                   log, timeout=7200)
    for ln in _read(log).splitlines():                   # one line per example
        m = re.match(r"\[\d+/\d+\] (PASS|FAIL|SKIP)\s+(\S+)\s+\(([\d.]+) s\)", ln)
        if m:
            r.item("examples", m.group(2), m.group(1), float(m.group(3)))
        elif ln.startswith("        ") and r.counts["FAIL"]:
            r.line(ln[:200])
    r.item("examples", "all examples", "PASS" if rc == 0 else "FAIL", sec, _last(log))


def stage_stress(r):
    r.pytest("stress", os.path.join(HERE, "test_stress.py"))


def _timed(r, cmd, log, env=None, cwd=ROOT, best_of=3):
    best = None
    for _ in range(best_of):
        rc, sec = r.sh(cmd, log, timeout=900, env=env, cwd=cwd, append=True)
        if rc != 0:
            return rc, sec
        best = sec if best is None else min(best, sec)
    return 0, best


def stage_speed(r):
    folder = os.path.join(HERE, "speed")
    rows = []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".apsi"):
            continue
        name, src = f[:-5], os.path.join(folder, f)
        log = r.log_path("speed_" + name)
        exe = os.path.join(r.out, "speed_" + name + EXE)
        rc, bsec = r.sh([PY, "-m", "apsi.aot.build", src, "-o", exe], log, timeout=900)
        if rc != 0:
            r.item("speed", name, "FAIL", bsec, "native build failed: " + _last(log))
            continue
        nout = subprocess.run([exe], capture_output=True, text=True, timeout=900).stdout
        hout = subprocess.run([PY, "-m", "apsi", "run", "--python", src], capture_output=True, text=True, timeout=1800,
                              env=r.env, cwd=ROOT).stdout
        if nout != hout:
            r.item("speed", name, "FAIL", 0.0, f"native printed {nout[:60]!r}, apsi run {hout[:60]!r}")
            continue
        rc1, tn = _timed(r, [exe], log)
        rc2, th = _timed(r, [PY, "-m", "apsi", "run", "--python", src], log, best_of=2)
        ok = rc1 == 0 and rc2 == 0
        rows.append((name, tn, th))
        r.item("speed", name, "PASS" if ok else "FAIL", tn,
               f"native {tn:.3f} s | apsi run {th:.3f} s | {th / tn:.1f}x  (built in {bsec:.1f} s)" if ok else _last(log))
    if rows:
        import math
        g = math.exp(sum(math.log(th / tn) for _, tn, th in rows) / len(rows))
        r.line(f"      native is {g:.1f}x apsi run's speed over these {len(rows)} programs (geometric mean)")


def stage_servers(r):
    """The native web server under load: 10,000 concurrent keep-alive connections, 1,000 WebSockets, then a soak run
    of APSI_SOAK_MINUTES minutes (default 10; 1440 is the 24-hour target) with its memory watched."""
    src = os.path.join(HERE, "servers", "load_server.apsi")
    exe = os.path.join(r.out, "load_server" + EXE)
    log = r.log_path("servers")
    rc, sec = r.sh([PY, "-m", "apsi", "build", "--native", "--allow-net", src, "-o", r.out, "--name", "load_server"],
                   log, timeout=900)
    if rc != 0:
        r.item("servers", "build the load server", "FAIL", sec, _last(log))
        return
    port = 18000 + os.getpid() % 2000
    with open(log, "a", encoding="utf-8") as fh:
        srv = subprocess.Popen([exe, str(port)], stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, env=r.env)
    try:
        time.sleep(1.5)
        tools = os.path.join(ROOT, "tools")
        for name, cmd in (("10,000 keep-alive connections", [PY, os.path.join(tools, "c10k.py"),
                           f"http://127.0.0.1:{port}/hello", "--connections", "10000", "--requests", "10"]),
                          ("1,000 WebSockets", [PY, os.path.join(tools, "c10k.py"), f"ws://127.0.0.1:{port}/ws",
                           "--connections", "1000", "--requests", "50"])):
            rc, sec = r.sh(cmd, log, timeout=900, append=True)
            r.item("servers", name, "PASS" if rc == 0 else "FAIL", sec, _last(log))
        minutes = float(os.environ.get("APSI_SOAK_MINUTES", "10"))
        rc, sec = r.sh([PY, os.path.join(tools, "soak.py"), f"http://127.0.0.1:{port}/hello", "--pid", str(srv.pid),
                        "--minutes", str(minutes), "--every", "60", "--ws", f"ws://127.0.0.1:{port}/ws"], log,
                       timeout=int(minutes * 60) + 600, append=True)
        r.item("servers", f"soak {minutes:g} min (memory, errors)", "PASS" if rc == 0 else "FAIL", sec, _last(log))
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            srv.kill()


def stage_security(r):
    for f in SECURITY:
        if os.path.exists(os.path.join(HERE, f)):
            r.pytest("security", os.path.join(HERE, f))
    log = r.log_path("security_audit")                    # what every example may touch, and the flags it needs
    rc, sec = r.sh([PY, "-m", "apsi", "audit"] + sorted(
        os.path.join(ROOT, "examples", f) for f in os.listdir(os.path.join(ROOT, "examples")) if f.endswith(".apsi")),
        log, timeout=600)
    r.item("security", "apsi audit (every example)", "PASS" if rc == 0 else "FAIL", sec, _last(log))


def stage_gpu(r):
    log = r.log_path("gpu_cuda")
    rc, sec = r.sh([PY, "-m", "apsi", "cuda"], log, timeout=600)
    card = rc == 0 and "driver   none" not in _read(log)
    r.item("gpu", "apsi cuda", "PASS" if rc == 0 else "FAIL", sec, _last(log))
    for f in _test_files():
        if f.startswith("test_gpu"):
            r.pytest("gpu", os.path.join(HERE, f))
    exe = os.path.join(r.out, "gpu_check" + EXE)
    blog = r.log_path("gpu_build")
    rc, sec = r.sh([PY, "-m", "apsi.aot.build", os.path.join(HERE, "native_win", "gpu_check.apsi"), "-o", exe],
                   blog, timeout=900)
    if rc != 0 or not os.path.exists(exe):
        r.item("gpu", "native gpu_check build", "FAIL", sec, _last(blog))
    else:
        for label, extra in (("exact float32", {}), ("own kernels (APSI_CUBLAS=0)", {"APSI_CUBLAS": "0"}),
                             ("tf32", {"APSI_GPU_MATH": "tf32"}), ("bf16", {"APSI_GPU_MATH": "bf16"})):
            lg = r.log_path("gpu_native_" + label)
            if getattr(r, "_gpu_hung", False):           # (one stalled run is enough to look at: no 4 x 15 min)
                r.item("gpu", "native card: " + label, "SKIP", 0.0, "the run before it stopped responding")
                continue
            rc, sec = r.sh([exe], lg, timeout=int(os.environ.get("APSI_TEST_GPU_TIMEOUT", "300")), env=dict(r.env, **extra))
            if "*** stopped after" in _read(lg):
                r._gpu_hung = True
            text = _read(lg)
            bad = rc != 0 or re.search(r"\bFAIL\b|Error:", text) or (card and "gpu: none" in text)   # a card the program did not use
            st = "FAIL" if bad else ("PASS" if card else "SKIP")
            r.item("gpu", "native card: " + label, st, sec, _last(lg) if card or bad else "no card")
    pexe = os.path.join(r.out, "pinn_gpu_check" + EXE)          # a PINN trained on the card, native
    plog = r.log_path("gpu_pinn")
    rc, sec = r.sh([PY, "-m", "apsi.aot.build", os.path.join(HERE, "native_win", "pinn_gpu_check.apsi"), "-o", pexe],
                   plog, timeout=900)
    if rc != 0 or not os.path.exists(pexe):
        r.item("gpu", "native PINN on the card: build", "FAIL", sec, _last(plog))
    else:
        rc, sec = r.sh([pexe], plog, timeout=1800, append=True)
        text = _read(plog)
        bad = rc != 0 or re.search(r"\bFAIL\b|Error:", text) or (card and "gpu: none" in text)
        st = "FAIL" if bad else ("PASS" if card else "SKIP")
        r.item("gpu", "native PINN on the card", st, sec, _last(plog) if card or bad else "no card")
    for ex in GPU_EXAMPLES:
        p = os.path.join(ROOT, "examples", ex)
        if not os.path.exists(p):
            continue
        for eng, extra, env in (("own runtime", [], dict(r.env, APSI_BUILD_WAIT="3600")), ("--python", ["--python"], None)):
            lg = r.log_path("gpu_example_" + ex + ("_python" if extra else ""))
            rc, sec = r.sh([PY, "-m", "apsi", "run"] + extra + [p], lg, timeout=1800, env=env, cwd=os.path.join(ROOT, "examples"))
            text = _read(lg)
            bad = rc != 0 or (card and "trained on cpu" in text)
            r.item("gpu", f"apsi run {ex} ({eng})", "FAIL" if bad else "PASS", sec, _last(lg))
    bench = os.path.join(HERE, "native_win", "bench.apsi")
    bexe = os.path.join(r.out, "bench" + EXE)
    lg = r.log_path("bench")
    rc, sec = r.sh([PY, "-m", "apsi.aot.build", bench, "-o", bexe], lg, timeout=900)
    if rc == 0 and os.path.exists(bexe):
        rc1, s1 = r.sh([bexe], lg, timeout=1800, append=True)
        rc2, s2 = r.sh([PY, "-m", "apsi", "run", bench], lg, timeout=3600, append=True)
        r.item("gpu", "speed: native", "PASS" if rc1 == 0 else "FAIL", s1)
        r.item("gpu", "speed: apsi run", "PASS" if rc2 == 0 else "FAIL", s2,
               f"native is {s2 / s1:.1f}x faster end to end" if rc1 == 0 and rc2 == 0 and s1 > 0 else "")
    else:
        r.item("gpu", "speed: bench build", "FAIL", sec, _last(lg))


# ------------------------------------------------------------------ helpers
def _kill_tree(p):
    try:
        if WIN:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, timeout=60)
        else:
            os.killpg(p.pid, 9)
    except Exception:                                       # noqa: BLE001 - it may have ended by itself
        pass
    try:
        p.wait(timeout=30)
    except Exception:                                       # noqa: BLE001
        pass


def _has(mod):
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


def _read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _last(path):
    lines = [ln.strip() for ln in _read(path).splitlines() if ln.strip() and not ln.startswith("$")]
    return lines[-1][:140] if lines else ""


def _pytest_tail(text):
    for ln in reversed(text.splitlines()):
        if re.search(r"\b(passed|failed|skipped|error|errors|no tests ran)\b", ln) and (" in " in ln or "=" in ln):
            return ln.strip("= ").strip()[:140]
    return ""


def _need_test_tools():
    """The test files run under pytest; a release venv (setup.ps1 -SkipTests) does not have it, so install it once."""
    missing = [m for m in ("pytest", "pytest_timeout", "h2") if not _has(m)]
    if missing:
        names = {"pytest": "pytest", "pytest_timeout": "pytest-timeout", "h2": "h2"}   # h2: the HTTP/2 test's client
        print("installing " + ", ".join(names[m] for m in missing) + " for the test files", flush=True)
        subprocess.run([PY, "-m", "pip", "install", "-q"] + [names[m] for m in missing])
        importlib.invalidate_caches()


def main(argv):
    out = os.path.join(os.getcwd(), "apsi-test-results")
    only, skip = None, set()
    i = 0
    while i < len(argv):
        if argv[i] == "--out":
            out = argv[i + 1]
            i += 2
        elif argv[i] == "--only":
            only = [s.strip() for s in argv[i + 1].split(",") if s.strip()]
            i += 2
        elif argv[i] == "--skip":
            skip = {s.strip() for s in argv[i + 1].split(",")}
            i += 2
        elif argv[i] in ("--jobs", "-j"):                # test files at once (APSI_TEST_JOBS): -j 5
            os.environ["APSI_TEST_JOBS"] = argv[i + 1]
            i += 2
        else:
            print(__doc__)
            return 2
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    _need_test_tools()
    r = Run(out)
    with open(r.summary, "w", encoding="utf-8") as f:
        f.write(f"Apsi test run, {time.strftime('%Y-%m-%d %H:%M:%S')}  ({platform.platform()})\n")
    t0 = time.time()
    stages = [s for s in (only or STAGES) if s not in skip]
    for n, s in enumerate(stages, 1):
        r.line(f"\n[{n}/{len(stages)}] {s}")
        try:
            globals()["stage_" + s](r)
        except Exception as e:                              # noqa: BLE001 - one broken stage does not stop the run
            r.item(s, "stage itself", "FAIL", 0.0, f"{type(e).__name__}: {e}")
    c = r.counts
    r.line(f"\nTOTAL  {c['PASS']} passed, {c['FAIL']} failed, {c['SKIP']} skipped  in {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(out, "ALL_LOGS.txt"), "w", encoding="utf-8") as fh:
        fh.write(_read(r.summary))
        for p in r.order:
            fh.write(f"\n\n======================== {os.path.basename(p)}\n")
            fh.write(_read(p))
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
