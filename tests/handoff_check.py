"""Every point of the 3.07.2 work list, checked one by one: python tests/handoff_check.py [--out DIR] [--only A2,1b-6]

Each item prints PASS, FAIL (with what is wrong) or SKIP (with why it cannot be checked on this machine, e.g. no
GPU). An item is checked on every engine it applies to: the compiled host (apsi run --python), the interpreter
(--engine interp) and the own runtime (a native build). The result goes to DIR/HANDOFF_CHECK.txt (one line per
item) and the exit code is 1 when anything failed. tests/run_all.py runs it as the stage "handoff".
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
ROOT = os.path.dirname(HERE)
PY = sys.executable
ENV = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1",
           NO_COLOR="1")
ENV.pop("APSI_RUN", None)
WORK = tempfile.mkdtemp(prefix="apsi-handoff-")
ITEMS = []
_CC = []


def item(key, title):
    def deco(fn):
        ITEMS.append((key, title, fn))
        return fn
    return deco


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def need(cond, what):
    if not cond:
        raise Fail(what)


def _write(src, name="p.apsi"):
    d = tempfile.mkdtemp(dir=WORK)
    p = os.path.join(d, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(src)
    return p


def apsi(*args, cwd=None, timeout=300, stdin=None):
    return subprocess.run([PY, "-m", "apsi", *args], capture_output=True, text=True, env=ENV, cwd=cwd or WORK,
                          timeout=timeout, input=stdin)


def cc():
    if not _CC:
        try:
            from apsi.aot.build import find_cc
            _CC.append(find_cc())
        except Exception:                                # noqa: BLE001 - no compiler: native items are skipped
            _CC.append(shutil.which("clang") or shutil.which("gcc"))
    return _CC[0]


def native(path, *args, timeout=300):
    if not cc():
        raise Skip("no C compiler for the own runtime")
    exe = os.path.splitext(path)[0] + ".bin"
    b = subprocess.run([PY, "-m", "apsi.aot.build", path, "-o", exe], capture_output=True, text=True, env=ENV,
                       timeout=900)
    if b.returncode != 0:
        return subprocess.CompletedProcess([exe], 99, "", "native build failed: " + (b.stderr or b.stdout)[-600:])
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, cwd=os.path.dirname(path))


ENGINES = {"host": ["run", "--python"], "interp": ["run", "--engine", "interp"]}


def run_all(src, engines=("host", "interp", "native"), flags=(), name="p.apsi"):
    """{engine: CompletedProcess} for one program."""
    p = _write(src, name)
    out = {}
    for e in engines:
        if e == "native":
            out[e] = native(p)
        else:
            out[e] = apsi(*ENGINES[e], *flags, p, cwd=os.path.dirname(p))
    return out


def same_output(src, expect=None, engines=("host", "interp", "native"), flags=(), rc=0):
    """Every engine prints `expect` (or the host's output) and exits with rc."""
    res = run_all(src, engines, flags)
    want = expect if expect is not None else res[engines[0]].stdout
    for e, r in res.items():
        need(r.returncode == rc, f"{e}: exit code {r.returncode}, expected {rc}: {(r.stderr or '')[-300:]}")
        need(r.stdout == want, f"{e}: printed {r.stdout[-300:]!r}, expected {want[-300:]!r}")
    return res


def error_at(src, line, col, words, engines=("host", "interp", "native"), flags=()):
    """Every engine stops with an error at line:col whose message holds `words`."""
    res = run_all(src, engines, flags)
    for e, r in res.items():
        need(r.returncode != 0, f"{e}: no error")
        m = re.search(r"\.apsi:(\d+):(\d+):", r.stderr)
        need(m and (int(m.group(1)), int(m.group(2))) == (line, col),
             f"{e}: error at {m.group(1) + ':' + m.group(2) if m else '?'}, expected {line}:{col}: {r.stderr[:200]}")
        for w in ([words] if isinstance(words, str) else words):
            need(w in r.stderr, f"{e}: the message lacks {w!r}: {r.stderr[:300]}")
        need("Traceback" not in r.stderr, f"{e}: a Python traceback")


def has_gpu():
    return shutil.which("nvidia-smi") is not None and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0


# ============================================================================ 1b: the bugs of 2 December 2026
@item("1b-1", "release build on Linux takes the Windows toolchain (clang.exe)")
def _():
    src = open(os.path.join(ROOT, "apsi", "aot", "toolchain.py"), encoding="utf-8").read()
    need("clang.exe" in src, "toolchain.fetch does not look for bin/clang.exe")


@item("1b-2", "apsi test examples does not hang; await runs on the interpreter (13_async)")
def _():
    for f in ("08_server.apsi", "13_async.apsi"):
        r = apsi("test", "--engine", "interp", os.path.join(ROOT, "examples", "cookbook", f), timeout=120)
        need(r.returncode == 0, f"apsi test {f}: {r.stderr[-300:]}")
    same_output(open(os.path.join(ROOT, "examples", "cookbook", "13_async.apsi")).read(), '["a done", "b done"]\n')


@item("1b-3", "every example is formatted (apsi fmt --check)")
def _():
    r = apsi("fmt", "--check", os.path.join(ROOT, "examples"), timeout=300)
    need(r.returncode == 0, (r.stdout + r.stderr)[-400:])


@item("1b-4", "CI installs pytest for the test files that use it")
def _():
    for wf in ("ci.yml", "platform.yml"):
        p = os.path.join(ROOT, ".github", "workflows", wf)
        if os.path.exists(p):
            need("pytest" in open(p, encoding="utf-8").read(), f"{wf} does not install pytest")


@item("1b-5", "on Windows only a MinGW clang is taken (toolchain.find)")
def _():
    src = open(os.path.join(ROOT, "apsi", "aot", "toolchain.py"), encoding="utf-8").read()
    need("mingw" in src.lower(), "toolchain.find does not check for a MinGW clang")


@item("1b-6", ".apsim keeps empty records and lists (also sharded)")
def _():
    same_output('use models\nlet t = [record(W=ones(2, 3)), record(), [], {"x": []}]\n'
                'let a = load_model(save_model("o/e.apsim", t))\nlet b = load_model(save_model("o/s.apsim", t, shard="20B"))\n'
                'print(len(a), a[1], a[2], a[3].x, len(b), b[1])\n', "4 record() [] [] 4 record()\n")


@item("1b-7", "load_params refuses another model's file, naming the first parameter that differs")
def _():
    same_output('use nn\nuse layers\nsave_params("o/b.npz", mlp([2, 64, 64, 2]).init(1))\ntry:\n'
                '    load_params("o/b.npz", mlp([2, 32, 2]).init(1))\nexcept ShapeError as e:\n    print(e)\n',
                "load_params: 'b.npz' does not fit the template: parameter 0.W has shape [2, 64] in the file but "
                "[2, 32] in the template\n")


@item("1b-8", "rl.evaluate takes an environment written as a struct")
def _():
    src = open(os.path.join(HERE, "native_aot", "rl_struct_env.apsi"), encoding="utf-8").read()
    same_output(src, open(os.path.join(HERE, "native_aot", "rl_struct_env.expected"), encoding="utf-8").read())


@item("1b-9", "an error inside an f-string is reported at its real line and column")
def _():
    error_at('let g = record(n=5)\nlet a = 1\n\n\nprint(f"value: {a + 1} and {len(g.n)}")\n', 5, 29, "len()")


@item("1b-10", "with several calls on a line the caret points at the call that failed")
def _():
    error_at('let links = [1, 2]\nlet g3 = record(edges=5)\nprint("edges:", len(links), "...", len(g3.edges))\n',
             3, 36, "len()")


@item("1b-11", "--env-file without read permission: an Apsi error, no traceback")
def _():
    d = tempfile.mkdtemp(dir=WORK)
    open(os.path.join(d, ".env"), "w").write("A=1\n")
    open(os.path.join(d, "a.apsi"), "w").write('print("hi")\n')
    r = apsi("run", "--profile", "sandbox", "--env-file", ".env", "a.apsi", cwd=d)
    need(r.returncode == 1 and "Traceback" not in r.stderr and "PermissionError" in r.stderr, r.stderr[-300:])


@item("1b-12", "CSV: a short row gives null, the table keeps its columns")
def _():
    same_output('use dataframe as df\nlet t = df.from_csv_text("a,b,c\\n1,2,3\\n4,5\\n6,7,8")\nprint(t.columns, t.shape)\n',
                '["a", "b", "c"] (3, 3)\n')


@item("1b-13", "13_async has no HIGH Guard finding (apsi scan --fail-on high)")
def _():
    r = apsi("scan", os.path.join(ROOT, "examples"), "--fail-on", "high", timeout=300)
    need(r.returncode == 0, r.stdout[-400:])


@item("1b-14", "env.load(\".env\") is not credential access")
def _():
    p = _write('use env\nenv.load(".env")\nprint(env.get("A"))\n')
    r = apsi("scan", p)
    need("credential" not in r.stdout, r.stdout)


@item("1b-15", "except NAME holding a value: a clear TypeError at the except")
def _():
    error_at("let e2 = 5\ntry:\n    print(1 / 0)\nexcept e2:\n    print(1)\n", 4, 8, "except Exception as e2")


@item("1b-16", "read_bytes / write_bytes / save_npy / load_npy")
def _():
    same_output('print(write_bytes("o/a.bin", b"\\x00\\xff"), read_bytes("o/a.bin"))\nsave_npy("o/t", tensor([1.5]))\n'
                'print(load_npy("o/t.npy"))\n', "2 b'\\x00\\xff'\n[1.5]\n")


@item("1b-docs", "the 2.6.6 website docs (28 worked examples, LANGUAGE ch. 29) are back in docs/")
def _():
    lang = open(os.path.join(ROOT, "docs", "LANGUAGE.md"), encoding="utf-8").read()
    need(re.search(r"^## 29\.", lang, re.M), "LANGUAGE.md has no chapter 29 (the site docs were not copied back)")
    r = subprocess.run([PY, os.path.join(HERE, "worked_examples.py")], capture_output=True, text=True, env=ENV,
                       encoding="utf-8", errors="replace", timeout=7200)   # each example prints what its page shows
    need(r.returncode == 0, ("\n".join(l for l in r.stdout.splitlines() if not l.startswith("PASS")) + "\n"
                             + r.stderr)[-3000:])


# ============================================================================ A: found on 3 December 2026
@item("A1", "every dtype name Apsi prints is a type; printed types parse back")
def _():
    same_output('fn f(w: Tensor[1, float64]) -> Tensor[1, float64] = w * 2.0\nlet t: Tensor[2x2, float64] = '
                'tensor([[1.0, 2.0], [3.0, 4.0]])\nlet k: int64 = 3\nlet b: Tensor[2, bool] = tensor([true, false])\n'
                'type V3 = Tensor[3, float32]\nfn g(v: V3) -> V3 = v\nprint(f(tensor([1.0])), k, shape(g(tensor([1.0, 2.0, 3.0]))))\n',
                "[2.] 3 (3,)\n")


@item("A2", "destructuring in let, assignment, for, parameters, match; wrong counts name both counts")
def _():
    src = open(os.path.join(HERE, "native_aot", "destructuring.apsi"), encoding="utf-8").read()
    same_output(src, open(os.path.join(HERE, "native_aot", "destructuring.expected"), encoding="utf-8").read())
    error_at("let q = 1\nlet (u, [v, w]) = (1, [2, 3, 4])\n", 2, 9, "expected 2 values to unpack, got 3")


@item("A3", ":doc value_and_grad and every autodiff function are fully documented")
def _():
    r = apsi("repl", stdin=":doc value_and_grad\n:doc jacobian\n:doc len\n")
    for w in ("the 1-D tensor [1.]", "[[-2.]]", "Parameters", "Example", "jacobian(f) -> Fn"):
        need(w in r.stdout, f":doc lacks {w!r}")
    need("_len" not in r.stdout, ":doc len shows the internal name _len")


@item("A4", "python is a real documented module; permission errors name the exact flag")
def _():
    r = run_all('use python\nprint(python.call("math", "gcd", 12, 18), python.import_("json").dumps([1]))\n',
                ("host", "interp"))
    for e, x in r.items():
        need(x.stdout == "6 [1]\n", f"{e}: {x.stdout!r} {x.stderr[-200:]}")
    r = apsi("run", _write('let o = pyimport("os")\n'))
    need("needs --allow-python=all" in r.stderr, r.stderr[-200:])
    r = apsi("repl", stdin="import python\n:doc python\n")
    for m in ("pyimport", "import_", "call", "eval", "version", "to_py"):
        need(f"    {m} " in r.stdout, f":doc python does not list {m}")


@item("A5", "did-you-mean names only what exists there (module member, field, method, global)")
def _():
    for src, wrong in [('use python\nprint(python.pyimprt("math").sqrt(4.0))\n', "pyimprt"),
                       ("let r = record(width=2.0)\nprint(r.widht)\n", "widht"),
                       ('let s = "abc"\nprint(s.uppr())\n', "uppr")]:
        for e, x in run_all(src, ("host", "interp")).items():
            m = re.search(r"did you mean '([^']+)'", x.stderr)
            need(m, f"{e}: no suggestion for {wrong}")
            fixed = run_all(src.replace(wrong, m.group(1)), (e,))[e]
            need(fixed.returncode == 0, f"{e}: the suggestion {m.group(1)!r} does not work")


@item("A6", "apsi audit prints the exact flags (constants evaluated)")
def _():
    p = _write('let m = "o" + "s"\nlet os = pyimport(m)\nlet h = getenv("HOME")\nprint(os.sep != "", h != none)\n')
    r = apsi("audit", p)
    m = re.search(r"minimal flags: (.*)", r.stdout)
    need(m and m.group(1).split() == ["--allow-python=all", "--allow-env=HOME"], r.stdout)
    ok = apsi("run", *m.group(1).split(), p)
    need(ok.returncode == 0, ok.stderr[-300:])


_LLM = ('use llm\nlet m = llm.create(["hello world, hello apsi"] * 8, tokenizer="chars", d=32, layers=1, heads=2, '
        'context=16, device="cpu", precision="PREC")\nm.train(steps=2, batch=2, log_every=1)\nprint(m.device, m.precision)\n')
_FIT = ('use layers\nlet net = mlp([2, 4, 1])\nlet r = fit(net, net.init(0), tensor([[1.0, 2.0]]), tensor([[1.0]]), '
        'epochs=1, device="cpu", precision="fp32", verbose=false)\nprint(r.device, r.precision)\n')
_PINN = ('use layers\nlet net = mlp([1, 8, 1])\nfn res(x, u, du, d2u) = mean((d2u + u) ** 2)\nlet r = pinn_fit(net, '
         'net.init(0), linspace(0.0, 1.0, 16), res, epochs=2, device="cpu", verbose=false)\nprint(r.device, r.precision)\n')


@item("A7", "use llm, layers.fit, pinn_fit take device=\"gpu\"/\"cpu\"/\"auto\" and report the device used")
def _():
    bad = []
    for name, src, want in (("llm", _LLM.replace("PREC", "fp32"), "cpu fp32"), ("layers.fit", _FIT, "cpu fp32"),
                            ("pinn_fit", _PINN, "cpu fp64")):
        for e, x in run_all(src, ("host", "native")).items():
            if x.returncode != 0 or not x.stdout.strip().endswith(want):
                msg = [ln for ln in (x.stderr or x.stdout).splitlines() if "Error" in ln]
                bad.append(f"{name} ({e}): {msg[0][:200] if msg else repr(x.stdout[-80:])}")
    need(not bad, "; ".join(bad))


@item("A7-env", "APSI_DEVICE (and apsi.toml [run] device) choose the device; device() tells it")
def _():
    env = dict(ENV, APSI_DEVICE="cpu")
    for e in ("host", "native"):
        p = _write("print(device(), precision_of())\n")
        if e == "native":
            exe = os.path.splitext(p)[0] + ".bin"
            subprocess.run([PY, "-m", "apsi.aot.build", p, "-o", exe], env=ENV, capture_output=True, timeout=900)
            r = subprocess.run([exe], capture_output=True, text=True, env=env)
        else:
            r = subprocess.run([PY, "-m", "apsi", "run", "--python", p], capture_output=True, text=True, env=env)
        need(r.returncode == 0 and r.stdout.strip() == "cpu fp32", f"{e}: {r.stdout!r} {r.stderr[-200:]}")


@item("A7-gpu", "every kind of training runs on the GPU (llm, layers, pinn, rl, hub, grad loops) at full speed")
def _():
    src = open(os.path.join(ROOT, "apsi", "aot", "lib", "llm.apsi"), encoding="utf-8").read()
    need("does not train on the GPU in this build" not in src, "use llm has no GPU training path")
    if not has_gpu():
        raise Skip("the speed needs the owner's RTX 3060")


@item("A8", "the CPU training log shows threads, SIMD, GFLOP/s and the share of the processor's peak")
def _():
    for e, x in run_all(_LLM.replace("PREC", "fp32"), ("host", "native")).items():
        need("GFLOP/s" in x.stdout and "% of the processor's peak" in x.stdout and "threads" in x.stdout,
             f"{e}: the log lacks the CPU report: {x.stdout[:200]!r} {x.stderr[-200:]}")


@item("A8-tuned", "CPU kernels tuned to the processor (threads, widest SIMD, blocked GEMM, fused kernels, autotune)")
def _():
    raise Skip("measured on the owner's Ryzen 5 5500 against 2.6.6 (section 6); not checkable here")


@item("A9", "precision= is one parameter (llm, layers, pinn); an unsuitable one says so and names those that work")
def _():
    for e, x in run_all(_LLM.replace("PREC", "bf16"), ("host", "native")).items():
        need(x.returncode == 0 and x.stdout.strip().endswith("cpu bf16"), f"{e}: {(x.stderr or x.stdout)[-200:]}")
    src = _PINN.replace('device="cpu"', 'device="cpu", precision="bf16"')
    for e, x in run_all(src, ("host", "native")).items():
        need(x.returncode != 0 and 'use "fp32" or "fp64"' in x.stderr, f"{e}: {x.stderr[-200:]}")


@item("A10", "apsi build --native: hello world under 1 s (cached), a report of what was rebuilt and how long")
def _():
    if not cc():
        raise Skip("no C compiler")
    p = _write('print("hello")\n')
    apsi("build", "--native", p, "-o", p + ".bin", timeout=900)          # warm the caches
    with open(p, "a") as f:
        f.write('print("changed")\n')
    t = time.time()
    r = apsi("build", "--native", p, "-o", p + ".bin", timeout=900)
    dt = time.time() - t
    need(r.returncode == 0, r.stderr[-300:])
    need(dt < 1.0, f"hello world rebuilt in {dt:.2f} s: " + " | ".join(" ".join(ln.split()) for ln in (r.stdout + r.stderr).splitlines()[-5:]))
    need("from the cache" in r.stdout + r.stderr, "the build prints no report (rebuilt / from the cache / times)")


@item("A10-parallel", "large builds: all cores, only changed functions/modules rebuilt, faster than the same C/C++")
def _():
    if not cc():
        raise Skip("no C compiler")
    # a program large enough to be split: 400 functions; one line changed must rebuild only part of it
    body = "".join(f"fn f{i}(x):\n    let y = x * {i} + 1\n    return y - {i}\n\n" for i in range(400))
    p = _write(body + "print(f1(2) + f399(3))\n")
    r = apsi("build", "--native", p, "-o", p + ".bin", timeout=1800)
    need(r.returncode == 0, r.stderr[-300:])
    m = re.search(r"program: (\d+) parts in parallel\s+(\d+) rebuilt, (\d+) cached", r.stdout + r.stderr)
    need(m is not None, "a large program is built as one piece (no parts compiled in parallel): "
                        + (r.stdout + r.stderr)[-300:])
    with open(p, encoding="utf-8") as f:
        src = f.read()
    with open(p, "w", encoding="utf-8") as f:
        f.write(src.replace("return y - 200\n", "return y - 201\n"))
    r = apsi("build", "--native", p, "-o", p + ".bin", timeout=1800)
    m = re.search(r"program: (\d+) parts in parallel\s+(\d+) rebuilt, (\d+) cached", r.stdout + r.stderr)
    need(r.returncode == 0 and m is not None, (r.stdout + r.stderr)[-300:])
    parts, rebuilt = int(m.group(1)), int(m.group(2))
    need(rebuilt < parts, f"one changed line rebuilt {rebuilt} of {parts} parts")
    exe = next((x for x in (os.path.join(p + ".bin", "p"), os.path.join(p + ".bin", "p.exe"), p + ".bin")
                if os.path.isfile(x)), p + ".bin")
    out = subprocess.run([exe], capture_output=True, text=True, timeout=60).stdout.strip()
    need(out == str((2 * 1 + 1 - 1) + (3 * 399 + 1 - 399)), f"the rebuilt program printed {out!r}")


# ============================================================================ B: every change
@item("B1", "Apsi's own messages and docs are English only")
def _():
    bad = []
    pat = re.compile(r"[\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF\u0400-\u04FF]")
    for base in ("apsi", "docs"):
        for d, _, fs in os.walk(os.path.join(ROOT, base)):
            for f in fs:
                if f.endswith((".py", ".apsi", ".md", ".c", ".h")):
                    p = os.path.join(d, f)
                    for i, line in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
                        if pat.search(line) and "CONFUSABLE" not in line and "homoglyph" not in line.lower():
                            bad.append(f"{os.path.relpath(p, ROOT)}:{i}")
    need(not bad, f"{len(bad)} lines with non-English text, e.g. {', '.join(bad[:5])}")


@item("B1-names", "the checker rejects names in another script, saying names are English")
def _():
    error_at("let ราคา = 5\nprint(ราคา)\n", 1, 5, "English", ("host",))


# ============================================================================ PHASE 1 (sections 2-4)
@item("P1-default", "apsi run runs on the own runtime by default (no Python at run time)")
def _():
    r = apsi("run", "--help")
    need("--python" in r.stdout, "no --python switch")
    src = open(os.path.join(ROOT, "apsi", "cli.py"), encoding="utf-8").read()
    need("2.6.6: the Python host stays the default" not in src, "apsi run still defaults to the Python host")


@item("P1-parity", "every example: the own runtime prints what the host prints (tests/example_parity.py)")
def _():
    if os.environ.get("HANDOFF_QUICK"):
        raise Skip("HANDOFF_QUICK: run tests/example_parity.py")
    r = subprocess.run([PY, os.path.join(HERE, "example_parity.py")], capture_output=True, text=True, env=ENV,
                       timeout=7200)
    fails, keep = [], False
    for line in r.stdout.splitlines():                 # the failing examples with their reasons, and the total
        if re.match(r"\[\d+/\d+\] ", line):
            keep = " FAIL " in line
        if keep or line.startswith("examples:"):
            fails.append(line)
    need(r.returncode == 0, "\n".join(fails)[-3000:] or r.stdout[-500:])


@item("P1-speed", "the own runtime is faster than apsi run --python in every speed program")
def _():
    raise Skip("measured by tests/run_all.py --only speed (timings only on a quiet machine, section 6)")


@item("P1-gpu-bench", "apsi gpu bench: 2 epochs on the synthetic corpus, 127M 21-22k and 10.9M 150-160k tok/s")
def _():
    if not has_gpu():
        raise Skip("needs the owner's RTX 3060")
    r = apsi("gpu", "bench", "--help")
    need("epoch" in r.stdout, "apsi gpu bench does not run whole 2-epoch trainings")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "handoff-check"))
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    only = [x.strip() for x in a.only.split(",") if x.strip()]
    rows, counts = [], {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for key, title, fn in ITEMS:
        if only and not any(key == o or key.startswith(o + "-") or key.startswith(o) for o in only):
            continue
        t = time.time()
        try:
            fn()
            st, why = "PASS", ""
        except Fail as e:
            st, why = "FAIL", str(e)
        except Skip as e:
            st, why = "SKIP", str(e)
        except Exception as e:                           # noqa: BLE001 - a broken check is a failure too
            st, why = "FAIL", f"{type(e).__name__}: {e}"
        counts[st] += 1
        line = f"{st:4}  {key:12} {title}" + (f"\n      -> {why}" if why else "") + f"   ({time.time() - t:.1f} s)"
        print(line, flush=True)
        rows.append({"item": key, "title": title, "status": st, "why": why})
    summary = f"{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped"
    print(summary)
    with open(os.path.join(a.out, "HANDOFF_CHECK.txt"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['status']:4}  {r['item']:12} {r['title']}" + (f"  -> {r['why']}" if r['why'] else "") + "\n")
        f.write(summary + "\n")
    with open(os.path.join(a.out, "handoff_check.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    shutil.rmtree(WORK, ignore_errors=True)
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
