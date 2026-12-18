"""The quick check: one run of a few minutes over what changed lately, on Windows, Linux or macOS.

    python tests/quick_check.py [--out FOLDER]

Every item prints PASS / FAIL / SKIP with its time; the same lines go to FOLDER/QUICK_RESULT.txt (default: the
current folder). Items: a smoke program on every engine, native programs built with ANX (no C compiler) and compared
with their .expected output, a program built for Linux, Windows and macOS from this machine, the asset loaders, the
printf of ANX, drawing (anti-aliasing aa=4, FXAA, the shader library, compiled = interpreted) and a paced window
(max_fps, aa=4) where a screen and a Vulkan device are present."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
EXE = ".exe" if os.name == "nt" else ""
NATIVE = ["core", "closures", "exceptions", "generators", "big_ints", "destructuring", "builtins_more",
          "deep_recursion", "dag_layers", "auto_parallel", "round_digits", "list_build"]
LINES = []
ONLY = []


def say(status, name, secs, why=""):
    line = f"{status:<4} {name:<40} {secs:6.1f}s  {why}".rstrip()
    print(line, flush=True)
    LINES.append(line)


def run(cmd, timeout=900, env=None, cwd=None):
    return subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True, timeout=timeout, encoding="utf-8",
                          errors="replace", env=dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""),
                                    **(env or {})))


def item(name):
    def wrap(fn):
        if ONLY and not any(o in name for o in ONLY):
            return fn
        t = time.time()
        try:
            r = fn()
            if isinstance(r, str) and r.startswith("SKIP"):
                say("SKIP", name, time.time() - t, r[5:])
            else:
                say("PASS", name, time.time() - t, r if isinstance(r, str) else "")
        except AssertionError as e:
            say("FAIL", name, time.time() - t, str(e)[-600:].replace("\n", " | "))
        except Exception as e:                                     # noqa: BLE001 - reported
            say("FAIL", name, time.time() - t, f"{type(e).__name__}: {e}"[-600:].replace("\n", " | "))
        return fn
    return wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.getcwd())
    ap.add_argument("--only", nargs="*", default=[], help="run only the items whose names hold one of these words")
    args = ap.parse_args()
    ONLY.extend(args.only)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="apsi-quick-")
    t0 = time.time()
    print(f"Apsi quick check - {sys.platform} - Python {sys.version.split()[0]} - {ROOT}", flush=True)

    @item("warm: the runtime for Linux, Windows, macOS at once")
    def _():
        r = run([PY, "-m", "apsi", "native", "warm", "all"], timeout=1800)
        assert r.returncode == 0, r.stderr[-800:]
        return r.stdout.strip().replace("apsi native warm: ", "")

    @item("smoke: run = run --python = native")
    def _():
        p = os.path.join(tmp, "smoke.apsi")
        with open(p, "w") as fh:
            fh.write('let (a, b) = (1, 2)\nprint("hello", a + b, [x * x for x in range(4)])\n')
        want = run([PY, "-m", "apsi", "run", "--python", p])
        assert want.returncode == 0, want.stderr
        own = run([PY, "-m", "apsi", "run", p], env={"APSI_BUILD_WAIT": "600"})
        assert own.stdout == want.stdout, f"apsi run: {own.stdout!r} {own.stderr[-300:]}"
        b = run([PY, "-m", "apsi", "build", "--native", p, "-o", os.path.join(tmp, "smoke_bin")])
        assert b.returncode == 0, b.stderr[-500:]
        got = run([os.path.join(tmp, "smoke_bin", "smoke" + EXE)])
        assert got.stdout == want.stdout, f"native: {got.stdout!r} {got.stderr[-300:]}"
        return want.stdout.strip()

    for name in NATIVE:
        src = os.path.join(ROOT, "tests", "native_aot", name + ".apsi")
        exp = os.path.join(ROOT, "tests", "native_aot", name + ".expected")

        @item(f"native (ANX): {name}")
        def _(src=src, exp=exp, name=name):
            if not os.path.exists(src):
                return "SKIP not in this version"
            o = os.path.join(tmp, "n_" + name)
            b = run([PY, "-m", "apsi", "build", "--native", src, "-o", o])
            assert b.returncode == 0, b.stderr[-500:]
            got = run([os.path.join(o, name + EXE)], cwd=os.path.dirname(src))
            if os.path.exists(exp):
                want = open(exp, encoding="utf-8").read()
            else:
                want = run([PY, "-m", "apsi", "run", "--python", src], cwd=os.path.dirname(src)).stdout
            assert got.stdout.replace("\r\n", "\n") == want.replace("\r\n", "\n"), \
                f"differs (rc {got.returncode}): {got.stdout[-200:]!r} {got.stderr[-200:]}"

    for target in ("linux", "windows", "macos"):
        @item(f"ANX cross build: {target}")
        def _(target=target):
            o = os.path.join(tmp, "x_" + target)
            b = run([PY, "-m", "apsi", "build", "--native", os.path.join(tmp, "smoke.apsi"), "-o", o],
                    env={"APSI_ANX_TARGET": target})
            assert b.returncode == 0, b.stderr[-500:]
            names = os.listdir(o)
            assert names, "nothing written"
            return ", ".join(sorted(names))[:80]

    for f in ("test_assets.py", "test_anx_printf.py", "test_macho.py", "test_gfx.py", "test_gfx_window.py"):
        @item(f"pytest {f}")
        def _(f=f):
            p = os.path.join(ROOT, "tests", f)
            if not os.path.exists(p):
                return "SKIP not in this version"
            r = run([PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", p], timeout=1800)
            last = (r.stdout.strip().splitlines() or [""])[-1]
            assert r.returncode in (0, 5) and "failed" not in last and "error" not in last, \
                r.stdout[-1500:] + r.stderr[-500:]
            return last

    @item("window: max_fps=60 + aa=4 (native, 90 frames)")
    def _():
        try:
            sys.path.insert(0, ROOT)
            from apsi import gfx
            if not gfx.device():
                return "SKIP no Vulkan device"
        except Exception as e:                                     # noqa: BLE001
            return f"SKIP no Vulkan ({e})"
        if sys.platform.startswith("linux") and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            return "SKIP no screen"
        p = os.path.join(tmp, "paced.apsi")
        with open(p, "w") as fh:
            fh.write("""use gfx
@vertex
fn vs(pos: Vec2):
    return vec4(pos, 0.0, 1.0)
@fragment
fn fs() -> Vec4:
    return vec4(1.0, 0.6, 0.2, 1.0)
let win = gfx.window("Apsi quick check", 480, 320, vsync=false, aa=4, max_fps=60)
let tri = [[-0.8, -0.8], [0.8, -0.8], [0.0, 0.8]]
var frames = 0
while win.open() and frames < 90:
    win.present(vs, fs, tri, {}, clear=[0.05, 0.05, 0.1, 1.0])
    frames += 1
print(frames, round(win.fps()), round(win.frame_ms(), 1))
win.close()
""")
        o = os.path.join(tmp, "paced_bin")
        b = run([PY, "-m", "apsi", "build", "--native", p, "-o", o])
        assert b.returncode == 0, b.stderr[-500:]
        r = run([os.path.join(o, "paced" + EXE)], timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        frames, fps, ms = r.stdout.split()
        assert frames == "90" and 55 <= int(fps) <= 65, f"frames {frames}, fps {fps} (want 55..65)"
        return f"fps {fps}, {ms} ms a frame"

    npass = sum(1 for x in LINES if x.startswith("PASS"))
    nfail = sum(1 for x in LINES if x.startswith("FAIL"))
    nskip = sum(1 for x in LINES if x.startswith("SKIP"))
    total = f"TOTAL {npass} passed, {nfail} failed, {nskip} skipped in {time.time() - t0:.0f}s"
    print(total)
    with open(os.path.join(out, "QUICK_RESULT.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Apsi quick check - {sys.platform} - Python {sys.version.split()[0]}\n" + "\n".join(LINES) +
                 "\n" + total + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
