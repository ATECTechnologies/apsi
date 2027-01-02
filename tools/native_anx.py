"""Build ANX's linker and C compiler as native programs: Apsi's own toolchain with no Python in it.

    python tools/native_anx.py [-o DIR] [--backend anx|c] [--only ld|cc]

Copies ANX's sources (apsi/anxld; apsi/anxc with apsi/ir and apsi/native/x64*.py), converts them
with `apsi convert`, adds the two driver programs (apsi/anxld/apsi_ld.apsi, apsi/anxc/native_main/anx_cc.apsi) and
builds them with `apsi build --native`:

    DIR/bin/apsi_ld   ARGS.json                       links like apsi.anxld.elf.link (APSI_ANX_LD uses it)
    DIR/bin/anx_cc    FILE.c OUT.o INCLUDE_DIR ...    compiles like apsi.aot.anx_build.compile_c_file
    DIR/bin/apsi_native build PROG.apsi -o OUT       the whole build (front end, compiler, linker): no Python

Both write the same bytes as the Python versions (tests/test_anxld_native.py checks that). --backend c builds them
with a C compiler instead of ANX (about 3 times faster to build, for trying changes).
"""
import argparse
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APSI = os.path.join(ROOT, "apsi")


def run(*args, env=None):
    r = subprocess.run([sys.executable, "-m", "apsi", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"apsi {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout


def copy_tree(src, dst):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)


def build_ld(out, env):
    src, conv = os.path.join(out, "src", "anxld"), os.path.join(out, "conv", "anxld")
    shutil.rmtree(src, ignore_errors=True)
    copy_tree(os.path.join(APSI, "anxld"), src)
    run("convert", src, "-o", conv, "--force")
    shutil.copy(os.path.join(APSI, "anxld", "apsi_ld.apsi"), conv)
    if os.environ.get("NATIVE_ANX_CONVERT_ONLY"):
        return None
    run("build", "--native", os.path.join(conv, "apsi_ld.apsi"), "-o", os.path.join(out, "build", "ld"),
        "--allow-python=all", "--allow-all", env=env)
    return os.path.join(out, "build", "ld", "apsi_ld")


def build_cc(out, env):
    src, conv = os.path.join(out, "src", "anxcc"), os.path.join(out, "conv", "anxcc")
    shutil.rmtree(src, ignore_errors=True)
    copy_tree(os.path.join(APSI, "anxc"), os.path.join(src, "anxc"))
    for d in ("include", "support", "native_main"):                  # (C headers and drivers: not converted)
        shutil.rmtree(os.path.join(src, "anxc", d), ignore_errors=True)
    os.makedirs(os.path.join(src, "native"), exist_ok=True)
    for f in ("x64.py", "x64opt.py"):
        shutil.copy(os.path.join(APSI, "native", f), os.path.join(src, "native", f))
    copy_tree(os.path.join(APSI, "ir"), os.path.join(src, "ir"))          # (Apsi's own IR)
    for pkg in ("native",):
        open(os.path.join(src, pkg, "__init__.py"), "a").close()
    run("convert", src, "-o", conv, "--force")
    copy_tree(os.path.join(APSI, "anxc", "include"), os.path.join(conv, "anxc", "include"))
    shutil.copy(os.path.join(APSI, "anxc", "native_main", "anx_cc.apsi"), conv)
    if os.environ.get("NATIVE_ANX_CONVERT_ONLY"):                    # (for apsi_native: the sources only)
        return None
    run("build", "--native", os.path.join(conv, "anx_cc.apsi"), "-o", os.path.join(out, "build", "cc"),
        "--allow-python=all", "--allow-all", env=env)
    return os.path.join(out, "build", "cc", "anx_cc")


def build_native(out, env):
    """apsi_native: the self-hosted front end + ANX's C compiler + ANX's linker in one program (no Python)"""
    conv = os.path.join(out, "conv", "native")
    shutil.rmtree(conv, ignore_errors=True)
    os.makedirs(conv)
    cc, ld = os.path.join(out, "conv", "anxcc"), os.path.join(out, "conv", "anxld")
    if not os.path.isdir(cc):
        build_cc(out, env)
    if not os.path.isdir(ld):
        build_ld(out, env)
    for d in ("anxc", "native", "ir"):
        copy_tree(os.path.join(cc, d), os.path.join(conv, d))
    copy_tree(ld, os.path.join(conv, "anxld"))
    for f in os.listdir(os.path.join(APSI, "selfhost")):
        if f.endswith(".apsi") and not f.endswith("dump.apsi") and f != "apsic.apsi":
            shutil.copy(os.path.join(APSI, "selfhost", f), conv)
    fsrc, fconv = os.path.join(out, "src", "fmt"), os.path.join(out, "conv", "fmt")   # apsi fmt's text part
    shutil.rmtree(fsrc, ignore_errors=True)
    os.makedirs(fsrc)
    shutil.copy(os.path.join(APSI, "fmt_text.py"), fsrc)
    run("convert", fsrc, "-o", fconv, "--force")
    shutil.copy(os.path.join(fconv, "fmt_text.apsi"), conv)
    shutil.copy(os.path.join(APSI, "anxc", "native_main", "apsi_native.apsi"), conv)
    run("build", "--native", os.path.join(conv, "apsi_native.apsi"), "-o", os.path.join(out, "build", "native"),
        "--allow-python=all", "--allow-all", env=env)
    # what it reads while it runs: the prelude, the libraries and the runtime's C, and ANX's support code
    dst = os.path.join(out, "bin")
    shutil.rmtree(os.path.join(dst, "aot"), ignore_errors=True)
    os.makedirs(dst, exist_ok=True)
    copy_tree(os.path.join(APSI, "aot", "lib"), os.path.join(dst, "aot", "lib"))
    copy_tree(os.path.join(APSI, "aot", "rt"), os.path.join(dst, "aot", "rt"))
    shutil.copy(os.path.join(APSI, "aot", "prelude.apsi"), os.path.join(dst, "aot"))
    copy_tree(os.path.join(APSI, "anxc", "support"), os.path.join(dst, "anxc", "support"))
    copy_tree(os.path.join(APSI, "anxc", "include"), os.path.join(dst, "anxc", "include"))
    os.makedirs(os.path.join(dst, "aot", "gpu"), exist_ok=True)      # (apsi_plan's @gpu and @kernel parts)
    shutil.copy(os.path.join(APSI, "native", "gpu_math.c"), os.path.join(dst, "aot", "gpu", "gpu_math.c"))
    copy_tree(os.path.join(APSI, "shader", "lib"), os.path.join(dst, "aot", "gpu", "shader_lib"))
    import gzip                                     # the DLLs' export table, for Windows programs built elsewhere
    with gzip.open(os.path.join(APSI, "anxld", "win_exports.json.gz")) as fh, \
            open(os.path.join(dst, "win_exports.json"), "wb") as w:
        w.write(fh.read())
    return os.path.join(out, "build", "native", "apsi_native")


# the planner (aot/plan_gen.py) and the native compiler it drives: Python files converted for apsi_plan
PLAN_FILES = ["ast.py", "errors.py", "units.py", "lexer.py", "parser.py", "idioms.py",
              "aot/plan_gen.py", "aot/llvm_native.py", "aot/native_loops.py", "aot/hoist.py", "aot/gpu_kernels.py",
              "native/gpu_build.py", "native/nptx.py", "native/compiler.py", "native/lower.py", "native/types.py", "native/records.py", "native/jam.py",
              "native/x64.py", "native/x64opt.py"]


def _x64_version():
    """as llvm_native._x64_version: the back end's sources (the objects' names carry it, as in Python builds)"""
    import hashlib
    h = hashlib.sha256()
    for n in ("x64.py", "x64opt.py", "a64.py"):
        with open(os.path.join(APSI, "native", n), "rb") as fh:
            h.update(fh.read())
    return "apsi-x64-" + h.hexdigest()[:16]


def build_plan(out, env):
    """apsi_plan: aot/plan_gen.py with the native compiler and ANX x64, converted, over the stubs of
    aot/native_plan/stubs (the parts of apsi run's engine a build does not use)"""
    src, conv = os.path.join(out, "src", "plan"), os.path.join(out, "conv", "plan")
    shutil.rmtree(src, ignore_errors=True)
    shutil.rmtree(conv, ignore_errors=True)
    pkg = os.path.join(src, "apsi")
    for f in PLAN_FILES:
        os.makedirs(os.path.dirname(os.path.join(pkg, f)), exist_ok=True)
        shutil.copy(os.path.join(APSI, f), os.path.join(pkg, f))
    copy_tree(os.path.join(APSI, "ir"), os.path.join(pkg, "ir"))
    copy_tree(os.path.join(APSI, "shader"), os.path.join(pkg, "shader"))        # (@kernel: SPIR-V)
    shutil.rmtree(os.path.join(pkg, "shader", "lib"), ignore_errors=True)
    copy_tree(os.path.join(APSI, "anxc"), os.path.join(pkg, "anxc"))            # (@gpu: gpu_math.c through ANX C)
    for d in ("include", "support", "native_main"):
        shutil.rmtree(os.path.join(pkg, "anxc", d), ignore_errors=True)
    copy_tree(os.path.join(APSI, "aot", "native_plan", "stubs"), pkg)
    for f in ("native/compiler.py", "native/lower.py", "native/types.py"):     # NumPy: the stand-ins
        p = os.path.join(pkg, f)
        with open(p, encoding="utf-8") as fh:
            text = fh.read()
        text = text.replace("\nimport numpy as np\n", "\nfrom . import _npstub as np\n", 1)
        text = text.replace("        import ml_dtypes\n", "        ml_dtypes = None\n")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(text)
    p = os.path.join(pkg, "aot", "llvm_native.py")
    with open(p, encoding="utf-8") as fh:
        text = fh.read()
    head = "def _x64_version():\n"
    i = text.index(head)
    j = text.index("\n\n\ndef ", i)
    text = text[:i] + head + f"    return {_x64_version()!r}" + text[j:]
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text)
    run("convert", src, "-o", conv, "--force")
    shutil.copy(os.path.join(APSI, "aot", "native_plan", "apsi_plan.apsi"), conv)
    if os.environ.get("NATIVE_ANX_CONVERT_ONLY"):
        return None
    run("build", "--native", os.path.join(conv, "apsi_plan.apsi"), "-o", os.path.join(out, "build", "plan"),
        "--allow-python=all", "--allow-all", env=env)
    return os.path.join(out, "build", "plan", "apsi_plan")


RT_SRC = ["apsi_rt.c", "apsi_tensor.c", "apsi_gpu.c", "apsi_gemm.c", "apsi_gemm_avx.c", "apsi_gemm_avx1.c"]


def _rt_sources(aot, target="linux"):
    """as apsi_native.apsi's runtime(): for Linux Apsi's own C library too"""
    rt = os.path.join(aot, "rt")
    srcs = [os.path.join(rt, f) for f in RT_SRC] + [os.path.join(aot, "..", "anxc", "support", "anx_support.c")]
    hdrs = [os.path.join(rt, f) for f in os.listdir(rt) if f.endswith(".h") or (f.endswith(".c") and f not in RT_SRC)]
    libc = os.path.join(rt, "libc")
    win_libc = ("math.c", "string.c", "stdlib.c", "time.c", "win_crt.c")     # (as anx_build.WIN_LIBC)
    if os.path.isdir(libc):
        srcs += [os.path.join(libc, f) for f in sorted(os.listdir(libc)) if f.endswith(".c") and not f.startswith("wasm_")
                 and ((f in win_libc) if target == "windows" else not f.startswith("win_"))]
        hdrs += [os.path.join(libc, f) for f in os.listdir(libc) if f.endswith(".h") or
                 (f.endswith(".c") and os.path.join(libc, f) not in srcs)]
    return srcs, sorted(hdrs)


def _obj_name(src):
    b = os.path.basename(src)[:-2] + ".o"
    return ("libc_" + b) if os.path.basename(os.path.dirname(src)) == "libc" else b


def _rt_key(target, paths):
    """as apsi_native.apsi's stamp(): sha256 of each file's name and bytes, in order"""
    import hashlib
    h = hashlib.sha256()
    for p in paths:
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as fh:
            h.update(fh.read())
    return f"{target}-rt-{h.hexdigest()[:16]}"


def _compile_rt(job):
    """one runtime file as apsi_native compiles it: quick, no AVX (any x86-64)"""
    src, out, target, rt = job
    os.environ["APSI_X64_PICK"] = "0"
    os.environ.setdefault("APSI_X64_BIG", "20000")
    sys.path.insert(0, ROOT)
    from apsi.anxc import compile_file
    from apsi.anxc.ctype import Target
    from apsi.native import x64
    win = target == "windows"
    d = {"APSI_MS_ABI": 1} if win else {}
    m = compile_file(src, target=Target("windows") if win else None,
                     include_dirs=[rt, os.path.dirname(src)], defines=d)
    ex = {f.name: f.name for f in m.functions if f.blocks and f.linkage not in ("internal", "private")}
    obj = x64.compile_module(m, ex, fmt="coff" if win else "elf", c_code=True)   # (apsi_gemm_avx.c: AVX2 by its pragma)
    with open(out, "wb") as fh:
        fh.write(obj)
    return out


def prebuild(out, targets):
    """the runtime's objects for each target, next to apsi_native (bin/runtime/KEY/): first builds need none"""
    import multiprocessing
    aot = os.path.join(out, "bin", "aot")
    jobs = []
    for t in targets:
        srcs, hdrs = _rt_sources(aot, t)
        d = os.path.join(out, "bin", "runtime", _rt_key(t, srcs + hdrs))
        os.makedirs(d, exist_ok=True)
        jobs += [(s, os.path.join(d, _obj_name(s)), t, os.path.join(aot, "rt")) for s in srcs
                 if not os.path.isfile(os.path.join(d, _obj_name(s)))]
    jobs.sort(key=lambda j: -os.path.getsize(j[0]))             # the biggest first
    with multiprocessing.Pool(max(1, os.cpu_count() or 1)) as pool:
        for o in pool.imap_unordered(_compile_rt, jobs):
            print("  runtime", os.path.relpath(o, out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=os.path.join(os.path.expanduser("~"), ".apsi", "native-anx"))
    ap.add_argument("--backend", choices=("anx", "c"), default="anx")
    ap.add_argument("--only", choices=("ld", "cc", "native", "plan"))
    ap.add_argument("--prebuild", default="", help="runtime objects to ship with apsi_native: linux,windows")
    a = ap.parse_args(argv)
    env = dict(os.environ)
    env.setdefault("APSI_LINK", "static")       # (the tools with Apsi's own C library: no library of anyone else's)
    if a.backend == "c":
        env["APSI_BACKEND"] = "c"
    os.makedirs(os.path.join(a.out, "bin"), exist_ok=True)
    for what, fn in (("ld", build_ld), ("cc", build_cc), ("native", build_native), ("plan", build_plan)):
        if a.only and a.only != what:
            continue
        exe = fn(a.out, env)
        if exe is None:                          # (NATIVE_ANX_CONVERT_ONLY: the sources only)
            continue
        dst = os.path.join(a.out, "bin", os.path.basename(exe))
        shutil.copy2(exe, dst)
        print("built", dst)
    if a.prebuild:
        prebuild(a.out, [t for t in a.prebuild.split(",") if t])


if __name__ == "__main__":
    main()
