"""Build ANX's linker and C compiler as native programs: Apsi's own toolchain with no Python in it.

    python tools/native_anx.py [-o DIR] [--backend anx|c] [--only ld|cc]

Copies ANX's sources (apsi/anxld; apsi/anxc with apsi/_vendor/llvmlite_ir and apsi/native/x64*.py), converts them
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
    os.makedirs(os.path.join(src, "_vendor"), exist_ok=True)
    copy_tree(os.path.join(APSI, "_vendor", "llvmlite_ir"), os.path.join(src, "_vendor", "llvmlite_ir"))
    for pkg in ("native", "_vendor"):
        open(os.path.join(src, pkg, "__init__.py"), "a").close()
    run("convert", src, "-o", conv, "--force")
    copy_tree(os.path.join(APSI, "anxc", "include"), os.path.join(conv, "anxc", "include"))
    shutil.copy(os.path.join(APSI, "anxc", "native_main", "anx_cc.apsi"), conv)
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
    for d in ("anxc", "native", "_vendor"):
        copy_tree(os.path.join(cc, d), os.path.join(conv, d))
    copy_tree(ld, os.path.join(conv, "anxld"))
    for f in os.listdir(os.path.join(APSI, "selfhost")):
        if f.endswith(".apsi") and not f.endswith("dump.apsi") and f != "apsic.apsi":
            shutil.copy(os.path.join(APSI, "selfhost", f), conv)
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
    return os.path.join(out, "build", "native", "apsi_native")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=os.path.join(os.path.expanduser("~"), ".apsi", "native-anx"))
    ap.add_argument("--backend", choices=("anx", "c"), default="anx")
    ap.add_argument("--only", choices=("ld", "cc", "native"))
    a = ap.parse_args(argv)
    env = dict(os.environ)
    if a.backend == "c":
        env["APSI_BACKEND"] = "c"
    os.makedirs(os.path.join(a.out, "bin"), exist_ok=True)
    for what, fn in (("ld", build_ld), ("cc", build_cc), ("native", build_native)):
        if a.only and a.only != what:
            continue
        exe = fn(a.out, env)
        dst = os.path.join(a.out, "bin", os.path.basename(exe))
        shutil.copy2(exe, dst)
        print("built", dst)


if __name__ == "__main__":
    main()
