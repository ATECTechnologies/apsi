"""apsi export: an Apsi program as a C project that builds with any C11 compiler, with nothing of Apsi installed.

    apsi export app.apsi --to c -o app_c/      # app_c/program.c, app_c/rt/ (Apsi's runtime), build.sh, build.bat

The C is the code `apsi build --native` compiles (the same front-end, the same runtime), so the exported program
prints what `apsi run` prints. Functions that `apsi build` turns into LLVM machine code keep their ordinary C body
here: the project needs no LLVM, only a C compiler (gcc, clang, MinGW, zig cc).
"""
import os
import shutil
import sys

RT_SOURCES = ["apsi_rt.c", "apsi_tensor.c", "apsi_gpu.c", "apsi_gemm.c"]


def export_c(path, out_dir):
    from .aot.build import check, RT
    from .aot.cgen import compile_c
    src = open(path, encoding="utf-8").read()
    check(src, path)
    extra = []
    old = os.environ.get("APSI_NATIVE_LLVM")
    os.environ["APSI_NATIVE_LLVM"] = "0"          # plain C bodies: no LLVM objects in a portable project
    try:
        c = compile_c(src, path, extra)
    finally:
        if old is None:
            os.environ.pop("APSI_NATIVE_LLVM", None)
        else:
            os.environ["APSI_NATIVE_LLVM"] = old
    from .aot.csource import with_symbol_table
    c = with_symbol_table(c, extra)
    if c.startswith("/* apsi: needs-python "):
        what = c[len("/* apsi: needs-python "):c.index(" */")]
        raise SystemExit(f"apsi export: this program needs the Python host ({what}); it cannot be exported to C")
    name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(os.path.join(out_dir, "rt"), exist_ok=True)
    with open(os.path.join(out_dir, "program.c"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(c)
    for f in sorted(os.listdir(RT)):
        if f.endswith((".c", ".h")):
            shutil.copy2(os.path.join(RT, f), os.path.join(out_dir, "rt", f))
    extras = []
    for f in extra:                                # C / C++ files the program cload()s
        shutil.copy2(f, os.path.join(out_dir, os.path.basename(f)))
        extras.append(os.path.basename(f))
    files = " ".join(["program.c"] + [f"rt/{s}" for s in RT_SOURCES] + extras)
    common = "-O2 -std=gnu11 -w -fno-math-errno -fno-optimize-sibling-calls -D_CRT_SECURE_NO_WARNINGS -I rt"
    sh = (f"#!/bin/sh\n# builds {name} from the C that `apsi export` wrote (any C11 compiler: CC=gcc / clang)\n"
          f"set -e\ncd \"$(dirname \"$0\")\"\n${{CC:-cc}} {common} {files} -o {name} -lm -lpthread -ldl\n"
          f"echo built ./{name}\n")
    bat = (f"@echo off\r\nrem builds {name}.exe (MinGW gcc, clang or zig cc: set CC)\r\ncd /d \"%~dp0\"\r\n"
           f"if \"%CC%\"==\"\" set CC=gcc\r\n%CC% {common} {files} -o {name}.exe -static -lm -lws2_32 -lbcrypt "
           f"-lwinhttp -ladvapi32 -Wl,--stack,268435456\r\nif errorlevel 1 exit /b 1\r\necho built {name}.exe\r\n")
    with open(os.path.join(out_dir, "build.sh"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(sh)
    os.chmod(os.path.join(out_dir, "build.sh"), 0o755)
    with open(os.path.join(out_dir, "build.bat"), "w", encoding="utf-8", newline="") as fh:
        fh.write(bat)
    return name


def cmd_export(args):
    lang = args.to.lower()
    if lang != "c":
        print(f"apsi export: --to {args.to}: only c is supported (a C project that any C compiler builds); "
              "Python programs come into Apsi with `apsi convert`", file=sys.stderr)
        return 2
    out = args.output or os.path.splitext(args.file)[0] + "_c"
    try:
        name = export_c(args.file, out)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:                         # noqa: BLE001 - a check error, an unsupported construct
        print(f"apsi export: {e}", file=sys.stderr)
        return 1
    print(f"exported {args.file} to {out}/ (program.c, rt/, build.sh, build.bat): "
          f"sh {out}/build.sh  (Windows: {out}\\build.bat)  -> {name}")
    return 0


def add_parser(sub):
    p = sub.add_parser("export", help="write an Apsi program as a C project (program.c, Apsi's runtime, build "
                                      "scripts) that builds with any C compiler")
    p.add_argument("file")
    p.add_argument("--to", default="c", help="target language (c)")
    p.add_argument("-o", "--output", help="output folder (default: FILE_c next to the program)")
    p.set_defaults(fn=cmd_export)
