"""`apsi build --lib FILE`: an Apsi file's number functions as a shared library other languages call directly.

    apsi build --lib physics.apsi            # physics-lib/: libphysics.so (.dll / .dylib), physics.h,
                                             #   physics.py (ctypes), physics_mod.f90 (Fortran bind(C))

Every top-level function whose parameters are Int, Float or Bool (typed, or `fn f(x: Float) -> Float`) and whose
result is one of them becomes a C function of the same name: Int is int64_t, Float double, Bool int64_t (0 / 1).
The machine code is the one `apsi build --native` makes (no Apsi runtime inside, no Python). An error inside
(an Int past 64 bits, a division by zero, an index out of range) leaves the result undefined and sets the
library's error code: NAME_last_error() (0: none), cleared by each call. Functions with text, lists or objects are
listed as left out, with the reason."""
import os
import re
import shutil
import subprocess
import sys

C_TYPES = {"i": "int64_t", "b": "int64_t", "f": "double"}
ERRORS = {1: "an index out of range", 2: "an Int past 64 bits", 3: "a division by zero",
          5: "a negative exponent of an Int power", 7: "out of memory", 11: "NaN or infinity made an Int"}
F_TYPES = {"i": "integer(c_int64_t)", "b": "integer(c_int64_t)", "f": "real(c_double)"}
PY_TYPES = {"i": "ctypes.c_int64", "b": "ctypes.c_int64", "f": "ctypes.c_double"}


def _suffix(windows, mac):
    return ".dll" if windows else ".dylib" if mac else ".so"


def build_lib(path, out_dir=None, cc=None):
    from .cgen import _own_parse
    from .llvm_native import compile_function, program_table, WHY
    from .. import ast as A
    from ..compile_cache import cache_dir
    src = open(path, encoding="utf-8-sig").read()
    prog = _own_parse(src)
    table = program_table(prog.body)
    name = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(path)), f"{name}-lib")
    os.makedirs(out_dir, exist_ok=True)
    made, left = [], []
    objs = []
    for st in prog.body:
        if not isinstance(st, A.FnDef) or st.name.startswith("_"):
            continue
        if st.decorators and not all(isinstance(d, A.Name) and d.id == "native" for d in st.decorators):
            left.append((st.name, "a decorator other than @native"))
            continue
        nat = compile_function(st, os.path.join(cache_dir(), "aot", "native-objects"), auto=True, table=table)
        if nat is None:
            left.append((st.name, WHY.get(st.name) or "its values are not all Int, Float or Bool"))
            continue
        if any(k not in C_TYPES for k in nat["kinds"]) or nat["ret"] not in C_TYPES:
            left.append((st.name, "a parameter or the result is a list or tensor"))
            continue
        params = [p.name for p in st.params]
        made.append((st.name, params, nat))
        if nat["obj"] not in objs:
            objs.append(nat["obj"])
    if not made:
        raise SystemExit(f"apsi build --lib: no function of {path} can be exported (Int, Float or Bool "
                         f"parameters and result): " + "; ".join(f"{n}: {w}" for n, w in left))
    windows = os.name == "nt"
    mac = sys.platform == "darwin"
    exp = "__declspec(dllexport) " if windows else "__attribute__((visibility(\"default\"))) "
    shim = ["/* made by apsi build --lib: the C side of " + os.path.basename(path) + " */", "#include <stdint.h>",
            "int64_t apsi_err[8];", "uintptr_t apsi_native_stack_floor;"]
    header = [f"/* {name}.h: the functions of {os.path.basename(path)} (apsi build --lib) */",
              f"#ifndef {name.upper()}_APSI_H", f"#define {name.upper()}_APSI_H", "#include <stdint.h>",
              "#ifdef __cplusplus", "extern \"C\" {", "#endif"]
    for fn, params, nat in made:
        args = ", ".join(f"{C_TYPES[k]} {p}" for k, p in zip(nat["kinds"], params)) or "void"
        call = ", ".join(params)
        cargs = ", ".join(C_TYPES[k] for k in nat["kinds"]) or "void"
        shim.append(f"extern {C_TYPES[nat['ret']]} {nat['sym']}({cargs});")
        shim.append(f"{exp}{C_TYPES[nat['ret']]} {fn}({args}) {{ apsi_err[0] = 0; "
                    f"return {nat['sym']}({call}); }}")
        header.append(f"{C_TYPES[nat['ret']]} {fn}({args});")
    shim.append(f"{exp}int64_t {name}_last_error(void) {{ return apsi_err[0]; }}")
    header += [f"int64_t {name}_last_error(void);   /* 0: the last call was fine; "
               + ", ".join(f"{k}: {v}" for k, v in ERRORS.items()) + " */", "#ifdef __cplusplus", "}",
               "#endif", "#endif", ""]
    shim_c = os.path.join(out_dir, f"{name}_shim.c")
    with open(shim_c, "w") as fh:
        fh.write("\n".join(shim) + "\n")
    with open(os.path.join(out_dir, f"{name}.h"), "w") as fh:
        fh.write("\n".join(header))
    lib = os.path.join(out_dir, ("" if windows else "lib") + name + _suffix(windows, mac))
    from .build import find_cc
    cc = cc or os.environ.get("APSI_CC") or find_cc()
    if not cc:
        raise SystemExit("apsi build --lib: a C compiler (gcc or clang) is needed to make the shared library")
    cmd = [cc, "-shared", "-O2", shim_c] + objs + ["-o", lib]
    if not windows:
        cmd.insert(1, "-fPIC")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("apsi build --lib: linking failed:\n" + r.stderr[-3000:])
    os.remove(shim_c)
    _python(out_dir, name, made, os.path.basename(lib))
    _fortran(out_dir, name, made)
    return lib, made, left


def _python(out_dir, name, made, libfile):
    lines = [f'"""{name}: the functions of {name}.apsi from Python (ctypes; made by apsi build --lib)"""',
             "import ctypes", "import os", "",
             f"_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), {libfile!r}))",
             f"_lib.{name}_last_error.restype = ctypes.c_int64", "", "",
             "class ApsiError(ArithmeticError):", "    pass", "", f"_WHY = {ERRORS!r}", ""]
    for fn, params, nat in made:
        lines.append(f"_lib.{fn}.argtypes = [{', '.join(PY_TYPES[k] for k in nat['kinds'])}]")
        lines.append(f"_lib.{fn}.restype = {PY_TYPES[nat['ret']]}")
    lines.append("")
    for fn, params, nat in made:
        conv = {"i": "int", "b": "int", "f": "float"}
        args = ", ".join(f"{conv[k]}({p})" for k, p in zip(nat["kinds"], params))
        wrap = "bool(r)" if nat["ret"] == "b" else "r"
        lines += ["", f"def {fn}({', '.join(params)}):", f"    r = _lib.{fn}({args})",
                  f"    if _lib.{name}_last_error():",
                  f"        e = _lib.{name}_last_error()",
                  f"        raise ApsiError(\"{fn}(): \" + _WHY.get(e, \"an error in the Apsi code\") + \" (code %d)\" % e)",
                  f"    return {wrap}"]
    with open(os.path.join(out_dir, f"{name}.py"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _fortran(out_dir, name, made):
    lines = [f"! {name}_mod.f90: the functions of {name}.apsi from Fortran (bind(C); made by apsi build --lib)",
             f"module {name}_mod", "  use iso_c_binding", "  implicit none", "  interface"]
    for fn, params, nat in made:
        ps = [f"x_{p}" for p in params]
        lines.append(f"    function {fn}({', '.join(ps)}) bind(C, name=\"{fn}\")")
        lines.append("      import :: c_int64_t, c_double")
        for k, p in zip(nat["kinds"], ps):
            lines.append(f"      {F_TYPES[k]}, value :: {p}")
        lines.append(f"      {F_TYPES[nat['ret']]} :: {fn}")
        lines.append("    end function")
    lines += [f"    function {name}_last_error() bind(C, name=\"{name}_last_error\")",
              "      import :: c_int64_t", f"      integer(c_int64_t) :: {name}_last_error", "    end function",
              "  end interface", f"end module {name}_mod", ""]
    with open(os.path.join(out_dir, f"{name}_mod.f90"), "w") as fh:
        fh.write("\n".join(lines))


def cmd_build_lib(args):
    lib, made, left = build_lib(args.file, args.output)
    print(f"built {lib}")
    for fn, params, nat in made:
        print(f"  {C_TYPES[nat['ret']]} {fn}({', '.join(C_TYPES[k] + ' ' + p for k, p in zip(nat['kinds'], params))})")
    for fn, why in left:
        print(f"  left out {fn}: {why}")
    d = os.path.dirname(lib)
    print(f"  C/C++: #include \"{os.path.join(d, os.path.basename(d).rsplit('-lib', 1)[0] + '.h')}\"  "
          f"Python: import from {d}  Fortran: use ..._mod ({d})")
    return 0


__all__ = ["build_lib", "cmd_build_lib", "shutil"]
