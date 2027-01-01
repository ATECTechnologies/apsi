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
    if windows or mac:
        raise SystemExit("apsi build --lib: ANX links shared libraries for Linux (ELF) so far")
    from .anx_build import compile_c_file
    shim_o = shim_c[:-2] + ".o"
    compile_c_file(shim_c, shim_o)                   # (ANX C)
    from ..anxld.elf import link, LinkError
    try:                                             # (ANX's linker: a shared library, the C library imported)
        link([shim_o] + objs, lib, shared=True, soname=os.path.basename(lib))
    except LinkError as e:
        raise SystemExit(f"apsi build --lib: linking failed: {e}")
    os.remove(shim_o)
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


# ------------------------------------------------------------------------------------------------ WebAssembly
WASM_LL = {"i": "i64", "b": "i64", "f": "double"}


def build_wasm(path, out_dir=None):
    """`apsi build --wasm FILE`: the file's number functions as a WebAssembly module (NAME.wasm) and an ES module
    that loads it (NAME.js), for browsers, Node.js, Deno and edge workers; the same machine code path as --lib,
    through LLVM's wasm32 target and wasm-ld."""
    import tempfile
    from .cgen import _own_parse
    from .llvm_native import compile_function, program_table, WHY
    from .. import ast as A
    from ..native import engine as _E  # noqa: F401 - loads llvmlite
    import llvmlite.binding as llvm
    ld = shutil.which("wasm-ld") or shutil.which("wasm-ld-18") or shutil.which("rust-lld")
    if not ld:
        raise SystemExit("apsi build --wasm: wasm-ld (LLVM's WebAssembly linker) is needed: apt install lld, "
                         "brew install llvm, or the LLVM installer on Windows")
    src = open(path, encoding="utf-8-sig").read()
    prog = _own_parse(src)
    table = program_table(prog.body)
    name = re.sub(r"\W", "_", os.path.splitext(os.path.basename(path))[0])
    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(path)), f"{name}-wasm")
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="apsi-wasm-")
    old = os.environ.get("APSI_DUMP_IR")
    os.environ["APSI_DUMP_IR"] = work
    made, left = [], []
    try:
        from ..compile_cache import cache_dir
        for st in prog.body:
            if not isinstance(st, A.FnDef) or st.name.startswith("_"):
                continue
            nat = compile_function(st, os.path.join(cache_dir(), "aot", "native-objects"), auto=True, table=table)
            if nat is None or any(k not in C_TYPES for k in nat["kinds"]) or nat["ret"] not in C_TYPES:
                left.append((st.name, WHY.get(st.name) or "its values are not all Int, Float or Bool"))
                continue
            made.append((st.name, [p.name for p in st.params], nat))
    finally:
        if old is None:
            os.environ.pop("APSI_DUMP_IR", None)
        else:
            os.environ["APSI_DUMP_IR"] = old
    if not made:
        raise SystemExit(f"apsi build --wasm: no function of {path} can be exported: "
                         + "; ".join(f"{n}: {w}" for n, w in left))
    llvm.initialize_all_targets()
    llvm.initialize_all_asmprinters()
    tm = llvm.Target.from_triple("wasm32-unknown-unknown").create_target_machine(opt=3)
    objs = []
    for fn, _params, nat in made:
        lls = [f for f in os.listdir(work) if f.endswith(".ll") and nat["sym"][len("apsi_direct_"):] in f]
        if not lls:
            raise SystemExit(f"apsi build --wasm: {fn}: no IR")
        m = llvm.parse_assembly(open(os.path.join(work, lls[0])).read())
        m.triple = "wasm32-unknown-unknown"
        m.data_layout = str(tm.target_data)
        m.verify()
        pto = llvm.create_pipeline_tuning_options(speed_level=3)
        pb = llvm.create_pass_builder(tm, pto)
        pb.getModulePassManager().run(m, pb)
        o = os.path.join(work, fn + ".o")
        with open(o, "wb") as fh:
            fh.write(tm.emit_object(m))
        objs.append(o)
    shim = ['target triple = "wasm32-unknown-unknown"', "@apsi_err = global [8 x i64] zeroinitializer",
            "@apsi_native_stack_floor = global i32 0"]
    err0 = "i64* getelementptr ([8 x i64], [8 x i64]* @apsi_err, i32 0, i32 0)"
    for fn, params, nat in made:
        ps = ", ".join(f"{WASM_LL[k]} %a{i}" for i, k in enumerate(nat["kinds"]))
        args = ", ".join(f"{WASM_LL[k]} %a{i}" for i, k in enumerate(nat["kinds"]))
        rt = WASM_LL[nat["ret"]]
        shim += [f"declare {rt} @{nat['sym']}({', '.join(WASM_LL[k] for k in nat['kinds'])})",
                 f"define {rt} @{fn}({ps}) {{", f"  store i64 0, {err0}",
                 f"  %r = call {rt} @{nat['sym']}({args})", f"  ret {rt} %r", "}"]
    shim += ["define i64 @last_error() {", f"  %v = load i64, {err0}", "  ret i64 %v", "}"]
    m = llvm.parse_assembly("\n".join(shim) + "\n")
    m.data_layout = str(tm.target_data)
    so = os.path.join(work, "shim.o")
    with open(so, "wb") as fh:
        fh.write(tm.emit_object(m))
    wasm = os.path.join(out_dir, name + ".wasm")
    cmd = [ld, "--no-entry", "--strip-all", "-O2"] + [f"--export={fn}" for fn, _p, _n in made] + \
        ["--export=last_error", so] + objs + ["-o", wasm]
    if ld.endswith("rust-lld"):
        cmd[1:1] = ["-flavor", "wasm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    if r.returncode != 0:
        raise SystemExit("apsi build --wasm: linking failed:\n" + r.stderr[-3000:])
    _wasm_js(out_dir, name, made)
    return wasm, made, left


def _wasm_js(out_dir, name, made):
    lines = [f"// {name}.js: the functions of {name}.apsi in WebAssembly (made by apsi build --wasm)",
             f"// import {{ load }} from './{name}.js'; const m = await load(); m.{made[0][0]}(...)",
             f"const WHY = {json_dumps(ERRORS)};",
             "export async function load(source) {",
             f"  if (source === undefined) source = new URL('./{name}.wasm', import.meta.url);",
             "  let bytes;",
             "  if (typeof source === 'string' || source instanceof URL) {",
             "    if (typeof process !== 'undefined' && process.versions && process.versions.node && String(source).startsWith('file:')) {",
             "      const fs = await import('node:fs'); bytes = fs.readFileSync(source);",
             "    } else { bytes = await (await fetch(source)).arrayBuffer(); }",
             "  } else { bytes = source; }",
             "  const { instance } = await WebAssembly.instantiate(bytes, {});",
             "  const e = instance.exports;",
             "  const check = (f) => { const c = Number(e.last_error()); if (c) throw new RangeError(f + '(): ' + (WHY[c] || 'an error in the Apsi code') + ' (code ' + c + ')'); };",
             "  const big = (r) => (r >= -9007199254740991n && r <= 9007199254740991n) ? Number(r) : r;",
             "  return {"]
    for fn, params, nat in made:
        args = ", ".join((f"BigInt({p})" if k in "ib" and k != "b" else
                          f"({p} ? 1n : 0n)" if k == "b" else f"Number({p})") for k, p in zip(nat["kinds"], params))
        conv = {"i": "big(r)", "b": "r !== 0n", "f": "r"}[nat["ret"]]
        lines.append(f"    {fn}: ({', '.join(params)}) => {{ const r = e.{fn}({args}); check('{fn}'); return {conv}; }},")
    lines += ["  };", "}", ""]
    with open(os.path.join(out_dir, name + ".js"), "w") as fh:
        fh.write("\n".join(lines))


def json_dumps(d):
    import json
    return json.dumps({str(k): v for k, v in d.items()})


def cmd_build_wasm(args):
    wasm, made, left = build_wasm(args.file, args.output)
    print(f"built {wasm} ({os.path.getsize(wasm)} bytes) and {os.path.splitext(wasm)[0]}.js")
    for fn, params, nat in made:
        print(f"  {fn}({', '.join(params)})")
    for fn, why in left:
        print(f"  left out {fn}: {why}")
    return 0
