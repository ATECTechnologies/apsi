"""C and C++ source files next to an Apsi program: compiled with Apsi's own toolchain.

`cload("vecmath.c")` in `apsi run` builds the file into a shared library once (cached by the hash of the source
and the compiler) and loads it; `apsi build --native` compiles the same files into the program itself."""
import hashlib
import os
import re
import shutil
import subprocess
import sys

C_SUFFIXES = (".c",)
CXX_SUFFIXES = (".cc", ".cpp", ".cxx", ".c++")
FORTRAN_SUFFIXES = (".f90", ".f95", ".f03", ".f08", ".f", ".for")   # (cload in apsi run: a Fortran compiler)
SOURCE_SUFFIXES = C_SUFFIXES + CXX_SUFFIXES


def is_source(path):
    return str(path).lower().endswith(SOURCE_SUFFIXES)


def cxx_of(cc):
    """The C++ driver next to a C compiler (clang -> clang++, gcc -> g++)."""
    d, name = os.path.split(cc)
    for a, b in (("clang", "clang++"), ("gcc", "g++"), ("cc", "c++")):
        if os.path.splitext(name)[0].endswith(a):
            cand = os.path.join(d, name.replace(a, b, 1)) if d else name.replace(a, b, 1)
            if os.path.isfile(cand) or shutil.which(cand):
                return cand
    return cc


_CXX_INC = {}


def cxx_include_flags(cc):
    """Where the C++ library's headers are in a Windows toolchain folder (libc++'s c++/v1), as -isystem flags: some
    llvm-mingw layouts keep them where clang does not look by itself ('cmath' file not found)."""
    if os.name != "nt" or "clang" not in os.path.basename(cc).lower():
        return []
    root = os.path.dirname(os.path.dirname(os.path.abspath(shutil.which(cc) or cc)))
    if root not in _CXX_INC:
        found = []
        for sub in ("include", "generic-w64-mingw32/include", "x86_64-w64-mingw32/include"):
            d = os.path.join(root, *sub.split("/"), "c++", "v1")
            if os.path.isfile(os.path.join(d, "cmath")):
                found = ["-isystem", d]
                break
        if not found:
            for dp, dn, fn in os.walk(root):
                if dp.replace("\\", "/").endswith("c++/v1") and "cmath" in fn:
                    found = ["-isystem", dp]
                    break
        _CXX_INC[root] = found
    return _CXX_INC[root]


def lib_suffix():
    return ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")


def compile_shared(src, cache_dir=None):
    """Build one C/C++ source file into a shared library (cached); returns the library's path."""
    from .toolchain import find
    src = os.path.abspath(src)
    if not os.path.isfile(src):
        raise FileNotFoundError(src)
    if src.lower().endswith(FORTRAN_SUFFIXES):              # Fortran: the procedures with bind(C) names
        fc = shutil.which("gfortran") or shutil.which("flang-new") or shutil.which("flang") or shutil.which("ifx")
        if not fc:
            raise RuntimeError("cload of a Fortran file needs a Fortran compiler (gfortran, flang or ifx); or "
                               "apsi convert it into Apsi")
        with open(src, "rb") as fh:
            key = hashlib.sha256(fh.read() + fc.encode() + b"v1").hexdigest()[:24]
        cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".apsi", "cache", "c")
        os.makedirs(cache_dir, exist_ok=True)
        out = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(src))[0]}-{key}{lib_suffix()}")
        if os.path.isfile(out):
            return out
        cmd = [fc, "-O3", "-shared", src, "-o", out + ".part"] + ([] if os.name == "nt" else ["-fPIC"])
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"compiling {os.path.basename(src)} failed:\n{r.stderr[-3000:]}")
        os.replace(out + ".part", out)
        return out
    cc = find()
    cxx = src.lower().endswith(CXX_SUFFIXES)
    tool = cxx_of(cc) if cxx else cc
    with open(src, "rb") as fh:
        key = hashlib.sha256(fh.read() + tool.encode() + b"v1").hexdigest()[:24]
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".apsi", "cache", "c")
    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, f"{os.path.splitext(os.path.basename(src))[0]}-{key}{lib_suffix()}")
    if os.path.isfile(out):
        return out
    cmd = [tool, "-O3", "-shared", "-I", os.path.dirname(src), src, "-o", out + ".part"]
    if cxx:
        cmd[1:1] = cxx_include_flags(tool)
    if os.name != "nt":
        cmd[1:1] = ["-fPIC"]
    else:
        from .toolchain import link_flags
        cmd[1:1] = link_flags(tool)
        cmd += ["-static-libgcc"] + (["-static-libstdc++"] if cxx else []) if "clang" not in os.path.basename(tool).lower() else ["-static"]
    cmd[1:1] = ["-std=c++17"] if cxx else ["-std=gnu11"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"compiling {os.path.basename(src)} failed:\n{r.stderr[-3000:]}")
    os.replace(out + ".part", out)
    return out


_C_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_C_FUNC = re.compile(r"^(?!\s)(?!static\b)(?!typedef\b)(?!#)[A-Za-z_][\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{",
                     re.M)


def c_functions(path):
    """The functions a C file (or the extern "C" functions of a C++ file) defines for other files: the names
    cload() can find in a program they are built into. Read from the text: non-static definitions at the left
    margin."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = _C_COMMENT.sub(" ", fh.read())
    except OSError:
        return []
    if path.lower().endswith((".cc", ".cpp", ".cxx", ".c++")):
        text = "\n".join(m.group(1) for m in re.finditer(r'extern\s+"C"\s*\{(.*?)\n\}', text, re.S)) + "\n" + \
            "\n".join(m.group(1) for m in re.finditer(r'extern\s+"C"\s+([^{;]*\{)', text))
    out = []
    for m in _C_FUNC.finditer(text):
        name = m.group(1)
        if name not in out and name not in ("if", "for", "while", "switch", "return", "main", "sizeof"):
            out.append(name)
    return out


def with_symbol_table(c, sources):
    """The program's C with a table of the functions of the C sources built into it, so cload() finds them by
    name on every system (Windows does not look up a program's own functions unless they are exported)."""
    # the call cgen writes for cload("x.c"): (a_need(A_PERM_FFI, "cload(\"x.c\")"), a_cload(NULL)). Only that
    # call is changed, never the same text inside a string constant (the self-hosted compiler's own source has it)
    call = re.compile(r'(\(a_need\(A_PERM_FFI, "(?:[^"\\]|\\.)*"\), )a_cload\(NULL\)\)')
    if not call.search(c):
        return c
    names = []
    for src in sources:
        if isinstance(src, str) and is_source(src):
            names += [n for n in c_functions(src) if n not in names]
    decl = "".join(f"extern void {n}(void);\n" for n in names)
    rows = "".join(f'    {{"{n}", (void *){n}}},\n' for n in names)
    table = f"\n/* the C functions built into this program, for cload() */\n{decl}" \
            f"static const ACSym apsi_csyms[] = {{\n{rows}    {{0, 0}}\n}};\n"
    c = call.sub(lambda m: m.group(1) + "a_cload_table(apsi_csyms))", c)
    at = c.index('#include "apsi_rt.h"\n') + len('#include "apsi_rt.h"\n')      # before any code uses it
    return c[:at] + table + c[at:]
