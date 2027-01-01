"""C source files next to an Apsi program, compiled by ANX (Apsi's own C compiler).

`cload("vecmath.c")` in `apsi run` compiles the file once and loads it into the process; `apsi build --native`
compiles the same files into the program itself. C++ and Fortran are converted to Apsi (apsi convert)."""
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
