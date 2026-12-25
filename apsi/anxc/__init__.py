"""ANX C: Apsi's own C compiler. C source -> IR (apsi/anxc/gen.py) -> machine code by ANX. No other C compiler:
the headers of the C library come from apsi/anxc/include (declarations only; the library itself is the system's).

    module = compile_file("program.c", target=Target("linux", "x86_64"), include_dirs=[...])
"""
import os

from .ctype import Target
from .lex import CError, Preprocessor
from .parse import Parser
from .gen import Gen

INCLUDE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "include")


def predefined(tgt):
    d = {"__ANXC__": 1, "__STDC__": 1, "__STDC_VERSION__": "201112L", "__x86_64__": 1 if tgt.arch == "x86_64" else None,
         "__aarch64__": 1 if tgt.arch == "aarch64" else None, "__LP64__": None if tgt.win else 1,
         "_WIN32": 1 if tgt.win else None, "_WIN64": 1 if tgt.win else None,
         "__linux__": 1 if tgt.os == "linux" else None, "__APPLE__": 1 if tgt.os == "macos" else None,
         "__MACH__": 1 if tgt.os == "macos" else None, "__unix__": 1 if tgt.os == "linux" else None,
         "__CHAR_BIT__": 8, "__SIZEOF_POINTER__": 8, "__SIZEOF_LONG__": tgt.long_size, "__SIZEOF_SIZE_T__": 8,
         "__SIZEOF_INT__": 4, "__SIZEOF_LONG_LONG__": 8, "__SIZEOF_SHORT__": 2, "__SIZEOF_FLOAT__": 4,
         "__SIZEOF_DOUBLE__": 8, "__SIZEOF_PTRDIFF_T__": 8, "__SIZEOF_WCHAR_T__": 2 if tgt.win else 4,
         "__BYTE_ORDER__": 1234, "__ORDER_LITTLE_ENDIAN__": 1234, "__ORDER_BIG_ENDIAN__": 4321,
         "__clang__": 1 if tgt.win else None, "__ATOMIC_RELAXED": 0, "__ATOMIC_CONSUME": 1, "__ATOMIC_ACQUIRE": 2,
         "__ATOMIC_RELEASE": 3, "__ATOMIC_ACQ_REL": 4, "__ATOMIC_SEQ_CST": 5, "__SIZEOF_INT128__": 16,
         "__GCC_ATOMIC_INT_LOCK_FREE": 2, "__stdcall": "", "__cdecl": "", "__fastcall": "", "__unaligned": "",
         "__forceinline": "inline", "_MSC_EXTENSIONS": None}
    return {k: v for k, v in d.items() if v is not None}  # ("": defined, empty)


def compile_file(path, target=None, include_dirs=(), defines=None):
    tgt = target or Target()
    d = predefined(tgt)
    d.update(defines or {})
    # (APSI_ANX_INCLUDE: ANX's headers somewhere else - the native toolchain carries them next to itself)
    pp = Preprocessor([os.environ.get("APSI_ANX_INCLUDE") or INCLUDE] + list(include_dirs), d)
    toks = pp.run(path)
    p = Parser(toks, tgt)
    objs = p.program()
    if getattr(p, "implicit", None):                          # undeclared functions (int f()): a missing header
        import sys
        print(f"anxc: {path}: undeclared functions: {' '.join(p.implicit)}", file=sys.stderr)
    m = Gen(tgt).program(objs)
    if "avx" in pp.flags or "avx1" in pp.flags:               # (ANX x64: AVX code for this module; with FMA but
        m.anx_avx = True                                      # for avx1)
        m.anx_fma = "avx" in pp.flags
    return m
