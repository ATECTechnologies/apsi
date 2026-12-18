"""ANX's Mach-O linker (apsi/anxld/macho.py): a C program and an Apsi program built for x86-64 macOS. On a Mac
they run; on x86-64 Linux tests/macho_run.py loads them as dyld would (segments, rebases, binds, LC_MAIN)."""
import hashlib
import os
import platform
import struct
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
X64 = platform.machine().lower() in ("x86_64", "amd64")
ON_MAC = sys.platform == "darwin"
def _rosetta():
    from apsi.aot.anx_build import rosetta
    return rosetta()


HERE_RUNS = (ON_MAC and (X64 or _rosetta())) or \
    (sys.platform.startswith("linux") and X64)

C_PROG = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
static __thread int tcount = 7;
int table[3] = {1, 2, 3};
int *tp = &table[1];
const char *names[] = {"a", "bb"};
int main(int argc, char **argv) {
    tcount++;
    char *p = malloc(16); strcpy(p, "heap");
    printf("mac %d %d %s %.2f %s %d\n", tcount, *tp, names[1], 0.125, p, argc);
    free(p);
    return 3;
}
"""


def _build_c(tmp_path):
    from apsi.aot import anx_build as AB
    from apsi.anxld import macho
    old = AB.TARGET
    AB.set_target("macos")
    try:
        src = tmp_path / "p.c"
        src.write_text(C_PROG, encoding="utf-8")
        AB.compile_c_file(str(src), str(tmp_path / "p.o"))
        AB.compile_c_file(AB.SUPPORT, str(tmp_path / "s.o"), quick=True)
    finally:
        AB.set_target(old)
    out = str(tmp_path / "p")
    macho.link([str(tmp_path / "p.o"), str(tmp_path / "s.o")], out)
    return out


def _run(exe):
    if ON_MAC:
        r = subprocess.run([exe], capture_output=True, text=True)
    else:
        r = subprocess.run([sys.executable, os.path.join(HERE, "macho_run.py"), exe], capture_output=True, text=True)
    return r.returncode, r.stdout


def test_headers_and_signature(tmp_path):
    exe = _build_c(tmp_path)
    data = open(exe, "rb").read()
    magic, cpu, _, ftype, ncmds, size, flags, _ = struct.unpack_from("<IiiIIIII", data, 0)
    assert (magic, cpu, ftype) == (0xFEEDFACF, 0x01000007, 2) and flags & 0x200000      # x86-64, executable, PIE
    o, cmds = 32, {}
    for _ in range(ncmds):
        cmd, cs = struct.unpack_from("<II", data, o)
        assert cs % 8 == 0 and cs > 0
        cmds[cmd] = o
        o += cs
    assert o == 32 + size
    for need in (0x19, 0x2, 0xB, 0xC, 0xE, 0x1B, 0x1D, 0x32, 0x80000022, 0x80000028):
        assert need in cmds, hex(need)
    off, sz = struct.unpack_from("<II", data, cmds[0x1D] + 8)
    assert off + sz == len(data)
    magic, length, count = struct.unpack_from(">III", data, off)
    assert magic == 0xFADE0CC0 and count == 1
    cd = off + struct.unpack_from(">II", data, off + 12)[1]
    (cmagic, clen, ver, cflags, hoff, ioff, nspecial, ncode, limit, hsize, htype, _, pshift) = \
        struct.unpack_from(">IIIIIIIIIBBBB", data, cd)
    assert cmagic == 0xFADE0C02 and limit == off and hsize == 32 and htype == 2 and pshift == 12
    assert cflags & 0x2                                                        # ad hoc
    for k in range(ncode):                                                     # every page's SHA-256
        page = data[k * 4096:min((k + 1) * 4096, limit)]
        assert data[cd + hoff + 32 * k:cd + hoff + 32 * (k + 1)] == hashlib.sha256(page).digest()


@pytest.mark.skipif(not HERE_RUNS, reason="needs an x86-64 Mac (or Rosetta 2), or x86-64 Linux")
def test_c_program_runs(tmp_path):
    rc, out = _run(_build_c(tmp_path))
    assert (rc, out) == (3, "mac 8 2 bb 0.12 heap 1\n")


@pytest.mark.skipif(not HERE_RUNS, reason="needs an x86-64 Mac (or Rosetta 2), or x86-64 Linux")
def test_apsi_program_runs(tmp_path):
    prog = tmp_path / "h.apsi"
    prog.write_text('fn fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n'
                    'print("anx", fib(20), [1, 2, 3], 0.125)\n'
                    'print(tensor([[1.0, 2.0], [3.0, 4.0]]) @ tensor([[1.0], [1.0]]))\n', encoding="utf-8")
    from apsi.aot.build import build
    from apsi.aot import anx_build as AB
    old = AB.TARGET
    try:
        exe = build(str(prog), str(tmp_path / "h"), target=None if ON_MAC else "x86_64-apple-darwin")
    finally:
        AB.set_target(old)
    rc, out = _run(exe)
    assert rc == 0
    assert out == "anx 6765 [1, 2, 3] 0.125\n[[3.],\n [7.]]\n"
