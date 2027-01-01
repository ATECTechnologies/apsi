# ANX: Apsi's own native tool chain

`apsi build --native` and `apsi run` build programs with Apsi's own tools only. No C compiler, no LLVM and no
system linker are needed:

```
Apsi program -> cgen -> C -> ANX C -> IR -> ANX x64 -> object -----------------+
runtime C sources (compiled once per machine, cached) -> ANX C -> ANX x64 -----+-> ANX linker -> executable
```

| Part | Where | What it does |
|---|---|---|
| ANX C | `apsi/anxc` | C11 with GNU extensions: preprocessor, parser, C types and both x86-64 calling conventions (System V, Windows), `_Complex`, `__int128`, vector types, atomics, thread-local variables, VLAs, wide strings. Its own headers (`apsi/anxc/include`) for Linux, macOS and Windows; structure layouts are checked against glibc and the Windows SDK. |
| ANX x64 | `apsi/native/x64.py`, `x64opt.py` | The optimizer (inlining, mem2reg, value numbering, loop-invariant code motion, if-conversion, 64-bit twins of 32-bit loop counters, scaled addressing ...) and the code generator: register allocation (integers, doubles and floats), whole-vector SSE / AVX code for GCC vector types, register-blocked micro-kernels for the matrix and dot products, ELF and COFF objects. |
| Support library | `apsi/anxc/support/anx_support.c` | What a compiler's helper library gives: 128-bit division and conversions, CPU feature checks; on Windows the entry point, printf (ANX's own formatting), thread-local storage, directory listing. Compiled by ANX C. |
| C library | `apsi/aot/rt/libc` | Apsi's own C library. Linux x86-64: over the kernel's system calls only; programs are linked statically unless they load a system library (the GPU driver, cload, gfx, audio, sqlite). Windows x64: `win_crt.c` with the portable files (`math.c`, `string.c`, `stdlib.c`, `time.c`) over kernel32 only, in place of ucrtbase.dll; setjmp / longjmp are `apsi/anxld/winobj.py`'s machine code. |
| ANX linker | `apsi/anxld` | ELF (Linux x86-64): a position-independent executable loaded by the system's loader, with a symbol table for debuggers. PE (Windows x64): imports resolved from the system's DLLs, no other linker. |

## Choosing another tool chain

The default is ANX. Others are chosen by name:

| Setting | Effect |
|---|---|
| `APSI_BACKEND=c` | The C compiler, as before (clang / gcc, Apsi's toolchain on Windows). |
| `APSI_BACKEND=anx` | ANX only: when ANX cannot build a program, the build stops with the reason instead of using a C compiler. |
| (no setting) | ANX; where ANX does not reach yet (another processor, C++ sources a program loads), the C compiler when there is one. |
| `apsi run --python` | The Python host. |

Tuning: `APSI_X64_FMA=1` (fused multiply-add where the processor has it; off by default, because a fused a*b+c rounds once and prints different last digits than the interpreter), `APSI_X64_PICK=0` (one code shape per
function: faster builds), `APSI_X64_TRACE=1` (each function's name as it is compiled).

## Status

| Platform | Status |
|---|---|
| Linux x86-64 | ANX end to end: the runtime and programs compile and link with ANX. |
| Windows x64 | ANX end to end with Apsi's own C library (no ucrtbase.dll: a program imports kernel32, ws2_32, bcrypt and other system DLLs only). Built on Linux and run under Wine 9.0 there (`tests/test_windows_wine.py`: the 59 programs of `tests/native_aot` with an `.expected` output, and `tests/native_win/crt_check.apsi` against the Linux build); not yet run on Windows itself with this library. |
| macOS | Not yet: a Mach-O linker is next. Builds use the C compiler there. |
| ARM64 | ANX's AArch64 back end compiles Apsi's machine-code functions; whole C programs are not yet compiled by it. |

Builds take longer than with a C compiler written in C: ANX runs in Python. The runtime is compiled once per machine
and kept; large programs are split into parts compiled side by side, each part kept by its text.

ANX needs nothing but Python 3.11 or newer: no NumPy, no llvmlite, no C compiler. NumPy is used by the Python host
only (`apsi run --python`, tensors in the REPL).

Code is made for the processor it is built on, as a C compiler's `-march=native` (AVX when the processor has it);
`APSI_PORTABLE=1` makes code for every x86-64.

## Speed

Measured on the build machine (Linux, 2 cores, AVX2 and FMA3): one Apsi program built twice, with ANX and with gcc
-O3 -march=native (`APSI_BACKEND=c`), run alternately three times each.

| Operation | ANX | gcc -O3 -march=native |
|---|---|---|
| 512 x 512 float64 matrix product, 10 times | 59.7 – 69.2 ms | 48.6 – 51.7 ms |
| 512 x 512 float32 matrix product, 10 times | 25.1 – 30.8 ms | 22.9 – 24.9 ms |
| 2048 x 2048 float64 matrix times vector, 50 times | 49.3 – 62.3 ms | 44.6 – 50.6 ms |
| a scalar loop of 20 million steps | 63.9 – 65.7 ms | 67.6 – 80.7 ms |

Loops of plain C are slower than gcc -O3 where gcc vectorizes the loop itself: ANX vectorizes GCC's vector types and
the runtime's kernels, not ordinary C loops yet.

## What is missing, in order

1. **ANX written in Apsi.** ANX runs in Python today, so the installers carry a private Python. Porting ANX C, the
   optimizer, ANX x64 and the linkers to Apsi (as the front-end already is, `apsi/selfhost/`) and compiling them with
   themselves removes Python from Apsi entirely, and makes builds many times faster.
2. **macOS.** A Mach-O linker (x86-64 and ARM64, with the ad-hoc code signature ARM64 needs) and ANX C's Darwin
   target. Until then macOS builds use the C compiler.
3. **ARM64 programs.** ANX's AArch64 back end compiles Apsi's machine-code functions; whole C programs (the runtime)
   are next, with ELF and Mach-O linking for ARM64.
4. **Loops of plain C.** Vectorizing ordinary loops (not only GCC vector types and the runtime's kernels), unrolling,
   and keeping vector values in registers between statements.
5. **Windows on real hardware.** The PE path is built and checked on Linux; it needs runs on Windows, and unwind
   tables (`.pdata`) for debuggers and crash reports.
6. **Build speed.** The optimizer's passes on large functions (compiling the runtime takes minutes, once per
   machine).
