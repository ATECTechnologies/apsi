# Changelog

## 3.12.2 — faster ANX, Windows 11 and current Linux, safer servers (in progress, December 2026)

### Supported systems
- Windows 11 or later (x64); Windows 10 is no longer supported (the installer refuses it with a message).
- Linux: Ubuntu 26.04 LTS and later, Debian 13 and later, current Fedora and Arch; macOS as before.
- The Windows installer no longer brings a C toolchain (llvm-mingw): ANX builds every native program. A C
  compiler of your own is used only when asked for (`APSI_BACKEND=c`).

### Toward an Apsi without Python
- **NPTX**: Apsi's NVIDIA back end and everything named after it is now NPTX (NVIDIA's PTX assembly): ANX NPTX
  (apsi/native/nptx.py), the card simulator (nptxsim.py), `kernel.nptx(...)`, tools/build_nptx.py, the shipped
  kernels (apsi/nptx/*.nptx.gz: the same text as before apart from the header line), rt/kernels_nptx.h.
- **No garbage collector**: native programs now free memory by reference counts (apsi_rt.c "How values live",
  docs/NATIVE.md). A stored reference counts (list and dict items, attributes, cells, defaults, iterators, tensor
  nodes); frames, globals and temporaries do not, and the objects whose count is 0 are freed at safe points every
  4 MB allocated. There is no tracing collector left in the runtime. A cycle of objects that only reference each
  other is not freed (documented). APSI_MEM_VERIFY=1 checks every count against the references really held and
  names the kind of holder of a count that is too low; APSI_MEM_STATS=1 prints the passes. Measured on one test
  program: 0.10 s and 26 MB peak, against 0.16 s and 190 MB with the collector.
- `apsi_native bundle FILE --format deb|tar|zip|app|sh` and `apsi_native iso FOLDER` (apsi/selfhost/pack.apsi):
  the installable files and disc images of `apsi bundle` / `apsi iso` with no Python. Checked against the Python
  tool on one program: the ISO image is the same bytes; the .deb, .tar.gz and .zip hold the same entries and bytes
  once unpacked. New format `sh` (also in `apsi bundle`): one script carrying the program. `--format app` in
  apsi_native needs a macOS program given with `--exe`.
- `apsi_native bundle --format setup`: an installer program (Windows `NAME-VERSION-setup.exe`, checked under Wine,
  or Linux), and `--format dmg` (Name.app in a UDTO disc image, not yet tried on a Mac). bytes / bytearray get
  `rfind` and `rindex` (zipfile's reader needed them).
- Apsi's C library: exp, exp2, expm1, log, log2, log10, log1p, pow, sin, cos, tan, atan, atan2, asin, acos, sinh,
  cosh, tanh and erf try a fast way first (Ziv's: tables made at the first call by the double-double functions, a
  short series and an error bound; the double-double way decides when the bound leaves the rounding in doubt), so
  each gives the same correctly rounded bits as before: checked on 300,000 random arguments per function, and by
  tests/test_libc_math.py. The two versions run in turn on the test machine: tanh 1,345 -> 185 ns, sin 1,282 ->
  109, pow 2,557 -> 77, log1p 1,334 -> 43, expm1 1,236 -> 48, atan 1,777 -> 74, erf 4,927 -> 186, exp2 1,159 -> 40,
  atan2 2,245 -> 178, log10 1,416 -> 161; exp and log, the double-double way and the fast way in one program:
  1,250 -> 17 ns and 1,300 -> 31 ns.
  tests/native_aot/llm_chat.apsi natively, the two builds run in turn: 162 s before, 10.1 s after (the same output).
- Native programs: `tarfile` and `zipfile` (writing and reading), `gzip.GzipFile(fileobj=...)`, `time.gmtime`,
  `time.strftime`, `time.timegm` (UTC, the calendar computed in Apsi: the same results as CPython on the test).
- `apsi_native --jobs N` (APSI_NATIVE_JOBS): how many C files compile at once.
- `apsi_native build --target macos`: x86-64 Mach-O programs (ANX's Mach-O linker, converted) with no Python.
  Built here; not run on a Mac yet.
- ANX x64: `x % c` and `x // c` of a value that is never negative (a square, a counter from 0) skip Python's sign
  correction; a multiply by 2^k +- 1 is a shift and an add. tri(200000000) on the idle 2-core test machine, the builds
  before and after run in turn: 0.169 s before, 0.081 s after (both cores; 0.160 s on one core).
- Compiling C with apsi_native (the object is the same bytes as the Python ANX makes): a small program's C
  (apsi_rt.h and 117 lines) takes 3.77 billion instructions instead of 4.38 (valgrind, counted, the same on any
  load): static functions of the headers are parsed only if something names them; the regular-expression cache
  finds a pattern by its hash in one probe; the names C code looks up are interned in a table that grows (past
  1,500 names each lookup made a new string); an import inside a function interns its names once; a call of a
  built-in with a list no longer goes through the quantity checks unless the list holds quantities; small
  tuples keep their items inside them (one allocation); `frozenset()` is one object, as in Python; re's Pattern
  remembers the length of the last text; a slice of bytes with step 1 is one copy (it went byte by byte: 18% of
  a whole `apsi_native build`, in the linker reading objects). A whole `apsi_native build` of that program:
  6.11 billion instructions instead of 7.86. APSI_MEM_STATS=1 also prints the objects freed by kind.
- `apsi_native run` of a program built before: 0.032 s instead of 0.09 s (the two versions run in turn, same
  machine and load): the cache's digests.json keeps each file's SHA-256 with its size and modification time, so
  the 26 MB tool and the runtime's sources are not hashed at every run. os.path.getmtime / os.stat in native
  programs now has the fraction of a second (as Python). memcpy / memset of Apsi's C library copy four words a
  step (memmove keeps a forward copy for overlapping bytes); the class a name such as `int` stands for is
  looked up once (type(x) asked for it by name at every call); `==` of two strings is tested first.
- The runtime for converted code: a method call remembers which class above holds the method (until some class's
  attributes change); `Class.name` is found without the string path; two objects of a class with no `__eq__`
  differ at once; the complex-number check of a built-in call is skipped unless it can apply; the freeing pass
  releases an object's values with the count inline; re's Match has lastindex / lastgroup as fields. One
  `apsi_native build` (valgrind, instructions): 6.56 billion before, 6.13 after; then a new object of a pool size
  is cleared by stores of a known count and a small tuple copies its items in a loop (no calls): 6.05.
- `for x in LIST` / comprehensions over a list or a tuple walk it by index (a_iter_seq / a_next_seq): no
  iterator object. One `apsi_native build`: 429,475 iterators freed before, 125,523 after; 6.72 billion
  instructions before, 6.56 after (valgrind). Items appended during the loop are still reached, as in Python.
- **Machine code in `apsi_native`, no Python**: `apsi_plan` (tools/native_anx.py --only plan) is the planner of
  `apsi build --native` (the new apsi/aot/plan_gen.py, which cgen.py and selfhost.py now use too) with the native
  compiler and ANX x64, converted to Apsi over small stand-ins (apsi/aot/native_plan/stubs: no ctypes, NumPy or
  parse cache). `apsi_native build` / `run` run it next to themselves: `@native` and typed functions and `parallel
  for` loops become machine code. Measured on the 165 programs of tests/native_aot and examples: 160 give the same
  plan as the Python planner, and all 149 objects they make are the same bytes; the other 5 are the @gpu / @kernel
  programs (their PTX and SPIR-V are not in apsi_plan yet: ordinary compiled code) and 2 that both reject. A typed
  loop (tri(200000000)): 0.19 s with apsi_native, 0.19 s with apsi build --native, 0.92 s without machine code.
- `apsi_native lsp` across a project (apsi/selfhost/lsp_index.apsi): every name with its scope (functions, classes
  and structs with their members, parameters, let / var, loop and comprehension names, imports); go to definition
  and type definition in this file, a used module, an imported file and the standard library (`x.name` through the
  module, the class a value holds, `self`), hover with the header (types, units), docstring and place, references,
  highlight and rename in every file of the project, completion after `x.`, signature help, document symbols with
  members, workspace symbols. tests/test_apsi_native.py test_lsp_project: passed.
- Native programs (converted Python): `type(name, bases, dict)` makes a class; `class C(tuple)` (items through
  `tuple.__new__`, compared and hashed as the tuple); `fractions.Fraction` (lib/_py/fractions.apsi);
  `copy.deepcopy` / `copy.copy` copy objects of the program's classes (they returned the object itself);
  `subprocess.Popen`; abs() / round() / int() use `__abs__` / `__round__` / `__int__`; `"%x" % n`, `format(n, "x")`
  and the octal / binary forms are exact for Ints past 64 bits (and `"%d" % n` no longer fails).
- `apsi_native debug FILE`: a debugger with no Python. The self-hosted front end writes, for this build only, a
  hook after each statement's place and the names of every function's slots and of the globals (the ordinary C
  is unchanged: test_selfhost's comparison holds); the runtime's prompt (apsi_rt.c a_dbg_stop) steps (s, n, o),
  stops at breakpoints ([FILE:]LINE), prints a variable, the locals, the globals, the frames and the source around.
  The standard library is stepped over. tests/test_apsi_native.py drives a session (breakpoint in a function,
  stepping, variables, frames): 1 passed (484 s with the runtime built once).
- `apsi_native lsp`: the language server with no Python (diagnostics from the self-hosted parser and checker,
  formatting, document symbols, hover and go-to-definition of the file's own definitions, completion of keywords,
  built-ins and the file's names). Native programs get `sys.stdin.buffer.read(n)` / `readline()` (`__stdin_read`),
  and `sys.stdout.flush()` now flushes.
- Fix: apsi_native kept a runtime built from older sources when only a file the runtime includes changed
  (apsi_lib.c, apsi_tls.c ...): its key now covers every .c and .h of the runtime and the C library.
- **Windows programs without ucrtbase.dll**: Apsi's own C library for Windows (apsi/aot/rt/libc/win_crt.c, with
  math.c, string.c, stdlib.c and time.c compiled for Windows too; setjmp / longjmp as machine code in
  apsi/anxld/winobj.py) gives the 127 C functions Windows programs imported from ucrtbase.dll, over kernel32
  only: the start (the command line and the environment in UTF-8), exit and atexit, errno, the heap, FILE streams
  with UCRT's text mode, scanf, stat / mkdir / rmdir / access / chmod, getenv / _putenv_s, the 64-bit time
  functions. ucrtbase.dll is no longer among the DLLs a program may import. Measured here under Wine 9.0 (not on
  Windows itself): tests/test_windows_wine.py, the 59 programs of tests/native_aot with an .expected output each
  print it exactly, and tests/native_win/crt_check.apsi prints byte for byte what the Linux build prints.
- Fix: machine-code functions that call themselves ran past a generator's stack on Windows (the recursion limit
  they check was the main thread's): a generator now gives them its own limit (seen under Wine with
  deep_recursion.apsi's generator case, which now reports RecursionError as the ordinary code does).
- Windows' headers (anxc/include/windows.h): GetTickCount, ExitProcess, OpenProcess and GetFileSizeEx were used by
  the runtime without a declaration, so the Windows runtime did not compile.
- `apsi_native test FILE ...` (the files' test blocks, reported as `apsi test` reports them) and `apsi_native fmt
  [--check]` (apsi/fmt_text.py, the formatter's text part, converted to Apsi; the self-hosted parser checks that
  the tree stays the same). tests/test_apsi_native.py with both: 1 passed (523 s, the runtime built once inside).
  Rerun after these changes: test_native_aot 134 passed, 2 failed (C++), 2 skipped; test_matrix_extra's
  own-runtime half 17,673 of 17,673; test_windows_wine 60 of 60.
- `apsi_native` (tools/native_anx.py --only native) now does `run`, `build`, `check`, `eval`, `repl` and
  `version` with no Python anywhere, and is itself linked statically with Apsi's own C library. `run` keeps the
  built program while the program and every module it uses stay the same (a manifest of their SHA-256).
  tests/test_apsi_native.py runs each command with no Python on the PATH and the Python bridge pointed at
  nothing: 1 passed (7.6 s with the runtime already built; building the runtime once took about 8 minutes on the
  2-core test machine). Not there yet: the debugger, `test`, `fmt`, the LSP; `@native` and `parallel for` run as
  ordinary compiled code; the REPL runs the definitions before each entry again.
- Fix: Linux programs were never linked statically with Apsi's own C library: the words "gpu" and "cuda" that
  chose the system's C library are in the prelude of every program. Now the program's own code decides (it names
  the GPU, or uses cload, gfx, audio, sqlite or db); a plain program is "statically linked" (`file`) and needs no
  library of anyone else's. Both front ends mark it the same way (test_selfhost 10 of 10); with the change
  test_native_aot gave 134 passed, 2 failed (the two C++ tests: ANX has no C++ compiler), 2 skipped, and
  test_matrix_extra's own-runtime half 17,673 of 17,673.
- `os.spawnv(os.P_WAIT, ...)` in native programs (the program on this one's terminal; `__rt_exec`).
- Apsi's own TLS speaks TLS 1.2 too (client and server): ECDHE (X25519, P-256, P-384) with RSA or ECDSA
  (PKCS#1 v1.5, PSS), AES-128/256-GCM and ChaCha20-Poly1305, extended master secret, the TLS 1.3 downgrade
  sentinel both ways; no RSA key transport, no CBC, no renegotiation. `APSI_TLS_MIN=1.3` refuses 1.2. Measured
  here: test_tls 6 of 6 (its client against `openssl s_server -tls1_2` in 10 setups, its server against Python's
  ssl limited to TLS 1.2 with EC, RSA and P-384 keys and two more ciphers), and the native HTTPS server answers
  `openssl s_client -tls1_2`. Not tested: a server without extended master secret (OpenSSL 3.0's s_server has no
  switch for it).
- zlib: the unused code for the system's zlib is gone from apsi_zlib.c (Apsi's own deflate and inflate only).
- ANX's C compiler converted to Apsi and built natively again (tools/native_anx.py): Apsi's own IR held
  attributes in a subclass of `set`, which the converter cannot make; it is a plain class now. Measured here:
  test_anxld_native 2 of 2 (the native linker and the native C compiler give byte-identical output).
- Fix: the garbage collector freed a young object that a write barrier had put on the incremental marking's
  stack (written into another young object while the old objects were being marked, then dead): the marking
  then read freed memory. Built programs that allocate a lot crashed in `a_shade` (the self-hosted front-end on
  11 of 448 programs, among them itself). Dead young objects now leave that stack before they are freed.
- Fix: since Apsi's own IR replaced llvmlite, `parallel for` loops and `@native` functions with array arguments
  were silently not compiled to machine code (a struct argument passed whole where the function takes its
  fields): they ran as ordinary compiled code. Both now call through `call_spec`, as the rest already did.
- ANX x64's cache of single compiled functions is off by default (`APSI_X64_FNCACHE=1` turns it on): its key
  missed dependencies three times (struct layouts, string contents, and a third not found: test_x64 seed 7 and
  the native model-file tests got another program's code from it). Program parts and whole programs stay cached
  by their full text. Measured here: test_x64 and test_model_files_native 18 of 18 pass with it off.
- Fix: built programs that draw (gfx), play sound or open SQLite were linked as static programs, where nothing
  can be loaded from the system ("Vulkan: no loader"): the link now looks for those modules too.
- Fix: `apsi build` of a `match` with a dotted pattern (`case Color.RED`) failed (`'set' object is not callable`):
  an attribute of the C generator hid its method of the same name.
- ANX x64's cache of compiled functions: the key now holds the initial contents of every global a function uses,
  constant or not, and every global its text names (a string literal's address is a constant expression, not an
  operand of its own). A C string literal is such a global: two programs with the same function text and other
  strings shared one cached machine code, so `open()` of a built program could look up another name than "File"
  and recurse (found by test_error_parity; the same cause explains earlier failures that went away when caches
  were cleared).
- Sound out on Linux through the kernel's own PCM interface first (`/dev/snd/pcmC<card>D<device>p`, ioctls, no
  library; `APSI_AUDIO_DEVICE=hw:C,D`); the system's libasound only when a sound server holds the device
  (PipeWire, PulseAudio) or `APSI_AUDIO_LIBASOUND` is set. Not tested here: this machine has no sound device.
- Apsi's own TLS 1.3 (`aot/rt/apsi_tls.c`, `apsi_tls_crypto.c`) replaces OpenSSL in native programs, client and server:
  AES-128/256-GCM and ChaCha20-Poly1305, x25519 and P-256 key exchange (HelloRetryRequest), ECDSA P-256 / P-384
  and RSA-PSS signatures, X.509 chains against the system's trust store (PEM bundles; the Windows root store
  through crypt32), host names, dates. Nothing is loaded from the system any more for TLS. Checked here: known
  answers (FIPS / RFC vectors, hashlib), the client against OpenSSL's s_server in 6 configurations, Python's ssl
  against the server with RSA, P-256 and P-384 keys, the native HTTPS / wss:// server test, and pypi.org through
  the workspace's TLS proxy. TLS 1.2 is not spoken (a server without 1.3 gets a clear error). Not measured: speed.
- ANX x64's cache of compiled functions now keys on the bodies of the named structs and the types of the globals a
  function uses (a struct that changed while a function's text did not gave stale code).
- The GPU's PTX without LLVM: ANX PTX (`apsi/native/ptx.py`) compiles Apsi's IR to PTX for the training kernels
  (`gpu_train_kernels.py`), the hub's kernels (`hub_gpu.py`), `@gpu` functions (`native/gpu.py`, with
  `gpu_math.c` compiled by ANX C and inlined) and the tensor kernels of built programs (`rt/kernels.c`, by ANX C;
  `aot/gen_kernels.py`). llvmlite and clang are gone from every GPU path; `gen_gpu_math.py` and `gpu_math_ll.py`
  are removed. The shipped PTX (`apsi/ptx/`) is rebuilt by ANX PTX and keyed by the kernels and the back end.
- A PTX interpreter (`apsi/native/ptxsim.py`: warps meet at shfl / mma / ldmatrix, blocks at bar.sync; bf16
  m16n8k16 products, cp.async) checks the card's code where there is no card. Measured here against the LLVM
  PTX shipped before, same inputs, output buffers compared bit for bit: main 97 of 97 runs identical, tc 4/4,
  tiled 54/54, tiled_h 38/38, hub 85/85, hub tensor-core 4/4, flash 16 of 18 — the 2 others are flash_k32 and
  flash_k64, where LLVM's PTX gives a dK different from flash_b's for the same inputs while ANX PTX gives flash_b's
  bits exactly (so the old shipped PTX had that fault). kernels.c against clang's PTX: identical except k_gemm,
  k_gemm128, k_gevm and k_adam, within 8e-6 relative (clang fused multiply-adds; ANX PTX rounds each operation).
  gpu_math.c on the card's code: within 2 ulp of Python's math; exp2 now exact to 1 ulp (2^k apart).
- Not measured: speed on a real card (no GPU here); ptxas has not seen this PTX.
- Built programs' emulated card (APSI_GPU_EMU_BUILD) is built by ANX again (kernels.c for the processor;
  pthread barriers in Apsi's C library).
- ANX C: `__builtin_rint/floor/ceil/trunc/fma` and their float forms; `__attribute__((address_space(3)))` marks a
  variable as the card's shared memory.
- `apsi build --wasm` uses Apsi's own WebAssembly back end (`apsi/native/wasm.py`) instead of LLVM's wasm32 target
  and wasm-ld: the IR after ANX's optimiser, control flow structured along the dominator tree, aggregates as
  several locals (multi-value results), a shadow stack for allocas, and Apsi's own `math.c` plus a small runtime
  (`rt/libc/wasm_rt.c`: malloc over memory.grow, serial parallel loops) in the module. Tested in Node.js 22:
  gcd, primes, factorial overflow, series, floor/sqrt, floor division, NaN comparisons, lists and nested loops
  give the same results as `apsi run`.
- ANX's ELF linker, converted with `apsi convert` and built as a native program, links a program byte-identical
  to the Python linker's (hello world: 6 objects, a 5.3 MB executable, 0.33 s; the Python linker 0.08 s).
- ANX's C compiler (the C front end, the IR builder and ANX x64: about 20,000 lines of Python) converted the same
  way and built as a native program compiles C to the same bytes as the Python version: a test program,
  anx_support.c (43 KB of object code) and apsi_gemm.c (428 KB). `tools/native_anx.py` builds both tools;
  `APSI_ANX_LD=path` makes builds link with the native linker. Not yet: the runtime's largest file, Windows
  (COFF) and ARM64 output, and speed (apsi_gemm.c: 8.5 s with the native compiler built by a C compiler, 2.8 s with the Python one;
  one run each on the 2-core test machine).
- **A whole build with no Python**: `apsi_native build prog.apsi -o prog` (tools/native_anx.py --only native)
  is one native program: the self-hosted front end (Apsi -> C), ANX's C compiler and ANX's linker. A test
  program built this way runs and prints the same as on the Python host. Measured on the 2-core test machine:
  the first build makes the runtime once (apsi_rt.c 53.5 s, apsi_tensor.c 216 s, the rest 15 s); after that a
  build takes 0.78 s. apsi_rt.c from the native compiler is byte-identical to the Python one's (1.58 MB).
  `--target windows` builds a Windows .exe (PE) the same way, from Linux or on Windows; Windows objects from the
  native compiler are byte-identical to the Python one's too (apsi_rt.c, apsi_gpu.c). With
  `tools/native_anx.py --prebuild linux,windows` the runtime's objects come with the tool, so even a first build
  takes under a second (hello world: 0.92 s for Linux, 0.84 s for Windows, measured from an empty cache).
  @native functions take the ordinary compiled path there (no LLVM). `apsi_native.exe` itself is built for
  Windows the same way (24 MB).
- The self-hosted front end now compiles `import "file" as m`, classes with several bases, `super(C, obj)`,
  class bodies that use their own names, `__file__`, `@staticmethod` under pycompat and the native stand-ins,
  and writes the same C as the reference for apsi_native itself (about 140,000 lines). apsi_native has built
  itself with no Python (59 parts, 1,424 s the first time on the 2-core test machine, 188 s after a change to
  one part), and the tool it built writes byte-identical programs (Linux and Windows) to the first one.
- `apsi_native build ... --permissions all | sandbox | env,net,ffi`: what the built program may do (files and
  the internet by default, as `apsi build`).
- What that needed, now in every native program: UTF-16 / UTF-32 `encode` / `decode` (le, be, with BOM),
  `float.fromhex`, `bytes.ljust/rjust/center`, Python's
  `hashlib`, `struct` (all formats; plain ones in C), `types`
  (MappingProxyType, SimpleNamespace) and `contextlib` (contextmanager, suppress, nullcontext, closing); `open()`
  in binary modes; `os.chmod`, `os.replace`, `os.environ.setdefault`, `os.path.normpath/isabs/relpath` (abspath normalises, and
  knows `C:\\` paths); `sys.argv` with the program name first;
  big integer literals and `& | ^` of negative big integers (two's complement); `int.to_bytes`,
  `int.from_bytes`, `bit_length`, `bit_count`; `import "file.apsi" as m` (one module object per file, its
  `_private` names too, import cycles inside functions allowed, a cycle at the top level reported as on the
  Python host); classes with several bases (Python's C3 order, `super()` along it, `__mro__`, `__bases__`);
  `__new__` and `object.__new__`; `object()`; classes that extend `dict`, `list` or `set`; `__init_subclass__`;
  `del obj.attr`; two-argument `super(C, obj)`; `super()` in a class made inside a function; a class body using
  its own earlier names (`name = property(_get, _set)`, `@x.setter`, `a = b = f`); private names
  (`__x` -> `_C__x`) in definitions too; `__file__`; `obj.__dict__` and `vars(obj)` (live, as Python);
  `del xs[i:j]`; `r = yield from g()` gives g's return value; `Cls[x]` calls `__class_getitem__`;
  `str.startswith` / `endswith` with a tuple and start / end.
- A program that uses something a native stand-in module does not have (`contextlib.asynccontextmanager`), or a
  metaclass, is found when it is compiled: `apsi run` then runs it on the Python host, as before.

### Faster (measured on a 2-core Xeon at 2.3 GHz, Linux; best of several runs, the machine is noisy)
- **Matrix products of medium size use every core properly.** The worker threads wait awake for about 0.1 ms
  before they sleep, so back-to-back products no longer pay a wake-up each time. On the owner's Ryzen 5 5500
  (Linux VM, 4 cores, same session), 128 x 128 went from 39.8 to 93.0-106.4 GFLOP/s in float64 and from 52.4-63.1 to
  167.4-231.0 in float32. NumPy (OpenBLAS) in the same session: 48.6 and 91.3. Other sizes are unchanged.
- **Objects with 5 to 32 fields** get their field table copied from the class, and attribute sites no longer
  share inline-cache slots when they sit in the same column on different lines. A 10-field `__init__` run 100,000
  times no longer spends 235.5M + 138.0M instructions in the slow attribute-set paths; the web server benchmark went
  from 56.0k to 45.9k instructions a request (callgrind, start-up included).
- **f-strings** 18% fewer instructions (`a_concat_strs` 79.7M -> 65.6M for 200k `f"item-{i}"`); **`sorted()` of
  numbers** 33% fewer (`sort_list` 88.8M -> 59.1M for 300k floats).
- **Cached `apsi build`**: NumPy is no longer imported at start-up, and a source that already passed the checker
  (unchanged, with the files beside it unchanged) is not checked again. hello: about 250 ms -> 160 ms on Linux.
- **`use pqc` faster** (instructions a call under callgrind, the runtime built by ANX; same bytes out, NIST ACVP
  vectors pass): ML-KEM-768 key pair 1.21M -> 0.87M, encapsulate 1.46M -> 1.10M, decapsulate 1.95M -> 1.44M;
  ML-DSA-65 key pair 4.57M -> 3.40M, sign 20.1M -> 13.9M, verify 4.22M -> 3.12M. Keccak works plane by plane (few
  values live: no spills); NTT sums and differences take one masked correction instead of a full reduction; the
  matrix-vector products sum in 64 bits and reduce once; Decompose, Power2Round and UseHint use multiplies and shifts
  in place of divisions (Decompose and Power2Round are now branch-free).
- **ANX**: `(x << c) | (x >> (w - c))` is one `rol`; a store takes the value from its own register (was copied
  through rax); an add / and / or / xor / mul may take the register of either operand that ends there; a value
  used in an inner loop may take a callee-saved register from a value used less. Object tree benchmark:
  1,705.8M -> 1,681.6M instructions.
- **ANX: fewer loads and stores** (object tree benchmark under callgrind: 1,825.2M -> 1,705.8M; `__init__` 279 ->
  258 instructions a call): generated code reads `o.x` / sets `o.x = v` through pointers to the frame slot and
  K[] entry (nothing held in registers around them); an AV returned from its two parts goes straight to rax / rdx
  (was copied through memory three times); a load after a store to other bytes of the same base takes the value
  it had; a byte compare is `cmp r8, imm8` (no zero extension first); a 16-byte copy (an AV) is one movups pair.
- **Fewer instructions in object code** (object tree benchmark under callgrind: 1,973.9M -> 1,825.2M): `o.x = v`
  remembers per place the entry it set last (as reads do), not a table keyed by class and name; ANX no longer
  zeroes a local struct whose initializer names every member (every function's AFrame); C's globals (i8 arrays,
  reached through a cast) and the runtime's own data declared `anx_local` (a_frame, a_allocated, K[], ...) are read
  and written at [rip + symbol] instead of their address being loaded first.
- A new object copies its class's ready-made field dict (made once, when the class learns its fields) instead of
  writing each entry: object tree benchmark under callgrind 2,032.1M -> 1,973.9M instructions (new_inst 335 ->
  212 a call, plus a 288-byte memcpy). gemm's KC / MC / NC can be set with -D (no change measured on the Ryzen:
  the machine was busy).
- **One build for every x86-64 processor.** The runtime is compiled for x86-64 itself, and its matrix products
  and elementwise kernels pick at run time what the processor has: AVX-512, AVX2 + FMA (apsi_gemm_avx.c,
  `#pragma anx avx`), AVX without FMA (apsi_gemm_avx1.c, Sandy / Ivy Bridge), or SSE2 (new SSE2 micro-kernel;
  Celeron / Atom-class processors without AVX). Before, the runtime used AVX only when built on a processor with
  it, so a prebuilt or cross-built runtime had none, and one built with AVX did not run without it.
  `APSI_AVX=0` / `=1` forces SSE2 / AVX alone. The gemm check (591 shapes) passes at each level. Measured on the
  test machine (one core): SSE2 level f64 512^3 3.7 -> 15.1 GFLOP/s, f32 7.2 -> 31.7; AVX-alone level f32 512^3
  71.2 (AVX2 + FMA: 99.9). Elementwise + - * / and exp / tanh / sigmoid also have SSE forms (SSE4.1 for the
  latter): the tanh network trained with AVX off, float32 4.20 -> 2.36 ms a step.
- **ANX keeps float32 in single precision** (registers and slots), instead of a double rounded after every
  operation with a conversion at each load, store and call (`APSI_X64_F32=0`: the old way). A float n-body
  program in C: 131.4M -> 78.8M instructions under callgrind, 0.30-0.39 s -> 0.054-0.094 s (gcc -O2:
  0.031-0.054 s); output identical to gcc's. Also: int64 -> float in one rounding (cvtsi2ss), and float -x flips
  bit 31.
- ANX: float constants folded at compile time were computed in double from the unrounded literal (1.1f taken as
  1.1), so `x + y + z` of float constants could be 1 ulp off; now each step is rounded to float, as the processor
  does (tests/test_anx_float32.py: the same bits as gcc for arithmetic, conversions, NaN compares, calls with 11
  float arguments, float structs, varargs).
- gemm (ANX's AVX2 kernels): A transposed (backpropagation's A^T @ g) read in place like A, its k steps lda
  apart, instead of packed by scalar code: f32 128x8x512 172.5 -> 16.2 us, 64x128x512 196.4 -> 88.9 us (one core,
  AVX2 path, the test machine). The tanh network above: float32 0.85-0.98 -> 0.51-0.65 ms a step, float64
  1.34-1.38 -> 0.97-1.10 (alternating runs).
- **exp, tanh and sigmoid of tensors in ANX's own vector kernels** (float32 8 lanes, float64 4 lanes, AVX2,
  chosen at run time): float32 as Cephes' expf / tanhf (tanh within 1.1e-7 relative on the test points), float64
  the same steps as the runtime's vexp / vtanh (within 1e-14 of the scalar functions). Also x ** 1 and x ** 2 of
  float tensors without pow, and float32 `number - tensor` (and + *) in the 256-bit kernels. A two-layer tanh
  network trained 60 steps (512 x 64 -> 128 -> 8, same loss): float32 3.60-4.52 -> 1.00-1.06 ms a step, float64
  5.27-6.45 -> 1.73-1.75 (alternating runs on the 2-core test machine; numpy right after: 0.78 and 1.38);
  under callgrind float32 1,545M -> 453M instructions.
- exp of a float64 tensor just under the top (709 < x <= 709.78) was clamped to exp(709); now right (both the
  ANX kernel and the C loop).
- **Tensors on Windows**: buffers of collected tensors are kept for reuse at every size (free lists by size,
  up to 512 MB). Before, a buffer under 4 KB went back to malloc, and with at most 64 of them kept, Windows' heap
  gave freed memory back to the system, so each new tensor cost page faults. Measured on a Ryzen 5 5500
  (Windows 11, `a @ b`, one thread, two alternating runs each): f64 16x16 8.2 -> 18.5-18.9 GFLOP/s, f64 48x48
  19.3-19.5 -> 45.9-50.6, f32 22x22 15.5-18.5 -> 33.2-35.2, f32 100x100 53-65 -> 86.6-95.1. numpy (OpenBLAS,
  one thread) on the same machine: 4.8, 31.6, 10.5 and 84.5.
- gemm (ANX's AVX2 kernel): a block of skipped rows whose columns are all there uses plain loads and stores, not
  vmaskmov (slow on AMD); double products from about 160^3 are packed (B read in place down rows 2 KB apart
  thrashed L1 at n = 256: 29.5-31.2 -> 51.5-52.4 GFLOP/s on the Ryzen); packed kernels take two k steps a turn
  (no gain measured; the machine was busy).
- `a @ b` of two host matrices goes to the product before anything else (8x8 f64 under callgrind, all of this
  entry's changes together: 2,463 -> 2,187 instructions a product).
- ANX x64: an alloca's address is no longer stored to a slot that nothing reads (object tree benchmark under
  callgrind: 2,068.8M -> 2,032.1M instructions).
- Own runtime's dict: an Int key is its own hash and the index is probed as CPython's (the start from the low
  bits, five more hash bits mixed in at each step), with 4-byte index slots: keys 0..n sit side by side instead
  of one cache miss each. 1M Int keys: insert 0.233 -> 0.096 s, look up 0.238 -> 0.056 s (CPython 0.148 /
  0.115 s, same machine). `hash(int)` is Python's value.
- Regular expressions (own runtime): a greedy run of one character class is taken whole and given back one
  character at a time (CPython's REPEAT_ONE; no backtracking entry per character), the backtracking stack starts
  on the C stack (no allocation per place a search starts), a search that failed after a `C+` run skips the run,
  and `re.findall` is one call into C (no Match object per match). Converted strs.py: findall 1.24 -> 0.10 s
  (CPython 0.10 s).
- Converted Python programs (benchmarks/python, built programs, best of 3, CPython on the same machine right
  after): strs 0.375 s vs 0.301 s, objs 0.394 vs 0.255 s, nbody 0.815 vs 0.702 s (0.80x, 0.65x, 0.86x of
  CPython's speed; 0.20x, 0.78x, 0.38x before, measured on another machine). What changed for them: `x / y` of
  numbers, `xs[i]` and `xs[i] = v` of lists inline (no call), `math.sqrt` and the like read straight from the
  native stand-in module, and ANX x64 optimises C functions whole up to 4,000 instructions (600 before).
- The ELF linker: 0.30 -> 0.08 s for hello world (the symbol table and GOT were built with list searches).
- Own runtime's memory: the next collection comes after about 8 times the live objects (2 before; APSI_GC_GROW
  sets it): ANX's compiler running natively on apsi_gpu.c 2.7 -> 2.0 s (1.2 s with no collections at all).
- Own runtime: `bytearray +=` grows in place and `b[i:j] = ...` moves only the tail (both copied the whole
  array); `==` on two strings or two ints and `x in list` take a short path.
- ANX x64 optimises Apsi's machine-code functions whole up to 12,000 instructions (600 before: large `@native`
  functions had no inlining and no loop-invariant hoisting); tiny functions are inlined into large ones.
- `x % n` and `x // n` are plain division when both are known non-negative (a loop counter and its limit); an index
  known non-negative is not counted from the end.
- Chains of `and` / `or` become branches; addresses `row + (j +- c)` split so stencils take the vector loop.
- heavy.apsi through the own runtime: ising 282 -> 155 ms, jacobi-2d 666 -> 401 ms, kmeans 178 -> 152 ms.
- The runtime is compiled with every ANX pass; small C structs passed by value stay in registers; `x op= y` on two
  numbers and `d.get(k, default)` on a dict need no call: word count 38 -> 25-29 ms, sort 67 -> 57-66 ms.
- Builds: programs with machine-code functions are split into parts of about 1,500 lines, compiled side by side and
  kept by their text (an edit rebuilds only its part); the report says what came from the cache. ANX itself:
  register allocation and GVN without quadratic steps (one 10,000-line unit: 11.1 -> 8.6 s).
- The build cache prunes itself: the 4 newest runtimes and at most 2 GB of program parts (it had grown to 5.9 GB).

- Objects: `C(...)` finds `__new__` / `__init__` once per class (looked up again only after a class changes),
  `o.field` holding another object is read inline, and `x is None` / `x is not y` is one comparison (no call). A
  converted binary-tree program (40 trees of depth 14) went from 1.07 s to 0.53 s (CPython 0.27 s, same machine).
- ANX x64: values whose live ranges do not overlap share one stack slot, and constants are stored straight into
  memory. A recursive function's frame went from 4,336 to 1,968 bytes; 10% fewer L1 data-cache misses on that
  program (measured with cachegrind). A function's values start as None with 16-byte stores (`memset` of a small
  constant size is inlined), not a loop: 10% fewer instructions on the binary-tree program (244 M to 218 M).
- ANX x64 code: a move between integer widths or pointers takes its source's register when the source dies
  there; 32-bit comparisons read the registers as they are; zero extension is one `movzx` / `mov r32`, not two
  shifts; a value stored to memory goes straight from its register. Objects: a field set goes into the small
  dict's free room without the general dict code, `f(...)` calls a function's code inline, and small dicts come
  from the allocator's pools (no malloc). Binary-tree program: 218 M instructions before these, 165 M after
  (cachegrind, the same program).
- Objects keep their fields in one order per class: the first object a class makes gives the order, the next
  ones start with places held for those fields (their dict's index copied, not built), and `o.x = v` finds the
  place through a small cache of (class, name) -> place, inline. Binary-tree program: 163.7 M instructions before,
  143.9 M after (cachegrind).
- ANX x64: phis and selects of small structs (an Apsi value is two words) become one per field, so the fields
  stay in registers; `c ? x : y` of structs read right after (every global name read) loads in each branch
  instead of through a pointer, so the struct locals behind it live in registers; a C call's struct result goes
  from rax / rdx straight to where its fields are read. Binary-tree program: 143.9 M instructions, now 137.1 M.
- `self.a, self.b = a, b` with locals or constants on the right sets the attributes straight from them (no
  copies first: setting an attribute cannot change a local). 137.1 M to 136.0 M on the binary-tree program.
- `use pqc`: X25519 (the classical half of `seal`) in 10 limbs of 25.5 bits with an addition chain for the
  inverse, instead of 16 limbs of 16 bits and 254 multiplies: 13x fewer instructions per X25519. A built program:
  `pqc.seal` of 1 KB 3,022 us to 729 us, `pqc.open` 1,822 us to 632 us. Checked against the old code on 3,000
  random keys and points (low-order and non-canonical points among them) and RFC 7748's vector; tests/test_pqc.py
  passes.
- ANX x64 code, closer to GCC's (measured on the same kernels, ANX object linked with the same main, gcc -O2 for
  the other): 32-bit integer arithmetic and shifts in the 32-bit instructions (no copies through rax / rcx, no
  masks), sign extension in one `movsx`, an operation's result in its first operand's register when that dies
  there, the callee-saved registers used for ordinary values when the scratch ones are taken, and constant-offset
  addresses folded into every load and store that uses them (the base kept, not each address). ML-KEM NTT and
  inverse: 12.4 us before, 6.2 us after (gcc -O2: 4.5 us); X25519 76 us (gcc 82 us); ML-KEM-512 key pair in a built
  program 118 us to 44 us.
- ANX x64: an address `p + i * size` is one `lea` into its own register, and a store keeps its pointer where it
  is (no copy to rdx). Value slots of Apsi functions are marked for ANX (`A_FRAME_SLOTS`): a load of one is reused
  across calls that are not given a pointer into it. Binary-tree program: 110.2 M to 104.7 M instructions.
- ANX x64: C's `fmin` / `fmax` inline (no call, no registers saved around it), `c ? x : y` of the two compared
  doubles is one `minsd` / `maxsd`, other double selects take no branch, and the if-conversion of short branches
  is always kept (the code-size estimate cannot see unpredictable branches). benchmarks/heavy/heavy.c built by
  ANX against gcc -O2 on the same machine: levenshtein 920 ms to 445-510 ms (gcc 496-625), k-means 162 ms to
  84-117 ms (gcc 74-102).
- Elementwise + - * / of float64 / float32 tensors (two arrays, or an array and one number) in ANX-built
  programs: one ANX kernel per op and type (`__builtin_anx_vbin`): 32 bytes a step in ymm0, the last elements one
  by one (C loops were one element at a time: ANX does not vectorize loops). 1M elements, same VM: float32 a + b
  1631 -> 503 us; float64 a * b 1432 -> 1318 us (24 MB per op: memory-bound). Checked against the element-by-
  element values for n = 1 ... 1001 (tests/native_aot/tensor_ewise_simd.apsi).
- The AVX2 kernels (processors without AVX-512: the owner's Ryzen 5 5500, Zen 3) get what the AVX-512 ones got:
  A and B read in place up to M*N*K = 2e7, edge tiles written into C with vmaskmov (the last vector's columns,
  B's loads of it too, mr rows, rows the block before did skipped), A's 6 rows from lda, products from 2 x 2 up.
  On the same VM with APSI_AVX512=0 (the AVX2 code; numpy there uses AVX-512, so it is ahead of an AVX2-only
  machine's numpy), `a @ b`, one core, GFLOP/s before / now [numpy]: float32 n=8 0.6 / 3.5 [2.5], 20 9.5 / 22.2
  [21.5], 31 15.4 / 51 [39], 48 49 / 92 [72], 100 33.5 / 94-100 [90-92], 256 52.7 / 94 [107-110], 1024 76 / 78-82
  [103-106]; float64 n=16 10.9 / 15-16 [12.5], 48 35.8 / 47-50 [38], 100 36.2 / 43-47 [48-49], 1024 37.3 / 34
  [52]. Above 128 the AVX2 code is still behind numpy's AVX-512 here; not measured on a Zen 3.
- Matrix products of every size, fourth round: a last block of fewer than 8 rows is the matrix's last 8 rows with
  the ones the block before did skipped (A stays in place for every block), products from 2 x 2 up go through the
  AVX-512 tile when they are small, and `a @ b` of two matrices of one type goes straight to the product. `a @ b`
  in an Apsi program, one core, GFLOP/s, numpy 2.5.3 / OpenBLAS on one thread in brackets (same VM, same run):
  float32 n=2 0.1 (0.0), 4 0.6 (0.3), 6 1.7 (1.0), 8 5.1 (2.4), 12 14.7 (7.6), 16 30.4 (15.9), 20 39.5 (22.8),
  22 48.4 (24.8), 24 60.8 (32.7), 31 92.9 (37.7), 33 64.8 (44.7), 48 128 (69.5), 64 151 (80.5), 100 141 (89.3),
  128 148 (98.3), 256 146 (109), 512 140 (108), 1024 161 (107); float64 n=8 6.3 (2.6), 16 29.5 (12.2), 22 38.5
  (20.0), 31 58.2 (24.2), 48 76.7 (39.2), 100 69.4 (48.6), 256 74.1 (53.1), 1024 66.6 (55.1). Not measured on a
  processor without AVX-512 (there the AVX2 kernels as before).
- AVX-512 matrix products, third round: small and odd sizes. Up to M*N*K = 2e7 (about 270^3) A's rows and B are
  read in place (no packing: for small products packing A cost more than the multiply-adds); the kernel gets 8 row
  addresses from lda (rax, r8 = lda, r9 = 3 lda, r10 = A + 3 lda), and an edge tile masks B's last vector (k1,
  zeroing loads: no read past the last column) as well as C's; the AVX-512 path takes every product from 8 x 8.
  Measured with a C program calling a_gemm_ex_f / _d on one core of the same VM, GFLOP/s (numpy 2.5.3 / OpenBLAS on
  one thread in brackets, from the sweep below): float32 n=8 28.6 (2.5), 16 82-93 (16.1), 31 63-74 (38.9),
  33 58-64 (48.4), 48 156-164 (74.5), 64 173-185 (85.1), 65 103-110 (78.7), 100 121-131 (96.7), 127 135-139
  (91.7), 129 121-133 (97.4), 256 160-177 (113.9); float64 n=16 69 (11.7), 31 52-54 (22.3), 33 45 (25.9), 48 87-93
  (37.2), 100 65-75 (45.3), 256 78-82 (50.8). Through `a @ b` in an Apsi program the smallest ones pay the call
  (n=16: 26 GFLOP/s). anxc refuses a `__builtin_anx_gemm*` whose element code is not a constant (a ? b : c chose
  the AVX2 kernel without a word).
- AVX-512 matrix kernel, second round: A's element broadcast once into a register for both FMAs of its row
  (18 loads per step before: past two a cycle), two k steps per turn, a one-vector form for a narrow last panel,
  and every tile written into C by the kernel itself, edges included (the last vector masked with k1, only the
  tile's rows): no copy of the sums through memory and C. One core, same VM, GFLOP/s before / now: float64
  n=512 56-59 / 69-74, n=256 58-62 / 64-73; float32 n=512 138-144 / 139-155, n=127 68 / 82-84, n=100 59-63 /
  66-70, n=48 28-31 / 38. Small odd sizes (31, 33, 65) and float32 below 100 are still behind numpy here
  (numpy 2.5 / OpenBLAS: float32 n=33 48, n=48 74, n=100 93-97).
- ANX x64: a call's argument that is dead after the call goes in any scratch register that call does not put
  an argument in (r10 / r11 only before), instead of a callee-saved register or the frame.
- ANX builds of very large programs (more than 50,000 lines of C) are split into parts even when they bring C
  files of their own; the split also takes the files built into a program (`apsi build` embedding). apsi_native
  for Windows (266,000 lines of C) needed more than 8 GB as one part and under 1 GB as 61. `APSI_ANX_PROCS=N`:
  at most N compilers at once; `APSI_ANX_PARTS_MAX`: the most parts (64).
- Fixed: `apsi_native.exe` (the build with no Python) stopped on Windows with "cannot find the header <stdint.h>"
  although its headers were beside it. It found them through an environment variable it set itself, and on
  Windows that value was not read back. ANX's headers now go to the compiler by name, `setenv` / `os.environ[...]
  = ...` also set the process's own copy on Windows (SetEnvironmentVariableA), and `getenv` falls back to it.
- PINNs (`use pinn`) in native programs: the whole network in one runtime operation. `__taylor_mlp(x, [W0, b0,
  ...], act)` carries values, first and second derivatives along each input through every layer and back in a few
  matrix products, with the activation's derivatives kept from the forward pass. The example of docs/PINN.md
  (1 -> 24 -> 24 -> 1, 40 points, 1500 steps) on the same 2-core VM: 0.27-0.28 s instead of 0.52-0.65 s; 1.76M
  instead of 3.28M instructions per step (callgrind, 100 steps). Values, derivatives and gradients agree with the
  layer-by-layer path to 1e-12 / 1e-10 for tanh, sin, sigmoid, softplus, silu and linear, with and without
  `hessian=true` (mixed derivatives) and with Fourier features (tests/native_aot/pinn_fused.apsi). `pinn.use_fused(false)` keeps the old path.
- AVX-512 matrix products. Where the processor has AVX-512 and the system saves its registers (checked at run
  time; `APSI_AVX512=0` turns it off), ANX's runtime multiplies with an 8-row x 2-vector kernel in zmm16-31 with
  A's elements broadcast from memory into the fused multiply-adds. One core, best of 5 runs, same machine (Xeon
  with AVX-512), GFLOP/s, AVX-512 / the AVX2 kernel / numpy 2.5 with OpenBLAS on one thread:
  float64 n=128 56 / 42 / 42, n=256 58 / 47 / 44, n=512 56 / 42 / 45;
  float32 n=128 93 / 72 / 82, n=256 128 / 95 / 90, n=512 138 / 95 / 89; float32 n=100 63 / 63 / 73 (still behind).
  ANX's x64 back end gained an EVEX encoder (registers 0-31, broadcast operands). tests/test_gemm.py now also runs
  its 591 cases with apsi_gemm.c built by ANX, with and without AVX-512.
- Fixed: three ANX x64 miscompilations found through `use pinn` (native programs and `apsi run`). A compare used
  only by a select dropped the store of a call result it read (`y = c.p; y is none` gave false; `pinn.mlp` lost
  its weights). Loads and stores at a constant offset from a pointer, away from where the address was made, read a
  base whose store to its slot had been left out (a crash in automatic differentiation). A select of values made
  at their use could overwrite its own condition. The per-function machine-code cache key now also covers whether
  the globals and functions a function uses are the module's own. New check: tests/native_aot/none_checks.apsi.
- Matrix products whose column count is not a multiple of the kernel's width (100, 104, 130 ...): the last narrow
  columns of B are packed once for all row blocks, not once per block of 6 rows. One core, same machine:
  float32 100x100 25 to 49 GFLOP/s, 104 22 to 49, 130 29 to 52; float64 100 21 to 30 (the multiples of the width
  are unchanged: float32 128 61, float64 128 33).
- Objects are made in one allocation with the dict of their fields inside them (the GC marks the dict through
  its object). Binary-tree program: 136.0 M instructions to 110.2 M, 0.346 s against CPython's 0.274 s (it was
  1.07 s at the start of this version's work).
- ANX x64 divides unsigned numbers by a constant with a multiply by its magic number (as it did for signed ones),
  not `div` (tens of cycles): writing a number's digits, hash buckets. f-strings of a few parts write the digits
  of an int straight into the new string. 200,000 `f"item-{i}"` and a join: 17 ms to 14 ms (best of 5).
- `sorted()` / `.sort()` of numbers with no key: their bits sorted by digits (radix), not compared n log n
  times. 300,000 floats: 68-74 ms before, 23 ms after (CPython 68 ms on the same machine).
- ANX keeps the machine code of each function between builds (`~/.apsi/native-cache/fn`; `APSI_X64_FNCACHE=0`
  turns it off): a function is compiled again only when its text, or the text of a function it can inline,
  changed. A converted 40-line program built again after a one-line edit: 1.04 s (8 s before, every function
  made again); a new program whose runtime header functions were made before: 4.2 s. Six built test programs
  run again: 5.1 s instead of 173 s (the first run made the runtime too).
- ANX compiles a module's functions side by side, one worker process per processor (`APSI_X64_JOBS`; in waves:
  the exported functions, then what they still call after inlining). The calling convention of each function is
  fixed before any is compiled, so each compiles on its own. A converted 40-line program with an empty function
  cache: 2.65 s before, 1.9 s after on this 2-processor machine (more processors: more of them at once).
- ANX compiles faster: jump threading keeps its maps up to date instead of making them again after every change,
  and makes the users map only once a thread is possible. apsi_rt.c: 51.4 s before, 43-47 s after (one machine,
  one run each). The shared stack slots are given out in a fixed order (the same object file every time).

### New in this round
- **Apsi's own IR** (apsi/ir, about 1,100 lines): the typed SSA form ANX C and the native compiler build and ANX
  x64 / AArch64 read; the vendored copy of llvmlite's IR builder (4,430 lines) is gone. Checked: all 18 objects of
  the runtime and its C library (apsi_rt.o: 1.5 MB) come out byte for byte the same as with the old builder, and
  LLVM's own parser accepts and verifies the text it prints (the GPU's path still reads that text).
- `apsi build --lib`: the shared library is linked by ANX's linker (a real shared object: no loader named, no PIE
  flag, DT_SONAME), so no C compiler is needed; C++ and Fortran files given to cload are converted to Apsi first.
- The host's C libraries (gfx, pqc, netgame, the small C kernels, the hub's int8 product) are built only by ANX.
- **Programs with no C library at all (Linux x86-64)**: `apsi build` links a static program that needs only the
  kernel: no ld-linux, no libc.so/libm.so/libpthread.so/libdl.so. Apsi's own C library (apsi/aot/rt/libc, about
  4,200 lines of C over system calls): start-up and thread-local storage, malloc (per-thread size classes, mremap
  for large blocks), strings, stdio, printf (ANX's exact formatter), scanf, strtod (correctly rounded, own big
  integers), time zones from the TZif files, threads on clone and futexes, processes and posix_spawn, signals,
  sockets, DNS (hosts file, UDP and TCP to the resolver), and a mathematics library computed in double-double and
  rounded once. Checked against exact decimal arithmetic on 2,000 random arguments per function: in every case
  where its result differs from glibc's (exp, log, sin, cos, tan, the inverse and hyperbolic functions, cbrt, erf,
  erfc, expm1, log1p, lgamma, tgamma), ours is the correctly rounded one. The program's entry, setjmp/longjmp and
  the context switches of generators are machine code written by apsi/anxld/startobj.py; the static ELF linker is
  apsi/anxld/elf_static.py. A program that loads a system library while it runs (a GPU driver, OpenSSL, SQLite,
  ALSA, Vulkan or X11, a C library through cload) is still linked dynamically; APSI_LINK=static|dynamic chooses.
- **@native under apsi run without LLVM**: the IR goes through ANX x64 and ANX's in-process loader (the parallel
  runtime is now C, apsi/native/jit_rt.c; the mathematics is Apsi's own, so apsi run and a built program print the
  same digits). ANX x64 gained what LLVM had taken: fmod for float %, roundeven, fminimum/fmaximum, and the
  compiler passes aggregates as their scalars and returns large ones through a pointer.
- **Builds never fall back to a C compiler**: when ANX cannot build a program it says why and stops; builds of
  @native functions make objects with ANX only (the llvmlite and clang paths are gone).
- zlib: always Apsi's own deflate and inflate (the system's libz is no longer loaded).
- ANX x64 fix: `split_slots` left a conversion pointing at a load it had replaced (a struct carried through a loop
  with `break` computed garbage); found by the new mathematics library.
- ANX C: `__builtin_anx_syscall`, `__builtin_anx_readfs`, `__builtin_anx_movsb` / `stosb` (rep movsb / stosb).
- GC: missing write barriers (lists filled by C loops that allocate: tensor trees, lifting, sorting keys, zip);
  a major collection also starts when the old generation's bytes double (a tensor-heavy training loop grew to
  8 GB because only object counts were watched); the final step of a major collection rescans the sticky objects
  that are marked, not all of them (the others kept dead autograd graphs alive). llm_chat: 9.7 s, the same output.
- ANX builds: a processor takes the next file as soon as one finishes, the largest files first.
- ANX x64: the register allocator compared every call of a block with every value of the block (quadratic); a
  program's 33,000-instruction main function spent 13.7 s there. Calls are now found by binary search per value:
  the same machine code, byte for byte; one 1,000-case program (1.9 MB of C, one process) 55 -> 43 s here.
- `apsi run`'s background builds run at a lower CPU priority, so they no longer compete with what runs now.
- Own runtime memory: generational collection with sticky mark bits and a write barrier; the old objects are
  marked incrementally, a step after each minor collection, with a short final step. Pauses no longer grow with the
  heap: a 524,287-node tree built three times went from 6 collections, longest 80 ms, to a longest pause of 2 ms;
  the dict / sort / list / loop set from longest 80 ms to 1.05 ms (measured here, APSI_GC_STATS=1).
  APSI_GC_VERIFY=1 checks every collection against a full walk (used on the case matrix and the native tests).
- `use arena`: manual memory that stays safe (one block taken once, pieces handed out, reset in O(1); use after
  reset, overruns and out-of-bounds are clear errors), on both engines.
- `apsi vendor`: every locked library as a file in vendor/, so installs need no network or registry (checked
  against the lock's SHA-256; a changed file is not used).
- `apsi build --wasm FILE`: the file's Int / Float / Bool functions as a WebAssembly module with an ES-module
  loader for browsers, Node.js, Deno and edge workers (run in Node.js here; needs wasm-ld).
- `apsi iso FOLDER -o disk.iso [--boot IMG]`: ISO 9660 + Joliet images with an optional El Torito boot entry, and
  `--list` to read one. Not booted in a VM here (no QEMU); USB writing is left to the system's tools.
- `apsi shader FILE`: each GPU function's instruction profile (arithmetic, transcendental, texture, memory,
  branch), its text in GLSL / HLSL / MSL / WGSL / SPIR-V assembly, and `--check` with spirv-val and glslangValidator.
- Own runtime: `float()` of a quantity is the UnitError the Python host gives ("cannot convert Time [s] to Float;
  use x.magnitude"), not "float() of object".
- `use frametime`: average fps, 1% and 0.1% lows, p99 / p99.9 / max frame time, hitches and a histogram for games,
  on both engines.
- The first `apsi run` after installing or updating Apsi answers at once on the Python host while ANX compiles
  its runtime in the background (about 15 s on 2 cores here; before, that first run waited for it). Measured
  here: first run 0.28 s, the next one native. APSI_FIRST_RUN=wait keeps the old way.
- `apsi check --json`: diagnostics as data (file, line, column, kind, message, the line, and the suggestion, fix
  or hint the message carries) for editors, CI and AI tools.
- `apsi bundle PROGRAM --format deb|tar|zip|app`: a native program as a .deb, .tar.gz, Windows .zip or macOS .app,
  packed by Apsi itself (checked here with dpkg-deb). MSI, DMG, APK and iOS are not made (they need the platforms'
  own tools and keys).
- `use admin`: a database admin page for a web app (tables, rows, search, add, edit, delete), token or local-only,
  names checked, values as parameters, on both engines (tests/test_admin.py).
- Native `req.host` is the attribute the Python host has (it was a method there only natively).
- Native web servers: `app.production()`, `app.force_https()`, `app.compress()` and `trust_proxy("cloudflare",
  "local", "10.0.0.0/8")` with address ranges (IPv4 and IPv6) as on the Python host (before: only exact
  addresses, no production / gzip / https redirect natively). The domain can come from `APSI_DOMAIN` and the port
  from `PORT` on both engines.
- `apsi loadtest URL`: keep-alive HTTP load over worker processes; requests/s, errors, p50 ... p99.99, max, a
  latency histogram, or `--json`. Here: 99,531 requests/s, p99 1.081 ms against a native server on the same VM.
- `apsi build --lib FILE`: the file's Int / Float / Bool functions as a shared library with a C/C++ header, a
  Python ctypes module and a Fortran bind(C) module, so C, C++, Fortran and Python call Apsi directly (the other
  way round from cload). Errors inside set NAME_last_error(). Checked from C, C++ and Python here; gfortran was
  not installed, so the Fortran module was written but not compiled here.
- Own runtime: `bor` / `band` / `bxor` of sets (and dicts for bor) work as on the bytecode engine; other values
  get the operator's own error there too (found by the extra case matrix: 17,673 of 17,673 now pass on both).
- Across files: the functions and constants of a program's own module (`use mathx`) reach machine code, both
  as the module's own functions and as `mathx.sq(i)` / `mathx.K` from the program's functions. A loop calling
  `mathx.sq` 3,000,000 times: 208 -> 15 ms here, the same as a call to a function of the same file. Objects of a
  module's classes still take the ordinary path. `APSI_NATIVE_MODULES=0` turns it off.
- Fixed two regressions of this round: a program with C++ sources and files built in passed the embedded-files
  object to the C compiler as C; ANX's Windows headers lacked PAGE_WRITECOPY / FILE_MAP_COPY (used by the
  copy-on-write model load), so Windows builds with ANX failed.
- 17,673 more generated cases (tests/matrix_extra.py, tests/test_matrix_extra.py): the matrix at eight times the
  size with another seed, plus tensors, derivatives, units, sets, generators, number formats, nested data and
  training loops; each on the bytecode engine (41 s here) and the own runtime (batches of 1,000).
- Own runtime: `x == none` (or `== 3`, `== "a"`) for an object whose class has no `__eq__` answers without an
  attribute lookup (the class's `__eq__` is cached with its `__new__` / `__init__`, found again when a class
  changes). A 524,287-node tree check: 95 -> 70 ms here.
- `use net` under `apsi run --python` has `get`, `post`, `request`, `Response` and `HTTPError` as the own runtime
  does (before: only `http_get` and `http_post_json` there).
- A host name that does not resolve is a `ConnectionError` ("check the name and the network connection") on both
  engines, not a `PermissionError`: nothing was refused. Refusals keep naming the flag and the
  `apsi security unlock` command (tests/test_security_ux.py).
- Case matrix (tests/matrix_cases.py, tests/test_matrix.py): 1,892 generated programs - whole numbers up to
  2^64 and beyond, floats and their formatting, quot / rem, strings, slices, lists, dicts, closures, classes,
  recursion, errors, while-else, match - each with the output computed from Python's semantics, each run on the
  bytecode engine and on the own runtime (3,784 tests; the runtime ones in batches of 320: 2 min 44 s here).
- Native `save_model` of int4 models: one-byte codes of negative numbers (two's complement) were packed wrong.
- `apsi convert` output for C, C++ and Fortran runs at machine speed, on every core where that is provably
  safe: number functions get `@native("unchecked")` (C's rules: no overflow / index / zero-division checks,
  strict IEEE floats), fixed-size arrays become tensors (0/1 flags one byte each), C's `/` and `%` become the new
  built-ins `quot` / `rem`, exact divisions become shifts, and an outermost loop whose iterations are independent
  becomes `parallel for` (own items, own variables, whole-number sums / maxima / minima only). Measured here
  (2 cores): sieve 24 ms (gcc 26–28), matmul 1.2–2.1 ms (gcc 4.8–5.0), collatz 32–35 ms (gcc 76–77).
  docs/C.md has the table and the rules; tests/test_convert_speed.py checks them.
- Fortran conversion: lower bounds (`a(0:n)`, `b(-2:2)`), typed function results (`integer function f`,
  `real(8) function g`, `integer(8) function h`), whole-number `/` as `quot`, `mod` as `rem`.
- `@native("unchecked")`: the checks of `"fast"` removed without fast-math.
- `@native("fast")` and other options on a function the native compiler cannot take now run (the decorator
  returned the string before: "'str' object is not callable").
- `zeros(n, dtype=int)` works in `apsi run --python` too.
- Soak, leak and fuzz tests (tests/test_soak_fuzz.py): a native program churning objects, dicts, strings,
  tensors and closures 160,000 times grows by 0.2 MB (measured here); valgrind finds no invalid read, write or
  free; 600 mutated programs never crash the parser or checker; mutated JSX, Fortran and C++ get a clean error
  (two crashes found and fixed: a Fortran line with no name before `=`, JSX that ends inside a tag).
- `apsi web` turns JSX into JavaScript itself as it serves .jsx / .tsx (apsi/jsx.py: elements, fragments,
  spreads, member tags, entities, the `@jsx` pragma; strings, comments and regular expressions left alone), and a
  page written for Babel standalone runs without it (its CDN script is dropped, inline text/babel scripts are
  turned): no build step, no CDN, works offline. The output runs under Node and builds the expected tree.
- `apsi convert program.cpp`: C++ into Apsi: functions (typed, so native builds make machine code of them),
  structs and classes with constructors, initializer lists and methods, std::vector / map / pair / string,
  references a function changes (given back and assigned at the call), range-for, for loops over a range as
  `for i in range`, switch, ternaries, casts, cout / cerr / cin / printf, <cmath> and <algorithm>'s common
  functions; `%` and `/` of a counter that never goes negative stay plain operators. Templates, pointers,
  inheritance, operator overloading and goto are refused with the line (`cload("lib.cpp")` calls such code instead).
- `apsi convert solver.f90` (and fixed-form `.f` / `.for`): Fortran into Apsi: programs, modules, functions and
  subroutines (arguments they change are given back and assigned at the call), arrays of any rank from 1, sections,
  do / do while / exit / cycle, if chains, select case, Fortran's integer division and mod, about forty intrinsics.
  goto, common, equivalence, pointers, derived types and I/O units other than the screen are refused with the line.
  `tests/fortran_corpus`: four programs, the same output in `apsi run` and native. `cload("lib.f90")` in `apsi run`
  builds a Fortran file with gfortran / flang / ifx when one is installed (procedures with `bind(C)`).
- `apsi build` with no file builds the project's programs (`[project] main` and `[build] programs`) into
  `dist/NAME/`; `apsi build FOLDER` builds every program of the folder (the files nothing else in it uses) into
  `FOLDER-build/`: one new folder, nothing written among the sources. (`apsi convert FOLDER` already writes a new
  `FOLDER-apsi`.)
- Libraries: `apsi add NAME` (newest version, into apsi.toml and the lock) and `apsi remove NAME`; the lock pins
  each library's file SHA-256 and registry, so a locked version served with other bytes, or the same name from
  another registry, is refused; downloads without a SHA-256 or over plain http are refused; `apsi install
  --frozen` installs exactly the lock; a project's `.venv` holds its libraries. Five new tests (a registry that
  is taken over, a second registry, unchecked downloads, typosquats, add / frozen / remove).
- Model files, native: a checkpoint of 1 MB or more is mapped copy-on-write (2 GB or more on Windows, which cannot
  save over a mapped file): its tensors are views, nothing is copied, and a change stays in memory. Quantised
  codes are written and read as their bytes, in their shape (as `apsi run` does), so files cross both ways. On the
  2-core VM, native: 134 MB float64 checkpoint load 177 -> 102 ms; a 17 MB INT8 one save 588 -> 141 ms, load 889
  -> 13 ms. `apsi run`: loaded tensors are copy-on-write too (they were read-only: `w[0, 0] = x` failed).
- `apsi build` builds the files a program names in as an object of their own (no C text: the build of a program
  naming a 134 MB file went from over 20 minutes to 3 s), and never the files the program writes (save_model,
  write_text, open(..., "w")).
- Quantised products: native builds keep 8-bit and smaller codes one byte a number (they were 8-byte floats), and
  `qmatmul(x, w)` never decodes the whole matrix: INT8 / INT4 weights go through ANX's new AVX2 kernels
  (`dq8`, `dq8x4`: bytes widened and multiplied-added in the vector registers, four rows a pass), FP8 / FP6 / FP4
  through a table, a block of rows at a time. Measured on the 2-core VM, native, 1 x 4096 by 4096 x 4096: 56 ms
  -> 0.89 ms (FP32 weights: 1.93 ms). `tests/test_qmatmul.py`: 144 products of six formats, every scale layout and
  odd sizes equal x @ dequantize(w), and print the same in `apsi run` and native.
- Fixed: `use log`, `use precision` and `use gpu` (modules named as builtin functions) gave "Fn has no attribute"
  for `log.info(...)`, `precision.quantize(...)`; now the module is bound where the file writes `name.something`,
  and calling it is still the function (`log(x)`, `@precision(f32)`). The same in both engines of `apsi run`, the
  native compiler and the self-hosted one.
- FLAC: `audio.load("music.flac")` and the builtin `flac_decode(bytes)` (Python and C, the same numbers): every
  prediction, residual coding and stereo mode, 4 to 32 bits, 1 to 8 channels, Vorbis comments as tags, each
  frame's CRC-16 checked. Samples identical to ffmpeg's on the test files in `apsi run` and native; 200 corrupted
  files are refused cleanly.
- `geometry.gltf(path)`: glTF 2.0 models (.gltf with .bin files or data: URIs, and .glb): interleaved and strided
  buffers, integer and normalized components, sparse accessors, the node tree, materials (color, metal, roughness,
  texture file or built-in image), and animation (step, linear, slerp for rotations, cubic spline) with skinning
  (four joints a vertex): `model.vertices("walk", t)` gives the posed scene. `geometry.obj(path, by_material=true)`
  and `geometry.mtl(path)`: parts by material with their .mtl colors and textures. `tests/test_gltf.py` checks
  every number against one worked out by hand, in `apsi run` and a native build.
- `apsi play GAME`: the game starts again when its code or assets (images, sounds, models) change; a change that
  fails the checker leaves it running and prints why; `--window`, `--borderless`, `--fullscreen` (APSI_WINDOW,
  read by every window). `gfx.window(borderless=true)`; full screen and frameless windows on Linux (X11) too, as on
  Windows. VS Code: Play Game, Play Game in a Borderless Window, Play Game Full Screen. `sys.sleep(seconds)`.
- `use canvas`: 2D drawing without writing a shader (boxes with round corners, circles, ellipses, lines, polylines,
  polygons of any shape, images with a source part, tint and turn, text, transforms), smooth edges, one draw call a
  frame (more than three images: passes); its stages come compiled (`tools/build_canvas.py`, checked in sync).
  `gfx.draw` takes compiled SPIR-V as bytes in `apsi run` as a native build does, so libraries can ship stages.
  `tests/gfx/canvas2d.apsi`: the same pixels in `apsi run` and a native build.
- Shader library: `height_fog`, `filmic` tone mapping, `bloom`, `god_rays`, `motion_blur`, `taa` and
  `particle_fade`; `geometry.Particles` (emit with a round spread, gravity and drag, expiry, camera-facing quads).
  `tests/gfx/effects.apsi` checks each on lavapipe (fog against a 20,000-step integral, light kept by motion blur,
  no TAA ghost) in `apsi run` and a native build.
- Supported processors widened: Intel Core i5-8400 / i5-8500 / i7-8700 and newer (8th gen on), i3 and i9 from the
  12th gen, laptop chips of the same generations (i5-8250U, i7-8550U); the Ryzen 5 3600 beside Zen 3 and newer;
  EPYC Rome (7002) and newer, Xeon Scalable 2nd gen (Cascade Lake) and newer, Xeon 6, Xeon W-2200 / W-3400, AWS
  Graviton5; Google TPU and AWS Trainium as accelerators. No GPU is needed to install; GPU features refuse a card
  below the list and say that the processor runs the work (`device="cpu"`).
- `collide.Physics`: gravity, bounce, Coulomb friction, stacking (warm-started sequential impulses) and sleeping
  for the bodies of a `World`, fast bodies swept; `tests/collide/physics.apsi` checks bounce height, sliding
  distance, a stack of 8, a 400 m/s ball at a 4 cm wall, waking and energy. `World.contacts()` tests the shapes
  inside its sweep: 2,000 bodies 12.4 -> 10.3 ms a frame (native, 2-core VM).
- Measured on the 2-core VM, the same day: the own runtime (native build) against `apsi run --python` on
  `benchmarks/versions/programs.apsi`: every row as fast or faster (matmul loops 3.4 / 4.0 ms, f-strings 13.0 /
  19.3 ms, sort 18 / 106 ms, dict 13.6 / 50.8 ms); the web server (`benchmarks/web/srv.apsi`, one process)
  against Node.js 22 with the same load generator: 72,215 / 53,665 req/s at 64 connections, 76,082 / 50,698 at 256.
- `use pqc`: the forward NTT of ML-DSA reduces once at the end instead of after every butterfly, and signing
  takes the hint's high bits from the check before it (one decomposition fewer a coefficient); ML-KEM's Barrett
  step works in one width. Measured on the 2-core VM, the same C compiled with gcc -O2, best of 5 x 400:
  ML-DSA-65 sign 548 -> 494 us; with ANX, encapsulation 220 -> 212 million instructions for 200. ANX's own code
  is still slower than gcc's here (ML-KEM-768 encapsulation 68 us against 39 us): register use in ANX.
- `tests/test_pqc_attack.py`: 887 attacks on sealed tokens, ML-KEM and ML-DSA at every level (bit flips,
  cuts, extensions, the wrong associated data, context, key, kind or level of key); none accepted, no crash.
- `apsi new NAME --template game`: a player that walks and falls through a level with hit boxes, with 3D sound
  and a test.
- `use collide` (docs/COLLIDE.md): hit boxes fitted to each model (oriented box, sphere, capsule, convex hull,
  triangle mesh, compound); a scene in one call with one hit box per object; contacts (exact for sphere / box /
  capsule pairs, GJK + EPA otherwise), rays and box queries through a tree, sweeps that do not tunnel, sliding.
- `use audio` (docs/AUDIO.md): WAV files (8/16/24/32-bit, float) with their markers, loops and tags; sections by
  marker name; resampling; a mixer with 3D gains, reach (`max_distance`) and equal-power panning; the speakers
  (`audio.output`: ALSA on Linux, waveOut on Windows).
- `pcm_decode(bytes, bits, channels, float)` / `pcm_encode(tensor, bits, float)`: samples between bytes and
  Float32 tensors, both engines; a decoded sound encodes back to the same bytes.
- `gfx.texture` mipmaps by default (trilinear and anisotropic: no shimmer far away); `gfx.window` anti-aliases by
  default (`aa=4`). `mipmaps=false` / `aa=1` give the old behaviour.
- `tests/test_mass_diff.py`: 10,000 generated programs, `apsi run` against native builds (`APSI_MASS_TESTS=1`);
  `tools/test_all.bat` runs every test with it.
- The self-hosted front-end (`--selfhost`) builds with machine code: `@native` and typed functions, `@gpu`
  kernels, `@kernel` shaders and `parallel for` loops get the same LLVM / PTX / SPIR-V code as with the Python
  front-end, and the C is byte-identical (see docs/SELFHOST.md, "Machine code").
- Web server: the C server hands a request to `web.apsi` as a tuple, not a dict; JSON responses no longer copy
  their headers; request ids come from a C builtin (`__hex08`). `benchmarks/web/srv.apsi` under callgrind, the
  same script before and after: 44,608 -> 37,977 instructions per request; 2756 -> 3307 requests/s in that run.
- `app.spa(dir)` (both engines): a React / JSX / Vue / Svelte build with client-side routes. Native static files are
  sent as bytes (images, fonts and wasm were read as text).
- Shaders: `apsi.shader.compile_text(src, name, "hlsl" | "msl" | "wgsl")` writes HLSL, Metal and WebGPU code from
  the same shader language. They are not yet run through dxc, Metal or a browser.
- ANX C: `__FILE__` and `__LINE__`; the `__SIZEOF_*__` macros; its own `<assert.h>`, `<inttypes.h>`, `<float.h>`,
  `<iso646.h>`, `<stdalign.h>` and `<stdnoreturn.h>`.
  - GCC inline assembly for the forms libraries use to look at the processor: `cpuid`, `xgetbv`, `bswap`,
    `pause` and empty barriers. Other assembly is still an error.
  - A parameter's array size may name an earlier parameter (`size_t n, const char a[n]`).
  - A static variable may hold its own address (`static T *p = &p`).
  - Tried on godot-master's third-party C (each file compiled to an object by ANX):
    - all files: zlib 10/10, libogg 2/2, wslay 4/4, minizip 3/3, libtheora 47/47
    - freetype 205/207
    - libjpeg-turbo 56/63: the 7 that fail are fragments that other files include
    - zstd 26/26 and libwebp 125/125 (both need the assembly above)
    - brotli 12/12
    - mbedtls 105/110: the rest need settings from Godot's own build
- **Python libraries in native programs** go through a bridge. `pyimport("any_library")` starts a Python process
  beside the program. Values come back as Apsi values, and other objects come back as handles that act like the
  objects themselves, so the program stays Apsi and only the library runs in Python (docs/NATIVE.md). Needs Python
  and `--allow-ffi`. New runtime calls `__rt_spawn`, `__rt_write`, `__rt_readline` and `__rt_kill` start a helper
  with both pipes.
- A name that Apsi's own stand-in for a Python module lacks (`math.comb`, `os.something`) no longer stops the native
  build: that one name comes from Python through the bridge, and the rest stays native.
- Native files act more like Python's: `writelines`, `seek`, `tell`, `readable`, `writable`, `next(f)`, and
  `open(..., newline="")` / `newline="\n"` keep `\r` as Python does. `open` takes `newline`, `errors` and `buffering`.
- Native `os` adds `getpid`, `kill`, `stat`, `walk` (a generator, as Python's), `rmdir`, `path.getatime`,
  `path.getctime` and `path.commonpath`. A new native `signal` holds the signal numbers and handlers.
- A `SystemExit` nobody catches ends a native program with its code, as Python does, instead of printing an error.
- Native programs: an import cycle works as in Python (each module sees the other's names bound so far, and the
  rest once it has run); `getattr` / `hasattr` use the class's `__getattr__`; `str.maketrans`, `str.translate`
  and `dict.fromkeys`; `list[int]`, `set[str]()` and `C[T]` as type hints; `sys.stdout.isatty()`, `sys.stdin`,
  `sys.path`; `__file__` of the main module is the running program's own file; `re.RegexFlag`.
- Bytes that a Python library returns through the bridge stay bytes (they came back as text).
- Native `zlib`, `gzip` and `atexit` for converted programs: the system's zlib when there is one (the same bytes as
  Python), else Apsi's own deflate and inflate; godot's shader builders now run without Python at all and still
  write their fixtures byte for byte.
- `apsi convert program.c`: C into Apsi through ANX's own C front end (docs/C.md). Types, loops over ranges,
  C's integer division and wrap-around, structs as classes, arrays and indexed pointers as lists, printf as
  f-strings; what it cannot say is refused by line. The programs in `tests/cconvert` print the same as gcc's
  builds on `apsi run` and natively.
- Native `io` (StringIO, BytesIO), `base64`, `textwrap`, `csv` and `urllib.parse` for converted programs, with the
  same output as Python in `tests/native_pystd/text_modules.py`.
- `apsi convert --idiomatic` keeps `b"..."` literals as bytes (they became text).
- `apsi convert --idiomatic`: a name used only inside one block is declared where it is first set (`var ax =
  0.0`, `let k1x, k1v = vdp(x, v)`) instead of `= none` at the top of the function, so a native build keeps it a
  Float; a loop variable read again by a later loop that rebinds it no longer forces `use pycompat`;
  `time.perf_counter()` / `monotonic()` / `process_time()` are numbers of seconds (`clock() / 1s`) as in Python,
  and `time.time()` stays Python's. The user's `hard.py` converted this way prints the same as Python, 50 times
  faster as a native program on this machine (0.106 s against 5.3 s, same run).
- `use pytext`: Python's text of values (None, True, 'strings' in lists, range(a, b)) with Apsi's semantics, on both
  engines; `apsi convert --idiomatic` writes it for programs that print values.
- godot-master's `tests/python_build/validate_builders.py` (its GLES3 and RD shader builders, with `methods.py`
  through the bridge for zlib) built natively writes the same headers as Python, byte for byte, and
  `validate_includes.py` fixes the same includes.
- godot-master's `header_guards.py`, `file_format.py`, `copyright_headers.py`, `purge_cache.py` and `check_ci_log.py`,
  converted and built natively, change the same files and print the same as Python in our test folders.
- Converted Python programs built natively now get Apsi's own `subprocess`, `shutil`, `glob`, `fnmatch`, `platform`,
  `shlex`, `tempfile`, `uuid` and `argparse`, written in Apsi, so they no longer need Python for these modules.
  Test programs that use every one of them print the same as Python.
- `apsi convert` of a folder: a module at the top of the folder is found from every subfolder, as when a build runs
  from the top. godot-master's 132 Python files convert and pass the checker.
- `apsi convert --idiomatic` writes plain Apsi (no `use pycompat`) for more programs, and falls back to Python's exact
  semantics where plain Apsi would differ: Python's exit / interrupt exceptions, error kinds from libraries, files
  opened in binary mode, a file object passed as a value. The program's own modules become `import "x.apsi"`. A call
  into a module that Apsi has its own version of no longer counts as a place to review. On godot-master: 104 of 132
  files plain Apsi, all 132 pass the checker, review notes 423 -> 145.
- SQLite `$N` parameters are sent as plain `?` in order (Python 3.14 rejects numbered `?N` with a list).
- The CPU report reads AVX2 / AVX-512 with cpuid on every Windows version.
- docs/PINN.md: low-precision training with float64 refinement (`precision="bf16"`, `refine`, `stages`).

### Fixed
- ANX: a function whose first block stores an error (a `raise` three calls deep, after inlining) was laid out
  with that block moved to the end, so its code started in the middle and freed a stray pointer ("double free")
  or returned without the error. The entry block now always comes first. Inlining a void function also no
  longer takes its error return for its normal one. Test: `tests/native_aot/deep_raise.apsi`.
- The macOS and Windows runtime builds with ANX failed (`<mach-o/dyld.h>` and `PROCESS_TERMINATE` missing from
  ANX's headers, `realpath` on Windows), so ANX fell back to a C compiler there.
- Native `(-inf) ** 0.5` gave `(inf+infj)` without machine code; it is `inf`, as Python.
- A loop the compiler turns into a function no longer shows up in error traces (`in __toplevel_loop_1()`).
- Native `import "f.apsi"` in a cycle is refused with the same "circular import" message as `apsi run`
  (cycles of `import ... as m`, as in converted Python, still work).
- Security: `apsi build` built into the executable files the program names even when your policy closes them to
  programs (`[protect] read`) or they are secrets (keys, browser profiles), so the built program could read them.
  Those files are never built in now.
- `build(..., target=...)` left the process building for that target (and `APSI_TARGET` set): every later build
  in the same process was a cross build. The process's own target comes back after the build.
- The converted ANX C compiler (`anx_cc`) tried to start Python worker processes through the bridge; it uses one
  process again.
- Native: a comprehension inside another one that reuses its variable name (`[v * sum([v for v in xs]) for v in
  ys]`) read the outer variable inside the inner one. Found by the generated tests. Both front-ends.
- The Windows build of the runtime did not compile (`realpath` in `__file__`'s code, `PROCESS_TERMINATE` missing
  from ANX's headers for `os.kill`); a new test builds for Windows with ANX on every machine.
- Native `str.title` / `capitalize` / `swapcase` / `isupper` / `islower` changed only ASCII letters
  (`"héllo".upper().title()` gave "HÉllo"); they follow Unicode now, as `apsi run`. Found by the generated tests.
- Native `band` / `bor` / `bxor` / `bnot` raised TypeError for Ints past 64 bits; they now give the exact result,
  as `apsi run`.
- ANX: LICM could move a value out of an outer loop when an inner loop's new preheader held it (an LZ77 match
  finder with lazy matching built wrong). Tail duplication copied a loop header whose phi took a value made
  around it, losing that value (Adler-32's `n -= k` crashed). Both cases are in `tests/test_anx_loops.py`.
- `apsi convert --idiomatic`: `"%s" % x` became an error at run time; it is an f-string now. Printed values follow
  Python's text through `use pytext`.
- Undefined names in rarely used error paths (`CompileError` in GPU kernel errors, `LinkError` with
  `APSI_ANX_LD`) are now the real error kinds; dead branches and unused imports removed.
- Native `getattr` / `hasattr`, import cycles, `__file__`, files left open: as Python (see above).
- Native `grad(f, wrt)` and `value_and_grad(f, wrt)` ignored `wrt` and always differentiated the first
  argument (`grad(loss, [0, 1])(w1, w2)` gave the gradient for w1, indexed by row). `wrt` is now an index or a
  list or tuple of them, as on the Python host.
- An exception class of your own made from a built-in one (`class Plain(ValueError)`) has the built-in
  kind in machine code too (`e.kind` is `ValueError`, as with the Python host).
- `@native` functions returning a constant pair (a function whose result is a struct constant) stopped ANX with
  an assertion, so the whole function quietly ran as ordinary code: matmul 512 in `@native` loops took 41-50 ms
  in a built program. Now it is machine code again: 8.4 ms (the Python host's LLVM build: 11.2 ms, same machine).
  `APSI_ANX_TRACE=2` prints the whole report when ANX leaves a function to the ordinary body.
- `[-0.0, 0.0]` printed `[-0.0, -0.0]` in machine code: ANX's value numbering took -0.0 and 0.0 for the same
  constant. Now they stay apart (`sorted([-0.0, 0.0, -0.0])` keeps its order, as Python).
- `for` / `while` ... `else`: the else part was dropped in machine code.
- The self-hosted compiler writes the same C as the reference again (top-level loops as functions): 394 of 394.
- Sets compare as subsets (`<`, `<=`, `>`, `>=`) in the own runtime, as in Python.
- `cload()` finds the C functions built into a program on Windows too (a table of them, Windows exports none).
- `sci.minimize(method="bfgs")` on the Python host, with the strong-Wolfe line search (as the own runtime);
  `pinn.stages` starts a stage again from other weights when it learns nothing.
- `x ** y` with a negative `x` and a fractional `y` is a complex number on both engines (as Python), and
  `0.0 ** -1.0` raises ZeroDivisionError.
- `space.lambert` raised through an undefined `fail()`, and on the Python host a negative value reached `** 1.5`.
- Windows: with `APSI_UNBUFFERED` set, programs built by ANX ended at once (ANX's `stdio.h` had glibc's buffering
  constants); a global's address held across a call was read from an unwritten stack slot.
- ANX: two new blocks could get the same label (a jump to the wrong block).
- `a += b` on a list or bytearray changes it in place on the Python host too, so other names for it see the
  change (as Python; it made a copy), and `list += tuple` works.
- Own runtime: a big integer shifted by 0 raised "shift count too large".
- Own runtime: `next()` on a generator expression returned garbage (the expression was a list; it is an iterator
  now, and `next()` of something that is not an iterator raises TypeError, as Python); `"x".startswith(tuple)`
  read a tuple as text (garbage, never true).
- Python host: `int.from_bytes`.
- `apsi build --native --target windows` from Linux: native functions were made by LLVM as ELF (the target named
  no processor), the build then failed and quietly fell back to clang; now ANX makes them as COFF.
- ANX COFF objects with more than 65,535 relocations in a section (a large program in one object) are written
  with IMAGE_SCN_LNK_NRELOC_OVFL, and ANX's PE linker reads them (the build failed).
- Self-hosted front end: a module imported by another took the importer's set of possibly-unbound names.
- apsi_native.exe on Windows looked for ANX's C headers where it was built (APSI_ANX_INCLUDE: the ones beside it).
- A large program built in parts (over 2,500 lines of C) that used `import "file" as m` gave each part its own
  table of module objects, and only one of them was kept from the collector: the table is shared now.
- apsi_native splits a large program the same way and keeps each part by its text (it ran out of memory
  compiling apsi_native itself in one piece).
- `apsi build` put a program's built-in files list inside a string constant when the program held C code as text
  (the build then failed); `math.copysign(x, -0.0)` divided by zero in native programs; ANX's headers lacked
  clock_nanosleep, sched_setscheduler, mlockall, SetWaitableTimer and GetThreadPriority (a warning on every
  runtime build).

### Security
- `app.run`, `netgame.host` and `hub.serve` open a port only with `--allow-net`: the default profile reaches the
  internet but opens no port to others (it did before). The examples print how to start their servers.

### Tools
- `apsi web DIR [--api app.apsi] [--spa] [--reload]`: any front-end (plain HTML, JSX through Babel in the page, a
  React / Vite / Vue build) served with an Apsi program's functions at `/api/<name>` on the same port; client-side
  routes get `index.html`; the page reloads when a file changes (docs/SERVER.md).
- `python -m apsi` prints where a crash in machine code happened; on Windows no "Python has stopped working"
  dialog waits for a click (`APSI_CRASH_DIALOG=1` keeps it).
- `APSI_UNBUFFERED=1` (or `PYTHONUNBUFFERED`) makes built programs write every line at once; the test runner sets
  it, and a stalled graphics-card run stops after 5 minutes (`APSI_TEST_GPU_TIMEOUT`).

## 3.09.5 — machine code by default, games with real materials, physics to 1e-10, trusted libraries (19 December 2026)

### Added (December 2026)
- Plain code as machine code: top-level loops become compiled functions; recursive functions without type hints
  (a stack check hands deep recursion to the ordinary body: RecursionError, not a crash); functions with no
  parameters; signed division and remainder by a constant through a multiply.
- gfx: `texture(repeat=, mipmaps=, bits=)`, `surface()`, anisotropic filtering, `save()` (PNG); `use geometry` (shapes,
  .obj models, tangents, materials per vertex, procedural textures); shader library `surface_normal(_grad)`,
  `parallax`, `triplanar`, `environment`, `aa_roughness`, post passes; `sample_grad` in the shader language;
  `gfx.place` / `gfx.transform`; a frame profiler (`APSI_GFX_PROFILE=1`); files a program loads are built into the
  executable.
- pinn: `fit(precision=)`, `refine()` (float64 BFGS), `stages()`; sci: `minimize(method="bfgs")`, strong-Wolfe line
  search.
- `use space` (orbits, Lambert, J2, frames, rocket equation); `use plot` (SVG charts).
- precision: TF32, MXFP8/6/4, MXINT8, NVFP4.
- Libraries: signatures, pinned publisher keys, typosquat check, release cool-off, security levels, `.venv`.
- rt: absolute-deadline waits and real-time priority.
- SHA-256 on SHA instructions; faster ML-KEM and ML-DSA arithmetic.
- `apsi convert` writes a new folder; `apsi build` writes to `build/`.

### Fixed (December 2026)
- gfx: the sky could show a black wedge where the far plane cut a sky box; post passes no longer soften the
  picture; parallax edges no longer step or crawl at a distance; `apsi run --python` could not build gfx with ANX.
- `apsi install`: a version in the lock file is used only when it satisfies the requested version.

### Changed
- ANX is the default tool chain end to end: `apsi run` and `apsi build --native` compile the program and the runtime
  with ANX C and ANX x64 and link with ANX's own linker (ELF on Linux, PE on Windows); no C compiler, LLVM or system
  linker is used unless chosen (`APSI_BACKEND=c`). `apsi run` waits for ANX's build from the first run
  (`APSI_RUN=background` gives the old first run on the Python host). See docs/ANX.md.
- NumPy and llvmlite are no longer required: Apsi's own tool chain needs neither. The Python host (`apsi run
  --python`, tensors in the REPL) needs NumPy (`pip install apsi[host]`); LLVM is the `llvm` extra. Python 3.11 is
  supported again (a build-and-run check with 3.11, 3.12, 3.13 and 3.14 on Linux; the test suite runs on 3.13).
- `apsi security unlock all` lifts every restriction except `secrets`, `protected`, `net-guard`, `overwrite-guard`
  and the new `sandbox` (lifted restrictions reach `--sandbox` runs too): those are lifted only by name with
  `--force`. The default profile reaches the internet; private, loopback and link-local addresses still need
  `--allow-net=HOST`.
- The REPL's first line says which native compiler is in use (`native: ANX`).
- Windows: right-click > "Run with Apsi as administrator" on .apsi files (both installers).

### Added
- ANX x64: whole-vector code for GCC vector types (SSE / AVX: one instruction per 16 / 32 bytes, broadcasts, wide
  copies), register-blocked micro-kernels for the matrix product and the dot product (AVX, FMA3 when the processor
  has it), 64-bit twins of 32-bit loop counters (C's signed `int`: `nsw`), scaled addressing for C's pointer
  arithmetic, floats in registers, shorter instruction encodings. Measured on this 2-core Linux machine (one Apsi
  program built with ANX and with gcc -O3 -march=native, run alternately three times): 512 x 512 float64 matmul x10
  59.7–69.2 ms against 48.6–51.7 ms (before: 1217 ms), float32 25.1–30.8 against 22.9–24.9 ms (before: 3219 ms),
  2048 x 2048 float64 matrix-vector x50 49.3–62.3 against 44.6–50.6 ms (before: 355 ms).

### Fixed
- ANX C: `static _Thread_local` variables inside functions were one shared variable (the parallel matrix product
  wrote one buffer from every thread: wrong results with more than one thread).
- ANX x64: a branch on a 128-bit compare compared only the low 64 bits (Ints past 64 bits came back wrapped).
- ANX x64: a load or store of another type than an alloca's was taken as its value (punned structs); a jump
  threaded past a block left a phi further on without its value (bytes.find gave -1); Apsi's vector loops took C
  loops they were not made for (LU decomposition, solve()).
- `round()` of a quantity in compiled programs (it gave the bits of a pointer); it keeps the unit, as `apsi run
  --python` does.

- gfx windows: two frames in flight (a frame is submitted and shown without waiting for it; its buffers live until
  its slot comes round). On lavapipe the frame time did not change measurably (0.82 vs 0.85 ms best of 3: the
  "card" is the same processor); on a real card it lets the processor prepare the next frame meanwhile (not
  measured yet).
- gfx: the render targets and framebuffers are kept while the size stays the same: a 320 x 240 window frame on
  lavapipe went from 1.43 to 1.05 ms (best of 3 runs of 3000 frames each, same machine).
- `use netgame` (docs/NETGAME.md): UDP game networking in both engines: hybrid X25519 + ML-KEM-512 handshake with an
  optional key, every packet sealed with ChaCha20-Poly1305 with replay protection, cookies against spoofing and
  amplification, unreliable and reliable ordered messages of any size (tested with 30 % and 50 % packet loss),
  delta compression, round-trip time and loss per player.
- `gfx.window`: native windows (X11, Win32) with keyboard and mouse input, presented through a Vulkan swap chain
  (resizes, vsync or lowest-latency modes, sRGB); both engines, checked by screenshots under Xvfb
  (tests/test_gfx_window.py). Not run on Windows yet; no macOS window yet.
- gfx: reverse-Z (`perspective_reverse_z`, `reverse_z=true`), camera-relative vertices for big worlds, quaternions
  and transforms; 2D: `ortho2d`, `sprite`, alpha / additive blending, `depth=false`, 2D lights and soft shadows
  traced through an exact distance field (`gfx.sdf`, `shadow_2d`). Both engines, tests/test_gfx.py.
- `round(x, digits)` is machine code (ANX / LLVM) instead of leaving the function to C; both engines now agree
  with Python: round(2.5, 0) == 2.0, round(7, 2) == 7, round(1250, -2) == 1200 (the Python host gave 2 / 7.0, the
  compiled runtime ignored negative digits for Ints).
- `use gfx` (docs/SHADERS.md, "Drawing"): `@vertex` / `@fragment` stages drawn through Vulkan offscreen into float
  (HDR) pictures and depth maps; a shadow-map pass then a lit PBR pass works on lavapipe (tests/test_gfx.py). The two
  stages share one resource numbering and their interface is checked. Textures and shadow maps stay on the card
  (`gfx.texture`, `keep=true`); the same drawing works in `apsi build` and `apsi build --native`. apsi_vkdefs.h grew the graphics part of the
  API; every struct's layout is checked against vulkan_core.h (tests/test_vulkan_defs.py).
- `apsi security` (docs/SECURITY.md 1): lift any of Apsi's restrictions on programs one by one, several or all,
  for a while (`--for 2h`) or until `apsi security lock`; logged in ~/.apsi/security.log, announced on every run,
  never under `--sandbox`, and ~/.apsi stays closed to programs. Every permission error names what would lift it;
  `apsi security log` shows the changes and what ran while something was lifted.
- A `hint:` line under common uncaught errors (missing file, refused connection, division by zero, endless recursion,
  full disk ...), the same on both engines; `{` after `fn f(x)` and `nul` / `nullptr` get their own explanation.
- `use pqc` (docs/SECURITY.md 0b): ML-KEM (FIPS 203) and ML-DSA (FIPS 204) at levels 1 / 3 / 5, and layered
  seal / open (X25519 + ML-KEM key exchange; Ascon-AEAD128 inside ChaCha20-Poly1305), in Apsi's own C, checked against
  NIST's ACVP vectors (720 ML-KEM / ML-DSA cases), RFC 7748 and the Ascon KAT.
- GPU code in Apsi (docs/SHADERS.md): `@kernel`, `@vertex` and `@fragment` functions compiled by Apsi itself to
  SPIR-V (Vulkan, every vendor) and GLSL 4.50 (OpenGL), with a lighting library written in the same language (PBR,
  PCF / PCSS soft shadows, ACES / Reinhard HDR tone mapping, sRGB, normal maps, fog). Kernels run through Vulkan
  from compiled programs (`saxpy(n, 2.0, xs, ys)`), on the processor without a device.
- ANX for AArch64 (ARM 64-bit): `apsi build --native --target aarch64-linux-gnu` makes ARM machine code with no
  LLVM (the native test programs pass under qemu-aarch64).
- ANX (Apsi Native eXecution): the name of Apsi's own back end and runtime. `[build] backend = "anx"` (or
  `"apsi"`) picks it; it is the default on x86-64. New in it: memory-aware load motion and merging, range-based
  removal of overflow and index tests, number arguments in registers, one-level opening of small recursive
  functions, and a per-function choice among pass variants (NATIVE.md, "ANX").
- Apsi's own x86-64 back end is the default way to make machine code. LLVM is the second choice: set
  `APSI_NATIVE_OBJ=llvm` / `clang`, or `[build] backend = "llvm"` in apsi.toml. It is also used on ARM.
  `tests/test_native_aot.py` passes with both back ends.
- `crypto.encrypt` / `crypto.decrypt`: authenticated encryption (ChaCha20-Poly1305, RFC 8439) of Str or bytes, with
  `aad`.
  - `crypto.new_key()` makes a key, and `crypto.key_from_password()` derives one with scrypt.
  - The host and the own runtime use the same token format, and each opens the other's tokens.
  - The host's code is checked against the RFC's test vector and against the `cryptography` package.
- More code becomes machine code in own-runtime builds:
  - tensor parameters (read and written);
  - lists the function sets in place;
  - lists built by append loops, and Int comprehensions;
  - `xs.sort()`;
  - struct values made and used inside the function, with their fields as locals;
  - `raise`, `assert` with a message, and `try` without `finally`, which run the ordinary body again when they fire;
  - top-level number constants;
  - parameters with no sign of their type (a Float version and an Int version).

  Measured on the same 2-core machine:

  | Case | Before | After | CPython |
  |---|---|---|---|
  | 1M appends plus filter | 30.5 ms | 2.5 ms | 67 ms |
  | 300k structs with a method | 40 ms | 0.2 ms | 56 ms |
  | Tensor matmul loop 200³ | 4.7 s | 1.6 ms | — |
- Apsi's x86-64 back end:
  - AVX vector loops, 4 lanes and unrolled to 8, when the processor has AVX;
  - tail duplication;
  - better phi coalescing.

  On the converted benchmark it now runs as fast as LLVM: 0.099–0.104 s, against 0.097–0.103 s for LLVM and
  0.099–0.101 s for clang (collatz 0.064 s → 0.055 s).
- Runtime: string `+`, `str(int)`, `",".join(list)` and `split` with one allocation per string; `str(x)` and `len(x)`
  call the common kinds directly; `d[k] = d.get(k, c) + r` looks k up once; numbers skip the object checks of
  `a_binop`. Measured on the same machine, minimum of 9 runs:

  | Test | Before | After | CPython |
  |---|---|---|---|
  | dict word count | 29–31 ms | 21.4 ms | 31.4 ms |
  | `str`/`join`/`split` | 45–48 ms | 36.3 ms | 34.1 ms |
- x64 back end:
  - loops laid out with the test at the bottom;
  - `a and b` conditions split into two jumps;
  - `it += 1` under `it < n` without the overflow check;
  - VEX three-operand float arithmetic;
  - constants folded (`x * 1.0`, `x * 2.0` → `x + x`, `0.5 * 0.001`);
  - sums of squares known non-negative, so `** 0.5` drops its `-inf` test;
  - loop constants kept in registers.

  - functions passed by address (parallel chunks) are built with the C calling convention.

  Independent top-level loops now run on all cores. The Mandelbrot task on 2 cores: 6.9 ms with LLVM's
  single-threaded code, 3.9–4.3 ms in parallel, the same result. `tests/native_aot/auto_parallel.apsi` checks
  1 and 2 threads against `apsi run --python`.

  The 5-task benchmark, minimum of 25 interleaved runs: x64 87.4 ms, LLVM 86.6 ms (nbody 9.2 / 8.9, mandelbrot
  7.2 / 6.9, jacobi 3.4 / 3.2, vanderpol 16.1 / 16.1, collatz 51.5 / 51.5).
- Apsi's own x86-64 back end (`apsi/native/x64.py`, `x64opt.py`): LLVM IR to ELF / COFF object files in Python,
  with an optimizer (inlining, mem2reg, folding, DCE, jump threading, GVN, LICM, loop-counter check removal) and a
  code generator with linear-scan registers, phi coalescing, addressing modes, `jo` checks and SSE2 map loops; used
  when neither llvmlite nor clang is available or with `APSI_NATIVE_OBJ=apsi`. Same output as clang's code; the
  converted 5-task benchmark: 0.110 s (LLVM 0.096 s, plain C 1.40 s). COFF links with MinGW, not run on Windows.
- Own-runtime builds no longer need llvmlite: the IR builder (llvmlite.ir, pure Python, BSD) is bundled and the
  object files are made by the clang that builds the program when llvmlite is missing (`APSI_NATIVE_OBJ=clang`
  forces it). test_native_aot passes both ways.
- `apsi export app.apsi --to c -o DIR`: the program as a standalone C project (program.c, the runtime, build.sh,
  build.bat) for any C11 compiler; tested: built with cc, same output as `apsi run --python`.
- `apsi run --fast` / `APSI_NATIVE_FAST=1` / `@native("fastfp")`: float sums in machine code may be reordered (SIMD,
  several accumulators, FMA) while Int overflow checks, NaN and infinity stay exact; a compute-bound float loop:
  22.7 ms -> 4.1 ms.
- `generate(model, params, ids, n)` in `use layers`: greedy writing with a KV cache (keys and values of every
  attention layer kept; rotary and learned positions continue from the cache). The same tokens as recomputing the
  whole text per token; 300 tokens: 6.80 s -> 0.29 s (own runtime), 6.47 s -> 0.41 s (`--python`). The LLM examples
  (47, cookbook 6) use it.
- **Functions without types become machine code** in programs built with the own runtime: parameter types are read
  from the body (`range(n)`, `n % 2`, `x * 1.5`) and checked at each call; float lists made inside the function
  (`[i / 10.0 for i in range(n)]`, `[0.0] * n`) are arrays of machine numbers; any other argument, an Int past
  64 bits or an index error runs the ordinary body, so results do not change. Python code converted by
  `apsi convert` (a 5-task benchmark: n-body, Mandelbrot, Jacobi, Van der Pol, Collatz) went from 2.14 s to 0.10 s
  on the Linux test machine, with the same printed results as CPython. A parameter that is only read as a list
  (`for x in xs`, `xs[i]`, `len(xs)`) is read in place when every item is a Float: the sum-of-squares loop of
  docs/BEST-PERFORMANCE.md went from 17.5 ms to 1.4 ms, bit for bit the same sum. A list of Ints is read the
  same way (a second compiled variant); items keep Python's rules (an Int product past 64 bits goes to the ordinary
  body and becomes a big Int, `x // 0.0` raises).
- `x ** 0.5` in machine code is a square root (one rounding, as exact as `pow` or more; `(-0.0) ** 0.5` and
  `(-inf) ** 0.5` as Python gives them); `Float.hex()` and `Float.is_integer()` in the own runtime.
- `tests/native_aot/threads_bit_exact.apsi`: sums, dot products, means and matrix products bit for bit equal with
  `native_threads(1)`, `(2)` and `(8)`; docs/NATIVE.md explains why (256 chunks fixed by the length, combined in order).
- Tensor parameters with size names (`x: Tensor[n, f64]`) bind `n` in the own runtime as under `apsi run --python`.
- **`apsi run` uses Apsi's own runtime by default**: the program is compiled to machine code once (cached) and runs
  without Python; a first build longer than `APSI_BUILD_WAIT` (3 s) goes on in the background while that run is made
  on the host; programs that need Python, stdin and host-only options run on the host; `--python` / `APSI_RUN=python`
  choose the host. Both engines enforce the same policy (Apsi Guard, file scopes from the program's folder,
  protected and credential locations, `--allow-net` hosts and blocked addresses, `--allow-env` names, the wiper
  monitor, `--timeout`) and print the same error reports (file as given, line, column of the operator / `[` / key /
  attribute, words, folded call trace).
- **Your own policy** in `~/.apsi/policy.toml` (`apsi policy init`, `apsi policy show`): grants for every program,
  folders and hosts closed for good, the wiper monitor's limit; a project's `apsi.toml [policy]` can only make a run
  stricter (a grant there is refused). `drop_permissions()` gives permissions up for the rest of a run. Both engines.
- **A new matrix product on the processor** (one implementation for float64 and float32, chosen by shape): B is
  packed by every core; a row of A times B, A times a column, a thin inner size and products with a few columns are
  streamed without packing on all cores; A and B can be transposed or strided and C strided, so backpropagation's
  `g @ B^T` and `A^T @ g` make no transposed copy; batches of products of any sizes share the cores
  (`a_gemm_batch_*`). Checked against a plain triple loop on 591 random shapes (tests/test_gemm.py).
- **On the card**, large products use 128 x 128 tiles with 8 x 8 results a thread (`k_gemm128`); small and thin ones
  keep 64 x 64 tiles.
- **Large native builds in parallel parts** with a per-part cache: a one-line change rebuilds only its part.
- **One `device=` / `precision=` setting** for training (`"gpu"`, `"cpu"`, `"auto"`; `"fp32"`, `"bf16"` …) in
  `use llm` (create, train, finetune; saved with the model), `layers.fit` and `pinn_fit`, with `device()`,
  `precision_of()`, `APSI_DEVICE` / `APSI_PRECISION` and `apsi.toml [run]`; results and logs say what was used.
- **CPU report** in the training log: threads, vector unit, GFLOP/s reached and the share of the processor's peak
  (`cpu_peak()`).
- **`apsi build --native` report** of what was rebuilt and what came from the cache, with times; an unchanged
  program's executable comes from the cache.
- **`tests/handoff_check.py`** (stage `handoff` of `tests/run_all.py`): every point of the 3.09.5 list, PASS / FAIL /
  SKIP with the reason.
- **`BUILD_AND_BENCH_APSI_3.09.5.bat`** (packaging/windows) and a check of the Linux `.sh` installer in
  `tools/check_release.py`.
- **Names in code are English**: another script in a name is an error (Greek letters and math marks are allowed).

- **A self-hosted front-end**: the lexer, parser, checker and C code generator written in Apsi
  (`apsi/selfhost/`), compiled by Apsi's own runtime into `apsic`. It gives the same tokens, trees, errors and C,
  byte for byte, as the Python front-end on every program of the repository, and compiles its own source to the
  same C. `apsi build --native --selfhost` / `APSI_FRONTEND=selfhost` build with it; typed C (unboxed int64 /
  double for functions with Int / Float / Bool parameters) stands in for LLVM. See [SELFHOST.md](docs/SELFHOST.md).
- **Servers for heavy load**: HTTP/2 (TLS with ALPN, cleartext with prior knowledge); 10,000 keep-alive connections
  and 1,000 WebSockets with 0 errors on a 2-vCPU VM; `processes=N` / `"auto"`; overload shedding (a quick 503 with
  `Retry-After` when an event-loop round runs past `shed_after`, default 0.5 s) and a cap on connections per client
  (`max_per_client`, default 1,000; loopback exempt); answers sent in the same loop round; SQLite statements reused
  in place; `Result.dicts()` and JSON made in C. On the realistic shop API at 3,000 requests/s (32 connections,
  same VM, back to back with Node.js 22): p99 2.5–4.0 ms (Node.js 2.2–3.6 ms; before these changes 4.2–8.4 ms).
- **rt vision**: light taken out per tile, from the neighbouring tile and as a gain; shadows told apart from
  objects; a 3×3 majority vote; the scene learned again when all of it changes; ghosts of what stood in the scene
  while learning gone after `ghost` frames; people side by side split at the valley between them or by `aspect`;
  parts of one body joined; occluded tracks kept with their ids; sudden turns followed. The same answers natively and
  under `apsi run`. `rt.background(device="gpu")` keeps the model on the card.
- **On the card**: `argmax` / `argmin` (first index on a tie), `std` / `var` with or without an axis.
- **Cache limits**: native builds (the runtime's objects, linked programs, parts, programs `apsi run` built) stay
  under `APSI_CACHE_MB` (default 4096), least recently used first; `apsi cache` shows them as `builds` and
  `apsi cache clean` removes what is past the limit.

### Fixed (found in 2.6.6)
- `apsi run`'s background -O3 build had been removed by mistake (`_aot_full` was called but no longer defined): a
  program built by `apsi run` stayed at the quick -O1 build. It is back, and the -O3 build replaces the quick one.
- **Model files keep empty layers:** `.apsim` (also sharded) and `.apsipkg` keep empty records and lists, so a model
  with activation layers loads back with all its entries (host and own runtime).
- **`load_params` refuses the file of another model**, naming the first parameter whose path or shape differs;
  `save_params` / `load_params` work on the own runtime (.npz, readable by NumPy).
- **Structs wherever library code takes user objects** (rl environments, callbacks, handlers): fields and methods
  are plain attributes on the Python side.
- **Errors at the exact place:** an expression inside an f-string reports its real line and column; with several
  calls on a line, the call that failed (host, interpreter and own runtime).
- **`--env-file` errors** are Apsi errors with an exit code, never a Python traceback.
- **CSV:** a short row gives null for its missing fields and never changes the table's columns; a row longer than
  the header is an error naming the row.
- **Async without Python:** `import asyncio` gives Apsi's own event loop under `apsi run` too (no `--allow-python`,
  no Guard finding); `await`, `async with` and `async for` work in the interpreter engine; `async with` / `async for`
  in native programs.
- **Apsi Guard:** loading a `.env` file through `use env` is not credential access.
- **`except NAME`** where NAME is not an error type is a TypeError at the `except` with the right form
  (`except Exception as NAME:`), the same on every engine.
- **`read_bytes` / `write_bytes`, `save_npy` / `load_npy`** are built in (host and own runtime).
- **Types:** every dtype name Apsi prints (`float64`, `int64`, `bool` …) and every printed type
  (`Tensor[2x2, float64]`, `None`, `Range`, `Module` …) is accepted in every type position; type aliases
  (`type Vec3f = Tensor[3, float32]`).
- **Destructuring everywhere:** tuples and lists (nested), records / structs / dicts by field (`{x, y: q}`), `_`,
  `*rest`, in `let`, assignment, `for`, comprehensions, `with`, function parameters, lambdas and `match`; a wrong
  count is a ValueError at the pattern naming both counts.
- **`:doc value_and_grad`** and every autodiff function document themselves fully (returned shapes, errors, tested
  examples); `:doc` shows public names only and lists a module's members.
- **The `python` module** is real and documented (`pyimport`/`import_`, `pyfrom`/`get`, `call`, `eval`,
  `pymodule`, `version`, `to_py`, `from_py`, `to_torch`, `from_torch`); every Python permission error names the
  exact flag.
- **"Did you mean"** only names something that exists in that place and works there.
- **`apsi audit`** prints the exact flags: constant arguments are evaluated, `--allow-python=all` where a module needs
  it, hosts and variable names; values known only at run time are named with their line.

## 2.6.6 — a new architecture: native programs with Apsi's own runtime, C and C++ next to Apsi, Python habits that just work (2 December 2026)

### A new architecture: native programs
- **`apsi build --native`:** a program compiled to C and machine code with Apsi's own runtime (values, collector,
  exceptions, generators, units, tensors, automatic differentiation, GPU) and the standard library written in Apsi.
  The executable contains no Python. The checker runs first. Output and error reports match `apsi run`.
- **The C toolchain comes with Apsi** on Windows (trimmed llvm-mingw in the installer, fetched once in a source
  checkout); `apsi toolchain` shows the compiler.
- **Native tensors:** float64 / float32 / int64 / bool, NumPy broadcasting and indexing, views for `reshape`,
  packed matrix products on every core, vectorised `exp` / `tanh`, buffers reused in place and recycled.
- **Gradients:** `grad` / `value_and_grad`, gradients of gradients, trees of parameters.
- **GPU in native programs:** `to_gpu` / `to_host`, Apsi's kernels as PTX built in, only the driver needed.
- **Standard library in Apsi:** `nn` (dense, `conv2d`, pooling, LSTM, GRU, batch norm, losses, optimizers,
  schedules, `train`), collections helpers, `evolve` integrators (euler, midpoint, rk4, symplectic, verlet, rk45),
  `physics.constants`.
- **`match` and `evolve`** in native programs; `u.<unit>` values; tensors with units.
- **Graph networks and mixtures of experts in native programs:** `layers.graph` / `batch_graphs`, segment
  sum / mean / max / softmax (`segment_sum` in C with its gradient), GCN, GraphSAGE, GAT, GIN, GINE, graph pooling,
  `moe` and `transformer_block(ffn="moe")`, `fit(graph=)` and `fit_batches`; same results as `apsi run`.
- **More of `layers` in native programs:** long-range graph layers (`graph_transformer`, `global_attention`,
  `mix_hop`, `graph_memory`, `pick_rows`, `hgt`, `typed_linear` / `typed_norm`, `k_hop`, `hop_distances`,
  `eccentricity`, `graph_transformer_net`), `dag` with merges, `siamese`, `autoencoder`, `vae`, `scale`, `bilinear`,
  `grad_scale`, `checkpoint`, `tied_output`, `model_state`; `describe()` and `summary` print what `apsi run` prints.
- **Long runs on several cards:** `steps=`, `checkpoint=`, `save_every=`, `resume=`, `callback=` and `state=` in
  `fit_batches` on several cards; a checkpoint keeps every weight by its place in the model, so a run resumes on
  another number of cards, or moves between one card and several; `adamw(state="bf16")` halves the optimizer's memory
  on several cards too (12 bytes per parameter without the protections that are on below 2 B).
- **Data-center cards are not paced:** B200, H100, A100, L40 and the like run at their own limits unless
  `APSI_GPU_TEMP` is set.
- **Sealed packages:** opening a package can only make Apsi's own layers. Before, a package sealed with the right
  key could name any class in a module that Apsi imports, such as a process. Publisher signatures (Ed25519:
  `new_signing_key`, `pack_model(sign=)`, `load_package(signer=)`, checked by `package_info` without the key) and
  `expires=`. Watermarks per copy (`watermark`, `watermark_check`, with or without the unmarked weights). The library
  built from a package checks the signature and offers `as_torch()`.
- **Model server keys per client:** `api_key=` takes a list of keys or `{key: requests per minute}`; each client has
  its own limit (429 with Retry-After), `/metrics` counts requests per client. A failure inside the model is logged
  on the server and no longer sends its details to the client.
- **Native programs match `apsi run` on the examples:** every program in `examples/` is built natively and its output
  compared with `apsi run` (`tests/example_parity.py`). Fixed on the way:
  - `segment_sum` read uninitialised memory, so graph models (GCN, GAT …) gave random results after a long run;
  - deep recursion crashed the program: it is now `RuntimeError: maximum recursion depth exceeded`, which can be
    caught (in generators too); the main stack is 256 MB;
  - `@memo` remembered nothing natively;
  - layer weights start from the same numbers as `apsi run` (25 layer kinds, bit for bit), so training matches;
  - units in `linspace`, `arange`, `full`, linalg, `solve_ivp`, `find_root`, `bisect`, `curve_fit`,
    `power_spectrum`; `.value` / `.magnitude` / `.unit`, `dim()`, `unit()`, `magnitude()`;
  - `x ± s` measurements, `a ~= b`, `@precision(exact)` fractions, `@precision(f32)`, `exact()`, `to_float()`;
  - Apsi checkpoints with units, compressed tensors (int8 / int4 / fp8 / fp6 / fp4 / bf16 / uint8), shards and
    signatures, readable by either engine; `quantize_model`, `load_safetensors(dtype=int8)`; GGUF files byte for
    byte as `apsi run` writes them (`save_gguf`, `gguf_info`, `load_gguf`);
  - `open_tensor` (a .npy file mapped into memory), `load_tensor(mmap=true)`, `flush`, `@disk_cache`;
  - `args()`, `einsum`, `slice`, `vars`, `dir`, `issubclass`, `security_policy`, `gpu_info()` as a record,
    `devices()`, `to_gpu` without a GPU, `summary()` as a table, `predict(graph=)`, `dtype=bool`.
- **Permissions in native programs:** a native program has the permissions `apsi run` gives: files by default; the
  network, environment variables and C libraries only with `--allow-net`, `--allow-env`, `--allow-ffi` or
  `--allow-all`, given to `apsi build --native` or on the program's own command line (`args()` does not see them);
  `--sandbox` takes all away; `permissions()` lists them.
- Worker threads leave one core to the operating system and run below normal priority.
- **The standard library in native programs:** `linalg` (LU, Cholesky, QR, symmetric and general eigenproblems,
  SVD, least squares), `stats` (every distribution, test and model of `apsi run`, the same results), `sci` (FFT,
  quadrature, interpolation, roots, L-BFGS, curve fitting, stiff and non-stiff ODE solvers, einsum), `data`
  (pipelines), `layers` (MLPs, CNNs, recurrent layers, attention with grouped-query heads / RoPE / QK norm,
  transformer language models, `fit`), `models` (safetensors and `.apsim` checkpoints, interchangeable with
  `apsi run`), `web` (an HTTP/1.1 server on Apsi's own event loop), `crypto` (SHA-2, SHA-3, BLAKE2, HMAC, scrypt), `special`, `signal`, `config`, `env`, `log`,
  `physics` (constants, formulas with units, fields) and `pde` (heat, waves, advection, Poisson, Navier–Stokes, CG), `mechanics`, `precision`, `lab`, `sys` / `gpu`, `tokens`, `dataframe` (group-by, joins, sorts and CSV parsing in C), `db.sqlite` (on the system's SQLite library), `db.postgres` and `db.redis` (in Apsi on native TCP), `quantum`, `medical`, `rl` (environments, PPO, DQN, REINFORCE, DPO / IPO / GRPO, MCTS, beam search), `layout` (C structs, bit fields, register maps, C headers), `scale` (training and inference plans), `parallel` (tasks on stacks of their own, channels, locks, atomics), `ffi`, `torch` (PyTorch's layers, losses, optimizers, schedulers, DataLoader and state dicts), `hp` (decimals of any precision in the runtime: Python's decimal arithmetic, rounding and text), `net` with `http_get` / `http_post_json` (WinHTTP on Windows, OpenSSL elsewhere).
- Native complex numbers and complex128 tensors: `complex(a, b)`, arithmetic with broadcasting, `@`, `sum` / `mean`, `abs` / `exp` / `log` / `sqrt` / `sin` / `cos`, `.real` / `.imag` / `.conj()`, indexing, printed as `apsi run` prints them; FFTs return them, with exact twiddle factors at the quarter turns; `linalg` solves, inverts, diagonalises (Hermitian) and takes determinants of complex matrices.
- Native errors raised inside Apsi's own library are reported at the line of the program that called it, with the program's own call chain.
- Native `bytes`: literals, indexing, slicing, iteration, `+` / `*`, `in`, `decode` / `encode`, `hex` / `bytes.fromhex`, `split` / `join` / `replace` / `strip`, as keys; SQLite BLOBs and the crypto functions take them; `UnicodeDecodeError`, `ConnectionRefusedError` and more built-in exceptions.
- Programs converted from Python (`use pycompat`) build natively and print what Python prints: Python's text for None / True / strings / ranges / types, CPython's set order for Ints, `%`-formatting, `str.format`, properties, static and class methods, `super().__init__()`, `__name__`, and native `math`, `collections`, `functools`, `itertools`, `typing`, `dataclasses`, `copy`, `sys`, `random` (bit-exact with CPython), `heapq`, `bisect`, `string`, `operator`, `json`, `time`, `os`, `abc`, `statistics`, `re` (a regular-expression engine in the runtime with Python's syntax and matching rules, Unicode classes from Python's tables); `map` over several iterables.
- Faster native objects and dicts: small dicts keep their entries inline (no allocation), names looked up by the runtime are interned, string keys compare without a call; creating and using objects is about 4x faster.
- `print(…, file=f)` and `sys.stdout` / `sys.stderr` in converted programs.
- Native Ints of any size: a result beyond 64 bits becomes an arbitrary-precision Int (as in `apsi run`) instead of an overflow error — `+ - * // % **`, shifts, `& |`, comparisons with Ints and Floats, `int("…")`, `math.factorial` / `comb`, `pow(b, e, m)`, formatting with `,` / `_`.
- Native reductions over several axes (`sum(x, axis=(0, 2))`, with gradients); `int()` of a one-element tensor; `keys()` of a record.
- Native `bytearray` (index and slice assignment, `append` / `extend` / `insert` / `pop` / `remove` / `reverse` / `clear`, `del`, the methods of `bytes`) and classes with `__setattr__`.
- Native `with` follows Python: `__exit__` gets the exception and can swallow it, several items work; `except module.Error`; `obj.__class__`; `type(x) == SomeClass`; `record["field"]`.
- `apsi run`: `db.sqlite` raises `db.DatabaseError` for SQLite errors, and `transaction()` commits (it used to fail with "no transaction is active").
- Native classes: rich comparisons return what `__lt__` / `__eq__` … return (with Python's reflected fallback), `__invert__`, `__getattr__`; `~` on tensors; `read_text` reads `\r\n` as `\n` like `apsi run`.
- The native compiler (`apsi.aot`, its runtime and libraries) is now part of the installed package.
- Native `json_str` takes `separators`, `sort_keys` and `ensure_ascii`, as in `apsi run`.
- **`use llm`** (one Apsi file for `apsi run` and native programs): a language model in a few lines — data from files, folders, globs or `{source: weight}`, BPE / character / byte tokenizers, grouped-query attention with RoPE and SwiGLU, a mixture of experts, answer-only training for question / answer data, AdamW with warm-up and cosine decay, LoRA fine-tuning with replay, chats that keep their key / value cache, history fitted to the context, longer contexts by position interpolation, and your own forward / init functions trained by the same machinery. See docs/LLM.md.
- **Native `db.mysql` / `db.mariadb`:** the MySQL client/server protocol in Apsi — `mysql_native_password`, `caching_sha2_password` (fast path, and the full path over TLS or with the server's RSA key: RSA-OAEP written in Apsi on big integers), authentication switches, `?ssl=true` / `ssl-mode`, placeholders `?` `%s` `$1` escaped by the client, multi-result statements, `insert_many`, transactions, `ping`. Decimals come back as floats and dates as text (as native Postgres does).
- **`use rt` in native programs:** `loop`, `ticks`, `scheduler` on a steady nanosecond clock with a sleep-then-spin wait (1 ms timers on Windows, no timer slack on Linux), the frame helpers, `synthetic` and list sources, and `video` with its report (newest-frame hand-off, dropped frames, adaptive scale). `rt.camera` stays with `apsi run`.
- **Native `db.mongo`:** BSON and the OP_MSG wire protocol in Apsi — SCRAM-SHA-256 / SCRAM-SHA-1 logins, `authSource`, `?tls=true`, collections (`insert_one` / `insert_many`, `find` with filters, projection, sort, limit, skip and server cursors, `find_one`, `update_one` / `update_many` / `replace_one` with upserts, `delete_one` / `delete_many`, `count_documents`, `aggregate`, `distinct`, `create_index`, `drop`), databases, `command`, `ObjectId` and `Binary` (now also exported by `use db` in `apsi run`). BSON dates come back as UTC text, decimal128 as floats. Native `db.pool` for Postgres, MySQL and Redis.
- Native big integers: `pow(b, e, m)` by square and multiply, `int(text, 16)` (and other bases) beyond 64 bits, `hex` / `oct` / `bin` of big integers; `bytes.lstrip` / `rstrip` / `strip` with a set of bytes; raw TLS connections can skip certificate checks when asked by name (`ssl-mode=REQUIRED`).
- **Native WebSocket and TLS serving:** `app.websocket(path, handler(ws, msg), origins, max_message, ping, on_open, on_close, subprotocols)` with rooms (`ws.join`, `app.room(name).send`), ping / pong, fragmentation, size limits, UTF-8 and masking checks, back-pressure, all inside the native event loop; `web.websocket_connect` for `ws://` and `wss://`; `app.run(tls_cert=, tls_key=)` serves HTTPS and `wss://` through the system's OpenSSL (Linux, macOS). The `apsi run` client gained `receive_json` / `send_json`.
- **`use hub` in native programs:** tokenizers from `tokenizer.json` (byte-level BPE, BPE with byte fallback / Metaspace, WordPiece, Unigram, the BERT normaliser), encoders (BERT, RoBERTa, XLM-R, DistilBERT: `embed`, `similarity`, `classify`, `tokens`, `fill_mask`) and decoders (GPT-2, Llama, Mistral, Qwen2/3, Gemma with RoPE scaling, grouped-query attention and a key / value cache: `generate`, `chat`, `conversation`), `model_from_folder`, and the Hub's `files` / `info` / `search` / `download` / `snapshot` / `load` / `config` / `tokenizer` / `model` with the cache `apsi run` uses. The same tokens and the same generated text as `apsi run`.
- Native `str.lower()` / `str.upper()` follow Python's Unicode mappings (ß → SS, final sigma, Greek, Cyrillic, …); `write_text` and the file writers make missing parent folders, as `apsi run` does.
- Native `...` in tensor indices (`x[..., 0]`, `x[...] = v`).
- **`use memory` in native programs:** `status`, `limits` (the container's cgroup limit included), `pressure`, `relieve`, `on_pressure`, `budget`, `devices`, `best_device`, `array` / `free` / `report`, `chunks`, `map`, `fit_batch`, `pool`, and the two-tier `store` / `cached` (tensors as the same `.npy` files `apsi run` writes, other values as signed JSON).
- **`use pinn`** (one Apsi file for both): physics-informed networks with first, second and mixed derivatives in one stacked pass, Fourier features, losses of several terms balanced by their gradient sizes, collocation points drawn again during training, and physical constants learned with the network.
- Native `rand` / `randn` / `randint` / `permutation` / `seed` draw exactly the numbers `apsi run` draws (NumPy's Generator: PCG64, the ziggurat, Lemire's bounded integers), so a native program trains and samples like `apsi run`.
- Native gradients of gradients of gradients (values recorded by three nested `grad` calls), comparisons and `tensor()` / `astype` of traced values, and the derivatives of `sign`, `floor`, `asin`, `acos`, `log2`, `log10`, `erf`, `rsqrt`.
- Native arithmetic on 0-d tensors gives plain numbers, as NumPy does; `float()` of a one-element tensor; `max(x)` of a number. `type()` of a 0-d tensor is `Tensor[float64]` in `apsi run` too.
- Native format specs take `#` (`{255:#06x}` → `0x00ff`); the format names `bf16`, `int8`, … print as in `apsi run`.
- Native `grad` nests across variables (a gradient in one argument differentiated in another), as in `apsi run`.
- Operators of a class (`__mul__`, `__radd__`, …) now win over tensors on either side; `round(tensor, n)` natively.
- **`async fn` / `await`** in native programs, with `asyncio.run`, `gather`, `create_task`, `wait_for`, `sleep`,
  `Event`, `Lock`, `Queue`.
- **Convolution and pooling in C** with their gradients: a small CNN trains about 1.7× faster than under `apsi run`.
- **cuBLAS when it is installed** (CUDA 11, 12 or 13): matrix products on the card go to it, Tensor Cores with
  `APSI_GPU_MATH=tf32 / bf16 / f16`. **`apsi cuda`** shows the driver and libraries, `apsi cuda install` puts cuBLAS
  into a `.venv` or `~/.apsi/cuda`. Freed card memory is reused instead of returned and asked for again.
- The runtime is compiled once and cached: later native builds compile only the program.
- More of Python's `str`, `set` and `dict` methods; `open()` with `with`, `load_csv` / `save_csv`, `roll`, `meshgrid`,
  `nan_to_num`, `jacobian`, `hessian`, `laplace`, bit operations, `format` and `platform` in native programs.
- "Did you mean …?" for misspelt attributes and methods at run time and for module names at build time.

- **Native now covers:** `pinn_fit` / `pinn_derivatives` on the processor, `data.train_tokenizer` (byte-level BPE,
  the same merges as `apsi run`) and `data.text_dataset` (text, JSONL, JSON, CSV, chat / instruction / Q&A records),
  `tokens.focus` / `unfold` / `fit_chat` / `outline` (Python read by a reader of Python's own syntax: the same parts
  as `apsi run`), `CustomLayer.train()` / `.eval()`. Every example prints the same under `apsi run` and natively.
- **Native programs are faster:** integer loops about 7x faster than before (a slot copied whole right after it was
  written stalled the processor; copies now go field by field), `for i in range(...)` is a C loop, `%` and `//` on
  integers inline, `obj.method()` calls the method without making a bound method, list / str / dict methods are
  called directly, small objects come from per-size free lists, small dicts are searched along their entries, and
  integers turn into text without printf. `tests/speed` times eight programs against `apsi run` (6.5x faster on
  average here; 18x on integer loops, 80x on start-up).
- **One command runs every test:** `python tests/run_all.py` (or `TEST_APSI_2.6.6_ALL.bat` on Windows) goes through
  the environment, the toolchain, every `apsi run` test file, the native tests, every example on both backends, the
  stress tests, the security tests and the card, item by item, and writes `SUMMARY.txt` and `ALL_LOGS.txt`.
- **Stress tests** (`tests/test_stress.py`): 64 clients at once on the native server, slow and broken clients,
  memory over 200 000 iterations, 10 000 async tasks with threads and generators, hostile model / data files, JSON
  fuzzing and the sandbox.

### Release files
- **The wheel, the `.deb` and the installers' payload now carry everything native programs need:** the standard
  library written in Apsi (`apsi/aot/lib`, 65 files) and the prelude were missing from the wheel that the Windows and
  Linux payloads install, and the `.deb` had no `apsi/aot` at all, so `apsi build --native` worked from a source
  checkout but not from an installed Apsi. `tools/check_release.py` now fails a release file that lacks any of them.
- `packaging/windows/BUILD_APSI_WINDOWS_RELEASE.bat`: the Windows release in one double-click, with a smoke test
  (`apsi run` and a native program built with the bundled toolchain must print the same).
- Documentation: an index of every page (`docs/README.md`), the language reference and the one-page reference for
  2.6.6 (Python habits, native programs), install and build pages for 2.6.6, the newer examples in the overview.

### Faster and measured more fairly
- **`apsi run --aot`** (or `APSI_RUN=aot`): the program runs on Apsi's own runtime, with no Python: it is compiled
  to machine code the first time (a quick build, then the full -O3 build in the background) and the cached program
  runs from then on; a change to any `.apsi` file next to it rebuilds it. A program that needs Python itself
  (`pyimport`) runs on the Python host. `apsi run` without it still uses the Python host in 2.6.6.
- **Native programs: `x[i, j]` on 2-d tensors** reads and writes the element directly (no index tuple): element
  loops such as a hand-written matrix product 35× faster.
- **Struct fields:** reading `p.x` of a struct takes the fastest path first; 200k objects created and summed
  1.13× faster than 2.6.2 on the same machine.
- **SQLite in servers:** the row type of a query and the `$1` → `?1` rewrite are made once per statement, not once
  per call: an item lookup through `use web` and `db.sqlite` 26 → 16 µs.
- **`apsi gpu bench`:** every timed run is repeated three times and the median kept (one slow run no longer moves
  the result); the 11m model trains 160 steps (about 5 s) instead of 40 (1.2 s); the output and the JSON line show
  the time of a step and every run. The "steady" figure of 2.6.2's 1.2-second runs could come out above the card's
  own kernel time; compare whole runs and step times instead.
- **`benchmarks/commits/measure.py`:** the median of the rounds by default (`--stat best` for the old way),
  `--pause` seconds of rest between rounds, `apsi check` measured every round; rows that need LLVM are left out on a
  machine without llvmlite. Three more programs: sort, dict, list comprehensions.
- **A realistic web server test** (`benchmarks/web/realistic`): SQLite lookups, a search, an HTML page and a static
  file, at a normal rate (latency from when each request was due) and at full load, against the same server in
  Node.js.

### Faster native programs on Windows
- **Runtime calls in registers on Windows:** the Windows x64 convention passes Apsi's 16-byte values through memory
  and returns them through a hidden pointer; native programs built with clang for Windows now use the System V
  convention for every runtime function, builtin and compiled function (`A_CC`), while calls into Windows and the C
  library keep the Windows one. Measured on Linux by forcing the Windows convention: function calls 2.5× and object
  code 1.4× faster with it. Checked at compile time: every program and the runtime build for Windows with
  mismatched function-pointer types as errors.
- **No partial copies of values:** a value's tag is written and copied as a whole 8-byte word, so values move with two
  8-byte instructions instead of overlapping partial ones that stall store-to-load forwarding (Zen 3 and others).

### Real time: faster, steadier, detection, tracking and 3-D
- **Video pipelines 2–3× faster under `apsi run` and 10–40× faster natively** (2-vCPU VM, gray + motion per frame):
  4K 62 → 161 fps (`apsi run`) and 0 → 42 fps (native); every size from 640×480 to 3840×2160 now holds its target
  in both, and 4K jitter fell from 18.5 to 3.3 ms. How: the synthetic source repaints only what changed; an uncapped
  source makes a frame only when the last one was taken (no wasted work, every frame of a list processed) and a
  paced one never paints over the frame being processed; the previous frame is no longer copied when it cannot
  change; `rt.gray(frame)` inside `process` reuses the pipeline's gray image; gray and motion split large frames over
  the cores; native frames use C helpers for gray, masks, subsampling and cells, and native tensors got tight loops
  for comparisons, `where`, float32 arithmetic, `abs` / `sqrt`, dtype conversions and `x[..., k]`.
- **Loops adapt to the machine:** the spin before each deadline is twice the worst recent sleep overshoot
  (0.1–3 ms) instead of a fixed 1.5 ms: less CPU on a quiet machine, no missed deadlines on a busy one.
- **`rt.background()`**: a per-pixel model of the scene (mean and spread), lighting changes taken out, moving things
  never learned, things standing still for `absorb` frames (and ghosts of where something stood while learning)
  taken into the scene at once; `.update(frame)` gives `moving`, `mask`, `objects`, `light`.
- **`rt.blobs(mask)`**: separate objects with boxes exact to the pixel and true centres, a few milliseconds at 4K.
- **`rt.tracker()`**: a constant-velocity Kalman filter per track: ids that stay with each object, velocity to
  ±0.05 pixel per frame on the test square, the position's uncertainty (`error`), prediction through short
  occlusions.
- **Cameras, files and streams natively:** `rt.camera` and the new `rt.stream` (files, RTSP / HTTP / HLS / UDP /
  SRT, test patterns) read through ffmpeg with a newest-frame reader thread, in native programs and under `apsi run`
  without OpenCV (`--allow-ffi`); files can give every frame (`realtime=false`).
- **3-D:** `rt.intrinsics`, `rotation`, `transform`, `project`, `locate`, `backproject` (depth image → point cloud),
  `stereo_depth`.
- Same answers natively and under `apsi run` (`tests/native_aot/rt_detect.apsi`); `examples/48_detect_and_track.apsi`.

### Licence and security policy 2.2
- **Apsi License 2.2** replaces 2.0, with nothing that 2.0 allowed taken away: clearer definitions (affiliates,
  paid accounts and plug-ins, package registries, electronic notices); model training and analysis of the source
  allowed; licence notices and protection measures kept; forks must say when they turn off a security protection by
  default; your work and data stay yours and are never collected; duties for personal data, regulated uses, export
  control and lawful use; the liability that law does not allow anyone to exclude named; no waiver, transfer,
  survival and notices. `docs/LICENSING.md` explains each change and the laws behind it.
- **Security Policy 2.2** (`docs/SECURITY.md`): supported versions, scope, private reporting channels, what a report
  needs, response and fix times by CVSS severity, 90-day coordinated disclosure, advisories and CVEs, safe harbour for
  good-faith research, reporters' personal data, third-party issues, legal reporting duties and credit. The security
  model follows as Part B.

### C and C++
- **`cload("file.c")` / `cload("file.cpp")`:** the source file itself. `apsi run` builds it once into a cached shared
  library, and native builds compile it into the program with a typed call per `lib.fn(...)`.

### Fixed
- Element-wise maths on two tensors with the same number of elements but different shapes took the same-shape path
  in the native runtime.
- Gradients through `concat` / `stack` reached only the first part in the native runtime.
- Native programs: a gradient of a gradient through indexing (`grad(fn(y) => grad(f)(y)[0])`) was zero.
- Native programs: thousands of suspended async tasks could free each other's temporaries and crash; each generator
  now keeps its own. Deeply nested JSON raises `RecursionError` instead of ending the program.
- Native programs: `print(..., flush=true)` did not flush into a pipe; `input()` flushes what was printed first.
- Native programs: indexing a non-ASCII string in a loop took time proportional to the position (now constant).
- Native programs: a torch layer's `init(seed=…)` moved the global random stream; `rl` drew from the global stream
  instead of the environment's and algorithm's own generators.
- `yield [a, b]` yields a list (it was read as indexing a variable named `yield`); `yield[0]` still indexes.
- `str.splitlines(keepends)` in native programs.
- `logsumexp` dropped gradients in `apsi run`.
- In native programs, `x = …` inside a nested function now sets the enclosing function's variable, as in `apsi run`.
- In native programs, a class whose `__iter__` returns a generator can be looped over.
- `tree_map` on trees of different shapes reports the mismatch instead of reading past a list.

### Python habits that just work
- **Single-quoted strings** `'text'`, `'''…'''`, `f'…'` and `b'…'`, as in Python (after a name or a closing
  bracket `'` stays the derivative mark of `evolve`: `y' = -y / tau`).
- **Quotes inside f-string fields**, also the f-string's own: `f"{'-'.join(xs)}"`, `f"{"x"!r}"`.
- **`lambda x, y=1: expr`**, the same function as `fn(x, y=1) => expr`.
- `filter(none, xs)` keeps the truthy items.
- **`def name(...):`** defines a function or method, the same as `fn`.
- Python's type names in annotations: `x: int`, `-> float`, `str`, `bool`, `list`, `tuple`, `dict`; typing names
  (`List[int]`, `Optional[str]`, …) and your own classes are accepted as annotations.
- **Plain assignment declares:** `x = 1` where `x` is declared nowhere makes `x` a variable of the enclosing
  function, module or class body, visible after the `if`/`for`/`try` it was assigned in (Python's rule). Names
  declared with `let`/`var` keep Apsi's rules, so existing programs behave exactly as before, and reading a name
  that was never assigned is still an error before the program runs.
- **`import json`, `import numpy as np`, `from dataclasses import dataclass`, `from collections import Counter`:**
  Python's import reaches the program's own files first, then Apsi libraries, then Python modules (through
  pyimport, so `--allow-python` and the Guard apply as before; pure modules such as json, math, re, itertools,
  functools, dataclasses and typing need no permission). `import a, b` and imports inside `try`/`if` work.
- `None` / `True` / `False`, raw strings `r"\d+"` / `r'…'` / `rb"…"`, `...`, `x: int = 5`, `a, *rest = xs`,
  `K.count += 1` on the program's own classes, `type(x).__name__`, `type(x) == int`, `@dataclass` classes in both
  engines.

### Fixed
- `match` with a class pattern (`case Point(x, y):`) inside a function failed in compiled code ("cannot be used in a
  case pattern"); the reference interpreter now runs `match` too, and Enum classes and `__name__`.
- `a, *rest = xs` in compiled code.
- `read_csv` with a C compiler on Windows: the kernels used 32-bit offsets there (`long`), now 64-bit everywhere.
- Setting an attribute of the program's own class (`Counter.count += 1`) was refused.
- Classes used as parameter types (`def f(a: Account)`) were unknown to compiled code's run-time check.

### Modules and libraries
- **`use NAME` finds the program's own files:** `use helpers` loads `helpers.apsi` next to the file, `use shapes.circle`
  loads `shapes/circle.apsi` (after the standard modules, before installed libraries). Libraries can be split into
  files this way.
- **`from M import a, b as c`** (also `from "file.apsi" import …` and the parenthesised multi-line form): only the named
  public names, checked before the program runs, with a suggestion for a misspelt name.
- `import "file.apsi"` without `as` now also brings in the file's classes and top-level `x = …` names.
- **Packages:** a folder with `__init__.apsi` (or `main.apsi`) is a module: `import geo`, `from geo.shapes import
  Circle`. **Relative imports** inside it: `from .util import fmt`, `from .. import core`, `from . import shapes`.
- **`__all__ = ["a", "b"]`** lists exactly what a file gives to `use` / `import` / `from`.
- **`apsi doc FILE|FOLDER [--out API.md]`:** Markdown API documentation of your own code: signatures as written,
  docstrings, the `#` comments above definitions, struct fields and methods, constants.
- **`apsi new NAME --template lib`** makes a library split into files (re-exports with `__all__`, a struct, tests
  of errors, an example, a changelog) with `doc`, `pack` and `publish` tasks; `pack`/`publish` check and test first.
- **Many-file programs start about 2× faster:** the code generated for each file is cached, keyed by the file, how
  every import resolves now (and the size and time of each local file it imports) and Apsi itself; entries are
  signed. A 300-file package: 570 ms → 265 ms from the second run. The "checked clean" marker now also covers
  small files.
- **`apsi build`** carries the program's packages and local modules (all the import forms above) and the installed
  libraries it uses, so the executable runs where they are not installed; `--list` shows what went in.

### Web server
- **About 2.4× the requests per second** on one process (hello-world JSON, 100 keep-alive connections, 2 cores:
  30k → 73k req/s): a connection that repeats its header block is parsed once, and the response head is built
  from cached status lines.
- The header-injection guard is stricter: a header whose name or value holds CR or LF is dropped.
- **On the internet behind Cloudflare or any proxy:** `app.trust_proxy("cloudflare", "local", "10.0.0.0/8")` takes
  the visitor's address and https from `CF-Connecting-IP` / `X-Forwarded-For` / `X-Forwarded-Proto`, believed only
  from the named proxies (Cloudflare's published ranges are built in), so rate limits and logs count visitors.
  `app.allowed_hosts("example.com", "*.example.com")` answers 421 for other host names; `app.force_https()`
  redirects with 308 and sends HSTS. `req.peer`, `req.scheme`, `req.host`, `req.url`.
- **`app.production(domain="example.com", cloudflare=true)`:** all of it in one call, plus security headers, a
  per-visitor rate limit, gzip, `/health` and `/ready`.
- **`apsi tunnel server.apsi --port 8080`:** starts the program and puts it on the internet through a Cloudflare
  Tunnel (`cloudflared`): a `https://….trycloudflare.com` address at once, or your own domain with `--name`; no
  open port, no public IP.

### GPU
- **Training with batches of many shapes stays inside the card:** the trainer's buffers remember the batch that last
  used them, and before a new or larger buffer would pass the card's budget (94 %, or `APSI_GPU_BUDGET_GB`) the ones
  the current batch does not use are given back. Before, a run mixing graph sizes and batch kinds kept the largest
  of every buffer at once, outgrew the card and spilled into the computer's memory (or stopped). A buffer that
  grows takes a quarter more than asked, so slowly growing batches do not reallocate every time.
- **Where the time goes:** with `verbose`, `fit_batches` prints every `every` steps the seconds a step spends making
  batches, in batches made during training (`later`) and on the card, card memory now / at the peak, what was given
  back, the process's RAM, and per kind of batch (the targets' `mode` / `kind`) the time and card memory.
- **`hgt` on the card computes keys only for the (node, relation) pairs the edges use**, not for every node and
  every relation: memory and work of that step fall by about the number of relations over the relations a node
  really has (tens of times on graphs with many relation kinds); results unchanged.
- **`global_attention` with learned keys:** its edges are made in int32, already in order, with offsets from each
  node's key count — no sort and no count over every edge on the processor in each pass.
- **`global_attention` with learned keys, pieces without sorting:** each piece's edges grouped by key are made from
  the graph blocks (every node of a graph has the same keys) by arithmetic instead of a stable sort and a count of
  every edge, three times a layer (forward, recompute, backward); the same arrays, checked against the sort.
- When the card is full, the trainer prints its largest buffers (and which the current batch uses) before stopping,
  and with `verbose` a 3-step profile of the processor's own time per function follows the card's.
- **`fit_batches(…, prefetch=true)`:** the next epoch's batches are made on a second thread while the card trains,
  for data pipelines that build graphs or tokenize on the processor.
- **`apsi gpu test`:** everything Apsi does on the card in one report (`report.txt`, `report.json`), every part
  PASS or FAIL: kernels and layers against the exact reference, every product build, an Apsi program trained,
  stopped, resumed to the same loss, predicted with, saved and read back on the card, bfloat16 moments, gradient
  accumulation, a graph network, the speed of three models, and the largest model that trains here.
- **`apsi gpu bench max`:** the largest GPT (125 M … 6.7 B, context 512, bf16 with bfloat16 moments) that trains on
  this card, its card memory and speed; sizes that cannot fit are refused before anything is allocated, and a
  size that spills into the computer's memory ends the ladder.

### Faster
- **`read_jsonl` about 15 % faster:** one parse of the whole file, columns built and typed at C speed.
- **`read_csv` without a C compiler** (most Windows machines): the CSV kernels are also written in Apsi
  (`apsi/csrc/fastcsv.apsi`) and compiled by Apsi's own native compiler. A 1 M-row file: 1.21 s → 0.23 s.
- **`read_csv` with a C compiler:** numbers with up to 15 digits are parsed in one correctly rounded operation (the
  same double `strtod` gives), and the string dictionary starts in a table that fits the processor's cache. On a
  GitHub runner: 0.14 s for 1 M rows, against pandas' 0.155 s.

## 2.6.2 — large graph and language models on one card, training that resumes exactly and learns from its own output, half the optimizer's memory, your own GPU kernels (21 November 2026)

### Training that resumes exactly, and batches made while it trains
- **Exact resume of everything:** a checkpoint now keeps the random generators, the step counts of parameter groups
  that step every batch, and your program's own state: `fit_batches(..., state=record(get=fn() => text,
  set=fn(text) => ...))` (a replay buffer, running averages, a curriculum position). Five steps + resume + five steps
  give the same loss as ten in one go (relative difference below 1e-10, on the card and on the processor). An epoch
  that has nothing left after resuming is no longer reported as a loss of 0.
- **Batches made when training reaches them:** an item `record(later=fn, end_step=false)` in the batch list is
  called at its turn and its batches are trained there; inside it `training_params()` reads the weights of that
  moment and `training_update(params, only=["part.sub"])` writes some back (a part trained by an optimizer of your
  own). Reinforcement learning from the model's own samples, data that depends on the model, curricula.
- **Steps of their own length:** `accumulate=0` ends a step at the batch whose targets say `end_step=true`; each
  batch divides its gradient by its `step_items`. Parameter groups with `every="batch"` take their own AdamW step
  after every batch (`hold=true` keeps the gradient for the next one): a decoder with its own optimizer inside a
  larger model.
- `card_loss(..., scale="field")` (a batch that counts more, less or with a negative sign) and labels `none` (the
  whole loss in `rest`, which may then read the logits).

### Less memory, the same updates
- **`adam(state="bf16")` / `adamw(state="bf16")`:** the optimizer's two moments in bfloat16 with stochastic rounding
  (random low bits added before cutting, so the rounding averages out): 4 bytes per weight less on the card, the
  update computed in float32 as before. Checkpoints keep the 16-bit moments; the processor path rounds the same way.

### The language
- **Raw strings** `r#"..."#`: no escapes, several lines, end at `"` followed by the same number of `#`
  (`r##"..."##` when the text holds `"#`). Regular expressions, Windows paths, other languages' source.
- **`pymodule(name, source)`:** Python source kept inside your program becomes a module (`--allow-python`), so a
  program ships as `.apsi` files only. Its code is the program's own: its `_private` names are reachable, a
  library's are not (`--allow-python=all` opens those too).
- `save_safetensors` keeps 0-d tensors as scalars (shape `[]`, as other programs write them).
- New example: `examples/47_train_your_llm.apsi` — a tokenizer, a LLaMA / Qwen3-style decoder, training and text
  written by the model, in 40 lines.

### Models that did not fit now train
- **Activation recompute** (`fit_batches(recompute="auto")`, the default on a card): the first step measures the
  memory; only the blocks whose activations do not fit are computed again in backward (residual / transformer
  blocks, hgt, global attention, graph transformer layers). `checkpoint(layer)` always recomputes. Same weights to
  the last bit as keeping every activation.
- **Global attention in pieces of whole rows** (`APSI_GA_PIECE`): nothing per edge is kept between forward and
  backward, so memory grows with the nodes, not nodes × keys.
- Weights reach the card in pieces; every parameter starts on a 32-byte boundary, so one odd-sized head no longer
  pushes the matrices after it off the fast 16-bit products.

### Your own kernels, your own losses
- **`gpu_layer(forward, backward, init, out)`**: your `@gpu` kernels as a layer of a model the GPU trainer trains,
  on the trainer's own buffers.
- **`card_loss(output, rest, labels, weights=)`**: a model with several outputs; the language model's cross-entropy
  stays on the card, the other outputs go to `rest` on the processor. `weights=` gives each label its own weight
  (`sum(w ce) / sum(w)`), exactly on the card.
- **Parameter groups:** `fit_batches(groups=[record(params=[...], lr=, b1=, b2=, eps=, weight_decay=, clip=,
  decay="matrices"|"all"|"none"|[parts], no_decay=[...]), ...])` — each part of a model with its own AdamW settings
  and its own gradient clipping, scaled by the schedule; the same update on the card and on the processor.
- **`grad_scale(k)`**: a chosen share of the gradient flows back (0 = stop, 0.08 = a soft bridge).

### Graphs and layers
- `pick_rows` with nothing picked gives zeros as on NumPy. `crypto.crc32`, `hash_int`.
- Stateful layers replay their running statistics in backward, and `model_state` / `set_model_state` save them;
  `fit_batches` checkpoints carry them.

### Model files of other programs
- **`models.named_tensors(params, rows, shapes)` / `from_named_tensors(like, named, rows)`**: a parameter tree under
  another program's tensor names (fused weights, transposes, scalars), so either program reads the other's
  checkpoints; `load_named_tensors(path)` reads a `.safetensors` file under its exact names and
  `safetensors_metadata(path)` its text metadata (a tokenizer, a configuration).
- GPU checkpoints record where each weight sits and refuse a checkpoint of another layout.

### Servers
- **`app.group(prefix)`:** routes under a path prefix (`let api = app.group("/api/v1")`, `@api.get("/users/{id:int}")`);
  groups nest, and take WebSockets too.
- **`app.compress(min_size=1024, level=5)`:** gzip for clients that send `Accept-Encoding: gzip` — text, HTML, JSON,
  JavaScript, CSS, XML and SVG bodies of at least `min_size` bytes; images, small bodies, `HEAD`, `304` and responses
  that set their own `Content-Encoding` are sent as they are; `Vary: Accept-Encoding` is added. `app.handle()` gives
  tests the decoded body.
- **`app.ready()`:** `GET /ready` answers 200 while serving and 503 (`Retry-After: 1`) once `app.stop()` was called,
  so a load balancer or orchestrator drains the instance; `app.health()` now also reports the uptime.

### Fixes
- `recompute="auto"` plans again when a batch larger than any planned for arrives (a batch made while training,
  `record(later=)`, or a larger graph): the blocks that no longer fit are recomputed from then on and their buffers
  freed, instead of the card filling up. The results stay the same to the last bit.
- The bfloat16 copy of a long array (the whole weight array of a large model) is made in launches the kernels can
  cover; before, the tail stayed stale and the 16-bit products were refused by the self-check.
- `layers.fit_batches` passes `exact_sums=` to the GPU trainer; `predict` on the card takes several inputs,
  several outputs and the batch's graph.

## 2.6.0 (Improved version) — exact training on any number of cards, heterogeneous graphs, training that finishes, fewer tokens (14 November 2026)

### Binary layouts and embedded work
- **`use layout`:** `c_struct` (natural alignment or `pack=`, little / big endian, arrays, nested structs, bit
  fields), `pack` / `unpack` / `view` (fields read and written in place), `numpy_dtype`, and `c_header()` with
  static assertions of every offset; `register_map` for device registers (a C header of volatile accesses, read and
  write over a memory image). Offsets checked against the C compiler; the headers compile with GCC and Clang.
- **FFI:** `ptr_void` / `ptr_u8` take a bytearray, a tensor or a layout view (C writes into Apsi's memory);
  `u8 u16 u32 u64 i8 i16` arguments.
- **`apsi convert` takes Jupyter notebooks** (`.ipynb`, also inside folders): code cells in order, markdown as
  comments, `%` / `!` lines kept as marked comments.
- **`enum` declarations** (`enum Color: RED, GREEN = 5, BLUE`, or one member per line) and **`match`** documented,
  with built-in types in class patterns (`case str() as s:`, `case int(n) if n > 100:`).
- **Base-16, 2 and 8 integers:** `0xFF`, `0b1010_0101`, `0o755`. `docs/EMBEDDED.md`.

### Sealed model packages
- **`pack_model` / `load_package` / `package_info`** (`use layers`): a trained model's architecture and weights in
  one encrypted file (`.apsipkg`: ChaCha20 + HMAC-SHA256, a password through scrypt or a 256-bit key); nothing in it
  can be read without the key, a changed byte is refused, and the architecture is data, never code.
  `apsi package lib MODEL NAME` builds a library around it (`load`, `predict`, `info`) that needs only Apsi, not the
  program that trained the model. Every layer now remembers the arguments it was made with.

### Graph batches that never make the card wait
- **Graphs of any size in one batch:** `batch_graphs([(x, graph, y), …])` (nodes renumbered; edges, relations,
  node types and edge features kept), `graph(…, edge_features=)` and `gine` (GIN with edge features). Same training
  on NumPy and the GPU trainer.
- **The next batch's graph is prepared on another core** while the card trains on this one (sorted edges, offsets,
  pooling order: the forms the layers asked for last time), and its buffers on the card come from a pool reused
  from batch to batch instead of being allocated and freed (each free waited for the card). Graphs of any size and
  any degrees per batch, the same training. `APSI_GRAPH_PREFETCH=0` turns the thread off.

### Faster everyday code
- **Facts the compiler can prove are no longer checked at run time:** a typed `Int`/`Float` parameter that is never
  rebound is a plain number for the whole call (a comparison of two such numbers is a plain condition; returning it
  needs no second check); `for i in 0..n` with whole-number ends runs on Python's own `range` and `i` is a known
  integer (indexes and f-strings use it directly); a name bound once to a list, dict, set or text literal calls its
  methods, iterates and stores directly. Same results, same errors.
- **Structs are built directly:** a struct whose fields are untyped, `Int` or `Float` gets a constructor of its own
  (no general plan per call): creating 200,000 structs is 1.8× faster.
- Measured against 2.4.4 on the same machine (GitHub runner): recursive calls (fib 25) 1.5×
  faster, a word count 2.1×, 200k f-strings 2.3×, 200k structs 1.7× (GitHub runner, geometric mean of the 12
  measurements 1.22×); the eight heavy `@native` programs are unchanged (the native code generator was already at
  C's speed).
- **Products whose sizes are not multiples of 4** (a SwiGLU width of 2730, an odd vocabulary) run on the tiled
  tensor-core kernels through zero-padded copies instead of the general kernel (`APSI_GEMM_PAD=0` turns it off).
- **bfloat16 training no longer keeps compensated weights by default:** the compensation (4 bytes per parameter and
  a fifth array for AdamW to read and write every step) stays on by default for fp32 training, where it keeps
  updates smaller than float32's step; in bf16 the products round every gradient far more coarsely, so it only cost
  memory and time: 0.5 GB less on the card for the 127 M GPT, and a lighter optimizer step. `compensated=true` or
  `APSI_GPU_COMPENSATED=1` turns it on.
- **The hidden layer of every MLP in bfloat16:** h = x W1 + b (kept for the backward pass) and act(h) are written in
  bfloat16 by the product that makes them and read in bfloat16 by the four products that use them, so the widest
  tensors of a transformer (4 × d per token) move half the bytes and take half the memory; the training follows the
  float32 one to 0.1 % (tests). `APSI_BF16_HIDDEN=0` keeps them in float32.
- **The held-out loss is computed on the card:** each batch's logits stay there and the loss kernel adds the mean
  into one number (before: every batch's logits were copied back and the softmax taken in float64 on the processor,
  hundreds of MB and seconds per evaluation with the card idle).
- **Fixed power, the fans hold the temperature:** while training, the card runs at a fixed 145 W
  (`APSI_GPU_TRAIN_POWER=140W` or `85%`) and never below 135 W (`APSI_GPU_POWER_FLOOR`; never above the card's
  default), and its fans are steered from 70 % up to 100 % (`APSI_GPU_FAN_MIN` / `APSI_GPU_FAN_MAX`) to hold
  78.5 °C: the error now, the error 4 s ahead along the slope, and a feed-forward from the power drawn (heat that is
  in the die but not yet on the sensor). Only with the fans at full and the card still at the ceiling does the power
  come down, slowly and no further than 135 W; past that the card runs warmer rather than slower (pauses only as
  protection from 87 °C). Before, the power limit itself held the temperature: the clocks fell with it (to 106-112 W
  on an RTX 3060), and at its floor the work was paused. The driver's fan curve comes back when the card is well
  below the ceiling and at exit; `APSI_GPU_FAN=0` leaves the fans alone.
- **bfloat16 is the default precision, said at the start of every run** (`precision="fp32"` or `APSI_PRECISION=fp32`
  for float32-exact products as three bfloat16 products, 3× the time; the low-bit formats as before).
- **Each card measured once, at install:** `apsi gpu setup` (the installer's GPU step, and the GPU Tuner) now also
  runs `apsi gpu calibrate`: about 2.5 minutes of matrix products at a trial power with the fans at the top and then
  the bottom of their range; each temperature curve is fitted to a first-order model, so the settled temperature is
  known without waiting for it. From the degrees per watt at each fan speed come the highest power the fans hold at
  77.5 °C (never below the card's own limit, never above its default) and the quietest fan range that holds it,
  saved in `~/.apsi/gpu-profile.json` and used by every run. Without a measurement: 85 % of the default power, fans
  70–82 %. Safety: the trial power drops 10 % at the ceiling + 1, the load stops at the ceiling + 3, and the card's
  own fan curve and power limit come back at the end.
- **Fans on GeForce cards under Windows:** where NVML refuses to set fan speeds, Apsi uses the driver's NvAPI fan
  control (the interface the vendors' tuning tools use); a probe at the start says which, and the training report's
  `control` line says what holds the temperature. The calibration restarts a phase whose trial power had to come
  down (one constant power per fitted curve) and measures on the driver's fan curve when the fans cannot be set.
- **The bfloat16 hidden layer's products on the fastest builds:** three of its four products (no activation on the
  way in) may now run on the cp.async builds, reading the hidden layer and the weights' bfloat16 copies directly;
  every faster build the card picks is first checked against the base build on the same inputs and never used if
  it differs (`APSI_GEMM_VERIFY=0` skips the check).
- **Fewer stalls from the power limit:** when it holds the temperature, changes are at least 1 W and 1 s apart
  (each change makes the driver re-plan the clocks).
- **`APSI_GPU_TEMP=max`: the card as PyTorch runs it:** the full default power limit for the run (170 W on an RTX
  3060, put back at exit), the card's own fan curve and temperature limits (the driver slows the clocks near 83 °C);
  Apsi only reports. For the fastest training and for comparisons with programs that hold nothing.
- **Fixed: a linear layer could overwrite the gradient it was reading.** The gradient buffers are shared by
  nodes two apart, and a linear layer with a fused activation made the layer two places further (linear, act,
  linear) one of them, so dy W^T wrote over its own dy; with the weight gradient on the second stream at the same
  time, the RTX 3060 check of three models (cnn, graph transformer, heterogeneous graphs) differed. Such a layer now writes to a buffer
  of its own (tests/test_gpu_train.py: no product writes over its input); with the fix the check agrees with the
  second stream on. The bfloat16 MLP hidden layer (`APSI_BF16_HIDDEN=1`) is opt-in: with it, the fused-attention
  transformer of the check did not give the same weights twice.
- **Two more product builds the card times:** slices of 32 in two stages (40 KB of tiles), so two blocks share a
  multiprocessor; on the RTX 3060 the 4-warp one is the fastest build for most large products (13-17 TFLOPS of
  kernel time against 9-15 for the earlier builds; `apsi gpu bench gemm` measures every build's error and speed).
- **Matrix products without register spills:** the epilogue (alpha, bias, beta, split-k parts, the fused last
  step) was emitted once per accumulator, 128 copies that kept hundreds of values alive: every 64 x 64 build spilled
  660-1,280 bytes per thread (ptxas). The accumulators now go through shared memory a few rows at a time and each warp
  walks its rows in a loop, writing every row of C with consecutive lanes: no build spills, the 8-warp builds need half
  the registers (two blocks per multiprocessor), and the base build is 1.5x faster on the RTX 3060.
- **A 3-stage build without padding:** 16-byte chunks XOR-permuted instead of padded rows, so 128 x 128 x 32 tiles in
  three stages take 48 KB and two blocks share a multiprocessor (14-17 TFLOPS on the large products).
- **The PTX comes with Apsi** (`apsi/ptx/`, built by `tools/build_ptx.py` from the kernel file, keyed by its hash): no
  LLVM build on the card's computer, and no failure of the computer's own LLVM (one stopped Python on Windows).
- **The attention's three weight gradients in one product:** x^T dq, x^T dk, x^T dv run as one batched product when
  dq, dk, dv and the three gradients lie one after another (self-attention, as many key/value heads as query heads):
  no split of k for 1024 x 1024 outputs (12 -> 18 TFLOPS on the RTX 3060). Batched products may now use the faster
  register builds too. `APSI_QKV_GRADS=0` keeps three products.
- **Weight gradients on the cp.async builds:** a product with a bias gradient may now run on the faster builds, the
  bias gradient then being a column sum of its own (the 1024 x 4096 x 4096 one: 19 -> 21 TFLOPS).
- **No idle gaps on Windows:** WDDM gathers launches into batches; every 32 launches a non-blocking stream query now
  hands them to the card at once (`APSI_GPU_FLUSH=N`, 0 = off).
- **bfloat16 twins instead of a conversion per product:** a layer norm writes its output's bfloat16 twin in the same
  pass, the attention output and each layer's dy are converted once for the two products that read them; the
  products take the twin instead of a conversion pass each (about 6 GB less memory traffic per step of the 127 M
  GPT). `APSI_BF16_TWIN=0` turns it off.
- **The card is held at 78–79 °C, never 80** (`APSI_GPU_TEMP` is now a ceiling, default 79, instead of a 77 °C
  target with a 75–78 band): the card gets all the power that temperature allows. The power limit looks ahead along
  the temperature's slope, cuts fast and gives back slowly, cuts 6 % at once at the ceiling and does not wind up
  during light phases, so sudden changes of load no longer overshoot.
- **A killed run no longer leaves the card slow:** the card's own power limit is recorded before the first change and
  restored by the next run (a run closed with its window used to leave the lowered limit for good).
- **Weight and input gradients side by side:** each linear layer's x^T dy runs on a second stream beside its
  dy W^T (`APSI_GPU_STREAMS=0` turns it off).
- `APSI_SPLITK=off|2|4|auto` fixes how the weight-gradient products split their long k (for tuning a card).

### Converting Python: one file, its imports, or the whole project
- `apsi convert app.py` converts the file and every module of the program it imports (as before);
  **`--only`** converts just the files named and keeps the program's other modules as Python imports;
  **`--project`** converts every `.py` of the project the file belongs to (the folder with `pyproject.toml`,
  `setup.py`, `setup.cfg`, `requirements.txt`, `Pipfile` or `.git`); **`--exclude PATTERN`** leaves files out;
  **`--plan`** lists each file, where it goes and why, and writes nothing.
- VS Code: *Convert Python to Apsi* asks how much: this file and its imports, this file only, the whole project, or
  the plan first.
- `pyimport` also finds modules in the program's own folder (a module kept as Python next to a converted program).
- **Real libraries convert and run:** checked on a downloader that brings datasets, huggingface_hub, fsspec, pyarrow,
  multiprocess and dill with it (603 library modules): `from . import Name` takes a name the package re-exports (or
  provides at run time) instead of failing; `import pkg.sub` inside pkg uses the converted package, never a second
  Python copy; an import cycle sees the partly run module, as in Python; a module is in `sys.modules` before it runs
  and becomes its parent's attribute however it was first loaded; one module per file however its path is spelled;
  fields declared under an `if` of a class body; `globals()` / `locals()` / one-argument `eval` / `exec` see the
  caller's namespace; `with (a / b).open() as f:`; a bare `return` in an async generator.

### Exact training on many cards
- **The same weights on any number of cards, to the last bit:** the gradients of a step's batches, of the copies of
  a stage and of the values that cross a cut are summed exactly (double-float, two new kernels: `acc2`, an
  error-free TwoSum accumulation, and `fin2`, one rounding at the end), and an exact sum crosses a cut whole (its
  high and low parts). Copies of the model and cuts between nodes give one card's training bit for bit; a weight two
  stages share is summed more exactly than one card does. On by default below 2 B parameters
  (`fit_batches(…, exact_sums=)`, `APSI_GPU_EXACT_SUMS`).
- **Order-free gradients inside the model:** a value used by several layers gets their gradients' exact sum,
  rounded once, whatever order they arrive in.
- **Run-to-run determinism on the card:** no atomic additions anywhere in training. Column sums (bias and norm
  gradients) run as blocks of 32 columns x 8 lanes of rows; with several chunks of rows, the last chunk to finish adds
  them in chunk order (a counter per launch, reset by that block). Embedding gradients use a sorted index
  (`embed_bs`, one thread per row, ids in order). Losses, sums of squares and dot products write per-block parts that
  the last block adds in order. Split-k products write each slice to a workspace and the last part of each tile adds
  them in order. The fused attention's backward computes dQ in a kernel of its own (`flash_q`, a block per 64
  queries summing over the key tiles in registers) next to dK / dV (`flash_k`). The same training twice gives the
  same weights bit for bit, checked on an RTX 3060 (`APSI_GPU_DETERMINISTIC=0`: the one-kernel attention backward
  with atomic dQ).
- **The processor never waits for the card inside a step:** copies to the card go through pinned memory and are
  queued behind the kernels already launched (`APSI_GPU_ASYNC_COPY=0` turns this off; `drop_ring()` gives the memory
  back); `fit_batches` keeps each batch's loss on the card and reads them once an epoch; tanh gates (gated attention)
  are computed, applied and differentiated on the card (`tanh_s` in float64, rounded once; `axpy_s`; `gate_g`).
  A small transformer's step on an RTX 3060 (a desktop in use, best of several runs): 5.3–6.0 ms before, 4.0–4.7
  ms after; single runs vary by about ±15 %.
- **Cross-entropy on the card with accurate exp and log** (Cody-Waite exp, log with a Newton step) instead of the
  approximate hardware instructions.
- **A loss of your own can keep its large part on the card:** `loss.on_card = (output, labels_of, rest)` computes
  that output's cross-entropy on the card and sends only the other outputs to the processor: the largest logits
  never leave the card (one card and many).
- **Optimizers on the processor keep float64 weights** (a master copy, as NumPy does); the card gets them rounded
  once. Frozen weights stay frozen in the master copy too.

### Training that finishes
- **`steps=N`** (`fit_batches`, GPU trainer and NumPy): N optimizer steps over as many epochs as it takes.
- **Checkpoints that resume bit for bit:** `checkpoint="run.npz"`, `save_every=K`, `resume=true`. The weights, the
  optimizer's moments and step, the carried rounding error, the float64 master copy and the position in the data
  (epoch and batch), written atomically every K steps, at the end and **when training stops on any error or Ctrl+C**.
  Running the same call again continues exactly: the result equals one uninterrupted run, with or without
  `accumulate`. A checkpoint of another model is refused. `callback=` after every epoch.
- **A guard against non-finite steps:** a step whose gradient holds inf or NaN is skipped inside the adam / sgd
  kernels (weights, moments and the carried rounding error unchanged), on one card, copies and split models; the same
  on NumPy and for optimizers on the processor (`APSI_GPU_GUARD=0` turns it off).
- **Clearer out-of-memory message:** suggests `accumulate=` with a smaller batch.
- `docs/TRAINING.md`: steps, checkpoints, crash protection, exactness, speed, the tokenizer, every setting and what
  turning it off changes. `config/apsi-training.env`: every setting with its default.

### Tokens and tokenizers
- **`tokens.focus(context, query, budget)`** (`use tokens`): the parts of a long context a question needs, within a
  token budget, chosen on code and text graphs — Python cut along its syntax tree (long functions into their parts)
  and linked by its code property graph (calls, data flow), text cut into blocks and sentences and linked by shared rare words;
  scores from the question's words (rarer words count more, identifiers split into their pieces) spread by a
  personalised PageRank. Left-out parts become numbered markers; functions that do not fit may stay as outlines.
  `unfold(f)` gives the original exactly, `unfold(f, [n])` one part. `fit_chat(messages, budget)`,
  `outline(source)`. `examples/46_focus_and_tokenizer.apsi`.
- **`data.train_tokenizer(source, vocab_size=…)`:** byte-level BPE (GPT-2 / Llama 3 / Qwen kind) trained in Apsi —
  distinct pre-tokens counted once, merges that touch only the words with the pair, a heap with lazy deletion, ties by
  text so the same corpus gives the same tokenizer — or in Hugging Face `tokenizers`' Rust trainer when installed
  (`engine=`). Saved as tokenizer.json (loads in Apsi and Hugging Face); `text_dataset(tokenizer=tok)` takes it.
- **Fixed:** a list of texts given to `text_dataset` that contained `*`, `?` or `[` could be taken for file patterns.

### Tensors on the card
- **`gpu_tensor(x)`:** a tensor on the card with Apsi's own kernels — products (batched, transposed views without
  copies), arithmetic with tensors, row vectors and numbers, activations, softmax, layer and RMS norms, sums and
  means, row lookups, reshape. Any other function sees an ordinary tensor, so code written for the processor runs
  unchanged; without a card everything runs on the processor. `gpu_device()`. Element-wise kernels of their own:
  exp, log (Cody-Waite reduction, a Newton step: within a few units in the last place), IEEE division and square
  roots, powers, maximum, minimum, abs.
- **`apsi gpu bench check`** also checks heterogeneous graph models (graphs, exact gradient sums, the same weights twice) and gpu_tensor
  against the reference; `apsi gpu bench cards` checks that every card gives one card's weights bit for bit.
  `tools\gpu_check.bat`: the whole check on a Windows computer's card, written to gpu-check.txt.
- **Faster record fields:** reading a record's field in the bytecode engine is 1.8x faster.
- `.numpy()` works on every result of `gpu_tensor` code, also on a value the processor computed (a fallback, or
  no card), so the same program runs with and without a card.

### Training modes
- **Any optimizer on the GPU trainer:** adam, adamw and sgd keep their kernels; rmsprop, adagrad or an optimizer of
  your own (anything with `step(params, grads)`) steps on the processor with the weights as the model's tree, on one
  card and across cards (one optimizer per stage). The same training as NumPy.
- **Frozen parts:** `fit(…, freeze=["enc", "layers[0]"])`, `train_only="w*"` (names by path, `*` at the end, or a
  function of the path) on NumPy, one card and many: the frozen weights get no gradient, do not count in `clip`,
  and keep their exact values (weight decay and momentum cannot move them). Fine-tuning, or training a model
  part by part.
- **Frozen means untouched, also in its type:** the result's frozen weights are the very arrays given (float64 stays
  float64), on every backend; before, training in float32 could hand them back rounded to float32.
- **Any loss name on the card:** a loss without a kernel (`"vae"`, …) is evaluated on the processor, like a loss
  function.
- **Variants without a kernel run inside the model on the card** instead of refusing (an activation such as mish,
  `graph_pool("max")`, `sage(aggregate="max")`, `parallel(combine="list")`, …).
- **`fit()` on many cards** trains a loss function, another optimizer or frozen parts through `fit_batches`' cards
  instead of refusing. `fit_batches(…, accumulate=A)` on many cards takes A batches a step (default 1, as on one
  card).

### Heterogeneous graphs and attention
- **Encoders that own node types and relations:** `types=[…]` and `relations=[…]` on `hgt`, `typed_linear`,
  `typed_norm`, `global_attention`; nodes of other types pass through, edges of other relations are not read, so
  several encoders share one graph.
- **`global_attention` options:** `ratio=` (fewer heads of the same size), `learned_keys=true` (values scaled by
  2 sigmoid(score); above `max_keys` the best-scored keys), `bias=`, `zero_init=`, `types=`.
- **Attention:** `multi_head_attention(…, bias=false, gate=0.25, memory_mask=true)` — no output bias, the output
  scaled by tanh of a learned gate, a memory whose last column says which slots may be read; `tied_output(owner)`,
  `slice_layer`.
- **GPU trainer:** kernels for all of the above (typed groups by owned types, edges by owned relations, learned keys, gated and masked
  cross-attention, the tied output); a `dag` with several outputs and a loss of your own over all of them, targets given as a record, on
  one card and across cards; a weight held by two stages (a tied output on another card than its embedding) gets the
  sum of both gradients; the cut of a dag balances the work each node really does (rows followed from the inputs:
  graph nodes, tokens, one row per graph after pooling).
- **`accumulate=A` across cards is A batches a step** whatever the number of cards and copies of the pipeline: the
  training no longer depends on how many cards there are.
- **Layers written in Apsi:** a `custom_layer`'s forward function gets only the keywords it takes (`train`, `graph`,
  `mask`), never the dag's own context; such layers train inside a model on one card or split across cards.
- **Fixed:** a lambda's parameter named like something outside it (`fn(p, x, train=true) => …` after `use nn`) could
  not be passed by keyword.
- **Heterogeneous graphs:** `graph(…, node_types=)`, `typed_linear`, `typed_norm` and `hgt` (heterogeneous graph transformer:
  weights per node type, keys through each relation and head, one softmax over a node's in-edges) on NumPy and the
  GPU trainer (rows grouped by type, one product per type; the relations in one batched product).
- **Any model split across cards in batches:** `fit_batches(…, device="cuda:all", accumulate=M, stages=)` cuts a
  dag (several inputs, several values crossing every cut) or a sequence into stages, with a different graph per
  micro-batch; the same training as one card, step for step.
- **`fit_batches`** (`use layers`, every backend): batches that each bring their own shape and graph; `dag` models
  with several inputs (token ids and node features) on the GPU trainer; `graph_memory` on the card; cross-attention
  from text to a graph's memory. A graph-and-text model (graph transformer, graph memory, a decoder with rotary
  positions, grouped heads and SwiGLU) trains on the card exactly as on NumPy.

### Physics-informed networks
- **`pinn_fit` and `pinn_derivatives`** (`use layers`): the loss is any formula of the points and the network's
  values, first and second derivatives along each input (`loss(x, u, du, d2u)`): equations, boundary and initial
  conditions, measurements, systems of equations. On the GPU in Taylor mode (values and derivatives through the
  network in one stack, new kernels with the activations' first three derivatives); on the processor with autodiff of
  any order, for any model. The two give the same training. `docs/PINN.md`,
  `examples/44_physics_networks.apsi` (the heat equation, error 0.001; a damped oscillator).
- **`sin` and `cos` activations** on every backend and in the GPU trainer.

### One model across many cards
- **Model parallelism on Apsi's own GPU trainer:** `fit(..., backend="gpu", device="cuda:all")` splits a model that
  does not fit one card across the cards (`parallel="auto"`), or on request (`parallel="pipeline"`). The model is cut
  into stages where the work balances and every stage's weights, gradients and optimizer state fit its card; each
  card holds only its stage, so the trainable size grows with the cards, with no limit on their number. The default
  `device="cuda"` takes every card by itself when the first one cannot hold the model.
- **A pipeline, not a relay:** a batch flows through the stages as micro-batches in a one-forward-one-backward order,
  every card on its own thread, so the cards work at the same time; only the activations at the cuts travel between
  them (card to card where the driver allows).
- **Split and copied at once:** more cards than stages copy the pipeline (stages x replicas); the copies of a stage
  sum their gradients and share the optimizer's work.
- **Your own cut:** `stages=4`, or `stages=[6, 4, 4, 6]` (the units in each stage); `micro_batches=`. `r.stages`,
  `r.replicas`, `r.micro_batches`.
- **Modern transformer blocks on the GPU trainer:** grouped-query attention (`kv_heads=`), rotary positions
  (`rope=true`, a kernel of its own, in place), per-head query / key RMS norms (`qk_norm=true`), `swiglu` feed-forward
  blocks, `transformer_block(…, norm="rms", ffn="swiglu")`; `transformer_lm(…)` takes them all. The same layers on
  NumPy autodiff and PyTorch.
- **Sparse graphs on the GPU trainer:** `gcn`, `sage`, `gin`, `gat`, `graph_pool` with `fit(…, graph=g, mask=…)`, node
  and graph tasks. The edges are kept in compressed rows (CSR) and every node sums its edges in a register: no atomic
  additions, the same result every run. New kernels: sparse products with per-edge, per-head weights, the edge
  softmax and its gradient, edge dot products.
- **Mixture of experts:** `moe(d, experts=8, top_k=2)` and `transformer_block(…, ffn="moe")` on NumPy, PyTorch and
  the GPU trainer: the router's top-k choice and its softmax in one kernel, the rows grouped by expert, every expert
  on its own rows (no padding, no row dropped), the outputs summed back by the gates without atomics.
- **Long-range graph layers on the GPU trainer:** `graph_transformer` (attention along the edges, keys and values
  by relation, biases by relation and hop), `global_attention` (every node over the nodes of its graph), `mix_hop`,
  `graph_transformer_net`: the encoder of a graph-language model trains on the card.
- **Convolutions on the GPU trainer:** `conv2d` (windows unfolded into rows, one product, folded back by a thread
  per input value: no atomics), `max_pool` (ties share the gradient, as on NumPy), `avg_pool`, `global_avg_pool`;
  `cnn` trains on the card. **Recurrent layers:** `lstm`, `gru` (a kernel per cell, the input products of all the
  steps at once), `last_step`.
- **Any layer and any loss with the GPU trainer:** a layer with no kernel of its own (a custom layer, a lambda,
  batch_norm, bilinear, graph_memory) runs on the processor with Apsi's autodiff inside a model trained on the card,
  and a loss written as a function is evaluated there; the rest stays on the card.
- **More exact weights:** the optimizer kernels carry the rounding error of every update to the next
  (compensated summation), so updates far below float32's step at a weight's size still add up (300 Adam steps of
  1e-9 move a weight of 1 by 3e-7; a plain float32 update leaves it unchanged). On by default below 2 B parameters
  (`compensated=`), on one card, several cards and split models.
- **More activations on the card:** elu, softplus, mish. **More losses:** `mae` and `bce` (one kernel, with a weight
  per element for masks), on one card, several cards and split models.
- **`apsi gpu bench`:** tokens per second of the 127 M GPT (or `11m`, `modern`), the kernels' shares, temperature,
  power and energy per token, a JSON line to send back; `apsi gpu bench check` compares every new kernel on the card
  with the exact reference; `apsi gpu bench cards` checks a model split across all cards against one card.
- **Any architecture on the GPU trainer:** `dag(...)` (values by name, gradients added where a value feeds several
  layers), `parallel`, `add` / `multiply` / `concatenate` / mean, `scale`, `identity`, `reshape`, `flatten`,
  `mean_pool` (so `transformer_classifier`), and cross-attention: `multi_head_attention` on `["query", "memory"]` with
  any memory length, grouped heads, rotary positions and q/k norms.
- The same result as one card with the whole batch (tested with Adam, AdamW, SGD, clipping over the whole model, EMA,
  EWC, low-bit precision); a failure on any card stops all of them at once with that card's error.

## 2.4.4 — Python, exactly; real time; data, databases and the web (10 November 2026)

### Training on the GPU with Apsi alone, low-bit formats, an AI server
- **`fit(..., backend="gpu")`: Apsi's own GPU trainer** — CUDA kernels written in Apsi's code generator and loaded
  through the driver: no PyTorch, no CUDA toolkit, nothing to download. Matrix products on the tensor cores (any
  strides, so transposes and attention heads need no copies), layer/RMS norm, attention softmax, embeddings,
  cross-entropy, AdamW / SGD over all parameters in one kernel, gradient clipping on the card, the data set on the
  card. Gradients equal Apsi's autodiff (tested to 1e-5) and the training curve equals the NumPy backend's.
  `backend="auto"` uses it whenever there is an NVIDIA card and the model fits its layers.
- **Low-bit training:** `precision="fp8" | "fp6" | "fp6_e2m3" | "fp4" | "int8" | "int4"` on the GPU trainer, NumPy and
  PyTorch; real fp8 products on Ada / Hopper / Blackwell tensor cores with PyTorch.
- **fp6 on the card:** `APSI_GPU_WEIGHTS=fp6` (E3M2) and `fp6_e2m3` (E2M3: as close as fp8 at 6 bits), bit-exact
  with ml_dtypes.
- **GPU temperature control:** long training, long answers and busy servers keep the card near 77 °C (75–78) by
  pacing the work while it is above the band (the driver's NVML gives the temperature); a cool card is never slowed.
  `APSI_GPU_TEMP=72` / `off`; `r.gpu_temperature`, `/metrics`, `hub.gpu_status()`.
- **The installer sets up full GPU speed:** an option (on when an NVIDIA card is found) installs the GPU helper with
  one administrator prompt, so ordinary, non-administrator runs hold the temperature by the power limit too.
- **Less work per step:** the optimizer kernel clears the gradient it has used (no separate pass over all the
  gradients each step), and each weight matrix is rounded to bfloat16 once per update instead of once per product.
- **A fourth build of the products:** the operands rounded to bfloat16 once (one pass each), then copied into shared
  memory with cp.async four slices ahead (no registers, no conversion in the loop); the card times it against the
  others per shape, its rounding pass included, and keeps the fastest.
- **Several cards:** `device="cuda:all"` (or "cuda:0,1,…") trains data-parallel: reduce-scatter of the gradient
  (each card sums its slice, all cards at once), the optimizer's state and update sharded, all-gather of the
  weights; the same result as one card with the whole batch (tested). No size is refused in advance (a warning
  with the numbers; a clear error if the card runs out).
- **`apsi gpu hold 77`:** holds the card's temperature by its power limit for any program (used to measure PyTorch
  under the same conditions as Apsi).
- **Large models:** a third build of the tiled products (4 warps of 64 x 64 over slices of 16), tiles visited in
  groups of 8 rows (large weights hit the L2 cache), and a size check before training starts.
- **Measured after the fix (RTX 3060): 151,008 tokens/s for the 10.9 M GPT (PyTorch bf16 133,491), 17,134 for
  127 M parameters (PyTorch bf16 20,111).**
- **Fused attention works again** (a build error had left the trainer on the slower separate kernels); every kernel
  module is now built by the test suite, without a card, so such a mistake fails there.
- **The Linux release zip carries the Apsi GPU Tuner** (gpu-tuner/), built offline by packaging/make_release_zip.sh.
- **GPU trainer:** `ema=` (moving average of the weights) and `ewc=` (elastic weight consolidation); each tiled
  product shape runs the faster of two builds, measured on the card; split-k sized from the real occupancy; the
  temperature pacing counts the card's queued work (large models were paced too little and ran hot).
- **Faster matrix products on the card:** the loads of the next slice now overlap the tensor-core work (LLVM had
  moved them after it, so every slice waited the full memory latency), the rounding to bfloat16 is one
  cvt.rn.bf16x2 per pair, and split-k fills whole waves of the card (float32 on the tiled kernels as three bfloat16
  products is there with APSI_FP32_TILED=1; the default stays the faster separate kernel).
- **Level pacing:** the temperature control follows the smoothed temperature and gathers its pauses (a card whose
  die jumps with each change of load was paced between none and most of the time: 62-77 C and half the speed).
- **Apsi GPU Tuner** (tools/gpu-tuner, on the download page): Apply / Restore files for Windows and Linux that set
  every NVIDIA card to the recommended sustained-training power limit, kept after restarts, and undo it.
- **Steady speed at a steady temperature:** with the right to set the card's power limit Apsi holds the temperature
  with it (PI control, no pauses); `apsi gpu setup` (once) installs a helper so no program ever needs to run as
  administrator for that; `apsi gpu` / `apsi gpu watch` / `apsi gpu power 80%`.
- **A model works from any thread:** every call to the card makes its context current on the calling thread first.
  (Before, a server's request threads could not use the card and the model quietly moved to the processor.)
- **`docs/GPU.md`:** everything on NVIDIA cards in one guide — formats, training, serving, temperature, measured
  numbers, and troubleshooting.
- **`apsi serve-model` / `hub.serve(lm)`: the OpenAI API** (`/v1/chat/completions` with streaming, `/v1/completions`,
  `/v1/models`, `/health`, `/metrics`), first-come-first-served queue with a limit and 429, a client that leaves frees
  the model at once, time limits, API keys. `examples/31_ai_server.apsi` adds your own routes in Apsi.

### Long context, logs, training data, side-by-side installs
- **Twice the context in the same GPU memory:** the key/value cache is float16 by default (`APSI_KV_CACHE=fp32` for
  the old one), read four values at a time; long prompts split attention over more blocks of the card.
- **Long-context models work past their training length:** YaRN rope scaling (Qwen2.5 `rope_scaling`, Llama 3.1
  style) with the attention temperature, on the GPU and the processor alike.
- **`use log` and `apsi log`:** logging to the terminal (coloured) and to `.log` files, text or JSON lines, rotation
  by size or by day, named loggers with fields, `with log.timer("step"):`; `apsi log FILE --level warn --grep x -f`
  reads, filters and follows them (also across rotations). See [`docs/LOG.md`](docs/LOG.md).
- **Faster tokenizers:** BPE merges with a heap (long words were quadratic), Unigram results cached; the same tokens.
- **Downloads that do not give up:** an interrupted download resumes by itself (up to 8 times); large files use
  several connections only when that is faster on your network.
- **Training text in any shape:** `data.text_dataset` reads txt/md/jsonl/json/csv/tsv/parquet and plain text,
  chat (`messages`, ShareGPT), Alpaca, prompt/completion and question/answer records, or your own template; any
  tokenizer (hub, `"bytes"`, `"chars"`, a function); packed windows; the prompt part labelled -100, which
  `cross_entropy` now leaves out.
- **Mixed precision chosen by itself:** `fit(..., backend="torch")` defaults to `precision="auto"` — bf16 on GPUs
  that have it, fp16 with loss scaling on older ones, fp32 on the CPU; any name or `{store, compute}` pair to choose
  yourself, `APSI_PRECISION` for every program.
- **`apsi convert --idiomatic` never changes what a program does:** a file that uses something the idiomatic form
  cannot express exactly (match, async, metaclasses, `__exit__`, exception subclasses, loop variables read after the
  loop, late-binding closures, shared list defaults, complex numbers, a line it could not translate) is converted with
  the exact form instead, and the converter says why. Keyword-only parameters after `*args` are kept in place.
  24 test programs give the same output as Python.
- **Several versions side by side:** 2.4.4, 2.5 … each install in its own folder (`<Apsi folder>/<version>`), none
  removed or overwritten; `apsi` runs the newest (or the one chosen with `apsi use 2.4.4`), `apsi-2.4.4` always that
  one, `apsi versions` lists them. Removing a version keeps the others; an install from before 2.4.4 is moved into
  its own version folder. Both the Windows/Linux setup app and the Linux `.sh` installer do this.
- Launchers start Python with `-P`, so a folder named `apsi` in the current directory can no longer replace Apsi.
- **Models on the processor twice as fast and half the RAM:** int8 matrices (Q8_0 layout, error below bfloat16's
  rounding; made once and memory-mapped afterwards) and a native thread team that starts a product on every core in
  about a microsecond. A Qwen2.5-0.5B-sized model: 96 → 52 ms per token on 2 cores. `APSI_CPU_WEIGHTS=bf16` for the
  exact weights.
- **Large models whole on the GPU:** weights are quantized on the card itself to int8 or int4 (32 values per scale;
  int4 as ggml's Q4_0) with new matrix-vector kernels that read them directly and a dequantize step for the
  tensor-core prompt product. `gpu_weights="auto"` (`APSI_GPU_WEIGHTS`) keeps bfloat16 when the model fits, else
  int8, else int4, and turns layers back into int8 where room is left — a 14B model on a 12 GB card runs all 48
  layers on the GPU instead of 16.
- **Split models done properly:** the processor's layers use the native int8 products (they fell back to float32
  NumPy before), their int8 copy is cached on disk and memory-mapped (also for memory-mapped checkpoints, whose copy
  stayed in RAM and could fill it), long prompts through them run on the GPU, and loading shows progress lines.
  `lm.plan` tells what runs where, in which format, from RAM or SSD.
- **`@gpu` calls reuse device buffers** instead of allocating and freeing them on every call (cuMemFree waits for
  the GPU): faster video frames and loops.
- **Benchmarks in four more languages:** Java, JavaScript (Node.js), C# (.NET) and Julia join C, C++, Rust and Go in
  `benchmarks/heavy` (identical checksums); `benchmarks/tokens` and `benchmarks/gpu` added.
- **Prompts on tensor cores** (RTX 30 series and newer): bfloat16 `mma.sync` with the activations split in two
  bfloat16 parts (matches float32 to about 1e-5), checked against the float32 kernel at start-up.
- **`save_checkpoint` / `load_checkpoint`:** weights, optimizer state, step, config and files (tokenizer …) in one
  `.apsim`, or shards above 4 GB; loads from the file, the index, the bare name or any shard; resuming is exact.
- **`use config`:** settings in their own files (TOML, JSON, YAML, INI, .env), layered, overridden by environment
  variables and `--set key=value`, types checked against defaults, `${other.key}` references, `config.save`.
- **`diagnose(model, params, X, y)`:** checks a model built from scratch before a long run (data, shapes, first loss,
  dead or exploding gradients, whether it can fit a small batch) and suggests a learning rate.
- **`apsi cache`:** every cache and its size, downloaded models, and `apsi cache clean` for what can never be used
  again (or one model, or everything).

### Language models on the GPU (`use hub`)
- **Decoders run on an NVIDIA graphics card by themselves, with nothing to install but the display driver.** The
  whole network runs on the card (weights as bfloat16, key/value cache, norms, rotary embeddings, attention, MLP) in
  kernels Apsi generates as PTX and the driver compiles: no CUDA Toolkit, CuPy or PyTorch. Measured on an RTX 3060
  with Qwen2.5-0.5B: 193 tokens/s greedy, 190 sampled, 211 through `lm.chat` (7.7 on the processor before this
  release); a prompt of 512 tokens in 118 ms, of 2,048 in 0.81 s; a token after 2,000 tokens of context in 5.5 ms;
  the model ready in 0.86 s.
- **Starts in a fraction of the time:** bfloat16 checkpoints go from the file to the card as they are (no float32
  copy); the driver starts while the file is read; kernels are compiled once and cached; a model downloaded before
  starts with no network request (the Hub is asked for a newer version at most once a day; without a connection the
  cached copy is used).
- **Prompts in passes of up to 512 positions** with a tiled matrix product; single tokens with a product that normalises
  its input on the fly; attention with a warp per key.
- **Models larger than the card:** the first layers that fit run on the GPU, the rest on the processor, from RAM or
  memory-mapped from the SSD (`gpu_layers=`, `memory="disk"`); `device="cuda"` insists on the card alone.
- **Steady under failure:** out of GPU memory frees scratch space and continues in smaller passes; any other driver
  error moves the model to the processor, which carries on from the tokens already produced, reported once.
  One model serves several threads.
- **`lm.chat(messages)` and `lm.conversation()`:** the model's own chat format (ChatML, Llama 3, Gemma, Mistral),
  stops at the end of the turn, oldest turns left out when the window is full; `hub.devices()` lists the GPUs.
- **The next token is chosen on the card:** penalty, temperature and softmax there; only the candidates come back.
- **Conversations reuse their cache:** a prompt that starts like the previous generation computes only the new part.
- **On the processor, bfloat16 products on all cores** (native code from Apsi's compiler): half the memory of
  float32 NumPy and faster per token (124 → 91 ms on the same machine).
- Faster sampling (top-p sorts only the likely tokens), streamed text that never splits a character, the output head
  computed for the last position only (long prompts on the processor were paying for every position), no forward
  pass after the last token, weights read from the file only when needed (a GPU model never holds a copy in RAM).

### Faster everyday code, clearer errors
- **Objects 4–6× faster:** `self.x` inside a method of an Apsi class compiles to Python's own attribute access;
  other attribute reads and writes on ordinary objects, text, lists and dicts skip straight to it after the first
  check. Creating objects and calling methods: 0.646 s → 0.102 s for 300,000 (CPython: 0.041 s).
- **`str()` / f-strings / `print` of numbers and text, conditions, dict and list stores** take their common case
  first: f-string building 1.8×, dict updates 1.7×, float loops 1.5× faster.
- **Every error says how to fix it, and the caret points at what failed** (not the start of the line):
  `'ad' is not defined (did you mean 'add'?)`, `Str has no attribute 'uper' (did you mean 'upper'?)`,
  `cannot join Str and Int with '+'; … write str(x)`, `'[' is not closed: expected ']' … at the end of line 1`,
  `'abc' is not a whole number`, `key not found: 'b' (use d.get(key, default) …)`, index, tuple, `len()`,
  unpacking (`for k, v in d.items()`) and classes without `__init__`.
- **Habits from other languages are translated:** `def` → `fn`, `else if` → `elif`, `print "x"` → `print(x)`,
  `x++` → `x += 1`, `&&` / `||` / `!` → `and` / `or` / `not`, `if x = 5` → `==`, `True` / `null` → `true` / `none`,
  `import os` → `use os`, `3[m] + 1` → give the number a unit.
- A parameter without a default after one with a default is reported at the parameter (it used to stop with a
  Python traceback); no program can show a Python traceback for a compile problem any more.

### Python conversion: exact, complete
- **`apsi convert` keeps Python's semantics byte for byte.** Converted files start with `use pycompat`, which gives
  them Python's object model, scoping and built-ins. Real classes (inheritance from any library class, metaclasses,
  descriptors, `__slots__`, `__init_subclass__`, `__class_getitem__`, name mangling of `__private` names),
  dataclasses, enums, `with`, `try/except/else/finally`, `raise … from`, generators with `send`/`throw`, closures,
  `global`/`nonlocal`, chained comparisons, walrus, star targets, `del`, f-strings with every conversion and nested
  spec — all with Python's behaviour.
- **Every Python 3.13 construct converts:** `match`/`case` (all pattern kinds and guards), `except*` and exception
  groups, `async def`/`await`/`async for`/`async with` and async comprehensions, comprehensions that assign to
  attributes or indexes, `type X = …` and generic functions/classes (`def f[T]`), `from x import *`, `a[*idx]`,
  `a[1,]`, error kinds computed at run time (`except KINDS:`), names that are Apsi keywords (written in backticks
  and kept as the same name), names read before they are bound (`UnboundLocalError`, `NameError` as in Python).
- **Verified on the standard library:** 34 pure-Python standard modules (`_pydecimal`, `_pydatetime`, `argparse`,
  `tomllib`, `json`, `pickle`, `dataclasses`, `enum`, `statistics`, `ipaddress` …, about 38,000 lines) convert and
  print byte-identical output to CPython (`tests/test_stdlib_convert.py`), alongside 15 feature programs.
- Faithful conversion is the default (`--idiomatic` keeps the old mapping onto Apsi built-ins); local modules and
  packages convert with the program; a converted module is reused only when it is newer than its source and was
  written by the same Apsi version; `apsi run file.apsi -- args` passes `sys.argv`; `SystemExit` behaves as in Python.
- The sandbox stays on: `sys`, `os`, `pathlib` and `numpy` are permission-checked stand-ins; interpreter internals
  (frames, `__globals__`, `__subclasses__`, `eval`, `exec` …) need `--allow-python=all`.

### Language
- New syntax (available everywhere, with Python's meaning): `class`, `with`, `del`, `global`, `nonlocal`, `match`,
  `async`/`await`, set literals and comprehensions, generator expressions, `is`/`is not`, chained comparisons,
  `| & ~ << >>` and their assignments, `:=`, `for … else`, `while … else`, bytes literals, `\x \u \U` escapes,
  positional-only and keyword-only parameters, `` `name` `` for identifiers that are keywords.

### Real time (`use rt`)
- Loops at 1–2 kHz with microsecond lateness (`rt.loop`, `rt.ticks`, `rt.scheduler` for many rates on one loop),
  missed ticks counted and skipped instead of drifting, the garbage collector paused, 1 ns timer slack on Linux and
  1 ms timer resolution on Windows while a loop runs.
- Video pipelines (`rt.video`): capture thread, newest-frame-only hand-off, adaptive resolution under sustained
  overload, error isolation, a report with fps, latency, jitter and dropped frames. **Any size from 16×16 to
  16384×16384** with 17 named sizes (`vga`, `hd`, `hd+`, `fhd`, `qhd`, `4k` …). Measured CPU-only on 2 cores:
  640×480 at 976 fps, 1600×900 at 372 fps, 1920×1080 at 264 fps, 3840×2160 at 65 fps; capped runs hit 240/120/90/60/30
  fps exactly with 1–12 ms latency.
- Frame helpers on OpenCV, NumPy or the GPU (`rt.backend("gpu")` through PyTorch or CuPy).

### RAM, SSD, CPU and GPU (`use memory`)
- `memory.array` stays in RAM while it fits a budget and moves to a memory-mapped SSD file when it does not;
  `memory.chunks` and `memory.map` process data larger than RAM on all cores with read-ahead; `memory.store` and
  `@memory.cached` are two-tier caches (RAM, then SSD) with signed entries; `memory.fit_batch` halves a batch on
  out-of-memory (CPU or CUDA) until it fits; `memory.status`, `memory.devices`, `memory.best_device`.

### Hugging Face without Python (`use hub`)
- Search, download (cached by commit, resumed, SHA-256 checked, offline mode) and load safetensors / GGUF weights
  from the Hugging Face Hub; access tokens for private and gated models, sent only to the Hub itself.
- Native `tokenizer.json` engines: WordPiece (BERT family), byte-level BPE (GPT-2, Llama 3, Qwen),
  SentencePiece-style BPE with byte fallback (Llama 2, Mistral) and Unigram (T5, XLM-R).
- **Graphs that reach far** (`use layers`): `graph_transformer` (pre-norm residual neighbour attention with
  relations and hop biases), `global_attention` (one hop to any node of the same graph, landmark keys above
  `max_keys`), `mix_hop` (several hop distances in parallel), `k_hop` shortcut graphs, `graph_memory` (the k most
  salient node states per graph), `graph_transformer_net`, `hop_distances`, `eccentricity`; `graph(…, types=,
  reverse=true)` for relations in both directions. `docs/GRAPHS.md`.
- **Number formats in native and GPU code.** `@native` and `@gpu` functions accept f64, f32, f16, bf16, FP8
  (E4M3, E5M2) and int8 tensors. 16- and 8-bit values are read into f32, computed in f32 and rounded once (to
  nearest, ties to even) when stored; the conversions are bit-identical to NumPy and ml_dtypes for every 16-bit
  and 8-bit pattern and work the same on every CPU and GPU. `var acc: f32 = 0.0` types a scalar's precision;
  `zeros(n, dtype=bf16)` and `dtype=fp8_e4m3` create real tensors (ml_dtypes). `docs/NUMBERS.md`.
- **GPU.** `to_gpu(x)` keeps tensors in GPU memory between calls (no copy per call; `to_host` brings them back). One thread per element for row loops with an independent inner loop (collapse); fewer than 4,096
  iterations run on the CPU and larger sizes are timed once on each and then use the faster; matrix-product loop
  nests run as one cuBLAS GEMM when cuBLAS is installed (Tensor Cores with f32 accumulation for f16/bf16).
- **Exact outer-loop vectorisation.** Independent outer iterations with a reduction along the inner loop run four
  at a time with bit-identical results (n-body forces, k-means assignment): n-body 2.8× faster relative to C,
  now ahead of Rust; k-means now faster than C. `APSI_JAM=0` turns it off.
- **Platforms.** The native compiler works on ARM64 (Linux and Apple silicon); every push is tested on linux-x64,
  linux-arm64, windows-x64, darwin-x64 and darwin-arm64.
- **Faster ordinary code.** Struct construction 9× faster (type checkers are built once per annotation, not per
  object); `Int`/`Float` argument and return checks, and `if`/`while` conditions on plain booleans, skip the checker
  call (recursive calls 2.3× faster); attribute access on structs, lists, dicts and strings takes a short path.
  Measured against 2.0.0 on the same machine: `benchmarks/versions` (geometric mean 3.84× faster on a
  GitHub runner with the native compiler, 7.31× on a 2-core VM without it).
- **Matrix products written as loops run with BLAS.** Three nested loops computing `c[i, j] += a[i, k] * b[k, j]`
  (any loop order, a hoisted `a[i, k]`, or the dot-product form with an accumulator) are recognised in the compiled
  engine and in `@native` code and run with the tuned BLAS kernel: 4–11× faster than the same loops in C with `-O3`,
  about 1,000× faster than before in the compiled engine. The loops remain the fallback (integer arrays, aliasing,
  out-of-range bounds) so behaviour never changes; `APSI_IDIOMS=0` turns it off. `benchmarks/matmul`.
- **Models run natively** (`hub.model`, `hub.pipeline`): BERT, DistilBERT, RoBERTa, XLM-R and sentence-transformers
  (embeddings, similarity, classification, named entities, fill-mask); GPT-2, Llama, Mistral, Qwen 2/3 and Gemma
  (text generation with a key/value cache, greedy or sampled, streaming).

### Fewer AI tokens (`use tokens`)
- Exactly reversible transforms for what you send to language models: `pack`/`unpack` (lists of records as
  tables: 57–63 % fewer tokens than JSON), `dedupe`/`expand` (repeated lines once: 59 % on a log), `diff`/`patch`
  (only the changed lines: 99.7 % on an edited document), `best`, and `count` (exact with tiktoken).

### Data, databases, web
- **`use dataframe`**: a columnar table engine (filter, select, group by, join, sort, windows, CSV/JSON/JSONL, a C
  CSV parser). Against pandas on 2M rows: filters 24×, group-by 4.2–4.3×, joins 3.1×, sorting 1.8× faster, 4× less memory.
- **`use db`**: PostgreSQL (v3 protocol, SCRAM, TLS, parameters, prepared statements, LISTEN/NOTIFY, pools),
  MySQL / MariaDB (caching_sha2 and native authentication, TLS), MongoDB (OP_MSG, BSON with decimal128,
  SCRAM-SHA-256/1, cursors), Redis (pipelines, pub/sub) and SQLite — no driver to install.
- **Data-parallel training:** `fit(…, workers=N)` splits every batch across N processes and averages the gradients
  (the same step as one process).
- **WebSocket** server routes, rooms and a client (`app.websocket`, `web.websocket_connect`), RFC 6455 complete.
- **The HTTP server is about 3× faster** (an asyncio protocol; routes that prove fast run on the event loop, measured
  by CPU time so a busy server never misleads it; slow or blocking routes stay on the workers): 20,300–20,700
  requests per second from 50 to 1,000 concurrent connections on 2 cores, up from 6,700–7,700.
- **`use env`**: `.env` files, typed settings and secrets that print as `******`; `apsi run --env-file`, `--venv`
  (or a `.venv` next to the program) for `pyimport`.

### Tools
- **Apsi License 2.0** replaces the Non-Commercial License 1.0: any use is allowed, including commercial work;
  only selling Apsi itself needs a licence. `docs/LICENSING.md` explains it with examples.
- The formatter keeps hand-aligned continuation lines and comment columns; `@native` and `@gpu` functions run as
  ordinary functions in the interpreter engine instead of stopping it.
- **Debugger**: `apsi debug` in the terminal and F5 in VS Code-family editors (`apsi dap`): breakpoints with
  conditions, hit counts and log points, stepping, the call stack, variables, tensor summaries, stop on errors.
- **Faster programs:** the main program starts with the loaded runtime frozen out of the cycle collector and a
  50,000-allocation first generation: object-heavy code runs about 8 % faster than on CPython (`APSI_GC=default`
  turns it off). Module attribute access (`math.sqrt`) is a plain attribute lookup.
- **Faster start and compile:** start-up about 30 % faster (heavy modules load on first use); a cold compile of a 20,000-line program 3.7 → 2.5 s (faster
  lexer and parser, the Guard scan 3× faster, a signed "checked clean" marker so unchanged programs are not checked
  again).

### Faster web server
- Less work per request (request ids without a system call, merged security headers, literal routes without a
  regular expression, one timer per connection, one-regex header validation, fast routes timed by the wall clock
  only): 19,200 → 22,400 requests/s per process on a 2-vCPU VM.
- uvloop when installed (`pip install "apsi[web]"`); `app.run(processes="auto")`; `stop()` also ends uvloop's
  `serve_forever`. Synthetic test on a 4-vCPU EPYC 7763: 1 process 14,600–15,700 req/s, `processes="auto"`
  38,800–41,500, Node.js 22 (bare `http`, one process) 23,400–24,100.

### Syntax and library
- `a ?? b`, `a?.b`, `a?.f(x)`, `a?[i]` in both engines, the checker, the formatter and the editor grammars.
- `use collections`: `Counter`, `DefaultDict`, `Deque`, `Heap`, `LRUCache`, `OrderedSet`, `BiMap`; built-in
  `first`, `last`, `partition`, `take_while`, `drop_while`, `scan`, `fold`, `flat_map`, `zip_longest`, `interleave`,
  `distinct_by`, `min_by`, `max_by`, `sum_by`, `frequencies`, `compose`, `partial` (`tests/test_new_syntax.py`).

### Smarter memory (`use memory`)
- Container-aware: the memory cgroup's limit (v1 and v2) is used when it is smaller than the machine's, for the
  budget, `array()`, `status()` and the new `limits()`.
- `pressure()` (ok / moderate / high / critical, from free memory and Linux PSI); under high pressure big arrays go
  to the SSD and stores and pools give RAM back by themselves; `relieve()`; `on_pressure(fn)` watcher.
- `pool()`: reusable buffers for big temporaries (`take` / `give`), 1.36× faster for 256 MB temporaries.
- `chunks()` and `map()` stream memory-mapped files with flat memory (3 GB file: peak RSS 3,103 → 97 MB, same speed),
  with kernel read-ahead; `chunks()` of arrays in RAM returns views.
- Stores keep a running SSD total: `set` no longer lists the folder (8.6 → 0.07 ms per `set` at 8,000 entries).
- `report()`: every array from `array()`, its size and whether it is in RAM or on the SSD.

### Speed on every processor
- The jammed lanes of an outer loop (n-body forces, matrix-vector products, distances) are emitted as SIMD vector
  instructions by Apsi itself instead of relying on LLVM's SLP vectoriser, which with LLVM 22 failed on AVX2
  processors: n-body 127.5 → 46.0 ms on an EPYC 7763 (gcc -O3: 44.2 ms); results bit-for-bit unchanged (`tests/test_jam.py`).
- `@native("fma")`: checks on, `a * b + c` may fuse into one instruction (gcc's default for C); ODE benchmark
  440 → 288 ms (gcc -O3: 387 ms).
- `@gpu` CPU/GPU choice: the first GPU launch (kernel loading) is no longer counted, and the losing side is timed
  again every 64 calls (`tests/test_gpu_choice.py`).
- `benchmarks/commits/measure.py` and the `commits` workflow measure several commits on one machine, in rotating
  rounds; the native cache now also depends on `APSI_SLP`. From the start of this work to the release, on one
  EPYC 7763: n-body 4.0×, ODE 1.5×, k-means 1.27×, compiling 1.21× faster, nothing slower
  (`benchmarks/commits/results-2.4.4.md`).

## 2.0.0 — native machine code, all CPU cores and NVIDIA GPUs (9 November 2026)

Apsi 2.0 replaces "everything runs on the Python VM" with a native compiler. Python stays where it helps (the
tooling, libraries, the rest of the language), while numeric code runs as machine code built through LLVM.

### Python compatibility — write Apsi the way you write Python
- **Exceptions:** `try / except Kind, Other as e / else / finally` and `raise` (with Python's kind names; errors Apsi
  raises itself — division by zero, missing keys, bad indices, unit mismatches — match them too). Own error types
  are structs with a `message` field.
- **Generators:** `yield` and `yield from` produce values lazily; endless generators work.
- **`*args` / `**kwargs`** in definitions and `*xs` / `**d` in calls.
- **Operators on structs:** methods `add sub mul div eq lt len get contains iter to_str call hash …` are used by
  `+ - * / == < len() [] in for print() …` (the conversion of Python's special methods).
- **Pure standard modules without permissions:** `pyimport("collections")`, heapq, itertools, functools, bisect,
  re, string, copy, datetime, fractions, decimal and more need no `--allow-python` (only public, non-module
  members are exposed, so nothing reaches files, network or processes).
- New built-ins `bor band bxor shl shr bnot` (Python's `| & ^ << >> ~` for ints, sets, dicts and boolean tensors),
  `chain_lists`, `set`, `frozenset`; `json_str(…, indent=, sort_keys=)`; named tuples print as `Point(x=1, y=2)`.
- **`apsi convert` keeps behaviour instead of commenting it out:** `try/except` blocks, `raise`, generators, variadic
  functions, `for/while … else`, class attributes, special methods, `field(default_factory=…)`, nested
  comprehensions, `filter(None, …)`, `sum(xs, start)`, `nonlocal`. `tests/test_python_compat.py` converts real
  Python programs and requires identical output.

### Website commands (from any computer)
- `apsi release upload FILE… --version V` (platform detected from the file name, resumable 32 MB pieces),
  `apsi release list / delete ID / hide / unhide`, `apsi release bench results.json --version V`.
- `apsi yank NAME VERSION [--undo]`, `apsi unpublish NAME VERSION`.
- `benchmarks/heavy/run.py`: one command, live-updating table in the terminal, `--publish V` updates
  apsi.dev/benchmarks while it runs, `--apsi-root` measures another Apsi version.

### Native compiler (`@native`) — new architecture
- **Checked AST → specialised, unit-erased LLVM IR → machine code for the host CPU** (`-O3`, loop and SLP
  vectorisation, AVX2 / AVX-512 / FMA / NEON as available). Each function is specialised on the types, tensor
  dtypes/ranks/layouts and physical units of its arguments; types are inferred by abstract execution.
- **Units at zero cost:** dimensional analysis happens at compile time (wrong units are a `UnitError`), the machine
  code works on SI numbers, and results get their units back. Argument units are still checked on every call.
- **Safe by default:** 64-bit integer overflow, index range and integer/float floor-division-by-zero checks with
  source lines; Python semantics for `//`, `%`, negative indices, `min`/`max`, `round`. Strict IEEE arithmetic, so
  results are bit-identical to the bytecode engine. Index checks are **hoisted out of inner loops** by proving
  their range before the loop (the loop is versioned, behaviour unchanged), which lets LLVM vectorise.
- **`@native("fast")`**: checks off, `nsw` integers, fast-math — for proven code. **`@native("strict")`**: an error
  instead of a fallback.
- **Tensors:** direct element access on contiguous and strided tensors, row and slice views without copies,
  **fused** element-wise expressions with NumPy broadcasting (one pass, no temporaries), fused reductions
  (`sum mean min max argmin argmax prod dot norm`), `zeros/ones/full/*_like`, zero-copy tensor returns, and
  per-iteration memory arenas so temporaries created in loops are freed every iteration.
- **Never breaks a program:** unsupported constructs or argument kinds fall back to the bytecode engine with one
  note naming the construct and line; `grad` of a native function, `evolve` calling native right-hand sides, and
  native ↔ bytecode calls all work.
- **Signed machine-code cache** (`~/.apsi/cache/native`, HMAC-SHA256 with the per-user key), keyed by IR, CPU,
  CPU features, LLVM and Apsi versions.
- **Benchmarks** (`benchmarks/`, [`docs/NATIVE.md`](docs/NATIVE.md#performance)): 100–3,500× faster than 1.10;
  `@native("fast")` fastest or tied single-threaded on Mandelbrot, spectral-norm, sieve and fused-array sums
  against GCC, G++, Clang, Rust and Go, within 6–20 % on n-body and matmul.

### Exact semantics
- Native code now follows the bytecode engine **exactly**, including where Python numbers and NumPy scalars
  (tensor elements) obey different rules (division by zero, Int overflow, `//` and `%` by zero, `0.0 ** -1`): every
  value's origin is tracked at compile time, or with a one-bit run-time flag when it depends on the path taken,
  through variables, branches, `min`/`max` and function returns. Results come back as the same Python class.
- `tests/test_native_fuzz.py`: seeded differential fuzzing of random programs with Python and NumPy arguments —
  values, errors and result classes must all match (0 differences in 14,400 calls). Bugs it found and that are fixed:
  `-0.0 // nan` (CPython treats NaN as true), `floor`/`ceil` return Ints like the bytecode engine, provenance lost
  through `abs` and Bool → Int.

### Parallelism
- **Native thread runtime**: dispatcher and workers in machine code, spinning workers with `pause`, a seqlock-style
  job hand-off, one cache line per shared field and guided chunk claiming — a parallel region starts in ~5 µs
  instead of ~70 µs; parallel speed-ups improved accordingly (spectral-norm 15.9 → 12.6 ms, matmul 20.9 → 15.0 ms
  on 2 cores). Stress-tested with hundreds of thousands of regions, errors mid-region, nesting, thread-count changes
  and concurrent callers, including under gdb; this found and fixed a use-after-return race in the error path and
  an out-of-bounds read.
- **Call latency** from bytecode into native code: ~0.9 µs (was ~8 µs) through a signature cache, a direct typed
  entry point and tensors passed as the NumPy object (struct layout measured and verified at start-up); Ints beyond
  64 bits are routed to the bytecode engine instead of being truncated.
- **`parallel for`** (soft keyword): iterations on all CPU cores in native code; deterministic reductions
  (`+= -= *=`, `x = min(x, …)`, `x = max(x, …)`) that give **bit-identical results for any thread count**; one
  thread wake-up per core per loop (chunks are claimed by native workers with an atomic counter). An ordinary `for`
  on the other engines, so programs stay portable.
- **Automatic multi-core kernels:** fused tensor expressions and `sum`/`mean`/`prod`/`min`/`max` over 131,072 or more
  elements run on all cores without any code change, with deterministic chunked combination;
  `native_threads(n)`, `APSI_THREADS`, `apsi run --threads N`.

### GPUs (`@gpu`)
- A `parallel for` becomes a CUDA kernel: Apsi generates **PTX for sm_75** (GTX 1660 / RTX 20xx and newer) with
  LLVM's NVPTX backend and loads it through the **CUDA driver API** (`nvcuda.dll` / `libcuda.so.1`) — no CUDA
  toolkit needed. `+=` reductions use GPU atomics.
- **Multi-GPU:** iterations are split across all GPUs (`APSI_GPUS` to choose); each GPU copies back only the rows it
  wrote. Without a GPU, or for kernels outside the GPU rules, the function runs on all CPU cores instead.
- `gpu_info()`; `use gpu`'s `gpu_info()` now works with only the NVIDIA driver (it required CuPy and crashed without it).

### Large models
- **`apsi plan` / `use scale`**: plans training of 1B–2T-parameter models, dense or mixture-of-experts, BF16 or
  FP8, on 13 GPU types: tensor × pipeline × data-parallel layout, recomputation, memory per GPU, GPU count, nodes,
  days, GPU-hours, dataset size and serving memory, with the standard published accounting
  ([`docs/SCALE.md`](docs/SCALE.md)).
- **`@` in native code** runs on the multi-threaded BLAS (the same kernels as NumPy), so matrix-heavy native
  functions get BLAS speed plus fused element-wise work around it.

### Science, engineering and medicine
- New standard modules, all verified against reference implementations (`tests/test_science.py`):
  - `use special`: gamma, digamma, beta, error functions and inverses, regularized incomplete gamma/beta and
    inverses, Bessel J and I, elliptic K and E, Legendre/associated Legendre, Hermite, Laguerre, Chebyshev,
    spherical harmonics, ζ, E1. Relative errors are 1e-16 to 1e-13 against SciPy.
  - `use stats`: 11 distributions (pdf/pmf, cdf, sf, ppf, sample), descriptive statistics, t-tests, ANOVA,
    χ², Fisher's exact test, Mann–Whitney, Wilcoxon, Kruskal–Wallis, exact two-sample KS, Jarque–Bera,
    Pearson/Spearman/Kendall, binomial test, Wilson and Clopper–Pearson intervals, OLS and logistic regression,
    power and sample size (exact noncentral t), bootstrap, permutation tests, Bonferroni/Holm/BH/BY. Results agree
    with SciPy and statsmodels to 1e-10 or better.
  - `use signal`: Butterworth design (second-order sections), zero-phase filtering with SciPy-identical edges,
    notch, windows, convolution, peak detection (height, distance, prominence), Welch, spectrogram,
    Savitzky–Golay, resampling, Hilbert envelope.
  - `use mechanics`: Verlet, 4th-order Yoshida and RK4 integration; Hamiltonian and Lagrangian dynamics whose
    equations of motion come from automatic differentiation; N-body gravity with energy and momentum
    tracking; Kepler's equation, orbital elements, Hohmann transfers; inertia tensors, quaternions and torqued
    rigid bodies; normal modes; Euler–Bernoulli beams and plane trusses by finite elements.
  - `use pde`: heat (Crank–Nicolson, ADI), wave, advection, Poisson by fast sine/Fourier transforms, 2-D
    incompressible Navier–Stokes (pseudo-spectral), conjugate gradients, BiCGSTAB, batched tridiagonal solver.
  - `use quantum`: Schrödinger bound states (fourth-order) and split-operator time evolution, expectation values
    and uncertainties, operators, spin matrices, qubit gates and circuits, measurement sampling, density matrices,
    partial trace, entropy, fidelity, concurrence, hydrogen.
  - `use physics` gains formulas with units: Planck, Wien, Stefan–Boltzmann, Lorentz transformations, Doppler,
    Snell/Fresnel/Brewster, thin lens, diffraction, Coulomb fields, exact Biot–Savart, Lorentz force, kinetic
    theory, decay.
  - `use medical`: one- and two-compartment pharmacokinetics with repeated dosing, non-compartmental analysis;
    SIR/SEIR, final size, incidence rates, RR/OR/RD/NNT, Mantel–Haenszel; diagnostic accuracy with confidence
    intervals, ROC with DeLong intervals and paired comparison, Cohen's kappa, Brier score; Kaplan–Meier, log-rank,
    Cox regression (Efron ties) and Harrell's C, matching lifelines; eGFR (CKD-EPI 2021), Cockcroft–Gault, QTc, BSA,
    BMI; ECG R-peak detection and HRV; DICOM reading (pixel-identical to pydicom, identifiers left out by default)
    with 3-D series and windowing. Marked as research and education software, not a medical device.
  - `use lab`: one seed for every generator, provenance records, JSON-lines experiment logs, measurement
    formatting, Markdown/LaTeX/CSV tables.

### PyTorch programs → native Apsi
- New module `use torch`: PyTorch's API implemented natively with PyTorch's parameter names and exact results —
  layers (convolution with groups/dilation/`"same"`, pooling, BatchNorm with running statistics, LayerNorm, RMSNorm,
  GroupNorm, Embedding, multi-layer and bidirectional LSTM/GRU/RNN, MultiheadAttention with every mask option,
  Transformer encoder/decoder), losses with all options (`weight`, `ignore_index`, `label_smoothing`, `pos_weight`,
  `reduction`), eight optimizers, fifteen learning-rate schedulers including `OneCycleLR` and `ReduceLROnPlateau`,
  `DataLoader` over tensors or your own `Dataset` classes, `state_dict` / `load_state_dict`, gradient clipping and
  gradient checkpointing.
- `apsi convert` now targets `use torch`, so schedulers, BatchNorm, attention, RNN states, custom datasets and loss
  options are converted exactly instead of being reported for review. A full training run (convolution, BatchNorm,
  LSTM, attention, AdamW, cosine annealing, clipping, label smoothing) ends with the same weights as PyTorch to 1e-9.
  `torch.save` / `safetensors` files keep PyTorch's names, so weights move between PyTorch and Apsi unchanged.
- Training state is computed once per step (`value_and_grad_aux`): values from the forward pass stay available
  without a second forward pass.
- New: `layers.custom_layer`, `layers.load_torch_weights`, `nn.loader`, more `nn` losses, the built-ins `swapaxes`,
  `permute`, `unsqueeze`, `squeeze`, a differentiable `erf` and `clip`, and the exact GELU.

### Reinforcement learning (`use rl`)
- Vectorised environments (CartPole identical to Gymnasium's, grid world, bandits), GAE, PPO (reaches the maximum
  CartPole return), double DQN, REINFORCE, DPO / IPO / Bradley–Terry / GRPO / KL-penalised RLHF objectives,
  Monte Carlo tree search, beam search and best-of-n. Guide: `docs/RL.md`.

### Memory
- Gradient checkpointing (`torch.checkpoint`, `layers.checkpoint`): about a third of the peak memory for twice the
  compute, with identical gradients (dropout masks are replayed).
- float32 training keeps parameters, gradients and optimizer state in float32 end to end (`fit(…, precision="fp32")`).

### Libraries (`.apsil`)
- New package format and registry client: `apsi install NAME` (newest version, semantic-version ranges, dependencies,
  lock file), `apsi uninstall`, `apsi pack` (checks the code, builds a reproducible `dist/NAME-VERSION.apsil`),
  `apsi publish` with API tokens, `apsi search`, `apsi lib list / info / registry / login`; the official registry is https://apsi.dev. Every download is
  verified by SHA-256 per file and scanned by Apsi Guard. Installed libraries are used with `use NAME`.
- `use NAME` now also makes the module available as `NAME.member` (unless the name is taken).
- `apsi new NAME --template lib` creates a publishable library.

### Benchmarks
- New heavy suite in `benchmarks/heavy/` against C, C++, Rust, Go and Mojo with checksum verification.

### Requirements
- Apsi now needs **Python 3.12 or newer** (tested with 3.12, 3.13 and 3.14), NumPy 1.26+ and llvmlite 0.43+. The
  Windows installer and the portable Linux build bring their own Python 3.12; `import apsi` on an older Python
  gives a clear message.

### Model files
- **Apsi checkpoints (`.apsim`)**: `save_model` / `load_model` / `model_info`. Standard safetensors files that
  also keep physical units, compressed tensors (INT8/INT4/FP8/FP6/FP4/BF16) at their real size, and the parameter
  tree. A SHA-256 over the tensor table and data is checked when loading. Optional HMAC-SHA256 signatures use a
  per-user key or a shared key. Sharding with a Hugging Face style index supports 70B–2T-parameter checkpoints.
  Writes are atomic, and loading is memory-mapped.
- **GGUF**: `save_gguf` / `load_gguf` / `gguf_info`, version 3, F32/F16/BF16/Q8_0/Q4_0 and integer tensors, all
  metadata types. Q8_0 and Q4_0 output is bit-identical to the reference `gguf` package (0 of 1,331,200 bytes
  differ over 200 random matrices).
- `apsi model info | verify | convert` converts between safetensors, GGUF and `.apsim`.
- Hardened parsers: header sizes, offsets and tensor sizes are checked before mapping, and fuzzed files produce
  clear errors instead of crashes. The model functions are covered by permission checks and `apsi audit`.

### Tools
- `apsi native info | explain FILE | ir FILE FN | asm FILE FN | clear-cache`; `apsi run --native` (every function
  that allows it becomes machine code); `apsi doctor` reports the native compiler and the GPUs.
- New built-ins `native`, `gpu`, `native_threads`, `native_info`, `gpu_info`; editor grammars and snippets
  (`native`, `pfor`, `gpu`) for `parallel`, `@native` and `@gpu` in every supported editor.
- Examples `31_native_speed.apsi` and `32_gpu.apsi`; `tests/test_native.py` runs every native construct against the
  bytecode engine and requires identical results and errors.
- [`docs/NATIVE.md`](docs/NATIVE.md) (native code reference and benchmarks) and
  [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) (`apsi` not recognized and PATH, VS Code colours and
  Ctrl+F5, `needs permission 'python'`).

### REPL
- The prompt shows the current folder, like a shell: `C:\Users\me\project apsi>` (`~/project apsi>` on Linux; long
  paths shortened in the middle; `APSI_PROMPT=short` for the plain `apsi>`). `cd` no longer prints the folder,
  since the prompt shows it.
- `ls` / `dir` print an aligned table: folders first, then files, with modification time and size, a header and a
  summary line (`1 folder, 2 files (2.9 KB), 1 hidden (ls -a)`); empty folders say so.
- A line ending in an operator (`let x = 1 +`) now continues correctly: the REPL already waited for the next line,
  but the two lines were then rejected as a syntax error.

### Fixes
- **Windows setup wizard build:** the wheel builder read `pyproject.toml` with a regular expression and wrote the
  dependency `pyreadline3>=3.4; sys_platform == \"win32\"` with the escaping left in, which pip rejects
  (`invalid metadata: Expected a marker variable or quoted string`). It now uses a real TOML parser (`tomllib`,
  with a correct fallback for Python 3.9/3.10) and refuses to write malformed requirements.
- The wheel builder, `apsi build`, the installation manifest (`apsi verify`) and the playground bundle now include
  subpackages (previously only top-level files were packaged and verified).
- Installers say clearly that terminals and editors opened before installation keep the old PATH, and the Linux
  installer prints the command that fixes the current shell.

### Packaging
- New dependency: `llvmlite` (prebuilt wheels for Windows and Linux; it contains LLVM). The Windows payload and the
  Linux portable build bundle it; the shell installer installs it into a private environment when the system lacks
  it; the `.deb` recommends `python3-llvmlite`. Without it Apsi still runs, on the bytecode engine.

## 1.10.0 — first production release with installers (8 November 2026)

Development started on **Sunday, 8 November 2026 at about 04:00** (Bangkok time, UTC+7); this release was completed the same morning at about **09:00** — about **5 hours** of development.

### Command line and REPL
- **New REPL**: shell words work as in a terminal (`cd C:\Users\me\project`, `cd -`, `pwd`, `ls`/`dir`, `clear`/`cls`,
  `run app.apsi`, `exit`), any operating-system command with `!cmd`, and 26 `:commands` (`:help`, `:vars`, `:type`,
  `:doc`, `:time`, `:bench`, `:load`, `:reload`, `:run`, `:check`, `:test`, `:fmt`, `:edit`, `:paste`, `:save`,
  `:history`, `:ast`, `:tokens`, `:reset`, `:perms`, `:env`, …)
  - automatic multi-line input (open brackets, trailing `:`, `\`, `=`, `,` or an operator), `_` holds the last result
  - persistent history, Tab completion of names, fields, `:commands` and paths (pyreadline3 on Windows),
    colours (respects `NO_COLOR`), Ctrl+C cancels the current input instead of quitting, helpful hints after errors
- **Shortcuts**: `apsi` alone starts the REPL (or runs a program piped on stdin), `apsi FILE.apsi ARGS` runs a file,
  `apsi -e "CODE"` evaluates code, `apsi NAME` runs an `apsi.toml` task, mistyped commands get "did you mean"
  - permission flags may come first and never swallow the file: `apsi --allow-python app.apsi`,
    `apsi run --allow-read app.apsi`, `apsi --allow-python -e "CODE"`
- **Projects**: `apsi new NAME --template app|lib|physics|ai|server`, `apsi init`, `apsi.toml`
  (`[project] main`, `[run] profile/allow`, `[tasks]`), `apsi task [NAME]`; `apsi run` / `apsi test` without
  arguments use the project
- **New commands**: `apsi eval`, `apsi watch` (re-run / re-test / re-check on save), `apsi bench`, `apsi doc`,
  `apsi completion bash|zsh|fish|powershell`, `apsi help COMMAND`
- `apsi run`: program arguments (read them with `args()`), `--time`, `--watch`, `-` for stdin;
  `apsi check` and `apsi fmt` accept folders and default to the current folder; coloured error messages
- New built-ins: `args()`, `input(prompt)`, `exit(code)`
- **`apsi build app.apsi`** makes an executable (`app.exe` on Windows, `app` on Linux) containing the program, its
  imports, the parsed program, Apsi as bytecode and the permissions chosen at build time; `--standalone` (Windows)
  adds its own Python runtime with the packages the program uses, `--windowed`, `--add` for data
- **compile cache**: every program file is parsed once per process (previously the Guard scan, the checker and the run
  each parsed it) and kept in a signed on-disk cache (`~/.apsi/cache/compiled`); `apsi compile PATHS` fills it ahead
  of time, `--runtime`, `--stats`, `--clear`, `APSI_NO_CACHE=1`

### Python to Apsi
- **`apsi convert`** translates Python files and whole folders: let/var inference, block-scope hoisting,
  functions, closures, lambdas, classes and dataclasses (with inheritance), generators, comprehensions, f-strings,
  nested and starred unpacking, `with open`, try/except, comments and docstrings
- library mapping for numpy, math, random, json, time, os.path, sys, statistics, PyTorch tensors, `torch.nn`
  layers (→ `use layers`) and `torch.nn.functional`; every other library keeps working through `pyimport`
- every place that is not an exact translation is reported with its line; the result is checked automatically;
  `--run` converts, checks and runs; **Apsi: Convert Python File to Apsi** in VS Code/Cursor

### AI
- **`use layers`**: any architecture as a graph of layers — `sequential`, `residual`, `parallel`, `dag` (any directed
  acyclic graph with several inputs/outputs), dense, convolution, pooling, LSTM/GRU, multi-head and cross attention,
  transformer blocks, normalisation, dropout, 12 activations
- **graph neural networks**: `graph()`, GCN, GraphSAGE, GAT, GIN, graph pooling and differentiable
  `segment_sum/mean/max/softmax` (gradients verified against finite differences)
- model zoo: `mlp`, `resnet_mlp`, `cnn`, `lstm_classifier`, `transformer_lm`, `transformer_classifier`, `autoencoder`,
  `vae`, `gcn_net`, `gat_net`, `gin_net`, `siamese`; `fit` (mini-batches, graph masks, validation), `predict`, `summary`
- **PyTorch backend**: every `use layers` model trains and runs on PyTorch with `fit(…, backend="torch")` — CPU,
  NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU; precisions fp64/fp32/tf32 and bf16/fp16 mixed precision (automatic
  loss scaling), `torch.compile`, fused attention, cuDNN LSTMs; `backend="auto"`, `devices()`,
  `torch_module(model, params)` (a real `torch.nn.Module`) and `params_from_torch`; `check_torch()` compares every
  layer's outputs and gradients with NumPy. Needs `--allow-python`. Guide: `docs/BACKENDS.md`
- `apsi pkg install torch-auto` (also used by the `ai` group and the setup wizard) picks the PyTorch build from the
  NVIDIA driver version — CUDA 12.8 / 12.6 / 12.4 / 11.8 — ROCm for AMD on Linux, else CPU;
  explicit builds: `apsi pkg install torch-cuda` (CUDA 12.6) · `torch-cu128` (RTX 50) · `torch-cu124` · `torch-cu118` · `torch` (CPU):
  PyTorch is taken from PyTorch's own index (a CPU-only wheel from PyPI can no longer slip in), an installed build is
  kept, a different build replaces it
- `fit` mini-batches models with several inputs (`dag(inputs=[…])`, `siamese`); new `mean_pool(axis)` layer
- new complete reference `docs/LAYERS.md` (every layer with shapes and parameters, recipes, error messages)

### Physics, mathematics, data
- `sci.solve_ivp`: implicit, L-stable, adaptive TR-BDF2 for stiff systems and adaptive Dormand–Prince RK45, with units
  and dense output (`t_eval`); reproduces the Robertson kinetics reference values
- `fsum` (correctly rounded sums) and Python-compatible built-ins (`any`, `all`, `divmod`, `pow`, `ord`, `chr`, `dict`,
  `set`, `tuple`, `iter`, `next`, `format`, `getattr`, `hasattr`, …)
- data pipelines: `from_jsonl`, `from_parquet`, `interleave`, `window` (sliding windows), `shard`
- new examples `28_any_architecture` and `29_stiff_chemistry`

### Editors
- **one command for every editor**: `apsi editors [list|install|uninstall]`, also run by the setup wizard (component
  *Code editor support*, listed on the *System check* page) and undone by the uninstaller
- VS Code family — **VS Code, Cursor, Windsurf, VSCodium, VS Code Insiders, Trae** — get the same extension (through
  their command-line tool, or unpacked straight into their extension folder when the tool is missing)
- **Sublime Text** package: colours, build system with variants and clickable errors, command palette, comments,
  indentation, Goto Symbol, snippets
- **Neovim / Vim** package: filetype, colours, indentation, `:make`, mappings, help file; the language server starts
  automatically in Neovim
- **Notepad++** user-defined language with Apsi colours
- **JetBrains** TextMate bundle, **Helix**, **Zed** and **Emacs** (`apsi-mode`) configurations
- `tools/build_editors.py` keeps the Sublime/TextMate grammar and snippets identical to the VS Code ones

### Fixes
- `use hub` on the processor: a product could wait forever when several threads used the model and a worker
  thread went to sleep at the same moment (a lost wake-up, seen on ARM64). Publishing a job and counting the
  sleeping workers are now sequentially consistent atomics, and a worker leaves its sleep with an atomic count.

### Python conversion: libraries come along
- `apsi convert` converts the installed libraries a program imports that are written in Python (found in the
  program's `.venv` of any Python version, or in the converting Python) into `apsi_packages/` next to it, with their
  data files and `.dist-info`; the result runs on Apsi alone. Dynamic imports, `importlib.resources` and
  `importlib.metadata` find the converted libraries. Verified with `requests` + `urllib3` + `idna` + `certifi`
  (63 modules) against a local HTTP server with the real libraries blocked. `--no-packages` keeps Python imports.
- Libraries of compiled code (C, C++, Rust) stay Python imports; the notes say so and name Apsi's own tool for the
  job; libraries that are not installed are listed once
- `apsi run` no longer uses a `.venv` next to the program by itself (only `--venv DIR`)
- `from .pkg import submodule` inside a package converts to the submodule (relative level kept)

### VS Code extension
- `apsi run` does not mix in a `.venv` of another Python version or build (for example a free-threaded 3.14 venv
  under Apsi's 3.12): its compiled packages cannot load there ("No module named 'pyarrow.lib'"); it says so and
  how to install the packages for Apsi instead
- Apsi Guard: words in a docstring or long message are checked only when they are paths (a sentence that mentions
  `.env` or credentials is not code that reads them), `tdata` must be a folder name (no match inside `netdata` or
  `metadata`), and a line gives one finding per kind
- `apsi test examples` no longer downloads a model or opens ports: `31_ai_server` and `27_pretrained_models` load
  their models only when run, not under `apsi test` (the Windows build waited for a 1 GB download there)
- **finds the installed Apsi of every layout:** the side-by-side installs (`Programs\Apsi\<version>`, the version
  chosen with `apsi use` first) run through their own Python directly; a launcher found on PATH (`apsi.cmd`) is
  started through the shell, which current VS Code needs on Windows (before, the language server could not start and
  **Convert Python File to Apsi** failed with an empty output)
- **Convert Python File to Apsi** runs in the background, the progress note closes when it ends, and a failure says
  why (the command line and the error are in the Apsi output)
- richer grammar: definitions vs. calls, built-ins, parameters, types and generic types, units in their own colour,
  `as [unit]`, `±`, derivatives, f-string formats, triple-quoted strings, decorators, `TODO`, Apsi code blocks in Markdown
- **Apsi Dark** / **Apsi Light** themes, snippets, smarter indentation and folding
- commands: Run, Run with Arguments, Run Project, Test, Test Project, Check, Watch, Benchmark, Audit, REPL,
  Run Selection in REPL (`Shift+Enter`), Load File into REPL, Run Project Task, New Project, Show Documentation,
  Run Apsi Command, Restart Language Server; ▶ button, status-bar button, right-click menus, key bindings
- task provider for `apsi.toml` tasks and an `$apsi` problem matcher
- the file icon is now the Apsi logo letters only, on a transparent background

### Installers
- **`ApsiSetup-1.10.0-linux.sh`**: one-file installer for every Linux distribution (and WSL), no root, built offline
  by `packaging/make_linux_installer.py`: commands, `.apsi` file type and icons, *Run with Apsi*, templates, editor
  support, `uninstall.sh`; uses the system Python and installs numpy privately only when it is missing
- the wheel is built with the standard library only (`packaging/make_wheel.py`), so release builds work offline;
  the `.deb` now carries the release manifest (`apsi verify` passes)
- Windows: deep recursion works again — the program thread asked for a 256 MiB stack, which Windows refuses (the
  limit is below 256 MiB), so programs fell back to a 1,000-level limit; now 255 MiB with smaller fall-backs
- **Windows 10/11**: `ApsiSetup-1.10.0-x64.exe` contains Python 3.12 and numpy — nothing else to install, no administrator rights
  - adds `apsi` to PATH, creates Start-menu entries and registers `.apsi` files
  - `.apsi` files: logo icon (letters only, transparent, every standard size 16–256), *Run with Apsi*, *Edit*
    (VS Code when installed), *Test with Apsi*, and **New → Apsi source file**; Explorer refreshes the icon immediately
  - uninstall from Settings → Apps
- the setup wizard shows its *Preparing Apsi Setup…* window immediately and keeps it on top of other windows until the
  wizard is ready, then opens the wizard in its place; a balanced 900 × 610 window; software rendering, crash and
  load-failure recovery, and helpers that can never crash Setup (more stable on every GPU driver); English-only locales
  make the package smaller and faster to unpack
- Linux: `.apsi` file icons in every size, *New Document → Apsi file* when `~/Templates` exists, more terminals
  for *Open the REPL*
- **Portable Windows**: `apsi-1.10.0-windows-x64.zip` — unzip and use
- **Linux (Debian/Ubuntu)**: `sudo apt install ./apsi_1.10.0_all.deb`
- **Any system**: `pip install apsi-1.10.0-py3-none-any.whl`

### Security (see docs/SECURITY.md)
- **Apsi Guard** scans programs automatically before they run; `apsi scan` scans on demand (Microsoft Defender/ClamAV with
  `--av`, YARA rules and block lists)
  - detects Trojan Source, look-alike characters, password or key theft, data exfiltration, start-up persistence,
    crypto-miners, ransomware patterns, sandbox escapes and obfuscated code
- **Ransomware shield**: stops a program that rewrites or deletes many existing files in a short time, or touches a decoy file
- **Protected locations**: no program may overwrite `~/.apsi`, the runtime, system folders or start-up files; reading
  password stores needs an explicit, specific permission
- **Network guard**: blocks SSRF (cloud metadata, link-local), checks every redirect and limits response sizes
- `--allow-python` allows ordinary libraries only; subprocess, os and ctypes need `--allow-python=all`
  - `--allow-ffi=lib@sha256` pins native libraries by hash; libraries in temp folders are refused
- the installed runtime runs Python isolated (`-I`)
- **Setup**: checks the SHA-256 of every payload file before installing, validates the target folder, enables Electron fuses,
  checks the sender of every IPC message and whitelists every option

### Setup wizard (Electron + React)
- Express and Custom modes: system check, folder (validated while you type), components, optional packages
  (GPU/ONNX/PyTorch/Transformers), security profile and Apsi Guard, summary, progress with rollback
- maintenance mode: Modify, Repair, Uninstall; `--silent` for unattended installs
- the Apsi logo in every standard size (ICO 16–256, PNG 16–1024) for Setup, NSIS, `.apsi` files, VS Code and the playground

### Package commands
- `apsi pkg list | install | remove | lock | audit` installs library bundles (gpu, onnx, torch, transformers, sci, data, ai, all)
  - binary wheels only, locked with hashes
- `apsi scan`, `apsi audit`, `apsi verify`, `apsi config`
- `setup.ps1` / `setup.sh` install, test and build the installers in one command

### Language and libraries
- `use precision`: FP64, FP32, FP16, BF16, FP8 (E4M3/E5M2), FP6 (E3M2/E2M3), FP4 (E2M1), INT8, INT4, UINT8
  - bit-exact with the standards, bit-packing, per-channel quantization, quantization-aware training and `qmatmul`
- `use data`: streaming pipelines (parallel map, prefetch, shuffle, batch), memory-mapped tensors on SSD, signed disk cache
- `use parallel`: tasks, channels, locks, atomics, parallel_for/reduce, set_threads, bench
- `use web`: HTTP server for many concurrent requests (asyncio + worker pool + multi-process), secure by default
  - JWT, API keys, rate limits, CORS, static files, metrics, TLS
- `use gpu`: `device()`, `to_device()`, `gpu_info()`; autodiff works on CuPy tensors
- `use models`: memory-mapped safetensors read/write, compressed loading (INT8/FP8/FP4), `quantize_model`, `qlinear`,
  ONNX Runtime, Hugging Face, PyTorch
- a line starting with `|>` continues the previous line
- `from_tensors(..., batch=N, shuffle=true)` yields vectorized batches
- new examples: `23_web_api`, `24_low_precision`, `25_data_pipeline`, `26_model_serving`, `27_pretrained_models`

### Documentation
- everything is in English
- [`docs/LANGUAGE.md`](docs/LANGUAGE.md): one complete reference for the syntax, the type system, units, functions,
  structs, modules, every built-in and module member, the REPL, the command line and `apsi.toml`
  (replaces `SPEC.md` and `STDLIB.md`)

## 0.3.0
- script installers for Windows/Linux, CI, language server, VS Code extension, `apsi fmt`, web playground, `use sci`, LSTM/GRU

## 0.2.0
- Apsi → bytecode compiler, higher-order autodiff, `±` uncertainty, `rk45`

## 0.1.0
- the language, units, shape generics, autodiff, `evolve`, nn, permissions, interop
