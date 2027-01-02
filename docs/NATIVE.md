# Native code

Apsi has two ways to turn a program into machine code:

- **Native programs** (`apsi build --native`): the whole program is compiled into an executable with
  Apsi's own runtime. It contains no Python.
- **`@native` functions** inside `apsi run`: single numeric functions compiled with LLVM while the rest of the
  program runs on the Python host.

**`apsi run` uses Apsi's own runtime (3.12.2):**

```bash
apsi run app.apsi                    # compiled once (cached), then the machine code runs; no Python at run time
apsi run --aot app.apsi              # the same, and the first run waits for the build however long it takes
apsi run --python app.apsi           # the Python host (or APSI_RUN=python)
```

The first run of a program builds it quickly (-O1) and runs it; the full -O3 build is made in the background for the
runs after it. If that first build takes longer than `APSI_BUILD_WAIT` seconds (default 3), this one run is made on
the Python host while the build goes on, so a first run is never held up by a long build. A change to any `.apsi`
file next to the program, or a new Apsi, rebuilds it.

The Python host still runs a program when:

- it calls Python itself (`pyimport`, `use python`), or uses something the native compiler does not have: this is
  noticed at the first build and remembered until the program changes, without a message (`--aot` says why);
- there is no C compiler (`apsi toolchain` says which one is used);
- it is read from stdin (`apsi run -`), or an option only the host has is given: `--watch`, `--venv`, `--env-file`,
  `--fp-check`, `--native`, `--engine`, `--no-check`, `--time`, `--max-memory`, or a pinned `--allow-ffi=lib@sha256`.

Both engines apply the same rules: Apsi Guard scans the program first; files are read and written from the
program's folder; `--profile`, `--allow-read`, `--allow-write`, `--allow-net`, `--allow-env` and `--allow-ffi` grant
the same things; protected locations are never written and credential folders are not read through a blanket grant;
a wildcard `--allow-net` does not reach metadata or link-local addresses (nor private ones under `--profile strict`);
the ransomware / wiper monitor stops a program that changes too many existing files; `--timeout` stops it. An error
prints the same report (see Errors below). `tests/test_policy_parity.py` and `tests/test_error_parity.py` run the
same programs on both engines and compare.

## Native programs

```bash
apsi build --native app.apsi             # -> app.exe (Windows) / app (Linux, macOS)
apsi build --native app.apsi -o dist     # into another folder
apsi build --native app.apsi --emit-c    # also keep the generated C next to the program
apsi toolchain                           # which C compiler is used
apsi export app.apsi --to c -o app_c     # a C project: program.c, rt/, build.sh, build.bat
```

`apsi export --to c` writes the program as a C project that any C11 compiler builds with nothing of Apsi installed
(`sh app_c/build.sh`, or `app_c\build.bat` with MinGW gcc / clang / zig cc on Windows); it prints what `apsi run`
prints. Functions that `apsi build` makes LLVM machine code of keep their plain C body there, so number-heavy
loops are slower than in `apsi build --native` (the converted 5-task benchmark: 1.40 s against 0.10 s).

The program is checked first, exactly as `apsi run` checks it, and nothing is built if the checker finds an error.
It is then translated to C and compiled together with Apsi's runtime:

```
app.apsi ─► parser ─► checker ─► C ─► clang / gcc ─► app.exe
                                       ▲
              Apsi runtime (C): values, memory, exceptions, generators, units,
              tensors, automatic differentiation, GPU
              standard library: linalg, stats, sci, data, layers, models, web, crypto,
              asyncio, nn, and the everyday built-ins
```

The runtime is compiled once per compiler and machine and kept (in `~/.apsi/cache/rt`), so after the first build a
program's build compiles only the program.

### What you get

- **One file.** On Windows the program is linked statically and needs nothing beside it. On Linux x86-64 it is
  linked statically with Apsi's own C library (apsi/aot/rt/libc) unless it loads a system library (the GPU driver,
  `cload`, `gfx`, `audio`, `sqlite` / `db`); on macOS it uses libSystem. The mathematics of Apsi's C library is
  correctly rounded (double-double, with a fast first try for the common functions: the same bits, 10 to 40 times
  sooner; tests/test_libc_math.py).
- **The same behaviour as `apsi run`.** Output, number formatting, error messages with their line and column, and
  the functions named in the traceback all match.
- **Compiled for this machine.** Programs are built for the processor of the computer that builds them. To build one
  that runs on any x86-64 computer, set `APSI_PORTABLE=1`.
- **Cross-building.** `--target x86_64-pc-windows-msvc` (or another clang target triple) builds for another system.
- **Fast calls on Windows too.** The Windows x64 convention passes Apsi's 16-byte values through memory; built with
  clang for Windows, every runtime function, builtin and compiled function uses the System V convention instead
  (values travel in two registers), while calls into Windows and the C library keep the Windows one. Values are
  copied as two 8-byte words, never with overlapping partial moves.

### How values live

There is no garbage collector. Every object counts the references other objects hold to it (a list's items, a
dict's keys and values, an object's fields, a cell, a bound method, an iterator's source ...): each store into one
of them counts the new value and releases the old one. References from frames, globals and temporaries are not
counted, so a function call or an assignment to a local costs nothing extra. An object whose count falls to 0 waits
in a table; at the next safe point (on entry to a function and at the end of each loop iteration, when 4 MB have
been allocated since the last one) it is freed unless a frame, a global, a temporary or a live generator holds it,
and what it held is released in turn. The work is in proportion to what was freed and to the frames, never to the
live heap: nothing walks all objects. Tensor buffers and GPU memory are freed the same way.

Objects that refer to each other in a ring (a parent and its child pointing back) are not freed while the program
runs; a program that builds many such rings and drops them should break them (set the back reference to `none`).

A variable captured by an inner function lives in a cell. A loop variable captured by a `fn(...) => ...` gets a
fresh cell on each iteration, as in `apsi run`. Exceptions unwind frames and handlers together. Generators run on
stacks of their own (fibers on Windows); what a live generator's suspended frames hold stays held.

`APSI_MEM_STATS=1` prints the passes and the objects freed (by kind) at the end; `APSI_MEM_VERIFY=1` checks every count
against the references really held at each safe point (slow: for finding a store the runtime does not count);
`APSI_MEM_MB=N` sets the megabytes between two freeing passes.

### Tensors and the GPU

Native tensors are float64, float32, int64 or bool arrays with NumPy's broadcasting, indexing (slices, masks,
position lists, blocks of positions) and printing. `reshape` returns a view. Matrix products use packed kernels on
every core. The worker threads leave one core to the operating system and run slightly below normal priority.

```apsi
use sys
if gpu_available():
    let a = to_gpu(randn(1024, 1024))
    let b = to_gpu(randn(1024, 1024))
    print(sum(a @ b), gpu_info())
```

On the card, element-wise maths, reductions, softmax, permutes, `where`, gathers, scatters, optimizer steps and
matrix products run as Apsi's own kernels, built into the program as NPTX. Only the NVIDIA driver is needed, and the
driver compiles the kernels for whatever card it finds. Operations the card does not have yet run on the processor
and the result returns to the card. `to_host` brings tensors and whole parameter trees back.

When cuBLAS is installed (any CUDA 11, 12 or 13: a CUDA Toolkit, or the `nvidia-cublas-cu12` / `-cu13` wheels in a
`.venv`), matrix products go to it. `APSI_GPU_MATH=tf32`, `bf16` or `f16` lets it use Tensor Cores; the default
stays exact float32. `apsi cuda` shows what is found and `apsi cuda install` adds cuBLAS (see
[GPU.md](GPU.md#cuda-libraries)). Freed card memory is kept for reuse (up to a quarter of the card, or
`APSI_GPU_CACHE_MB`) and given back when an allocation would fail.

### Programs converted from Python

`apsi convert prog.py` writes `use pycompat` at the top; such a program builds natively too and prints what Python
prints: `None` / `True`, `'strings'` inside lists, CPython's order for sets of Ints, `%`-formatting, `str.format`,
`type(x)` as the type, `@property` (with setters), `@staticmethod`, `@classmethod`, `super().__init__()`, `__name__`,
`frozenset`, `issubclass`, and native stand-ins for `math`, `collections` (Counter, defaultdict, deque, namedtuple,
OrderedDict), `functools`, `itertools`, `typing`, `dataclasses`, `copy`, `sys`, `random` (CPython's Mersenne Twister:
the same numbers as Python for a seed), `heapq`, `bisect`, `string`, `operator`, `json`, `time`, `os` / `os.path`,
`abc`, `statistics` and `re` (the runtime's regular-expression engine with Python's syntax and rules: groups, named
groups, back-references, lazy quantifiers, look-ahead and look-behind, flags I M S X A, Unicode `\w \d \s` as Python).

More of Python's library is written in Apsi for native programs, so a converted program needs no Python for it:
`subprocess`, `shutil`, `glob`, `fnmatch`, `platform`, `shlex`, `tempfile`, `uuid`, `argparse`, `pathlib`, `signal`,
`atexit`, `zlib`, `gzip`, `io` (`StringIO`, `BytesIO`), `base64` (64, 32, 16), `textwrap`, `csv` (reader, writer,
`DictReader`, `DictWriter`, the excel dialects and their options) and `urllib.parse` (quote, urlencode, urlsplit /
urlparse, parse_qs, urljoin as RFC 3986).

- `zlib` and `gzip` use the system's zlib when the computer has one (`libz.so.1` on Linux, `libz.dylib` on macOS,
  `zlib1.dll` on Windows): the compressed bytes are then those of a Python that uses the same zlib. Without it, Apsi's
  own deflate and inflate do the work (`rt/apsi_zlib.c`); Python reads what they write, but the compressed bytes can
  differ from zlib's. `compress`, `decompress`, `crc32`, `adler32`, `compressobj` / `decompressobj` (streaming,
  `unused_data`, `eof`), every `wbits` form (zlib, raw, gzip, auto-detect), `gzip.compress` / `decompress` / `open`.
  A preset dictionary (`zdict`) is not supported.
- Files the program opened for writing and never closed are written out when it ends, as Python does.
- `atexit.register` functions run when the program ends, the last registered first.

`apsi convert --idiomatic` writes plain Apsi instead of `use pycompat` where it can. When the program turns values
into text it writes `use pytext` at the top: only the text of values follows Python then (`None`, `True`,
`'strings'` inside lists and dicts, `range(0, 3)`, sets in CPython's order), on both `apsi run` and native builds,
and everything else is Apsi's own. `"%s: %.2f" % (a, b)` becomes `f"{a}: {b:.2f}"`.

### Numbers

Ints have no size limit, as in `apsi run`: a result beyond 64 bits becomes an Int of any size (`2 ** 200`,
`math.factorial(100)`, `int("…")` of a long text), and goes back to the fast 64-bit form when it fits again. `use hp`
gives decimals of any precision with Python's decimal arithmetic.

### Gradients

`grad`, `value_and_grad` and `stop_gradient` work on numbers, quantities with units, tensors and trees of parameters
(lists, dicts, records, structs). A gradient can itself be differentiated, which physics-informed networks need. The
backward pass walks its graph iteratively, so very deep graphs cannot overflow the stack.

### C and C++

`cload("file.c")` or `cload("file.cpp")` compiles the source file into the program, and each
`lib.fn("name", [types], result)` becomes a typed C call. As under the Python host, the program may load it only with
`--allow-ffi` (given to `apsi run`, to `apsi build --native`, or to the built program). See [INTEROP.md](INTEROP.md#c-and-c-source-files).

### The standard library in native programs

| Module | In native programs |
|---|---|
| `linalg` | solve, inv, det, slogdet, cholesky, qr, eig, eigh, eigvals, svd, svdvals, pinv, lstsq, matrix_rank, cond, norm, trace, matrix_power, kron, cross |
| `stats` | every distribution, test, model and correction of `apsi run`, with the same results (the test suite compares them to 6 digits) |
| `sci` | fft, ifft, rfft, irfft, fftfreq, power_spectrum, trapz, cumtrapz, integrate, interp, find_root, bisect, minimize (L-BFGS, Adam), curve_fit, solve_ivp (TR-BDF2, Dormand–Prince), einsum |
| `data` | the pipelines (sources, map, filter, batch, shuffle, window, shard, interleave, cache…), `.npy` files, glob patterns |
| `layers` | dense, mlp, cnn, lstm / gru layers, attention (grouped-query, RoPE, QK norm), transformer blocks, encoders and language models, normalisations, residual and parallel blocks, `fit`, `predict`, `summary` |
| `models` | safetensors (BF16 / F16 decoded on load) and `.apsim` checkpoints with their SHA-256, readable by `apsi run` and back |
| `web` | `server()` with routes, hooks, CORS, rate limits, static files, JWT and API keys, on Apsi's own HTTP/1.1 event loop |
| `crypto` | SHA-2, SHA-3, BLAKE2, SHA-1, MD5, HMAC, scrypt and PBKDF2 password hashes, Base64, secure random numbers |
| `asyncio` | `import asyncio` / `pyimport("asyncio")`: `async fn`, `await`, run, sleep, gather, create_task, wait_for, Event, Lock, Queue |
| `special` | gamma, beta, incomplete gamma and beta with their inverses, erf / erfinv, Bessel J and I, elliptic K and E, Legendre, Hermite, Laguerre, Chebyshev, spherical harmonics, zeta, E1 |
| `signal` | Butterworth filters as second-order sections, `filtfilt` (zero phase, as SciPy), notch, windows, convolution, peaks, Welch spectra, spectrograms, Savitzky–Golay, resampling, Hilbert envelope |
| `config` | TOML (read by Apsi's own parser), JSON, INI and `.env` settings, the environment and `--set` arguments, defaults with types, `${...}` references |
| `physics` | constants, the formulas with their units, `fields` (gradient, laplacian), `meshgrid` |
| `pde` | tridiagonal solves, heat (Crank–Nicolson, ADI), waves, advection, fast Poisson solvers, pseudo-spectral Navier–Stokes, CG, BiCGSTAB |
| `mechanics` | integrators, Hamiltonian / Lagrangian flows (by autodiff), N-body, orbits, rigid bodies, normal modes, beams, trusses |
| `precision` | FP16, BF16, FP8 (E4M3 / E5M2), FP6, FP4, INT8 / INT4 / UINT8: bit-exact rounding, quantised tensors, `round_to` with straight-through gradients (its names work without `use`, as in `apsi run`) |
| `lab` | seeds, provenance, experiment logs, `format_measurement`, Markdown / LaTeX / CSV tables |
| `sys`, `gpu` | `device`, `to_device`, `hardware`, `cpu_threads`, GPU info |
| `tokens` | `pack` / `unpack`, `dedupe` / `expand`, `diff` / `patch`, `best`, `count` (the estimate), `savings` |
| `dataframe` | typed columns, expressions, filter / select / group by / join / sort / window, CSV (parsed in C), JSON, the same table printout |
| `db` | SQLite through the SQLite library the system already has (Windows 11+, Linux, macOS; `APSI_SQLITE` names another); PostgreSQL (the wire protocol: SCRAM-SHA-256 / md5 / password, prepared statements, arrays, json, bytea, LISTEN / NOTIFY) and Redis (pipelines, pub/sub, every command by name) written in Apsi on native TCP connections. `numeric` comes back as a float and dates as text |
| `net`, `http_get`, `http_post_json` | HTTP and HTTPS requests: WinHTTP on Windows; sockets and Apsi's own TLS (1.3, and 1.2 for servers without it) on Linux and macOS (`HTTPS_PROXY` / `NO_PROXY`, `APSI_CA_FILE`); redirects, `HTTPError` |
| `quantum` | grid Schrödinger solver, split-operator evolution, operators, `expm`, spins, qubits and gates, density matrices, entanglement, hydrogen (complex128 tensors; `measure` draws from the native generator) |
| `rl` | CartPole, GridWorld and bandit environments, discounted returns, GAE, PPO, DQN, REINFORCE, evaluation, preference / DPO / IPO losses, KL-penalised rewards, GRPO advantages, PPO clip loss, sequence log-probabilities, MCTS, beam search, best-of-n |
| `torch` | PyTorch's layers (Linear … Conv1d/2d with stride, padding, dilation and groups, pooling with ceil mode, batch / layer / group / RMS norm with running statistics, LSTM / GRU / RNN, MultiheadAttention, Transformer encoder / decoder), the functional forms, every loss with weights / ignore_index / label smoothing, SGD … RAdam with PyTorch's update rules, all the learning-rate schedulers, DataLoader, state_dict / load_state_dict; `init(seed)` draws from the native generator |
| `parallel` | tasks (`spawn`, `wait_all`, `wait_any`), channels, locks, atomics, `parallel_for` / `parallel_reduce`, `sleep`, `set_threads`, `bench`: tasks take turns on stacks of their own (tensor kernels inside them use every core) |
| `ffi` | `ffi.cload` and the C type names, the same as the built-in `cload` |
| `scale` | training plans for 1B … 2T-parameter models (TP × PP × DP layout, recomputation, memory per GPU, GPUs, days), inference memory, the GPU table |
| `hp` | decimals of 2 to 100 000 significant digits with Python's decimal arithmetic, rounding and text: roots, exp / ln / log10, trigonometric and hyperbolic functions, exact sums and dot products, LU solve / det / inv, factorial, gamma |
| `layout` | C structs with natural or packed alignment, little / big endian, bit fields, arrays, nested structs, `pack` / `unpack`, views over a `bytearray`, C headers with static assertions, device register maps |
| `medical` | pharmacokinetics and NCA, SIR / SEIR, epidemiology, diagnostic accuracy, ROC with DeLong, Kaplan–Meier, log-rank, Cox regression, clinical formulas, ECG R-peaks and HRV, DICOM images and series |
| `env`, `log` | `.env` files and secrets; leveled logging to the console and rotating text / JSON files, timers, reading logs back |
| `llm` | your own language model (one Apsi file shared with `apsi run`): tokenizers, GQA / RoPE / SwiGLU transformers with mixtures of experts, weighted data, LoRA fine-tuning, chats with a kept key / value cache — see [LLM.md](LLM.md) |
| `pinn` | physics-informed networks (one Apsi file shared with `apsi run`): first, second and mixed derivatives in one pass, Fourier features, balanced loss terms, learned constants — see [PINN.md](PINN.md) |
| `hub` | Hugging Face tokenizers (`tokenizer.json`: byte-level BPE, BPE with byte fallback, WordPiece, Unigram), encoders (BERT family) and decoders (GPT-2, Llama, Mistral, Qwen, Gemma) run in float32, Hub downloads into the cache `apsi run` uses |
| `memory` | RAM / swap / SSD / cgroup measurements, pressure, budgets, pools, `fit_batch`, the two-tier store (`.npy` files shared with `apsi run`); arrays stay in RAM |
| `rt` | real-time loops, `ticks`, the scheduler, frame helpers (gray, resize, downsample, diff, motion, ema, box_blur, threshold, edges), detection (`background`, `blobs`, `tracker`), 3-D (`intrinsics`, `rotation`, `transform`, `project`, `locate`, `backproject`, `stereo_depth`), synthetic and list sources, cameras, files and network streams through ffmpeg (`camera`, `stream`, `--allow-ffi`), the video pipeline; frames are float32 0…255; the heavy frame work (gray, masks, the background step, labelling) is C on every core |
| `web` (more) | WebSocket routes (message mode), rooms and `websocket_connect` (`ws://`, `wss://`); HTTPS / `wss://` serving with `tls_cert` / `tls_key` through Apsi's own TLS 1.3 and 1.2 (RSA or EC P-256 / P-384 keys, PEM) on every system |
| `layers` (more) | graphs (`graph`, `batch_graphs`, segment sum / mean / max / softmax), GCN, GraphSAGE, GAT, GIN, GINE, graph pooling, `gcn_net` / `gat_net` / `gin_net`, mixtures of experts (`moe`, `transformer_block(ffn="moe")`), `fit(graph=)` and `fit_batches` with accumulation, clipping and schedules; `segment_sum` in C with its gradient; long-range graphs (`graph_transformer`, `global_attention`, `mix_hop`, `graph_memory`, `pick_rows`, `k_hop`, `hop_distances`, `eccentricity`, `graph_transformer_net`), typed nodes (`typed_linear`, `typed_norm`, `hgt`); `dag`, `add` / `multiply` / `concatenate`, `siamese`, `autoencoder`, `vae` / `vae_loss`, `scale`, `bilinear`, `grad_scale`, `checkpoint`, `tied_output`, `model_state` |
| `db` (more) | MySQL / MariaDB (native and caching_sha2 passwords, RSA, TLS) and MongoDB (SCRAM, BSON, cursors) written in Apsi; `db.pool` |

Convolutions and max pooling run as C kernels (image columns and the packed matrix product) with their gradients,
about 1.7× faster than `apsi run` on a small CNN.

### What is not native yet

These programs keep running with `apsi run`. A native build that reaches one of them stops with a message that says so.

- in `layers`: `diagnose`, `pack_model` / `load_package`, `training_params` / `training_update` and the PyTorch
  bridge; ONNX and PyTorch files in `models`; `pinn_fit(backend="gpu")` (Taylor mode on the card; the processor path
  is native); Parquet and `train_tokenizer(engine="rust")` in `data`; PostgreSQL / Redis / MySQL over TLS and TLS
  serving on Windows; `layout`'s `numpy_dtype()`; WebSocket session mode (`handler(ws)` looping over messages: write
  `handler(ws, msg)`)
- the module `python`; in programs converted from Python, Python modules other than the
  stand-ins listed under "Programs converted from Python"
- Python modules other than the ones Apsi has its own version of go through the Python bridge (below)

Random numbers are the same as in `apsi run`: `seed`, `rand`, `randn`, `randint` and `permutation` draw NumPy's
Generator (PCG64) sequence bit for bit. What draws from a generator of its own under `apsi run` does so natively too
(a layer's `init(seed=…)` in `torch`, a seeded `DataLoader`, every environment and algorithm in `rl`), so dropout
masks, shuffles, episodes and actions come out the same.

### Python libraries in native programs: the bridge

`pyimport("any_library")` (and what `apsi convert` writes for a library Apsi has no version of) works in a native
program too. The first use starts a Python process beside the program, and the program talks to it one JSON line at
a time (`lib/_py/_bridge.apsi`).

- Plain values come back as Apsi values: none, bools, numbers, text, bytes, lists, tuples and dicts.
- Anything else comes back as a handle that works like the object itself: attributes, calls with keyword
  arguments, indexing, `len`, iteration, `str`, arithmetic, comparisons and `with`.
- The program stays Apsi; only the library runs in Python.
- It needs Python on the machine (`APSI_PYTHON`, else `python3` / `python` on the PATH) and `--allow-ffi`.
- The modules Apsi has its own version of use the bridge only for a name that version lacks (`math.comb`, say):
  that one name comes from Python, and the rest of the module stays native. math, json, re, os, sys, signal,
  subprocess, shutil, glob, pathlib, argparse and the others in "Programs converted from Python" are Apsi's own.
- `apsi run` still gives such a program to the Python host, where the library runs in the same process.

```apsi
let difflib = pyimport("difflib")
print(difflib.get_close_matches("appel", ["apple", "apply", "ample", "maple"]))   # ["apply", "apple", "maple"]
let Fraction = pyimport("fractions").Fraction
print(str(Fraction(1, 3) + Fraction(1, 6)))                                         # 1/2
```

### Errors

A native program that stops on an error prints the same report as `apsi run`, and exits with code 1: the file name as
it was given, the line and column of what failed (the operator, the `[`, the key, the attribute's name, the call), the
same words, and the calls it was in (repeated calls folded). A misspelt attribute or method gets a suggestion
(`Str has no attribute 'uper' (did you mean 'upper'?)`), and so does a misspelt module name at build time:

```
app.apsi:12:15: RuntimeError: index out of range for this List (positions start at 0; [-1] is the last element; len() gives the size)
        let y = xs[5]
                  ^
  in step()
```

An error caught with `except IndexError as e` holds Python's text (`list index out of range`) on both engines.
`tests/test_error_parity.py` runs each program in `tests/error_parity` both ways and compares the reports.

### Functions without types

In a program built with Apsi's own runtime (`apsi run`, `apsi build --native`), a top-level function whose
parameters have no types becomes machine code too when its body shows what they are: `range(n)`, `xs[n]`, `n % 2`
make `n` an Int, `x * 1.5` or `x ** 0.5` make `x` a Float, and a direct call with numbers (`f(60, 1000)`) says the
same. Lists of floats made inside it (`[i / 10.0 for i in range(n)]`, `[0.0] * n`) become arrays of machine numbers,
and a list parameter that is only read (`for x in xs`, `xs[i]`, `len(xs)`) is read in place when all its items are
Floats, or all are Ints.
Each call checks the arguments: when they have the guessed types the machine code runs, otherwise (or when an Int
outgrows 64 bits, an index is out of range, a list would get a value of another type) the ordinary compiled body
runs, so the results are always those of `apsi run --python`. Code converted from Python (`apsi convert`) gets this
without any change. `APSI_NATIVE_GUESS=0` turns it off.

More shapes of code get machine code the same way:

- **Parameters with no sign of their type** get two versions, one for Floats and one for Ints; each call takes the
  one that fits its arguments.
- **Tensor parameters**: a parameter indexed as `x[i, j]` or read through `x.shape` is a Float64 tensor, read and
  set in place (`c[i, j] += a[i, k] * b[k, j]`: 4.7 s with the ordinary body, 1.4 ms as machine code).
- **Lists the function sets** (`xs[i] = v`): items are set in place when every item is a Float. If the machine code
  stops part-way, the items are put back first.
- **Lists built in the function**: `var xs = []` followed by a `range()` loop that appends to it (inside `if`s too)
  becomes a tensor filled from the front. Comprehensions of Ints become Int tensors. `xs.sort()` sorts in place,
  stable as Python's sort. A list the function gives back keeps the ordinary body.
- **Struct values made inside** (`let p = P(x, y)`): when the function only reads and sets their fields and calls
  their plain methods (methods that only read `self.field`), each field becomes a local number.
- **`raise`, `assert` and `try`** (without `finally`): when one fires, the call runs again in the ordinary body,
  which raises the real exception or runs the handler.
- **Top-level number constants** (`let G = 9.81`, `let H = G / 2`, bound once before the program starts its work)
  are constants in the machine code.
- **Independent loops run on all cores.** Some top-level loops of a function become `parallel for` on their own.
  A loop qualifies when each iteration only:
  - sets its own locals,
  - sets items `[i]` of arrays the function made itself,
  - adds to Int totals it never reads.

  The loop must also contain an inner loop. Int additions give the same total in any order, so the results are
  those of the plain loop.

  The first chunks run in the calling thread. Only when they take more than 30 µs is the rest handed to the
  pool, so a short loop never pays for waking threads.

  Loops that add Floats, read a total or set an outer variable stay sequential. `APSI_AUTO_PARALLEL=0` turns
  this off. The Mandelbrot loop of the converted benchmark took 6.9 ms with LLVM's single-threaded code and
  3.9–4.3 ms in parallel, on 2 cores.

`apsi run --fast` (or `APSI_NATIVE_FAST=1`, `@native("fastfp")` on one function) lets that machine code reorder
float additions and multiplications: a sum is kept in several parts at once with SIMD and fused multiply-adds,
so the last bits of a long sum can differ from the plain order (usually by a few units in the last place). Int
arithmetic keeps its overflow checks and NaN and infinity behave as without it. A loop adding 40 million
products took 22.7 ms without it and 4.1 ms with it (2-core VM). A loop over a list of a million floats does not
gain: it is limited by reading the list's memory, not by the additions. Recursive functions keep the ordinary body (it checks the
recursion depth; machine code would not).

## `@native` functions

Apsi compiles functions to machine code. A function marked `@native` is specialised on the types and units of
its arguments, translated to LLVM IR, optimised at `-O3` for the exact CPU it runs on (AVX2, AVX-512, FMA, NEON), and
called directly — no interpreter in between. `parallel for` spreads a loop over all CPU cores, and `@gpu` runs it on
NVIDIA GPUs.

```apsi
use physics.constants

@native
fn orbit_speed(m: Mass, r: Length) -> Velocity = sqrt(G * m / r)

@native
fn energy(x, v, k: Float) -> Float:
    var e = 0.0
    parallel for i in 0..len(x):              # all CPU cores
        e += 0.5 * v[i] * v[i] + 0.5 * k * x[i] * x[i]
    return e

print(orbit_speed(5.972e24kg, 384400[km]) as [km/s])     # 1.01828904573 km/s
```

Nothing else changes: native functions take and return ordinary Apsi values, call and are called by any other
function, and work inside `evolve`. Results are identical to the bytecode engine.

- [How it works](#how-it-works)
- [Performance](#performance)
- [What compiles](#what-compiles)
- [Semantics and safety](#semantics-and-safety)
- [Tensors](#tensors)
- [Units](#units)
- [`parallel for`](#parallel-for)
- [`@gpu`](#gpu)
- [Tools and settings](#tools-and-settings)
- [Limits](#limits)

---

## How it works

```text
 .apsi source ──▶ parser ──▶ checker (names, units, types) ──▶ checked syntax tree
                                                                    │
         first call with new argument types (Int, Float, f32, tensors of a dtype/rank/layout, units)
                                                                    ▼
   specialiser: infers every variable's type by abstract execution, checks units statically and erases them,
   proves index ranges, fuses tensor expressions, outlines parallel loops
                                                                    │
                                                                    ▼
   LLVM IR ──▶ LLVM -O3 (inlining, loop + SLP vectorisation, unrolling) for the host CPU ──▶ machine code
                                                                    │        (signed on-disk cache)
                                                                    ▼
   NativeFunction: checks argument types/units at the boundary, calls the machine code, restores units on the result
```

- **Specialisation.** `f(2.0)` and `f(tensor)` get separate machine code, each as fast as hand-written code for
  that type. The first call compiles (typically 10–50 ms); later calls go straight to machine code.
- **Machine-code cache.** Compiled code is stored in `~/.apsi/cache/native`, signed with HMAC-SHA256 using your
  per-user key; an entry whose signature does not verify is never loaded. The cache key covers the IR, the CPU
  model and features, and the LLVM and Apsi versions, so code is only reused where it is valid.
- **Fast calls.** A cheap check of the argument types finds the machine code directly; numbers are passed in
  registers and tensors as the NumPy object itself (the machine code reads its data pointer, shape and strides from
  NumPy's struct, whose layout is measured and verified at start-up). A call costs ~0.9 µs, ~1.1 µs with a tensor
  (it was ~8–10 µs in the first 2.0 build).
- **Never breaks a program.** If a function uses something the native compiler does not handle, Apsi prints one note
  with the reason and line, and that function runs on the bytecode engine. Arguments native code cannot take
  (lists, records, structs, values being differentiated by `grad`) also use the bytecode engine, so `grad(f)` of a
  native `f` works.
- **Translated once, then direct.** A processor only executes its own machine instructions, so every language is
  translated at some point: C, C++, Rust and Go before you ship, Apsi the first time a function is called with new
  argument types. LLVM IR is the in-memory form the optimiser works on, not an extra layer at run time. After that
  first call — and in every later run, through the signed cache — the call goes straight into machine code with no
  translation, interpretation or Python in between. Measured on a 2-vCPU machine: the first compilation of a
  small loop takes about 90 ms; later runs load it from the cache in about 30 ms, most of which is loading the
  LLVM library once per process; each call then costs under 1 µs.
- **One program, two engines.** Native and bytecode functions call each other freely. Calls between native
  functions are direct machine-code calls, usually inlined.

## Performance

Same algorithms, same inputs, best of 5 runs, milliseconds (lower is better). Every language produces the same
checksums. Measured on a 2-vCPU cloud machine (Intel Xeon, Emerald Rapids, AVX-512); GCC 13.3, Clang 18.1,
Rust 1.97, Go 1.24, Apsi 2.0 with LLVM 22.

| Benchmark | Apsi 1.x bytecode engine | Apsi `@native` | Apsi `@native("fast")` | C (gcc -O3) | C++ (g++ -O3) | C (clang -O3) | Rust (-O3) | Go | Apsi fast + `parallel for` |
|---|---|---|---|---|---|---|---|---|---|
| fib(32), recursion | 1421 | 14.1 | 6.7 | 3.5 | 3.7 | 5.2 | 5.0 | 10.0 | – |
| Mandelbrot 1000×1000, 50 it. | 6302 | 60.1 | **46.9** | 61.8 | 65.8 | 57.3 | 59.5 | 62.5 | **24.5** |
| spectral-norm 1000 | 16425 | 50.1 | **24.9** | 24.9 | 25.1 | 49.7 | 46.8 | 49.6 | **12.6** |
| sieve 10M | 13545 | 61.9 | **50.9** | 53.6 | 55.0 | 51.0 | 57.6 | 59.0 | – |
| n-body, 1M steps | 63520 | 67.0 | 45.9 | 57.6 | 55.7 | **38.7** | 65.5 | 79.1 | – |
| matmul 512, naive i-k-j | 102456 | 35.6 | 28.9 | **27.4** | 41.0 | 36.7 | 46.7 | 144.5 | **15.0** |
| `sum(sqrt(a*a + b*b))`, 4M | 46 | 11.1 | 4.0 | 4.7 | 6.6 | 10.2 | 11.1 | 10.4 | **2.2** (automatic) |

The Apsi columns before the last one are single-core. The last column uses both cores of this machine: through
`parallel for`, or automatically for large fused tensor expressions and reductions (the `sum(sqrt(…))` row runs
on both cores without any change to the code; `@native` without `fast` takes 4.95 ms there). C, C++, Rust and Go
were measured as written, single-threaded.

How to read it:

- **Against the 1.x bytecode engine:** 100× to 3,500× faster on loop-heavy code.
- **Against C, C++, Rust and Go:** `@native("fast")` is the fastest or tied single-threaded result on four of the
  seven benchmarks and within 6–20 % of the best on n-body and matmul. Recursive `fib` remains about 2× behind GCC,
  which applies recursion-specific transformations, and is faster than Go.
- **Default `@native`** keeps checks those languages' release builds do not have (64-bit integer overflow, every
  index, integer division by zero) and still lands in the same range as Clang, Rust and Go on most benchmarks.
- **Why no compiler is 100× faster than C on the same algorithm:** C, C++ and Rust already compile to machine code
  that runs close to what the processor can do; Apsi uses the same LLVM optimiser. Beyond that point, more speed
  comes from more hardware: `parallel for` scales with the number of cores (this machine has 2; a 16-core desktop
  gives up to about 16× over single-threaded C), and `@gpu` uses the thousands of cores of a GPU. Apsi does this
  for you: large tensor kernels split across cores automatically, while in C, Rust or Go you would add threads by
  hand.

Reproduce: `sh benchmarks/run_all.sh` (needs gcc, g++, rustc, go; clang optional).


### Heavy workloads against C, C++, Rust, Go and Mojo

A second suite (`benchmarks/heavy/`) uses larger, harder programs: dense all-pairs gravity, a PDE stencil, a
1024² matrix product, LU factorisation with pivoting, Ising Monte Carlo, a 100-million-cell dynamic program, a
20-million-step Runge–Kutta integration and k-means clustering. Each is written the same way in Apsi (`@native`,
strict IEEE), C, C++, Rust, Go and Mojo 1.2 (with raw pointers, as performance-oriented Mojo is written); the runner
refuses to report times unless all of them produce the same checksum. Apsi on a GitHub Actions runner
(AMD EPYC 7763), single core, milliseconds, best of 5 rounds (geometric mean: Apsi takes 0.81× the time of C):

| Benchmark | Apsi | C | C++ | Rust | Go |
|---|---:|---:|---:|---:|---:|
| nbody-dense 2000x10 | 46.5 | **44.1** | **44.1** | 181.9 | 317.4 |
| jacobi-2d 1024x200 | **151.4** | 167.1 | 157.3 | 166.6 | 700.7 |
| matmul 1024 | 177.6 | 199.6 | **164.8** | 182 | 479.4 |
| lu-pivot 800 | **40** | 40.3 | 40.1 | 41.2 | 116.5 |
| ising 512x50 | **81.5** | 90.6 | 90.4 | 83.6 | 145.9 |
| levenshtein 10k | **195.1** | 809.3 | 305.6 | 268.7 | 1,736 |
| ode-rk4 20M | 354.9 | **288.7** | 288.8 | 354.9 | 355.2 |
| kmeans 200k k16 x20 | **51.3** | 60.5 | 59 | 64.2 | 213.3 |

jacobi-2d is limited by memory bandwidth, which other jobs on the shared runner also use, so one round can be much
slower than the others (one of the five rounds took 261 ms); the best of several rounds is the reliable number.
C's ode-rk4 is faster because gcc fuses multiply-adds by default; with `@native("fma")` Apsi takes 263 ms there.
Results on another runner model (EPYC 9V45, AVX-512) and Mojo results from an earlier machine are in
`benchmarks/heavy/results.md` and `benchmarks/heavy/versions/`.

Run it on your own machine with `python3 benchmarks/heavy/run.py` (languages whose compiler is missing are skipped).


## Loops or built-in functions

A loop runs every step as written; a built-in function runs the whole tensor in one tuned pass. For the common
cases there is no choice to make by hand:

| You write | What happens |
|---|---|
| a matrix product as three loops (`c[i, j] += a[i, k] * b[k, j]`) | the compiler runs the product kernel instead (both engines) |
| a matrix times a vector as two loops (`y[i] += a[i, j] * x[j]`, also `a[j, i]`) | the product kernel instead (both engines) |
| a sum or a dot product as one loop over a float64 vector (`s += x[i]`, `s += a[i] * b[i]`) | one compiled pass, the same additions in the same order: the loop's result to the last bit (both engines) |
| any loop inside a `@native` or `@gpu` function | machine code (processor or card), no hint; a `parallel for` there uses every core |
| a `parallel for` in ordinary code that reads tensors and numbers and adds into at most one `+=` total | also built as machine code on every core (own runtime); it runs when the values have the types compiled for (float64 / float32 tensors on the processor, Int / Float), the ordinary loop otherwise or after an error inside. A `+=` total adds per chunk, so its last digits can differ from one-at-a-time adding, as in any parallel sum |
| a softmax, a layer norm, a convolution, a sum or an element-by-element loop elsewhere | the loop runs; `apsi check` and `apsi build` print a hint naming the function to call |

```text
$ apsi check model.apsi
✓ model.apsi: no errors
model.apsi:12:1: hint: this loop computes a softmax; softmax(x, axis=-1) is one fused pass on the processor and on the card
```

A softmax, a layer norm or a convolution written as loops is not replaced: the built-in functions compute `exp`,
`sqrt` and their sums in another order (and on the card), so the last digits would change without the program
asking for it. The hint says which function to call; calling it is the choice to take those digits.

The functions: `softmax(x, axis=-1)`, `layer_norm(x)` (use nn), `conv2d(x, w)` (use nn), `sum(x)`, `dot(a, b)`,
`a @ b`, and whole-tensor expressions (`y = 2.0 * x + 1.0`). A hint never changes what a program does; a loop
you keep on purpose gets the speed of machine code with `@native` on its function.

## What compiles

| Area | Supported in native code |
|---|---|
| Values | `Int` (64-bit), `Float` (f64), `f32` scalars, `Bool`, tensors of `f64 f32 i64 i32 i16 i8 uint8 bool` of any rank (contiguous or strided views), tuples, physical quantities |
| Statements | `let`, `var`, assignment (also to tensor elements and sub-tensors), `+= -= *= /= //= %= **=`, `if/elif/else`, `while`, `for` over ranges / `range()` / tensors / `enumerate(tensor)`, `parallel for`, `break`, `continue`, `return` (also of tuples and tensors), `assert`, `print` |
| Expressions | arithmetic, comparisons, `and`/`or`/`not`, `a if c else b`, `~=`, `as [unit]`, indexing `a[i]`, `a[i, j]`, `a[i][j]`, negative indices, slices `a[lo:hi:step]`, `a.shape`, `a.size`, `a.ndim`, `a.T` |
| Built-ins | `sqrt cbrt exp log log10 log2 sin cos tan asin acos atan atan2 sinh cosh tanh abs floor ceil round min max pow float int bool len shape ndim sum mean prod argmin argmax dot norm clip where relu sigmoid magnitude zeros ones full zeros_like ones_like` and the constants `pi e tau inf nan` |
| Matrices | `a @ b` for vectors and matrices (f64 or f32) runs on the multi-threaded BLAS, the same kernels as NumPy |
| Calls | other Apsi functions (compiled together, recursion included), physics constants and other global numbers and tensors, `module.name` constants such as `u.au` |

Not compiled yet (the function runs on the bytecode engine and the note says which): strings other than in
`print`/`assert`, lists, dicts, records, structs, lambdas and closures as values, comprehensions, `evolve` *inside* a
native function (an `evolve` that *calls* native functions is fine), `@` on tensors with more than 2 axes, reductions with
`axis=`, reading a global declared with `var` (pass it as an argument instead), and calls to Python libraries.

## Semantics and safety

Native code means the same thing as the bytecode engine. Default `@native` keeps every check:

| Situation | Native behaviour |
|---|---|
| `Int` arithmetic | 64-bit; overflow is an error with the source line (bytecode Ints never overflow); an argument too big for 64 bits runs the call on the bytecode engine |
| `//` and `%` | floor division and modulo with the sign of the divisor, exactly as Apsi defines them, for Int and Float |
| Division by zero | exactly as in the bytecode engine: for ordinary numbers `/`, `//`, `%` by zero and `0.0 ** -1` are `ZeroDivisionError`; for tensor elements (NumPy scalars) they give `inf`/`nan`, and `Int // 0` gives 0 |
| Number origin | a value read from a tensor is a NumPy scalar in the bytecode engine, with NumPy's rules (above; Int overflow wraps around). Native code tracks where every value came from, at compile time or with a one-bit run-time flag when it depends on the path, and applies the same rule. The result even comes back as the same Python class (`float` or `numpy.float64`) |
| Indexing | every index is checked; negative indices count from the end; loops whose index range can be proven safe up front run without per-element checks (the loop is versioned, so behaviour is unchanged) |
| `min`/`max` | the same choice as the bytecode engine, including the order of equal values |
| `round(x)` | round half to even, returns an Int |
| Float arithmetic | strict IEEE 754, no reassociation and no FMA contraction, so results match the bytecode engine bit for bit |
| Verified by | `tests/test_native.py` (every construct against the bytecode engine) and `tests/test_native_fuzz.py`: random Int/Float programs with Python and NumPy arguments must give the same values, the same errors and the same result classes — 0 differences in 14,400 calls with the default seeds and 8 more |
| `Int ** Int` | exact; an exponent that turns out negative at run time is an error (write it as a Float), because the result would have to change type |
| Errors | `assert` messages, line and column, and the call chain are reported as usual |

`@native("fast")` is for code that is known to be correct and must be as fast as possible: integer overflow and
index checks are removed, and floating-point reassociation and FMA are allowed, so sums may differ in the last
digits (like C with `-O3 -ffast-math`). Use it after the program works with `@native`.

`@native("unchecked")` removes the same checks as `"fast"` (integer overflow, index range, division by zero) but
keeps strict IEEE floats: no reassociation, no contraction, every sum in the order written. These are C's own rules
(like gcc `-O2`), so `apsi convert` marks the number functions of converted C, C++ and Fortran with it: the
original had no such checks either, and its results stay bit for bit those of the original's float operations.

`@native("fma")` keeps every check and the order of every operation, and only allows `a * b + c` to become one
fused multiply-add instruction (one rounding instead of two). That is what gcc and clang do for C by default, so it
is the like-for-like setting against C. Results differ from strict IEEE in the last bits (usually they are slightly
more accurate). On a chain of dependent arithmetic it is much faster: the ODE benchmark runs in 288 ms instead of
440 ms on a Xeon 8573C, against 387 ms for gcc -O3 (`benchmarks/heavy/fma.apsi`).

`@native("strict")` turns "cannot compile" into an error instead of a note — useful in tests and CI.

The fallback exists only on the Python host (`apsi run --python`, the REPL). `apsi run` and `apsi build --native`
compile the whole program with ANX (see [`ANX.md`](ANX.md)): every function is machine code, `@native` or not, and
there is nothing to fall back to. A program the native build cannot take stops with the reason under
`APSI_BACKEND=anx`.

## Tensors

- **Element loops** compile to direct memory access: `a[i, j]` on a contiguous tensor is one address computation.
  Tensors passed in are used in place (no copy); writes are visible to the caller, as in Apsi.
- **Views:** `m[i]` (a row) and `a[lo:hi]` are views of the same memory, without copying.
- **Fused expressions:** `sqrt(a * a + b * b) + 0.5 * a` is computed in one pass with no temporary tensors.
  Shapes broadcast like NumPy (`m * v` with `m: (6, 5)` and `v: (5,)`); incompatible shapes are an error.
- **Reductions fuse too:** `sum(a * b)`, `mean`, `min`, `max`, `argmin`, `argmax`, `prod`, `dot`, `norm` read their
  input once without building it.
- **All cores automatically:** fused expressions and `sum`/`mean`/`prod`/`min`/`max` over 131,072 elements or more
  are split into the same fixed 256 chunks as `parallel for` and run on every core, without any change to the code
  (`sum(sqrt(a*a + b*b))` over 4M elements: 11.3 ms on one core, 5.2 ms on two). Sums are combined chunk by chunk
  in a fixed order, so the result is identical for every thread count; it can differ in the last bits from a
  strictly sequential sum, as NumPy's pairwise sums do.
- **New tensors:** `zeros(n, m)`, `ones`, `full`, `zeros_like`, results of tensor expressions. Tensors created inside
  a loop iteration are freed at the end of the iteration when they do not outlive it; a tensor that is returned
  becomes a normal Apsi tensor with no copy.

## Units

Units are checked when a function is compiled and then erased: the machine code works on plain SI numbers, so
physical units cost nothing at run time, and the result gets its unit back.

```apsi
@native
fn kinetic(m: Mass, v: Velocity) -> Energy = 0.5 * m * v ** 2
print(kinetic(2kg, 3[m/s]))          # 9.0 J

@native
fn wrong(x: Length, t: Time) = x + t # UnitError: cannot add Length and Time (at compile time)
```

Arguments are checked against the parameter annotations on every call, so `kinetic(2kg, 3s)` is still a
`UnitError`. Calls from unit-erased code (inside `evolve`) use a separate specialisation without units.

## `parallel for`

```apsi
@native
fn mean_and_max(x):
    var total = 0.0
    var biggest = -inf
    parallel for i in 0..len(x):
        total += x[i]
        biggest = max(biggest, x[i])
    return total / len(x), biggest
```

- Iterations run on a pool of threads, one per core (`APSI_THREADS=n`, `native_threads(n)` or
  `apsi run --threads n` to change). The dispatcher and the worker loop are machine code: workers stay awake for a
  few milliseconds after a loop, spinning on a shared counter with the CPU's `pause` instruction, so back-to-back
  parallel loops start in about **5 µs** with no operating-system call (Python's thread pool needed ~70 µs). Idle
  workers then sleep and use no CPU (`APSI_SPIN` sets the spin length). Threads claim several consecutive chunks per
  atomic operation, so cores do not fight over one cache line, and every field threads share has its own cache line.
- Reductions (`+=`, `-=`, `*=`, `x = min(x, …)`, `x = max(x, …)`) use private copies that are combined in a fixed
  order. The work is always split into the same 256 chunks, so **the result is bit-identical for any number of
  threads and on every machine**.

  Why this holds: floating-point addition is not associative, so a sum's last bits depend on the order its terms
  are added in. A loop of `n` iterations is cut into 256 chunks whose bounds depend only on `n` (chunk `k` is
  iterations `k·n/256` to `(k+1)·n/256`). Each chunk is added up in its own order, from its first iteration to its
  last, into a private total; the 256 totals are then combined in chunk order 0, 1, …, 255 by one thread. Which
  thread ran which chunk, and when, changes nothing: the additions and their order are the same with 1, 2 or 64
  threads. `tests/native_aot/threads_bit_exact.apsi` checks it: the same sums, dot products, means and matrix
  products with `native_threads(1)`, `native_threads(2)` and `native_threads(8)`, compared bit for bit with
  `x.hex()`. (The order is not the plain left-to-right order of a sequential loop, so the result can differ in the
  last bits from `for` without `parallel`; it does not differ from one run, machine or thread count to another.)
- Outer variables that are not reductions are read-only inside the loop; a loop that assigns them, or contains
  `return`, `break` or `print`, runs sequentially, and the note says why.
- A `parallel for` inside another one runs sequentially in the thread that reaches it.
- Outside native code `parallel for` is an ordinary `for`, so programs run unchanged on every engine.

## `@gpu`

```apsi
@gpu
fn saxpy(a: Float, x, y):
    parallel for i in 0..len(x):
        y[i] = a * x[i] + y[i]

@gpu
fn sum_of_squares(x) -> Float:
    var s = 0.0
    parallel for i in 0..len(x):
        s += x[i] * x[i]
    return s
```

A `@gpu` function runs its `parallel for` with one GPU thread per iteration.

- **Requirements:** an NVIDIA GPU with compute capability 7.5 or newer (GTX 1660 / RTX 20xx and every newer
  generation) and the normal NVIDIA display driver, on Windows 11 or later, or Linux. No CUDA toolkit: Apsi generates NPTX
  itself (LLVM NVPTX backend, `sm_75`), and the driver compiles it for the installed GPU and caches it.
- **Several GPUs:** the iterations are split evenly across all GPUs (choose them with `APSI_GPUS=0,1`). When every
  tensor write is to row `i` of the loop (`out[i] = …`, `out[i, j] = …`), each GPU copies back only its own rows;
  otherwise one GPU is used. Reductions from all GPUs are added together.
- **Shape of a GPU function:** optional `let`/`var` lines, one or more `parallel for` loops over ranges (with
  `let`/`var` lines between them: one kernel per loop, run in order, all on the card or all on the processor), then
  optionally `return` of a `+=` reduction variable of the last loop. Programs on the own runtime carry the kernels'
  NPTX inside them (made at build time, float32 and float64 variants): no Python and no CUDA toolkit at run time. The loop body may use arithmetic, comparisons, `if`/`while`/`for`, tensor
  element reads and writes, `sqrt abs floor ceil min max where clip round int float`, `exp log log2 log10 expm1
  log1p sin cos tan asin acos atan sinh cosh tanh cbrt`, `**` with any exponent, and functions that follow the same
  rules. The card has no C math library: these come with Apsi (apsi/native/gpu_math.c, fdlibm's algorithms; within
  1 ulp for exp, log, sin, cos, atan and within 4 ulp for the others, measured against glibc over 2 million
  arguments), the same in float64 and float32 kernels. Float `//` and `%`, `print` and creating tensors are not
  available inside GPU kernels.
- **Always runs:** without a usable GPU, or for a function outside these rules, the same function runs as native
  code on all CPU cores, with the same results; one note says why.
- **One thread per element:** when the body of the `parallel for` over rows is a single inner loop whose
  iterations are independent (`c[i, j] = …`), the two loops become one loop over rows × columns, so a 2048 × 2048
  result gets 4 million GPU threads instead of 2,048. Nothing to write differently.
- **CPU or GPU, chosen per call size:** a launch of fewer than 4,096 iterations runs on the CPU (the GPU's fixed
  costs would dominate). For larger sizes the choice is measured per size class (powers of two): the first GPU
  call is a warm-up (it loads the kernel and is not counted), then one GPU call and one CPU call are timed, and
  later calls use the faster side. Every 64 calls the slower side is timed once more, so a choice made while the
  machine was busy does not stick. Each call runs exactly once, so side effects never repeat. `@gpu("strict")` or `APSI_GPU_AUTO=0` always uses the GPU; `APSI_GPU_MIN=n` changes the threshold.
- **Matrix products and Tensor Cores:** a `@gpu` function whose loop nest is a matrix product runs as one cuBLAS
  GEMM when cuBLAS is installed (`pip install nvidia-cublas-cu12`): Tensor Cores with f32 accumulation for f16 and
  bf16 tensors, SGEMM / DGEMM for f32 / f64. See [Number formats](NUMBERS.md).
- **Number formats:** f64, f32, f16, bf16, FP8 (E4M3, E5M2) and int8 tensors; 16- and 8-bit values are computed
  in f32 and rounded once when stored ([Number formats](NUMBERS.md)). `var acc: f32 = 0.0` keeps an accumulator in
  f32, which consumer GPUs run up to 64× faster than f64.
- **Data movement:** ordinary tensor arguments are copied to GPU memory for each call and written tensors are
  copied back. `to_gpu(x)` keeps a tensor in GPU memory instead: kernels read and write it in place, with no copy
  per call, and `to_host(g)` brings the values back when you need them. Without a GPU, `to_gpu` returns the tensor
  itself, so the program runs everywhere.
- **Precision:** IEEE arithmetic; `sqrt` is correctly rounded, as on the CPU.
- **Status:** NPTX generation, the kernel rules and the CPU path are covered by the test suite. The launch path
  uses the CUDA driver API (`nvcuda.dll` / `libcuda.so.1`) and needs a GPU to run, so it is not exercised by
  continuous integration on GPU-less machines. `apsi native info` and `gpu_info()` show the GPUs Apsi can use;
  `apsi doctor` reports them too.

For training neural networks on the GPU, the PyTorch backend (`fit(…, backend="torch")`, see
[`BACKENDS.md`](BACKENDS.md)) remains the right tool: it brings cuDNN and fused training kernels. `@gpu` is for your
own loops and kernels, including matrix products on Tensor Cores.

**Other GPU APIs.** `@gpu` targets NVIDIA GPUs through CUDA. Vulkan, DirectX 12 and Metal compute backends (which
would add AMD, Intel and Apple GPUs) are planned; until then those GPUs are used through the PyTorch backend
(ROCm, XPU, MPS).

## Tools and settings

| Command / setting | Effect |
|---|---|
| `apsi native info` | CPU model, SIMD features, threads, GPUs and the cache location (`--json` for scripts) |
| `apsi native explain app.apsi` | runs the program and lists each native function: compiled for which argument types, or why it runs on the bytecode engine (`--all` tries every function) |
| `apsi native ir app.apsi f` / `asm` | the optimised LLVM IR or the machine code of function `f` |
| `apsi native clear-cache` | empty the machine-code cache |
| `apsi run --native app.apsi` | try every function natively (silent fallback), as if each had `@native` |
| `apsi run --threads 8 app.apsi` | threads for `parallel for` |
| `native_info()`, `gpu_info()`, `native_threads(n)` | the same from inside a program |
| `APSI_THREADS=n` | default thread count |
| `APSI_NATIVE=auto` | same as `--native` |
| `APSI_NATIVE_QUIET=1` | hide "runs on the bytecode engine" notes |
| `APSI_NO_CACHE=1` | do not read or write the compile and machine-code caches |
| `APSI_NO_GPU=1` / `APSI_GPUS=0,2` | ignore GPUs / use only these GPUs |

The native compiler needs `llvmlite` (installed with Apsi; it contains LLVM, nothing else to install). Without it,
`@native` functions run on the bytecode engine and `apsi native info` says why.

Programs built with Apsi's own runtime (`apsi run`, `apsi build --native`) do not need `llvmlite`: without it the
machine code of `@native` functions, functions with typed or guessed parameters and `parallel for` loops is made
by the clang that compiles the program (Apsi's LLVM IR builder is pure Python, bundled in `apsi/_vendor`).
`APSI_NATIVE_OBJ=clang` chooses that way even when `llvmlite` is installed. Tested with llvmlite blocked: the
converted 5-task benchmark ran in 0.110 s (0.100 s with llvmlite's LLVM), same results.

### ANX: Apsi Native eXecution

ANX is Apsi's own back end and runtime for machine code (`apsi/native/x64.py`, optimizer in
`apsi/native/x64opt.py`, runtime in `apsi/aot/rt`). It turns the same LLVM IR into an object file (ELF on Linux,
COFF on Windows) in Python, with no LLVM at all.

It is the default on x86-64 processors (`backend = "anx"`; `"apsi"` is the same). LLVM is the second choice, which
a user can pick for one run with `APSI_NATIVE_OBJ=llvm` (llvmlite's LLVM, or clang without it) or
`APSI_NATIVE_OBJ=clang`, or for a whole project:

```toml
[build]
backend = "llvm"      # or "anx" (the default), "clang"
```

Optimizations added in 3.09.5:

- Memory: a pointer's object is found through its address arithmetic; two different fresh objects (lists,
  arrays, locals) never overlap. A load from memory that no store in a loop can reach is read once in front of the
  loop, when the read provably stays inside its object (the index's range comes from the branches above it); a
  load of an address read or written just before is replaced by that value.
- Ranges: `x + C` / `x - C` drop their overflow test when the branches above bound `x` (fib's `n - 1` after
  `n < 2` was false); `i >= 0` is known for counters that start at 0 and go up; `i <s n` with `i >= 0` makes
  the index test `i <u n` known; a sum with a positive term is never 0.0 (no division-by-zero test).
- `x / 2.0^k` is `x * 2.0^-k` (the same bits, a multiply instead of a divide).
- Calls: functions whose arguments and result are numbers take them in registers; a small recursive function's
  own calls are opened once (half the calls of fib); arguments, call results and values over calls get registers
  (xmm8-xmm15 for floats, kept by Apsi's functions and saved around C calls).
- Pass choice per function: passes do not add up (one that helps a function can slow another), so each optional
  pass that changed a function (if-conversion, tail duplication, load motion, constants in registers) is left out
  in turn, and the version with the cheapest estimated loops (machine code per block, 8 times more per loop
  level) is kept. `APSI_X64_PICK=0` turns this off.

On other processors (ARM) LLVM is used. Before making code it optimizes the IR:
inlining, mem2reg (SSA), constant folding, dead code (mark and sweep), jump threading, value numbering, loop-invariant
code motion, overflow checks a counting loop cannot fail, Python's `x % 2**k` / `x // 2**k` as masks and shifts.
The code generator allocates registers over whole functions (linear scan with loop-depth spill weights, phi
coalescing, callee-saved registers for values that live across calls), folds list indexing into addressing modes,
turns overflow checks into `jo`, lays error paths out of the hot path, and runs map loops (`d[j] = f(a[j-1], b[j],
...)`) two elements at a time with SSE2 after a run-time overlap check. Nothing reorders floating-point arithmetic:
results are bit for bit those of the LLVM build. `parallel for` loops are made by it too. The
converted 5-task benchmark (n-body, Mandelbrot, Jacobi, Van der Pol, Collatz) took 0.110 s with it and 0.096 s
with LLVM (2-core VM); n-body, Mandelbrot and Van der Pol are within 10 % of LLVM, Jacobi is 0.006 s against
0.004 s (LLVM uses 4-wide AVX). Tested: the native test programs and random integer and float programs (with
calls between functions) give the same output as with clang and as `apsi run --python` (tests/test_x64.py); the
Windows object links with MinGW but has not been run on Windows.

## Limits

- Native `Int` is 64-bit; bigger integers stay on the bytecode engine.
- Functions with shape parameters (`fn f[N](...)`) and parameters typed with structs run on the bytecode engine.
- Several Python threads calling native functions at the same moment share one error slot; run parallel work with
  `parallel for` instead of Python threads.
- The playground (WebAssembly) has no native compiler; `@native` functions run on the bytecode engine there.

## Worked example: a command-line tool, run and built

The same file runs with `apsi run` while you write it and becomes a single executable when it is done. It reads its
arguments with `args()` and returns an exit code, like any command-line tool.

```apsi
# wordfreq: the most common words of text files — one program for apsi run and for a native executable
fn words_of(text):
    var out = []
    for w in text.lower().split():
        let clean = w.strip(".,;:!?\"'()[]")
        if len(clean) > 2:
            out.append(clean)
    return out

fn main():
    let files = args()
    if len(files) == 0:
        print("usage: wordfreq FILE...")
        return 1
    var counts = {}
    for f in files:
        for w in words_of(read_text(f)):
            counts[w] = counts.get(w, 0) + 1
    let top = sorted(counts.items(), key=fn(kv) => -kv[1])
    for kv in top[0:5]:
        print(f"{kv[1]:>6}  {kv[0]}")
    return 0

exit(main())
```

```bash
apsi run wordfreq.apsi --allow-read -- story.txt     # while developing
apsi build --native wordfreq.apsi                    # -> wordfreq.exe / wordfreq
./wordfreq story.txt
```

```text
     5  the
     3  fox
     3  dog
     1  quick
     1  brown
```

* Arguments after `--` go to the program under `apsi run`; the executable takes them directly.
* `exit(main())` returns the exit code to the shell: `./wordfreq` with no file prints the usage line and exits
  with 1, so scripts and CI can test the result.
* `sorted(..., key=fn(kv) => -kv[1])` sorts by count, largest first; the sort is stable, so words with the same
  count keep the order in which they were first seen.
* Built on Linux, this executable is one 1.5 MB file that needs only the system C and math libraries.
