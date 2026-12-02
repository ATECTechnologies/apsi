## 2.6.6 — a new architecture: native programs with Apsi's own runtime, C and C++ next to Apsi, Python habits that just work (2 December 2026)

**Install:** [apsi.dev/download](https://apsi.dev/download) — `ApsiSetup-2.6.6-x64.exe` (Windows 10/11),
`ApsiSetup-2.6.6-linux.sh` (any Linux, WSL), `apsi_2.6.6_all.deb` (Ubuntu / Debian), or from this source:
`pip install numpy`, then `./apsi.sh` / `apsi.bat`. What's new, with examples: [docs/WHATS-NEW.md](https://github.com/ATECTechnologies/apsi/blob/main/docs/WHATS-NEW.md).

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
