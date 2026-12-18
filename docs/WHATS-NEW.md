# What's new in Apsi 3.09.5

3.09.5 starts from 2.6.6. Programs written for 2.6.6 run unchanged. This page lists what is in the
`dev/3.09.5` branch now; it grows with the version. The changes of 2.6.6 are in
[What's new in 2.6.6](WHATS-NEW-2.6.6.md).

- [ANX: Apsi's own compiler and linker](#anx-apsis-own-compiler-and-linker)
- [`apsi run` without Python](#apsi-run-without-python)
- [A front-end written in Apsi](#a-front-end-written-in-apsi)
- [Servers for heavy load](#servers-for-heavy-load)
- [Real-time vision](#real-time-vision)
- [The language](#the-language)
- [Errors that point at the exact place](#errors-that-point-at-the-exact-place)
- [Async without Python](#async-without-python)
- [Python from Apsi](#python-from-apsi)
- [Files, models and data](#files-models-and-data)
- [Tools](#tools)

## ANX: Apsi's own compiler and linker

- `apsi run` and `apsi build --native` compile the program and the runtime with ANX (ANX C, the ANX optimizer, ANX
  x64) and link with ANX's linker: ELF on Linux, PE on Windows. No C compiler, LLVM or system linker; NumPy and
  llvmlite are no longer required (`pip install apsi[host]` for the Python host, `apsi[llvm]` for LLVM).
- Matrix and matrix-vector products on ANX's own AVX / FMA kernels; GCC vector types as whole-vector code. Numbers
  against gcc -O3 -march=native are in [ANX](ANX.md#speed).
- 64-bit only: x86-64 and ARM64, a 64-bit Python 3.11 or newer. 32-bit systems are refused by the installers and by
  Apsi itself.
- The grammar of the language, written out: [Grammar](GRAMMAR.md).
- `apsi security unlock all` leaves `secrets`, `protected`, `net-guard`, `overwrite-guard` and `sandbox` in place;
  they are lifted only by name with `--force`. Programs reach the internet by default, not the local network.

## `apsi run` without Python

- `apsi run app.apsi` compiles the program to machine code with Apsi's own runtime (once; cached) and runs that: no
  Python at run time. `apsi run --python` (or `APSI_RUN=python`) uses the Python host.
- The run waits for the first build (`APSI_RUN=background`: a first build longer than `APSI_BUILD_WAIT` seconds goes
  on in the background and that one run is made on the host).
- A program that calls Python (`pyimport`), stdin, and the options only the host has run on the host, silently.
- The same rules on both engines: Apsi Guard, file scopes (paths are read from the program's folder), protected and
  credential locations, `--allow-net` hosts and blocked addresses, `--allow-env` names, the wiper monitor,
  `--timeout`. The same error reports. See [Native code](NATIVE.md).
- Your own rules for every program in `~/.apsi/policy.toml` (`apsi policy init` / `apsi policy show`): grants,
  folders and hosts closed for good, the wiper monitor's limit. A project's `apsi.toml [policy]` can only make a run
  stricter. `drop_permissions("net", ...)` gives permissions up for the rest of a run. See [Security](SECURITY.md).
- A large native build is compiled in parts on all cores, each part cached: a one-line change rebuilds its part only.

## A front-end written in Apsi

- The lexer, parser, checker and C code generator are written in Apsi (`apsi/selfhost/`) and compiled by Apsi's own
  runtime into `apsic`. They give the same tokens, trees, errors and C, byte for byte, as the Python front-end on
  every program of the repository, and `apsic` compiles its own source to the same C.
- `apsi build --native --selfhost` (or `APSI_FRONTEND=selfhost`) builds with it. Functions whose parameters are all
  Int / Float / Bool become unboxed int64 / double C; anything Apsi would do differently (Int past 64 bits, division
  by zero, deep recursion) hands the call back to the ordinary body. See [SELFHOST.md](SELFHOST.md).

## Servers for heavy load

- HTTP/2 (TLS with ALPN, cleartext with prior knowledge), 10,000 keep-alive connections and 1,000 WebSockets,
  `processes=N` / `"auto"` (one process per core sharing the port).
- Overload shedding: when a round of the event loop runs past `shed_after` (default 0.5 s) the requests still
  waiting get a quick `503` with `Retry-After` instead of a late answer; `max_per_client` caps the connections of one
  address (default 1,000; loopback exempt).
- Less work per request: the answer goes out in the same loop round, buffers are reused, SQLite statements are
  reused in place, `Result.dicts()` and JSON are made in C. Measured in [SERVER.md](SERVER.md).

## Real-time vision

- `rt.background` takes light out per tile, from the neighbouring tile and as a gain; tells shadows from objects;
  cleans single noisy pixels; learns the scene again when all of it changes; drops ghosts of what stood in the scene
  while it learned; runs on the card with `device="gpu"`.
- `rt.blobs` splits people walking side by side (at the valley between them, or by `aspect`) and keeps the parts of
  one body together; `rt.tracker` keeps occluded tracks with their ids and follows sudden turns.
  See [REALTIME.md](REALTIME.md).

## The language

**Destructuring everywhere.** A pattern takes a value apart in `let` / `var`, assignment, `for`, comprehensions,
`with … as`, function parameters, lambdas and `match`: tuples and lists (nested), structs, records, objects and
dicts by field, `_` to ignore a piece and `*rest` for the rest.

```apsi
struct Point:
    x: Float
    y: Float
fn loss(w) = sum(w * w)
let (value, g) = value_and_grad(loss)(tensor([1.0, 2.0]))
let {x, y} = Point(1.5, 2.5)
let _, keep, *tail = [1, 2, 3, 4]
fn dist((x1, y1), {x: x2, y: y2}) = sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
print(value, g, x, y, keep, tail, dist((0.0, 0.0), Point(3.0, 4.0)))
```

A wrong number of pieces is a `ValueError` at the pattern, naming both counts (`expected 2 values to unpack, got
3`), the same words under `apsi run`, the interpreter and in native programs. See LANGUAGE 7.6b.

**Every printed type is a type you can write.** `:type` shows `Tensor[2x2, float64]`; that text, and `float32`,
`int64`, `bool`, `None`, `Range`, `Module` …, are accepted in every type position (parameters, results, `let`,
fields). **Type aliases:** `type Vec3f = Tensor[3, float32]`.

**`except NAME`** where NAME holds a value and not an error type (`except e:` with `e` the constant) is a
`TypeError` at the `except` that gives the right form, `except Exception as e:`.

## Errors that point at the exact place

- An expression inside an f-string reports its own line and column.
- With several calls on one line, the error points at the call that failed, on every engine.
- On the own runtime an error reads as on the host: the file as given, the column of the operator, the `[`, the key
  or the attribute's name, the same words (`index out of range for this List …`, `key not found: …`,
  `Str has no attribute 'uper' (did you mean 'upper'?)`), and repeated calls folded in the trace.
- "Did you mean" only names something that exists in that place and works there; a test applies every suggestion
  and runs the program.
- `:doc value_and_grad` (and every autodiff function) shows the full description: parameters, the shapes it
  returns, errors and examples that are run as tests. `:doc` of a module lists its members.
- `--env-file` problems are Apsi errors with an exit code, never a Python traceback.

## Async without Python

`import asyncio` gives Apsi's own event loop under `apsi run` as it already did in native programs: no
`--allow-python`, no Guard finding. `await`, `async with` and `async for` work in the interpreter engine too, and
`async with` / `async for` in native programs.

```apsi
import asyncio
async fn fetch(name, delay):
    await asyncio.sleep(delay)
    return name + " done"
async fn main():
    print(await asyncio.gather(fetch("a", 0.02), fetch("b", 0.01)))
asyncio.run(main())
```

## Python from Apsi

`use python` is a documented module: `pyimport` / `import_`, `pyfrom` / `get`, `call`, `eval`, `pymodule`,
`version`, `to_py`, `from_py`, `to_torch`, `from_torch`. Modules that only compute (math, json, re …) need no
permission; others need `--allow-python`, and those that reach the rest of the computer (os, subprocess …) and
`python.eval` need `--allow-python=all`. Every permission error names the exact flag.

## Files, models and data

- `read_bytes` / `write_bytes` and `save_npy` / `load_npy` are built in (host and native).
- `.apsim` files keep empty layers (activations), also when sharded, so a model loads back whole.
- `load_params` refuses the file of another model and names the first parameter that differs; `save_params` /
  `load_params` work in native programs (.npz, readable by NumPy).
- CSV: a short row gives null for its missing fields; a row longer than the header is an error naming the row.
- Structs work wherever library code takes your objects (an rl environment written as a struct, callbacks …).

## Tools

- `apsi audit` prints the exact flags a program needs: constant arguments are evaluated, each Python module gets
  `--allow-python` or `--allow-python=all`, hosts and environment variables are named, and a value known only when
  the program runs is named with its line and the flag that covers it. Reading and writing files need no flag
  under the standard profile.
- Apsi Guard no longer reports loading a `.env` file through `use env` as credential access.

---

Apsi is designed and developed by ATEC, with the assistance of Claude (Anthropic).
