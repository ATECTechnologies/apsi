# Using Apsi with other languages

Apsi keeps a clear border between its own world and the outside: values that cross it are converted by fixed
rules (quantities with units always travel as `{"value": ..., "unit": "..."}`), and every cross-language
call needs a permission first.

## Python

```apsi
# apsi run app.apsi --allow-python
let np = pyimport("numpy")
let scipy_special = pyimport("scipy.special")
print(scipy_special.gamma(5.5))
```

- Python objects behave like normal values: call methods and read attributes — except attributes that start
  with `_`, which are blocked for safety
- `to_py(x)` converts an Apsi value into a Python/JSON value; `from_py(v)` converts back

### Calling Apsi from Python

```python
import apsi
it = apsi.Interpreter(permissions={"fs"})
env = it.run(open("physics.apsi", encoding="utf-8").read(), "physics.apsi")
kinetic = env.vars["kinetic"]          # Apsi functions can be called from Python directly
```

### Calling Apsi from C, C++, Fortran and Python: `apsi build --lib`

```
apsi build --lib physics.apsi      # physics-lib/: libphysics.so (.dll, .dylib), physics.h, physics.py, physics_mod.f90
```

Every top-level function of the file whose parameters and result are Int, Float or Bool becomes a C function of
the same name (Int and Bool: `int64_t`, Float: `double`), machine code with no Apsi runtime or Python inside. The
folder also has a header for C and C++, a ctypes module for Python (`import physics`; errors raise
`physics.ApsiError`) and a `bind(C)` module for Fortran (`use physics_mod`). An error inside a call (an Int past
64 bits, a division by zero, an index out of range) sets `physics_last_error()` (0: none; each call clears it).
Functions with text, lists or objects are listed as left out.

```c
#include "physics.h"       // cc app.c -Iphysics-lib -Lphysics-lib -lphysics
double h = hyp(3, 4);      // 5
```

### WebAssembly: `apsi build --wasm`

```
apsi build --wasm physics.apsi      # physics-wasm/: physics.wasm and physics.js (an ES module)
```

```js
import { load } from './physics-wasm/physics.js';
const m = await load();             // browsers, Node.js, Deno, edge workers
m.hyp(3, 4);                        // 5
```

The same functions as `--lib` (Int, Float and Bool parameters and results), through Apsi's own WebAssembly back
end (`apsi/native/wasm.py`: no LLVM, no wasm-ld). It compiles the same IR as native builds after ANX's optimiser,
and puts Apsi's own mathematics library (the correctly rounded one native programs use) in the module, so results
match native builds. Int results within 2^53 come back as JavaScript numbers, larger ones as BigInt; an error
inside throws a RangeError that says what happened. The three-function example is 852 bytes of WebAssembly.
Needs a WebAssembly engine with multi-value, bulk memory and saturating conversions (every current browser,
Node.js 16+, Deno).

## PyTorch

```apsi
# apsi run train.apsi --allow-python
let t = to_torch(randn(4, 4), device="cuda")    # Apsi tensor -> torch.Tensor
let back = from_torch(t @ t)                   # torch.Tensor -> Apsi tensor
# whole models: `use layers` then torch_module(model, params) -> torch.nn.Module (see BACKENDS.md)
```

## C and C++ source files

The simplest way to use C or C++ with Apsi is to put the source file next to the program:

```c
// vecmath.c
#include <stdint.h>
double dot(const double *a, const double *b, int64_t n) {
    double s = 0;
    for (int64_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
```

```cpp
// geometry.cpp — C++ is fine; export the functions with extern "C"
#include <cmath>
extern "C" double hyp(double x, double y) { return std::hypot(x, y); }
```

```apsi
let vec = cload("vecmath.c")
let dot = vec.fn("dot", [ptr_f64, ptr_f64, i64], f64)
let a = tensor([1.0, 2.0, 3.0])
print(dot(a, a, len(a)))                               # 14.0

let geo = cload("geometry.cpp")
print(geo.fn("hyp", [f64, f64], f64)(3.0, 4.0))        # 5.0
```

| | `apsi run app.apsi --allow-ffi` | `apsi build --native app.apsi` |
|---|---|---|
| The source file | compiled once into a shared library, cached in `~/.apsi/cache/c` by its contents | compiled into the program |
| `lib.fn(...)` | a call through ctypes | a typed C call generated at compile time |
| The compiler | Apsi's toolchain on Windows, the system's `clang` / `gcc` elsewhere | the same |

- C files are compiled as C11 (`gnu11`), C++ files (`.cc`, `.cpp`, `.cxx`) as C++17, with `-O3`. Header files next to
  the source are found.
- In native builds the types must be written in the call (`[ptr_f64, i64]`, not a variable holding the list), so
  the call can be generated.
- Native programs export their C functions, so a native program can also call C functions it was linked with
  through `cload` of a shared library.

## C / C++ / Rust shared libraries (FFI)

```c
// vecmath.c   ->   gcc -O3 -shared -fPIC vecmath.c -o libvecmath.so
double dot(const double *a, const double *b, int64_t n);
```

```apsi
# apsi run app.apsi --allow-ffi
let lib = cload("libvecmath.so")
let c_dot = lib.fn("dot", [ptr_f64, ptr_f64, i64], f64)
print(c_dot(a, b, len(a)))
```

- Types: `f64 f32 i32 i64 void cstr ptr_f64 ptr_f32 ptr_i32 ptr_i64`; with `use ffi` also `u8 u16 u32 u64 i8 i16`,
  `ptr_u8` and `ptr_void` (a bytearray, a tensor or a `use layout` view: C structs byte for byte, see
  [EMBEDDED.md](EMBEDDED.md))
- Tensors passed as `ptr_*` are **not copied**, so C code can write its results straight into an Apsi tensor
- C++: wrap the functions in `extern "C" { ... }`
- Rust: `#[no_mangle] pub extern "C" fn ...`, built as a `cdylib`
- Quantities must be passed as `x.magnitude`, so you choose the unit on purpose
- `library_path("vecmath")` shows the file `cload` would open (`vecmath.dll` on Windows, `libvecmath.so` on Linux);
  `--allow-ffi=vecmath.so@<sha256>` pins a library to its hash

## JavaScript / Next.js / Java / Go / C# (HTTP)

```bash
apsi serve model.apsi --port 8787 --only predict kinetic
```

- `GET /functions` lists the functions with their parameter types
- `POST /call/<name>` with the body `{"args": [...], "kwargs": {...}}`
- arguments are checked for type, unit and shape on every call; a mismatch returns HTTP 400 with `{"error", "kind"}`
- CORS is enabled and the body size is limited to 10 MB

**Next.js (App Router, server action or route handler):**

```ts
export async function kinetic(massKg: number, speed: number) {
  const r = await fetch("http://127.0.0.1:8787/call/kinetic", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ args: [{ value: massKg, unit: "kg" }, { value: speed, unit: "m/s" }] }),
  });
  const { result, error } = await r.json();
  if (error) throw new Error(error);
  return result; // { value: 9, unit: "J" }
}
```

**Java 11+:**

```java
var client = java.net.http.HttpClient.newHttpClient();
var req = java.net.http.HttpRequest.newBuilder(java.net.URI.create("http://127.0.0.1:8787/call/predict"))
    .header("Content-Type", "application/json")
    .POST(java.net.http.HttpRequest.BodyPublishers.ofString("{\"args\": [[1, 2, 3]]}"))
    .build();
System.out.println(client.send(req, java.net.http.HttpResponse.BodyHandlers.ofString()).body());
```

For a full server with routes, middleware and authentication use `use web` — see [`SERVER.md`](SERVER.md).

## Files and network

- `load_csv`, `save_csv`, `load_json`, `save_json`, `read_text`, `write_text` need the `fs` permission;
  relative paths are resolved against the `.apsi` file that is running
- `http_get(url)` and `http_post_json(url, data)` need the `net` permission

## Worked example: a C function that writes into Apsi's memory

A routine you already have in C (here a moving average) is used as it is: the file sits next to the program,
`cload` compiles it once with Apsi's toolchain and caches the library, and the function reads and writes the
tensors' memory directly.

```c
// smooth.c — a moving average written in C, working on Apsi's memory directly
#include <stdint.h>
void moving_average(const double *x, double *out, int64_t n, int64_t w) {
    double s = 0;
    for (int64_t i = 0; i < n; i++) {
        s += x[i];
        if (i >= w) s -= x[i - w];
        out[i] = s / (double)(i < w ? i + 1 : w);
    }
}
```

```apsi
# noisy sensor readings smoothed by a C function next to the program
let lib = cload("smooth.c")                              # compiled once, cached; needs --allow-ffi
let moving_average = lib.fn("moving_average", [ptr_f64, ptr_f64, i64, i64], void)

let x = tensor([20.0, 22.0, 19.0, 35.0, 21.0, 20.0, 22.0, 21.0])   # one spike at index 3
let out = zeros(len(x))
moving_average(x, out, len(x), 3)                        # C writes into `out`, no copy
print(round(out, 2))
assert abs(out[2] - 61.0 / 3) < 1e-12                    # the same as the formula
```

```bash
apsi run smooth.apsi --allow-ffi
```

```text
[20., 21., 20.33, 25.33, 25., 25.33, 21., 21.]
```

* `ptr_f64` passes the address of a contiguous float64 tensor; `out` is filled in place, so a large signal is
  never copied.
* The signature list must match the C declaration exactly (`int64_t` → `i64`, `void` → `void`); a wrong signature
  is not detected by C, so test one known value as the `assert` does.
* The compiled library is cached by the hash of the source and the compiler: changing `smooth.c` rebuilds it on
  the next run, nothing else does.
* `apsi build --native smooth.apsi` compiles the same `.c` file into the program itself.
