# Cookbook: programs you can use right away

Fifteen complete programs, each one tested on every release (`tests/test_cookbook.py`). Copy one, run it, then change it:
every recipe ends with the usual ways to adapt it. The files are in
[`examples/cookbook`](https://github.com/ATECTechnologies/apsi/tree/main/examples/cookbook).

Longer, explained programs for one task each (a report, an API with login, a support bot, a controller, a library
you can install) are the [worked examples](#worked-examples) at the end of the topic pages.

| # | Recipe |
|---|---|
| 1 | [Classes, functions, lists, dictionaries and errors](#1-classes-functions-lists-dictionaries-and-errors) |
| 2 | [Files and JSON](#2-files-and-json) |
| 3 | [Physical units](#3-physical-units) |
| 4 | [Tensors and gradients](#4-tensors-and-gradients) |
| 5 | [Train a neural network](#5-train-a-neural-network) |
| 6 | [Your own language model](#6-your-own-language-model) |
| 7 | [A simulation with units](#7-a-simulation-with-units) |
| 8 | [A JSON web API](#8-a-json-web-api) |
| 9 | [A database](#9-a-database) |
| 10 | [Tables](#10-tables) |
| 11 | [Detect and track moving objects in video](#11-detect-and-track-moving-objects-in-video) |
| 12 | [Call C (and C++) directly](#12-call-c-and-c-directly) |
| 13 | [Async functions](#13-async-functions) |
| 14 | [Tests](#14-tests) |
| 15 | [Solve an equation with a physics-informed network](#15-solve-an-equation-with-a-physics-informed-network) |

## 1. Classes, functions, lists, dictionaries and errors

Everyday Apsi looks like Python: `def` or `fn`, classes with `__init__` and inheritance, comprehensions, dictionaries and `try` / `except`. Type annotations (`w: Float`) are optional and checked before the program runs.

```apsi
# values, functions, classes, errors, collections
fn area(w: Float, h: Float) -> Float = w * h

class Shape:
    def __init__(self, name):
        self.name = name
    def describe(self):
        return f"{self.name} with area {self.area():.2f}"

class Rect(Shape):
    def __init__(self, w, h):
        super().__init__("rect")
        self.w = w
        self.h = h
    def area(self):
        return area(self.w, self.h)

let shapes = [Rect(2.0, 3.0), Rect(1.5, 4.0)]
for s in shapes:
    print(s.describe())
let big = [s.name for s in shapes if s.area() > 5.5]
print(big, len(shapes))
let counts = {"a": 1, "b": 2}
counts["c"] = 3
print(sorted(counts.items()))
try:
    let x = int("not a number")
except ValueError as e:
    print("could not parse:", e)
```

Run it: `apsi run 01_basics.apsi`.

**Adapt it**

- Add a method to `Shape` and override it in `Rect`.
- Replace the list comprehension with `filter(fn(s) => s.area() > 5.5, shapes)`.
- Catch several kinds of errors with `except (ValueError, KeyError) as e:`.

## 2. Files and JSON

`write_text` / `read_text` for whole files, `open(...)` with `with` for streams, and Python's `json` module (pure modules like `json`, `math`, `re` and `itertools` need no permission).

```apsi
# files and JSON
import json
let data = {"name": "probe", "readings": [1.5, 2.25, 3.0]}
write_text("probe.json", json.dumps(data))
let back = json.loads(read_text("probe.json"))
print(back["name"], sum(back["readings"]))
with open("log.txt", "w") as f:
    for i in range(3):
        f.write(f"line {i}\n")
print(read_text("log.txt").splitlines())
```

Run it: `apsi run 02_files_json.apsi --allow-read --allow-write` (files are a permission: `--allow-read=DIR` limits it to one folder).

**Adapt it**

- Read a CSV with `load_csv("data.csv")` or, for tables, `use dataframe`.
- Append instead of overwrite: `open("log.txt", "a")`.

## 3. Physical units

Units are part of the type: adding metres to seconds is an error **before** the program runs. `as [km]` converts; every SI unit and prefix is available.

```apsi
# physical units are checked before the program runs
let g = 9.81[m/s^2]
let t = 2.5[s]
let fall = 0.5 * g * t ** 2
print(fall)                       # 30.65625 m
print(fall as [km])
let v = 72[km/h]
print(v as [m/s])                 # 20 m/s
```

Run it: `apsi run 03_units.apsi`.

**Adapt it**

- Write a function with unit types: `fn kinetic(m: Mass, v: Velocity) -> Energy = 0.5 * m * v ** 2`.
- Use constants: `use physics.constants` then `c`, `G`, `h`, `k_B`.

## 4. Tensors and gradients

NumPy-style tensors (`@` is the matrix product) and automatic differentiation: `grad(f)` returns the function's gradient; `value_and_grad(f)` returns both, and gradients of gradients work too.

```apsi
# tensors and gradients
let x = tensor([[1.0, 2.0], [3.0, 4.0]])
print(x @ x, mean(x), shape(x))
fn loss(w):
    return sum((x @ w - tensor([1.0, 2.0])) ** 2)
let w = tensor([0.0, 0.0])
print(grad(loss)(w))
```

Run it: `apsi run 04_tensors_grad.apsi`.

**Adapt it**

- Fit a line by gradient descent: `w = w - 0.01 * grad(loss)(w)` in a loop.
- Second derivatives: `hessian(f)(w)`, or `grad(grad(f))` for scalars.

## 5. Train a neural network

`use layers` builds a model from layers; `layers.fit` trains it with any optimizer and loss; `layers.predict` runs it. The same code runs on the GPU with `backend="gpu"`.

```apsi
# a small network learns XOR
use layers
use nn
let X = tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
let Y = tensor([[0.0], [1.0], [1.0], [0.0]])
let model = layers.sequential([layers.dense(2, 16, act="tanh"), layers.dense(16, 1)])
let r = layers.fit(model, model.init(seed=0), X, Y, loss="mse", opt=adam(lr=0.02), epochs=800, batch_size=4, verbose=false)
print([round(float(v), 2) for v in layers.predict(model, r.params, X)[:, 0]])     # [0.0, 1.0, 1.0, 0.0]
```

Run it: `apsi run 05_train.apsi`.

**Adapt it**

- Classification: end with `layers.dense(16, k)` and use `loss="cross_entropy"` with integer labels.
- Bigger data: pass `batch_size=64` and `epochs=20`; go deeper with more `layers.dense(16, 16, act="relu")` layers.
- On an NVIDIA card: `backend="gpu"` (nothing else to install).

## 6. Your own language model

A byte-level BPE tokenizer trained on your text, a modern decoder (rotary positions, grouped-query attention, q/k norm, RMSNorm, SwiGLU), training and greedy writing — in about 20 lines. The same lines train a 127 M model on an NVIDIA card.

```apsi
# your own small language model: a tokenizer, a modern decoder, training, writing
use layers
use data
use nn

let corpus = ["The planet orbits the star once a year. " * 4,
              "Energy is mass times the speed of light squared. " * 4]
let tok = data.train_tokenizer(corpus, vocab_size=300)
let batches = [b for b in (data.text_dataset(corpus, tokenizer=tok, seq_len=24) |> batch(8))]
let lm = transformer_lm(tok.vocab_size, d=64, heads=4, layers=2, context=24,
                        kv_heads=2, rope=true, qk_norm=true, norm="rms", ffn="swiglu")
let r = fit_batches(lm, lm.init(seed=0), batches, loss="cross_entropy",
                    opt=adamw(lr=3e-3), epochs=40, clip=1.0)
print(f"loss {r.history[0]:.2f} -> {r.history[-1]:.2f}")

fn write(prompt, n):
    var ids = tok.encode(prompt)
    for k in 0..n:
        ids.append(int(argmax(predict(lm, r.params, tensor([ids]))[0, len(ids) - 1])))
    return tok.decode(ids)
print(write("The planet", 10))
```

Run it: `apsi run 06_llm.apsi`.

**Adapt it**

- Your own text: `data.train_tokenizer("corpus/", vocab_size=8000)` reads files and folders.
- Larger model: `d=384, heads=6, layers=6, context=256` and `backend="gpu"` in `fit_batches`.
- Serve it behind the OpenAI API: `apsi serve-model` (see [Your own language model](LLM.md)).

## 7. A simulation with units

A ball falling with air drag, integrated step by step. Every quantity carries its unit, so a wrong formula (for example a drag force without the mass) is reported before the program runs.

```apsi
# a falling ball with air drag, step by step (units are checked before the program runs)
let m = 0.145[kg]
let k = 0.0013[kg/m]
let g = 9.81[m/s^2]
var y = 100.0[m]
var v = 0.0[m/s]
let dt = 0.01[s]
var t = 0.0[s]
while y > 0.0[m]:
    let a = -g + k * v * v / m
    v = v + a * dt
    y = y + v * dt
    t = t + dt
print(f"lands after {t}, at {v}")
```

Run it: `apsi run 07_physics.apsi`.

**Adapt it**

- Use the built-in integrators instead of the loop: `evolve` with `rk4` or the adaptive `rk45` (see the language reference, chapter 14).
- Stiff chemistry or circuits: `sci.solve_ivp(f, [0, 10], y0, method="bdf")` (TR-BDF2, implicit and adaptive).

## 8. A JSON web API

`use web` gives an HTTP server: decorate functions with `@app.get` / `@app.post`; returning a dictionary sends JSON; `req.json()`, `req.params` and `req.query` read the request. Security headers and limits are on by default.

```apsi
# a JSON API: apsi run 08_server.apsi --allow-net   (or build it natively with --allow-net)
use web
let app = server()
var todos = []

@app.get("/todos")
fn list_todos(req) = {"todos": todos}

@app.post("/todos")
fn add_todo(req):
    todos.append(req.json()["text"])
    return {"ok": true, "count": len(todos)}

@app.get("/hello/{name}")
fn hello(req) = {"hello": req.params["name"]}

if not testing():                  # apsi test: check the routes, do not start the server
    app.run(port=8000)
```

Run it: `apsi run 08_server.apsi --allow-net`, then `curl -X POST -d '{"text":"milk"}' localhost:8000/todos`.

**Adapt it**

- One process per CPU: `app.run(port=8000, processes="auto")`.
- WebSockets: `@app.websocket("/chat")` (see [Servers](SERVER.md)).
- Ship it as one file: `apsi build --native 08_server.apsi --allow-net`.

## 9. A database

SQLite, PostgreSQL, MySQL, MongoDB and Redis clients are built in. `?` placeholders bind values safely; `.dicts()` gives rows as dictionaries.

```apsi
# SQLite with nothing to install (":memory:" needs no permission; a file needs --allow-read / --allow-write)
use db
let shop = db.sqlite(":memory:")
shop.execute("create table items (name text, price real)")
shop.insert_many("items", [["pen", 1.5], ["book", 12.0], ["lamp", 30.0]])
for row in shop.query("select name, price from items where price > ? order by price", 2.0).dicts():
    print(row["name"], row["price"])
```

Run it: `apsi run 09_sqlite.apsi` (a database file needs `--allow-read --allow-write`).

**Adapt it**

- A file instead of memory: `db.sqlite("shop.db")`.
- PostgreSQL: `db.postgres("postgres://user:pass@host/db")` with the same `execute` / `query` (see [Databases](DATABASES.md)).

## 10. Tables

`use dataframe` is a columnar table engine with an API close to Polars: `filter`, `group_by(...).agg(...)`, `sort`, `join`, CSV and JSON.

```apsi
# tables: build, filter, group, sort
use dataframe as df
let t = df.from_records([
    {"city": "Bangkok", "temp": 34.0}, {"city": "Oslo", "temp": 3.0},
    {"city": "Bangkok", "temp": 32.0}, {"city": "Oslo", "temp": 5.0}])
print(len(t.filter(df.col("temp") > 10.0)))
print(t.group_by("city").agg(mean_temp=df.col("temp").mean(), n=df.count()).sort("city"))
```

Run it: `apsi run 10_table.apsi`.

**Adapt it**

- From a file: `df.read_csv("sales.csv")` (`--allow-read`).
- More aggregates: `total=df.col("amount").sum(), top=df.col("amount").max()`.

## 11. Detect and track moving objects in video

A background model finds what moves (lighting changes are taken out), blobs separate the objects, and a Kalman tracker keeps an id and a velocity on each one. It runs the same natively.

```apsi
# find moving things in video and follow them (works natively too)
use rt
let bg = rt.background()
let tr = rt.tracker()
var last = [none]
fn process(frame, info):
    let tracks = tr.update(bg.update(frame).objects)
    if len(tracks) > 0:
        last[0] = tracks[0]
rt.video(rt.synthetic("hd", fps=0), process, frames=120, warmup=0)
print(last[0].box, round(abs(last[0].vx), 1), "pixels per frame")
```

Run it: `apsi run 11_track.apsi`; natively `apsi build --native 11_track.apsi`.

**Adapt it**

- A real camera: `rt.camera(0, "fhd", fps=60)` (OpenCV with `--allow-python`, or ffmpeg with `--allow-ffi`).
- An IP camera: `rt.stream("rtsp://user:pass@10.0.0.5/stream1")`.
- Place an object in 3-D: `rt.locate(t.cx, t.cy, depth, rt.intrinsics("fhd", fov=70))`.

## 12. Call C (and C++) directly

`cload("vec.c")` takes the C source itself; `lib.fn(name, argument types, return type)` makes a typed function. Tensors are passed without a copy. In a native build the C file is compiled into the program.

```apsi
# call C directly: apsi run 12_native_c.apsi --allow-ffi, or apsi build --native 12_native_c.apsi --allow-ffi
let lib = cload("vec.c")
let dot = lib.fn("dot", [ptr_f64, ptr_f64, i64], f64)
let a = tensor([1.0, 2.0, 3.0])
let b = tensor([4.0, 5.0, 6.0])
print(dot(a, b, len(a)))          # 32.0
```

`vec.c`, next to it:

```c
double dot(const double *a, const double *b, long long n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}
```

Run it: `apsi run 12_native_c.apsi --allow-ffi`; natively `apsi build --native 12_native_c.apsi --allow-ffi`.

**Adapt it**

- C++: `cload("geometry.cpp")` with functions declared `extern "C"`.
- Types: `f64 f32 i32 i64 void cstr ptr_f64 ptr_f32 ptr_i32 ptr_i64` (see [C, C++ and other languages](INTEROP.md)).

## 13. Async functions

`async fn` and `await` with `asyncio.run`, `gather`, `create_task`, `wait_for`, `sleep`, `Event`, `Lock` and `Queue`.

```apsi
# async functions and tasks: Apsi's own asyncio (no Python needed), the same under apsi run and in native programs
import asyncio
async fn fetch(name, delay):
    await asyncio.sleep(delay)
    return name + " done"
async fn main():
    let results = await asyncio.gather(fetch("a", 0.02), fetch("b", 0.01))
    print(results)
asyncio.run(main())
```

`import asyncio` gives Apsi's own event loop, the same under `apsi run`, `apsi run --engine interp` and in native
programs (`apsi build --native 13_async.apsi`); it needs no `--allow-python`.

**Adapt it**

- Limit a slow call: `await asyncio.wait_for(fetch("a", 5.0), 1.0)` raises `TimeoutError`.

## 14. Tests

`test "name":` blocks live next to the code and run with `apsi test`; they are skipped by `apsi run`.

```apsi
# test blocks run with: apsi test file.apsi
fn clamp(x, lo, hi) = max(lo, min(x, hi))
test "clamp keeps values in range":
    assert clamp(5, 0, 3) == 3
    assert clamp(-1, 0, 3) == 0
print(clamp(2, 0, 3))
```

Run the tests: `apsi test 14_tests.apsi` (or `apsi test` for the whole project).

**Adapt it**

- Approximate comparisons: `assert x ~= 0.3` (see the language reference, 6.6).
- Expect an error: `try: int("x")` / `except ValueError: ok = true`, then `assert ok`.

## 15. Solve an equation with a physics-informed network

The loss is the equation itself: `pinn` gives the network's value and its first and second derivatives in one pass. `adapt=true` balances the equation against the initial conditions.

```apsi
# a physics-informed network solves u'' + 4u = 0, u(0) = 1, u'(0) = 0  (the answer is cos(2t))
use pinn
let net = pinn.mlp([1, 24, 24, 1], act="tanh")
let t = reshape(linspace(0.0, 2.0, 40), 40, 1)
fn loss(x, u, du, d2u):
    return [mean((d2u[:, 0, 0] + 4.0 * u[:, 0]) ** 2), (u[0, 0] - 1.0) ** 2 + du[0, 0, 0] ** 2]
let r = net.fit(t, loss, epochs=1500, lr=1e-2, adapt=true, verbose=false)
let v = net.u(tensor([[1.0]]))
print(round(float(v[0, 0]), 2), "against", round(cos(2.0), 2))
```

Run it: `apsi run 15_pinn.apsi`.

**Adapt it**

- On the GPU in a native program: `pinn.mlp([1, 32, 32, 1], device="gpu")`.
- Unknown constants: `pinn.mlp(..., unknowns={"k": 1.0})` learns them from data (see [Physics-informed networks](PINN.md)).

## Where to go next

- [Language reference](LANGUAGE.md): every construct, with the Python habits that work in Apsi (chapter 28).
- [Everything on one page](REFERENCE.md): every built-in function and module member.
- [Native programs](NATIVE.md): `apsi build --native` and what it supports.

## Worked examples

Complete programs that were run as shown, with their real output and an explanation of every part.

| Task | Page |
|---|---|
| [Delivery trips: structs, units, match, generators, errors and tests together](LANGUAGE.md#29-a-complete-program-explained) | The Apsi Language Reference |
| [The same program, written both ways](WRITE-APSI.md#worked-example-the-same-program-written-both-ways) | You already know Apsi — three ways to write it |
| [One Python file, converted and run](PYTHON.md#worked-example-one-python-file-converted-and-run) | From Python to Apsi (`apsi convert`) |
| [Finding a wrong answer in the terminal](DEBUGGING.md#worked-example-finding-a-wrong-answer-in-the-terminal) | Debugging |
| [Format on save, check in CI](EDITORS.md#worked-example-format-on-save-check-in-ci) | Editors and developer tools |
| [From a function to an installed library](LIBRARIES.md#worked-example-from-a-function-to-an-installed-library) | Libraries (.apsil) |
| [A command-line tool, run and built](NATIVE.md#worked-example-a-command-line-tool-run-and-built) | Native code |
| [Measure three ways of writing the same thing](BEST-PERFORMANCE.md#worked-example-measure-three-ways-of-writing-the-same-thing) | Maximum performance — what to do, and why it matters |
| [A C function that writes into Apsi's memory](INTEROP.md#worked-example-a-c-function-that-writes-into-apsi-s-memory) | Using Apsi with other languages |
| [Packets from a sensor](EMBEDDED.md#worked-example-packets-from-a-sensor) | Embedded and binary layouts |
| [A classifier from start to finish](LAYERS.md#worked-example-a-classifier-from-start-to-finish) | `use layers` — reference |
| [Stop, resume, and check that nothing changed](TRAINING.md#worked-example-stop-resume-and-check-that-nothing-changed) | Training that finishes: steps, checkpoints, exact results, no surprises |
| [Ship a trained model and know it arrived intact](MODEL-FILES.md#worked-example-ship-a-trained-model-and-know-it-arrived-intact) | Model files |
| [A support bot from your own answers](LLM.md#worked-example-a-support-bot-from-your-own-answers) | Your own language model: `use llm` |
| [Finding a constant from measurements](PINN.md#worked-example-finding-a-constant-from-measurements) | Physics-informed networks |
| [Measure the reach your graphs need](GRAPHS.md#worked-example-measure-the-reach-your-graphs-need) | Graphs that reach far |
| [Choosing a format by measuring it](NUMBERS.md#worked-example-choosing-a-format-by-measuring-it) | Number formats: f64, f32, f16, bf16, FP8 and int8 |
| [Comparing sizes before choosing one](SCALE.md#worked-example-comparing-sizes-before-choosing-one) | Planning large models: `apsi plan` and `use scale` |
| [A log and a ticket list for a support assistant](TOKENS.md#worked-example-a-log-and-a-ticket-list-for-a-support-assistant) | Fewer tokens, nothing lost (`use tokens`) |
| [Statistics with a fixed amount of RAM](MEMORY.md#worked-example-statistics-with-a-fixed-amount-of-ram) | RAM, SSD, CPU and GPU (`use memory`) |
| [A temperature controller at 500 Hz](REALTIME.md#worked-example-a-temperature-controller-at-500-hz) | Real time: 1000–2000 Hz loops and video (`use rt`) |
| [A monthly revenue report](DATAFRAME.md#worked-example-a-monthly-revenue-report) | Tables (`use dataframe`) |
| [All or nothing with a transaction](DATABASES.md#worked-example-all-or-nothing-with-a-transaction) | Databases (`use db`) |
| [A notes API with login, checks and tests](SERVER.md#worked-example-a-notes-api-with-login-checks-and-tests) | Writing servers with Apsi (`use web`) |
| [Settings for a real service](ENV.md#worked-example-settings-for-a-real-service) | Configuration, secrets and virtual environments |
| [A job you can check the next morning](LOG.md#worked-example-a-job-you-can-check-the-next-morning) | Logging (`use log`) |
| [Your own environment, and an honest comparison](RL.md#worked-example-your-own-environment-and-an-honest-comparison) | Reinforcement learning |
| [From raw counts to a result with error bars](SCIENCE.md#worked-example-from-raw-counts-to-a-result-with-error-bars) | Science, engineering and medicine |
