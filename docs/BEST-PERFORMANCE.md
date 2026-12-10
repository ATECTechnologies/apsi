# Maximum performance — what to do, and why it matters

Apsi programs are correct by default. Being **fast** as well depends on a handful of habits. Each one below says
what to do, **why** (what happens inside Apsi), and how big the difference is. They are not style preferences:
skipping them is the difference between C-like speed and Python-like speed — often **100 to 3,500 times**.

## The short version

1. Put `@native` on the functions that do the heavy loops.
2. Give those functions simple, stable types: numbers, tensors, structs of numbers — not mixed lists.
3. Work on tensors in place, inside the native function, instead of building Python lists.
4. Use `parallel for` when iterations are independent.
5. Keep units at the edges; they cost nothing inside `@native`.
6. Measure with `apsi bench` and read `apsi native explain` when something stays slow.

## 1. Mark hot functions `@native`

**Do:** `@native` above functions with loops over numbers or tensors.

**Why:** without it, every operation goes through the bytecode engine, which checks types and units on each step.
With it, Apsi compiles the function through LLVM into machine code for your exact CPU (AVX2, AVX-512, FMA),
specialised for the argument types it receives; the code is cached on disk, so later runs start instantly.

**Difference:** the eight [benchmarks](/benchmarks) run 12× to 2,400× faster with `@native` than without it, and
land next to C, C++ and Rust.

**If it does not compile** (an unsupported construct), Apsi falls back to the bytecode engine and prints one note
with the line — the program keeps working. `@native("strict")` turns that into an error so you notice;
`apsi native explain file.apsi` lists every decision.

## 2. Keep types simple and stable inside hot code

**Do:** pass numbers, tensors (`zeros(n)`, `tensor(...)`) and structs of those. Keep one type per variable.

**Why:** the native compiler infers a machine type for every variable. `var s = 0` that later becomes a float, or
a list holding numbers *and* strings, cannot be given one machine type, so that function stays on the bytecode
engine.

**Difference:** all-or-nothing for that function — typically 50–500×.

## 3. Prefer tensors to lists in numeric loops

**Do:** `let x = zeros(n)` and `x[i] = …` instead of `xs.append(…)` on a list.

**Why:** a tensor is one contiguous block of memory of one element type; the compiler reads and writes it
directly, removes bounds checks it can prove safe, and vectorises the loop. A list holds separate objects.

**Difference:** 10–100× in tight loops, plus far less memory.

## 4. Use `parallel for` for independent iterations

**Do:** `parallel for i in 0..n:` when iteration `i` does not read what iteration `j` writes.

**Why:** the iterations are split across all CPU cores. Sums, products, `min` and `max` of outer variables are
combined safely and give bit-identical results on any number of cores; a loop that writes other outer variables
runs sequentially with a note explaining why — so you cannot get a wrong answer silently.

**Difference:** close to the number of cores (8 cores → about 7×).

## 5. Units: declare them at the boundaries

**Do:** annotate the function's parameters and result (`fn step(x: Length, dt: Time) -> Velocity`).

**Why:** units are checked when the function is compiled and once per call; the machine code itself works on plain
SI numbers. You keep the safety and pay nothing in the inner loop.

**Difference:** zero cost — but skipping units loses the checks that catch a whole class of physics bugs.

## 6. Choose the number format deliberately

**Do:** `f64` (default) for physics; `f32` or `bf16` for large AI models (`@precision(f32)`, `dtype=f32`).

**Why:** half the bytes per number means half the memory traffic; most AI workloads are memory-bound.

**Difference:** up to 2× for memory-bound work, and models that fit in memory at all. See
[number formats](/docs/performance).

## 7. Measure instead of guessing

```bash
apsi bench app.apsi            # repeated timed runs
apsi native explain app.apsi   # which functions are native, and why not
apsi native asm app.apsi FN    # the machine code, if you want to see it
python3 benchmarks/heavy/run.py     # compare with C, C++, Rust, Go, Java, JavaScript, C#, Julia and Mojo on your machine — live table
```

**Why:** the slow part is rarely where it seems. Two minutes with `apsi bench` saves hours of rewriting the wrong
function.

## Checklist before you publish a library

- [ ] hot functions `@native`, and `apsi native explain` shows them compiled
- [ ] no lists of mixed types in hot paths
- [ ] units on public functions
- [ ] tests (`test "…":` blocks) pass with `apsi test`
- [ ] `apsi bench` numbers noted in the README, so users know what to expect

## Worked example: measure three ways of writing the same thing

Rule 7 in practice. A sum of squares over a million numbers, written as a loop over a list, as tensor arithmetic,
and as one library call, each timed as the best of five runs:

```apsi
# the same sum of squares three ways: measure before you optimise
let n = 1_000_000
let xs = [i * 0.001 for i in range(n)]
let xt = tensor(xs)

fn with_loop(v):
    var s = 0.0
    for x in v:
        s += x * x
    return s

fn with_tensor(v) = sum(v * v)

fn with_dot(v) = dot(v, v)

for case in [["loop over a list", with_loop, xs], ["tensor: sum(v * v)", with_tensor, xt], ["tensor: dot(v, v)", with_dot, xt]]:
    var best = 1e9[s]
    var r = 0.0
    for rep in range(5):                                 # best of 5: the first call also warms caches
        let t0 = clock()
        r = case[1](case[2])
        best = min(best, clock() - t0)
    print(f"{case[0]:<20} {r:.6e}  {best / 1[ms]:8.2f} ms")
```

```text
loop over a list     3.333328e+11      1.38 ms
tensor: sum(v * v)   3.333328e+11      1.82 ms
tensor: dot(v, v)    3.333328e+11      1.40 ms
```

Measured with `apsi run` (Apsi's own runtime) on a 2-core cloud VM; your numbers will differ. Under
`apsi run --python` the loop over the list takes about 16 ms on the same machine and the tensor forms 1.5 ms.

* All three give the same answer. With the own runtime `with_loop` is machine code although its parameter has no
  type: the body only reads `v` as a list, so each call checks that every item is a Float and runs the loop over the
  list's numbers in place, adding them in the order written (bit for bit the result of the plain loop). About
  1.3 ms is the floor for that order: each addition waits for the one before it.
* `dot(v, v)` may add in another order (several sums at once, combined at the end): as fast or faster on big
  vectors, and the last bits can differ from the loop's.
* `sum(v * v)` makes a temporary million-element tensor; `dot(v, v)` does not. Here the difference is small, with
  tensors of hundreds of millions of elements it decides whether the program fits in memory.
* `clock()` returns seconds as a quantity; `best / 1[ms]` turns it into a plain number of milliseconds for
  formatting.
* Take the best (or the median) of several runs: the first run pays for caches, and a single run on a busy
  machine can be several times slower.
* When the loop cannot be written as tensor operations (a branch per element, a running state), mark the function
  `@native` instead.
