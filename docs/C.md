# C into Apsi: `apsi convert program.c`

`apsi convert` also takes C files. ANX's own C front end (`apsi/anxc`, the one that compiles Apsi's runtime) reads
the file with its headers and macros, and the converter writes the typed trees as Apsi:

```
apsi convert mandel.c            # mandel.apsi next to it
apsi convert mandel.c -o out.apsi
apsi run out.apsi                # or: apsi build --native out.apsi
```

| C | Apsi |
|---|---|
| `long long f(int n, double x)` | `fn f(n: Int, x: Float) -> Int` |
| `for (int i = a; i < b; i++)` (i and b unchanged in the body) | `for i in a..b:`; other loops: `while` |
| `do { } while (c);` | `while true:` … `if not (c): break` |
| `switch` | `if` / `elif` / `else` (fallthrough between cases with code is refused) |
| `x / y`, `x % y` on integers | toward zero, as C: `cdiv` / `cmod`, or inline for a constant divisor |
| unsigned arithmetic, narrowing casts, `char` / `short` `++` | wrap around as in C |
| `^` | `bxor()` (in Apsi `^` is a power) |
| arrays, indexed pointers, `malloc(n * sizeof(T))` / `calloc` | lists (`free` disappears) |
| strings (`char *`, `char s[] = "..."` never written item by item) | `Str`; `s[i]` as a char is `ord(s[i])` |
| `struct` | a class with the fields as constructor arguments and a `copy()`; copied where C copies |
| a pointer to a struct, `p->x`, `&s` | the object, `p.x` |
| `printf`, `fprintf(stderr, …)`, `puts`, `putchar` | `print` with an f-string of the same format |
| `<math.h>` | Apsi's math (`sqrt`, `sin`, `pow` → `**`, `floor` → `float(floor(x))`, …) |
| `clock()` | `int(clock() / 1s * 1000000)` (CLOCKS_PER_SEC is 1000000) |
| `c = f()` inside a condition | `(c := f())` |
| `int main(int argc, char **argv)` | `exit(main(len(args()) + 1, [name] + args()))` |

Refused, with the line: `goto`, pointer arithmetic other than indexing (`p + i` as a value, `p++`), `&` of a plain
variable, unions, function pointers, functions of your own with `...`, C library functions it does not map
(`rand`, `time`, file I/O), `++` / assignments inside larger expressions (other than `c = f()` in a condition).

Signed overflow is undefined in C and is not wrapped: an Apsi Int keeps growing. C leaves the order of a call's
arguments open; Apsi evaluates them left to right.

The test programs (`tests/cconvert`) print the same and end with the same exit code as the C compiler's build, on
`apsi run` and as native programs; the user's `c_only.c` (Mandelbrot, Van der Pol by RK4, Collatz) prints the same
numbers as `gcc -O2`.

## Speed of the converted program

The converter writes what the C program means first; then `apsi/convert_tune.py` (the same pass for C, C++ and
Fortran) makes the number crunching run as machine code:

- a function of numbers, flags and number arrays with a loop in it, and no text, output, dicts or objects, gets
  `@native("unchecked")`: compiled to machine code with C's rules (no overflow, index or zero-division checks,
  strict IEEE floats);
- an array made at a fixed size and only indexed (`calloc`, `malloc(sizeof(T) * n * m)`, `vector<T>(n)`,
  `allocate(a(0:n))`) becomes a tensor: one block of machine numbers; an array of 0/1 flags becomes a one-byte
  `bool` tensor;
- C's `/` and `%` on whole numbers are `quot` and `rem` (one instruction); `x / d` right after a test that
  `x % d == 0` is exact, so it is `x // d` (a shift for d = 2, 4, 8 ...);
- the outermost loop of such a function becomes `parallel for` when Apsi can see that its iterations are
  independent: each writes only its own items (`t[i]`, `t[i * n + j]` with `j` in `0..n`), its own variables, and
  whole-number sums, maxima and minima (exact in any order, so the result is the same on any number of cores).
  A float sum, a prefix sum (`a[i] = a[i - 1] ...`), a histogram, a call that is given an array, or a variable read
  after the loop keeps the loop on one core.

Measured on this 2-core cloud VM (`tests/convert_speed/bench.*`, best of 3, ms):

| | sieve 5M | matmul 200 | collatz 300k |
|---|---|---|---|
| gcc / g++ -O2 | 26–28 | 4.8–5.0 | 76–77 |
| converted C, native build | 24 | 1.4–2.1 | 33–35 |
| converted C++, native build | 22–23 | 1.2–1.8 | 32 |
| converted Fortran, native build | 24–25 | 1.7–1.9 | 32–33 |

The sieve cannot be split across cores (each prime crosses out later numbers) and runs at C's speed; matmul is
faster because the inner loop is vectorised; collatz uses both cores. More cores give the parallel loops more.
gfortran was not installed here, so the Fortran row has no compiler row of its own.

