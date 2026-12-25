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
