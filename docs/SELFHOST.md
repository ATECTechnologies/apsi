# The self-hosted front-end

Apsi's front-end — the lexer, the parser, the static checker and the C code generator — is also written in Apsi
(`apsi/selfhost/`). Built by Apsi's own runtime it is one executable, `apsic`, that reads a program and writes the C that
the runtime compiles to machine code. No Python runs between the source and the C.

```
apsi build --native --selfhost app.apsi       # this build
APSI_FRONTEND=selfhost apsi run app.apsi      # every native build, apsi run's included
```

`apsic` is built the first time it is needed (by the Python front-end, once per Apsi version and runtime) and kept in
the compile cache.

## The same result as the Python front-end

| part | file | checked against | how |
|---|---|---|---|
| lexer | `selfhost/lexer.apsi` | `apsi/lexer.py` | the same tokens (type, value, line, column, unit) for every `.apsi` file of the repository |
| parser | `selfhost/parser.apsi` | `apsi/parser.py` | the same tree for every file, and the same error (message, line, column) for 300 programs damaged on purpose |
| checker | `selfhost/checker.apsi` | `apsi/checker.py` | the same errors in the same order for every file, for `testdata/check_errors.apsi` (one of each kind) and for 200 programs changed on purpose |
| code generator | `selfhost/cgen.apsi` | `apsi/aot/cgen.py` | the same C, byte for byte, for every example, test, library module and self-hosted file, for `testdata/cgen/features.apsi`, and the same error for each program in `testdata/cgen/errors/` |
| bootstrap | `selfhost/apsic.apsi` | itself | apsic compiles its own source to the C the Python front-end writes for it, so apsic built by apsic is the same compiler |

`tests/test_selfhost.py` runs all of these.

What the standard library offers (built-in names and their units, the standard modules and their members, the
runtime's built-in functions) comes from `selfhost/checker_env.apsi` and `selfhost/cgen_env.apsi`, written from the
Python front-end by `python apsi/selfhost/gen_env.py`; run it again after adding a built-in, a module or a runtime
function.

## Machine code

A build's machine code (`@native` functions and functions with typed or guessed parameters, `@gpu` kernels,
`@kernel` shaders, `parallel for` loops) is made by the Python compilers, as for the Python front-end
(`cgen.machine_code_parts`), and handed to apsic as a plan (`aot/selfhost.py` `plan()`, `apsic ... --plan FILE`):
the C of every wrapper and table with its number left open, the names it reads, and the trees of the `@gpu` bounds
helpers. apsic puts them where the Python front-end does, so the C is the same with either front-end, machine code
included (`test_machine_code_parts_give_the_same_c`). With a plan apsic writes no typed C of its own
(`--no-typed`); without LLVM there is no plan and its typed C stands in, as before. In `apsi_native`, which runs
no Python, there is no plan either: those parts run as ordinary compiled code or typed C.

## What it does not do

* Libraries installed with `apsi install`: the checker reports `use` of one as an unknown module.
* `import M` of a Python package is recognised by name (the standard library and a fixed list of common packages);
  the Python front-end asks the Python installation.
