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

## What it does not do

* The LLVM machine code the Python build adds for `@native` functions, functions with typed parameters, `@gpu`
  kernels and `parallel for` loops: with `--selfhost` those run as ordinary compiled code (the same as
  `APSI_NATIVE_LLVM=0` with the Python front-end). LLVM is a library the Apsi front-end cannot call yet.
* Libraries installed with `apsi install`: the checker reports `use` of one as an unknown module.
* `import M` of a Python package is recognised by name (the standard library and a fixed list of common packages);
  the Python front-end asks the Python installation.
