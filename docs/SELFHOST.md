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

## Apsi with no Python: apsi_native

`tools/native_anx.py --only native` puts the self-hosted front-end, ANX's C compiler and ANX's linker into one
program, `apsi_native`, built by Apsi and linked statically with Apsi's own C library (no Python, no C library of
anyone else's; `file` says "statically linked"). It does the everyday commands:

```
apsi_native run app.apsi [ARGS ...]      # built once and kept while its sources stay the same, then run
apsi_native build app.apsi -o app        # [--target linux|windows] [--permissions all|sandbox|env,net,ffi]
apsi_native check app.apsi ...           # FILE:LINE:COL: KIND: MESSAGE, exit 1 when there are errors
apsi_native test app.apsi ...            # the test blocks (after the file's own code), as apsi test reports them
apsi_native fmt [--check] FILE|FOLDER    # apsi fmt's layout (apsi/fmt_text.py converted), only if the tree stays
apsi_native lsp                          # the language server for editors (stdio)
apsi_native debug app.apsi               # s n o c, b [FILE:]LINE, p NAME, l, g, w, ls, q
apsi_native eval "let x = 6; x * 7"      # the value of a last expression is printed
apsi_native repl                         # each entry is built and run
apsi_native version
```

Programs it builds for Linux are static too (Apsi's own C library) unless they load a system library: the GPU
driver (the program's own code names `gpu` or `cuda`), `cload`, `gfx`, `audio`, `sqlite` / `db`; those link
the system's C library, which the drivers need. The first build makes the runtime's objects once (about 8
minutes on the 2-core test machine; `--prebuild linux,windows` ships them with the tool); `APSI_NATIVE_CACHE`
or `--cache` says where they are kept.

What it does not do (yet): the DAP server for VS Code's debugger, hover with units and types (the Python LSP's) and the other tools of the Python CLI;
@native functions and `parallel for` loops run as ordinary compiled code (their machine code comes from the
Python compilers); the REPL builds each entry with the definitions before it, so a definition's side effects
(a `print` in a `let`) happen again on each entry; `cload` of C files.
`tests/test_apsi_native.py` runs every command with no Python on the PATH.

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
