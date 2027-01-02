"""`apsi guide`: the language in one text, for people new to it and for AI assistants that write Apsi.

    apsi guide                 the essentials: syntax, types, units, errors, modules, the commands (about 250 lines)
    apsi guide --full          the essentials, then the whole reference (docs/LANGUAGE.md) and every built-in
    apsi guide --json          the same facts as data: keywords, operators, built-ins with their signatures,
                               modules with their members, commands with their help, error kinds
    apsi guide --topic units   one part: syntax, types, units, tensors, errors, modules, structs, functions, commands

An assistant that reads `apsi guide --full` (or `--json`) knows every name the language has; `apsi check FILE`
then reports what it got wrong, with the line, the column and a suggestion."""
import json
import os
import sys

TOPICS = {}

TOPICS["syntax"] = r"""
## Syntax

Blocks are made by indentation (4 spaces), as in Python. Comments start with `#`.

    let x = 10                 # a constant (cannot be assigned again)
    var y = 0                  # a variable
    y += 1                     # += -= *= /= //= %= **= @=
    let a, b = 1, 2            # several names at once
    z = 1                      # Python's way: a new variable where no let/var is around

    if x > 0:
        print("positive")
    elif x == 0:
        print("zero")
    else:
        print("negative")

    for i in 0..10:            # 0 … 9 (0..=10 includes 10); range(10) works too
        if i == 3: continue
        if i == 7: break
    while n > 1:
        n = n // 2

    match shape:
        case Circle(r): print(pi * r ** 2)
        case [first, *rest]: print(first)
        case _: print("other")

    let squares = [i ** 2 for i in 0..10 if i % 2 == 0]
    let d = {k: v for k, v in pairs}
    print(f"x = {x:.3f}")      # f-strings
    print(xs |> sum)           # pipe: x |> f is f(x)
    let v = cfg.port ?? 8080   # a ?? b: a unless it is none

Keywords: let var fn def return if elif else for while in match case break continue pass struct class enum
record use import from as try except finally raise with test assert yield async await type global nonlocal
parallel and or not is none true false (True / False / None work too).
"""

TOPICS["functions"] = r"""
## Functions

    fn area(r: Length) -> Area = pi * r ** 2          # an expression body
    fn solve(a, b = 1.0, tol = 1e-9):                 # a block body; defaults; call by name: solve(1, tol=1e-6)
        var x = a
        while abs(x - b) > tol:
            x = (x + b) / 2
        return x
    let double = fn(x) => x * 2                       # a lambda (Python's lambda x: x * 2 works too)
    fn stats(*xs, **opts): ...                        # any number of arguments
    def area2(r): return 3.14 * r * r                 # def is fn

Functions are values and closures. Annotations (Int Float Bool Str List Dict Tuple Fn Any, a struct name,
a quantity such as Length, Tensor[B, T, D]) are checked before the program runs and again at run time.
A typed function (every parameter and the result typed with numbers) is compiled to machine code:

    fn tri(n: Int) -> Int:
        var s = 0
        for i in range(n):
            s += i * i % 7
        return s

`parallel for i in 0..n:` runs a loop on every core; `@gpu` (NPTX on NVIDIA cards, SPIR-V through Vulkan) and
`@kernel` put a function on the graphics card.
"""

TOPICS["types"] = r"""
## Values and types

    42  3.14  1e-9  0xFF  1_000_000        Int (any size) and Float (64-bit)
    true  false  none                      Bool and the empty value
    "text"  'text'  \"\"\"many lines\"\"\"  b"bytes"
    [1, 2, 3]   (1, 2)   {"a": 1}   {1, 2}   lists, tuples, dicts, sets
    record(x=1, y=2)                       a record: r.x
    tensor([[1.0, 2.0], [3.0, 4.0]])       n-dimensional arrays: + - * / @, sum, mean, grad ...
    2kg  3[m/s]  9.81[m/s^2]               numbers with units (see units)
    5.0 +/- 0.1  (or 5.0 ± 0.1)            a measurement with its uncertainty
    Fraction, Decimal (use hp), complex 1+2j, big Ints (2 ** 200 is exact)

Conversions: int(x) float(x) str(x) bool(x) list(x) tuple(x) dict(x) set(x); type(x) and isinstance(x, T).
"""

TOPICS["structs"] = r"""
## Structs, classes, enums

    struct Particle:
        pos: Vec3[Length]
        vel: Vec3[Velocity]
        mass: Mass = 1kg                        # fields with defaults come last
        fn kinetic(self) -> Energy = 0.5 * self.mass * dot(self.vel, self.vel)

    let p = Particle(pos, vel, mass=2kg)
    p.mass = 3kg

    class Account:                              # Python's classes work as in Python
        def __init__(self, owner): self.owner = owner; self.balance = 0
        def deposit(self, n): self.balance += n

    enum Color: Red, Green, Blue

Operators on your own types: add sub mul div eq lt len get set contains iter to_str call (or Python's __add__ ...).
"""

TOPICS["units"] = r"""
## Physical units

Numbers carry units and the dimensions are checked before the program runs:

    let d = 100m
    let t = 9.58s
    print(d / t)                    # 10.44 m/s
    print(1[kWh] as [MJ])           # 3.6 MJ
    fn kinetic(m: Mass, v: Velocity) -> Energy = 0.5 * m * v ** 2
    kinetic(2kg, 3s)                # an error before the run: a Time where a Velocity is needed

Quantity types: Length Mass Time Velocity Acceleration Force Energy Power Pressure Temperature Charge Voltage ...
`use physics.constants` gives c, G, h, k_B, M_earth ...
"""

TOPICS["tensors"] = r"""
## Tensors, gradients, AI

    let x = tensor([[1.0, 2.0], [3.0, 4.0]])
    print(x @ x, x.T, sum(x), shape(x))
    let f = fn(w) => sum((w * x - 1.0) ** 2)
    print(grad(f)(ones(2, 2)))                  # automatic differentiation
    use layers
    let model = layers.sequential([layers.dense(2, 16, act="tanh"), layers.dense(16, 1)])
    let r = layers.fit(model, model.init(seed=0), X, Y, loss="mse", opt=adam(lr=0.02), epochs=800)
    use llm                                     # your own language model: llm.create(...), m.train(), m.chat(q)
    use hub                                     # Hugging Face models run by Apsi itself: hub.model(NAME)
"""

TOPICS["errors"] = r"""
## Errors

    try:
        let n = int(text)
    except ValueError as e:                     # e.kind, e.message, e.line
        print("not a number:", e.message)
    except FileNotFoundError, PermissionError:
        pass
    finally:
        print("done")
    raise ValueError("speed must be positive")

Kinds (Python's names): ValueError TypeError KeyError IndexError ZeroDivisionError AttributeError NameError
RuntimeError NotImplementedError AssertionError StopIteration OSError FileNotFoundError PermissionError
TimeoutError OverflowError RecursionError, and Apsi's UnitError ShapeError.

The checker (`apsi check FILE`) reports before the run: unknown names (with "did you mean"), wrong argument
counts and names, unit and shape mismatches, types against annotations, assignments to constants. It also warns
(W codes; `# apsi: allow W103` on a line turns one off): code that never runs (W101), a typed function that can end
without a return (W102), a loop that never ends (W103), operations that always fail such as "a" + 1 (W104), results
thrown away such as s.strip() alone (W106), `x is 1` (W107), a dict key written twice (W108), x = x (W109), an
`except:` that drops every error (W111). `apsi check --json` gives errors and warnings as data.

A run's error names its kind (IndexError, KeyError, TypeError, ZeroDivisionError, AttributeError, ValueError ...,
the kind `except` catches) and shows the file, line and column, the source line with a caret, the calls that led
there, and a hint.
"""

TOPICS["modules"] = r"""
## Modules and files

    use nn                          # every public name of a module, and nn.name
    use linalg as la                # only la.name
    from linalg import eigh, solve
    import "lib/geometry.apsi" as geo
    import json                     # Python's import: an Apsi file, library, or Python's module
    import numpy as np              # with `apsi run` numpy works; `apsi build` converts what it can

Tests live next to the code and run with `apsi test`:

    test "kinetic energy":
        assert kinetic(1kg, 2[m/s]) ~= 2J
"""

TOPICS["commands"] = r"""
## Commands

    apsi run app.apsi [ARGS]        run (apsi app.apsi works too)
    apsi check FILE|FOLDER          check without running (--json for tools)
    apsi test FILE|FOLDER           the test blocks
    apsi build app.apsi -o app      one executable (--target windows|linux|macos); apsi_native build: no Python
    apsi fmt FILE                   format
    apsi lsp                        the language server for editors; apsi editors install adds it to VS Code ...
    apsi debug app.apsi             step, breakpoints, variables
    apsi convert prog.py|prog.c     Python or C into Apsi
    apsi bundle app.apsi --format deb|tar|zip|app|sh|setup|dmg       a file people install
    apsi doc NAME                   a built-in or module member; apsi guide: this text
    apsi new NAME --template app|lib|ai|game|server                   a new project
"""

ORDER = ["syntax", "types", "functions", "structs", "units", "tensors", "errors", "modules", "commands"]


def _builtins():
    from .interpreter import Interpreter
    from .repl import _signature, _docstring
    it = Interpreter()
    out = []
    for k, v in sorted(it.globals.vars.items()):
        if k.startswith("_"):
            continue
        doc = (_docstring(v) or "").strip().split("\n")[0]
        out.append({"name": k, "signature": _signature(v) or "", "doc": doc})
    mods = []
    for m in sorted(it.modules):
        d = it.modules[m]
        names = sorted(k for k in (d.keys() if hasattr(d, "keys") else []) if not k.startswith("_"))
        mods.append({"module": m, "members": names})
    return out, mods


_QUOTES = ('"' * 3, "'" * 3)


def library_modules():
    """The standard modules written in Apsi (apsi/aot/lib): name -> [(member, first line of its definition, doc)]."""
    import re
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aot", "lib")
    out = {}
    pat = re.compile(r"^(fn|def|struct|class|enum|let|var)\s+([A-Za-z]\w*)([^\n]*)", re.M)
    for dirpath, _dirs, files in os.walk(root):
        rel = os.path.relpath(dirpath, root)
        if rel.startswith("_"):
            continue
        for f in sorted(files):
            if not f.endswith(".apsi") or f.startswith("_"):
                continue
            mod = f[:-5] if rel == "." else rel.replace(os.sep, ".") + "." + f[:-5]
            try:
                text = open(os.path.join(dirpath, f), encoding="utf-8").read()
            except OSError:
                continue
            members = []
            for m in pat.finditer(text):
                kind, name, rest = m.groups()
                if name.startswith("_"):
                    continue
                head = f"{kind} {name}{rest}".rstrip()
                if kind in ("fn", "def"):
                    head = head.split(" = ")[0].split(" => ")[0].rstrip(":")
                after = text[m.end():m.end() + 600].lstrip()
                doc = ""
                for q in _QUOTES:
                    if after.startswith(q):
                        doc = after[3:].split(q)[0].strip().split("\n")[0]
                members.append((name, head[:160], doc))
            out[mod] = members
    return out


def _commands():
    from .cli import _parser
    _ap, sub = _parser()
    return [{"command": n, "help": (p.description or "") or next((a.help for a in sub._choices_actions if a.dest == n), "")}
            for n, p in sorted(sub.choices.items())]


def cmd_guide(args):
    if getattr(args, "json", False):
        from .lexer import KEYWORDS
        b, m = _builtins()
        known = {e["module"] for e in m}
        for mod, members in sorted(library_modules().items()):
            if mod not in known:
                m.append({"module": mod, "members": [n for n, _h, _d in members],
                          "definitions": [{"name": n, "head": h, "doc": d} for n, h, d in members]})
        kw = sorted(set(KEYWORDS) | set(TOPICS["syntax"].split("Keywords:")[1].split("(True")[0].split()))
        data = {"language": "Apsi", "keywords": kw, "topics": {t: TOPICS[t].strip() for t in ORDER},
                "builtins": b, "modules": m, "commands": _commands(),
                "error_kinds": ["ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
                                "AttributeError", "NameError", "RuntimeError", "NotImplementedError", "AssertionError",
                                "StopIteration", "OSError", "FileNotFoundError", "PermissionError", "TimeoutError",
                                "OverflowError", "RecursionError", "UnitError", "ShapeError"]}
        print(json.dumps(data, ensure_ascii=False, indent=1))
        return 0
    topic = getattr(args, "topic", None)
    if topic:
        if topic not in TOPICS:
            print(f"apsi guide: no topic '{topic}'; the topics: {', '.join(ORDER)}", file=sys.stderr)
            return 2
        print(TOPICS[topic].strip())
        return 0
    print("# Apsi in one text\n\nApsi is a programming language for science and AI: Python's syntax (Python code "
          "mostly runs as it is), physical units checked before the run, tensors and gradients built in, and one "
          "native executable from every program.")
    for t in ORDER:
        print(TOPICS[t].rstrip())
    if getattr(args, "full", False):
        ref = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "LANGUAGE.md")
        if os.path.isfile(ref):
            print("\n\n" + open(ref, encoding="utf-8").read())
        b, m = _builtins()
        print("\n\n## Every built-in\n")
        for e in b:
            print(f"- `{e['signature'] or e['name']}`" + (f": {e['doc']}" if e["doc"] else ""))
        print("\n## Every module and its members\n")
        known = set()
        for e in m:
            known.add(e["module"])
            print(f"- `{e['module']}`: {', '.join(e['members'])}")
        for mod, members in sorted(library_modules().items()):
            if mod not in known:
                print(f"- `{mod}` (written in Apsi): {', '.join(n for n, _h, _d in members)}")
    else:
        print("\nMore: apsi guide --full (the whole reference and every built-in), apsi guide --json (as data), "
              "apsi doc NAME (one name).")
    return 0


def register(sub):
    p = sub.add_parser("guide", help="the language in one text, for people new to it and for AI assistants "
                                     "(--full: everything, --json: as data, --topic NAME)")
    p.add_argument("--full", action="store_true", help="the essentials, the whole reference and every built-in")
    p.add_argument("--json", action="store_true", help="keywords, built-ins, modules, commands and error kinds as JSON")
    p.add_argument("--topic", help=f"one part: {', '.join(ORDER)}")
    p.set_defaults(fn=cmd_guide)
    return p
