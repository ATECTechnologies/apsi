"""Apsi native backend: the syntax tree of an Apsi program to C, linked with the C runtime (rt/apsi_rt.c) into a
machine-code executable. Nothing of Python is left in the result: the values, memory, exceptions and built-ins are
the runtime's.

Every value the program holds lives in a slot of its function's frame (locals first, then temporaries), and the
frames are chained for the collector, so collection can run at any safe point (function entry, loop back edges).
Variables captured by inner functions live in cells. Exceptions are setjmp / longjmp handlers that also undo
frames and the runtime's temporary roots."""
import copy
import os
import re

from .. import ast as A




_SLOT_RE = re.compile(r"[SKG]\[[^\[\]]*\]$")


def _slot_ref(x):
    """x is a frame slot, a constant or a global of the generated code (S[..], K[n], G[n]): it has an address"""
    return bool(_SLOT_RE.match(x))

class _BindPattern:
    """Inside the code made for `async for`: bind the loop's targets to the item just awaited."""

    def __init__(self, pattern, item, line, col):
        self.pattern, self.item, self.line, self.col = pattern, item, line, col


class NativeError(Exception):
    def __init__(self, msg, node=None):
        line = getattr(node, "line", 0) or 0
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line


_RT = os.path.join(os.path.dirname(__file__), "rt")


def _builtin_names():
    src = open(os.path.join(_RT, "apsi_rt.c"), encoding="utf-8").read()
    names = set(re.findall(r'\{"([A-Za-z_0-9]+)", b_[A-Za-z_0-9]+\}', src))
    tsrc = open(os.path.join(_RT, "apsi_tensor.c"), encoding="utf-8").read()
    names |= set(re.findall(r'\{"([A-Za-z_0-9]+)", tb_[A-Za-z_0-9]+\}', tsrc))
    lsrc = open(os.path.join(_RT, "apsi_lib.c"), encoding="utf-8").read()
    names |= set(re.findall(r'\{"(__[A-Za-z_0-9]+)", lb_[A-Za-z_0-9]+\}', lsrc))
    names |= set(re.findall(r'\{"([A-Za-z_0-9]+)", lg_[A-Za-z_0-9]+\}', lsrc))
    for glue in ("apsi_gfxglue.c", "apsi_netglue.c"):
        gsrc = open(os.path.join(_RT, glue), encoding="utf-8").read()
        names |= set(re.findall(r'\{"(__[A-Za-z_0-9]+)", lb_[A-Za-z_0-9]+\}', gsrc))
    exc = re.search(r"a_exc_names\[A_NEXC\] = \{(.*?)\};", src, re.S).group(1)
    names |= set(re.findall(r'"([A-Za-z]+)"', exc))
    return names | {"cload", "ptr_f64", "ptr_f32", "ptr_i64", "ptr_i32", "ptr_u8", "ptr_void", "void", "cstr", "u8",
                    "u16", "u32", "u64", "i8", "i16"} | {"pi", "e", "inf", "nan", "Ellipsis", "object", "Error", "IOError", "EnvironmentError", "f64", "fp64", "f32", "fp32",
                    "f16", "fp16", "bf16", "i64", "i32", "int8", "uint8", "int4"}


BUILTINS = _builtin_names()

FFI_NAMES = {"cload", "ptr_f64", "ptr_f32", "ptr_i64", "ptr_i32", "ptr_u8", "ptr_void", "void", "u8", "u16", "u32", "u64",
             "i8", "i16", "i32", "i64", "f32", "f64"}


def _is_exact_deco(d):
    return (isinstance(d, A.Call) and isinstance(d.func, A.Name) and d.func.id == "precision" and len(d.args) == 1
            and ((isinstance(d.args[0], A.Name) and d.args[0].id == "exact")
                 or (isinstance(d.args[0], A.Str) and d.args[0].value == "exact")))


def exact_rewrite(prog):
    """@precision(exact): every number written in the function is an exact fraction (as apsi run has it), so
    1 / 3 stays 1/3 and 0.1 + 0.2 is 3/10. Range bounds and indexes stay plain integers."""
    def lit(n):
        c = A.Call(A.Name("exact"), [A.Str(str(n.text or n.value).replace("_", ""))], [])
        for x in (c, c.func, c.args[0]):
            x.line, x.col = n.line, n.col
        return c

    def fix(n, keep=False):
        if isinstance(n, A.Num):
            return n if keep or n.unit is not None else lit(n)
        if isinstance(n, (A.Range, A.Index)):
            for f in n._fields:
                setattr(n, f, fix(getattr(n, f), True))
            return n
        if isinstance(n, A.FnDef):
            return n
        if isinstance(n, A.AST):
            for f in n._fields:
                setattr(n, f, fix(getattr(n, f), keep))
        elif isinstance(n, list):
            return [fix(x, keep) for x in n]
        elif type(n) is tuple:                       # not a Dim (a unit's dimension is a tuple of its own kind)
            return tuple(fix(x, keep) for x in n)
        return n

    def find(n):
        if isinstance(n, A.FnDef) and any(_is_exact_deco(d) for d in n.decorators or []):
            body = n.body
            if isinstance(body, list):
                n.body = [fix(x) for x in body]
            else:
                n.body = fix(body)
        if isinstance(n, A.AST):
            for f in n._fields:
                find(getattr(n, f))
        elif isinstance(n, list):
            for x in n:
                find(x)
    find(prog)
    return prog


def ffi_rewrite(prog):
    """`use ffi`: ffi.cload / ffi.f64 / ... are the built-in cload and C type names (cload("x.c") is compiled in)."""
    aliases = set()

    def find(n):
        if isinstance(n, A.Use) and n.path == "ffi" and not n.py and n.names is None:
            aliases.add(n.alias or "ffi")
        if isinstance(n, A.AST):
            for f in n._fields:
                find(getattr(n, f))
        elif isinstance(n, list):
            for x in n:
                find(x)
    find(prog)
    if not aliases:
        return prog

    def fix(n):
        if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id in aliases and n.name in FFI_NAMES:
            r = A.Name(n.name)
            r.line, r.col = n.line, n.col
            return r
        if isinstance(n, A.AST):
            for f in n._fields:
                setattr(n, f, fix(getattr(n, f)))
        elif isinstance(n, list):
            return [fix(x) for x in n]
        elif type(n) is tuple:                       # not a Dim (a unit's dimension is a tuple of its own kind)
            return tuple(fix(x) for x in n)
        return n
    return fix(prog)
PRELUDE = os.path.join(os.path.dirname(__file__), "prelude.apsi")


def _prelude_names():
    from ..parser import parse, static_public
    with open(PRELUDE, encoding="utf-8") as fh:
        return (set(static_public(parse(fh.read()))) | {"__destructure"}) - BUILTINS   # + what the parser calls


_PRELUDE_NAMES = None


def _dotted(prog):
    """names written as `name.attr` in a program: `use log` binds the module log (callable as log()) only where the
    program writes log.something, so log(x) stays the plain builtin elsewhere"""
    from .hoist import _walk
    return {n.obj.id for n in _walk(prog) if type(n).__name__ == "Attr" and type(n.obj).__name__ == "Name"}


def prelude_names():
    global _PRELUDE_NAMES
    if _PRELUDE_NAMES is None:
        _PRELUDE_NAMES = _prelude_names()
    return _PRELUDE_NAMES

def _same(*names):
    return {n: n for n in names}


# the standard modules the native runtime has: module member -> built-in function
NATIVE_MODULES = {
    "math": _same("abs", "acos", "asin", "atan", "atan2", "cbrt", "ceil", "comb", "cos", "cosh", "e", "erf", "erfc",
                  "exp", "factorial", "floor", "gamma", "inf", "lgamma", "log", "log10", "log2", "nan", "pi",
                  "round", "sin", "sinh", "sqrt", "tan", "tanh", "tau", "beta", "hypot", "expm1", "log1p"),
    "random": _same("seed", "rand", "randint", "randn", "permutation"),
    "io": _same("exists", "read_text", "write_text", "read_bytes", "write_bytes", "save_npy", "load_npy", "json_parse", "json_str", "load_json", "save_json"),
    "sys": _same("cpu_threads", "gpu_available", "gpu_info", "to_gpu", "to_cpu"),
    "collections": _same("first", "last", "fold", "scan", "partition", "flat_map", "take_while", "drop_while",
                         "max_by", "min_by", "sum_by", "frequencies", "distinct_by", "interleave", "zip_longest",
                         "compose", "partial"),
}

# names apsi run has without a `use` (the interpreter puts the precision module's names in the globals)
AUTO_LIB = {n: "precision" for n in ("quantize", "dequantize", "round_to", "qmatmul", "quant_error", "format_info",
                                      "fp8_e4m3", "fp8_e5m2", "fp6_e3m2", "fp6_e2m3", "fp4_e2m1", "fp8", "bf8", "e4m3", "e5m2", "fp6", "fp4")}
AUTO_LIB.update({"http_get": "net", "http_post_json": "net"})
AUTO_LIB.update({n: "uncertain" for n in ("plusminus", "measure", "nominal", "sigma", "relative_uncertainty", "Uncertain")})

# Python modules a native program gets as Apsi library modules (`import asyncio`, pyimport("asyncio"))
PY_NATIVE = {"asyncio": "asyncio", "math": "_py/math", "collections": "_py/collections", "functools": "_py/functools",
             "itertools": "_py/itertools", "typing": "_py/typing", "dataclasses": "_py/dataclasses", "copy": "_py/copy",
             "sys": "_py/sys", "random": "_py/random", "heapq": "_py/heapq", "bisect": "_py/bisect", "string": "_py/string",
             "operator": "_py/operator", "json": "_py/json", "time": "_py/time", "abc": "_py/abc",
             "statistics": "_py/statistics", "os": "_py/os", "os.path": "_py/os", "re": "_py/re", "struct": "_py/struct",
             "types": "_py/types", "contextlib": "_py/contextlib",
             "hashlib": "_py/hashlib", "subprocess": "_py/subprocess", "shutil": "_py/shutil", "glob": "_py/glob",
             "fnmatch": "_py/fnmatch", "platform": "_py/platform", "shlex": "_py/shlex", "tempfile": "_py/tempfile",
             "uuid": "_py/uuid", "argparse": "_py/argparse", "pathlib": "_py/pathlib", "_bridge": "_py/_bridge", "signal": "_py/signal", "zlib": "_py/zlib", "gzip": "_py/gzip", "atexit": "_py/atexit", "io": "_py/io", "base64": "_py/base64", "textwrap": "_py/textwrap", "csv": "_py/csv", "urllib": "_py/urllib", "urllib.parse": "_py/urllib_parse"}

# C types in cload(...).fn(name, [types], result): C spelling, AV -> C, C -> AV
FFI = {
    "f64": ("double", "a_c_f64({})", "a_float({})"), "f32": ("float", "(float)a_c_f64({})", "a_float({})"),
    "i64": ("int64_t", "a_c_i64({})", "a_int({})"), "i32": ("int32_t", "(int32_t)a_c_i64({})", "a_int({})"),
    "i16": ("int16_t", "(int16_t)a_c_i64({})", "a_int({})"), "i8": ("int8_t", "(int8_t)a_c_i64({})", "a_int({})"),
    "u64": ("uint64_t", "(uint64_t)a_c_i64({})", "a_int((int64_t){})"), "u32": ("uint32_t", "(uint32_t)a_c_i64({})", "a_int({})"),
    "u16": ("uint16_t", "(uint16_t)a_c_i64({})", "a_int({})"), "u8": ("uint8_t", "(uint8_t)a_c_i64({})", "a_int({})"),
    "cstr": ("const char *", "a_c_str({})", "a_str({0} ? {0} : \"\")"), "str": ("const char *", "a_c_str({})", "a_str({0} ? {0} : \"\")"),
    "ptr_f64": ("double *", "(double *)a_tensor_ptr({}, 0, \"ptr_f64\")", None),
    "ptr_f32": ("float *", "(float *)a_tensor_ptr({}, 1, \"ptr_f32\")", None),
    "ptr_i64": ("int64_t *", "(int64_t *)a_tensor_ptr({}, 2, \"ptr_i64\")", None),
    "ptr_i32": ("int32_t *", "(int32_t *)a_tensor_ptr({}, 3, \"ptr_i32\")", None),
    "ptr_u8": ("uint8_t *", "(uint8_t *)a_tensor_ptr({}, 4, \"ptr_u8\")", None),
    "ptr_void": ("void *", "a_tensor_ptr({}, 4, \"ptr_void\")", None),
    "void": ("void", None, None),
}

BINOPS = {"+": "OP_ADD", "-": "OP_SUB", "*": "OP_MUL", "/": "OP_DIV", "//": "OP_FLOORDIV", "%": "OP_MOD",
          "**": "OP_POW", "@": "OP_MATMUL", "&": "OP_AND", "|": "OP_OR", "^": "OP_XOR", "<<": "OP_SHL",
          ">>": "OP_SHR"}
CMPOPS = {"==": "OP_EQ", "!=": "OP_NE", "<": "OP_LT", "<=": "OP_LE", ">": "OP_GT", ">=": "OP_GE", "in": "OP_IN",
          "not in": "OP_NOTIN", "is": "OP_IS", "is not": "OP_ISNOT"}
FAST_CMP = {"<": "a_lt", "<=": "a_le", ">": "a_gt", ">=": "a_ge", "==": "a_eqf"}
# `S[3] = S[T+2];`: a slot copied to a slot. Copied whole, the 16-byte load right after the value was written as a
# tag byte and an 8-byte payload cannot take the data from the store buffer and waits for it (7x slower loops)
_SLOT_COPY = re.compile(r"^((?:S|G)\[[A-Za-z0-9_+ ]+\]) = ((?:S|G)\[[A-Za-z0-9_+ ]+\]);$")
FAST_BIN = {"+": "a_add", "-": "a_sub", "*": "a_mul", "%": "a_mod", "//": "a_floordiv"}


def cstr(s):
    b = s.encode("utf-8")
    out = []
    for ch in b:
        c = chr(ch)
        if c in '"\\':
            out.append("\\" + c)
        elif 32 <= ch < 127 and c != "?":
            out.append(c)
        else:
            out.append(f"\\{ch:03o}")
    return '"' + "".join(out) + '"'


# ======================================================================= scopes
class Scope:
    """One function (or the module): which names it binds, which it reads, and how each name is reached."""

    def __init__(self, node, parent, kind):
        self.node, self.parent, self.kind = node, parent, kind      # kind: module | fn | class
        self.bound = []          # names bound here, in first-binding order
        self.used = set()
        self.globals_ = set()    # `global x`
        self.nonlocals = set()
        self.children = []
        self.cells = set()       # bound names an inner function captures
        self.free = []           # names this function reads from an enclosing function (its cells, in order)
        self.loop_names = []     # while walking: the immutable names declared by the loops around (a stack of sets)
        self.snap = set()        # a lambda's names captured by value (per-iteration closures)
        self.is_coro = False     # an async fn
        self.is_gen = False      # a generator function (it yields)
        self.plain = []          # names given a value by `x = ...` (no let / var): local, or an outer variable's

    def bind(self, name):
        if name not in self.bound:
            self.bound.append(name)

    def fn_scope(self):
        s = self
        while s.kind == "class":
            s = s.parent
        return s


_EV = [0]


def lower_evolve(body):
    """`evolve a, b over t in r step h using m ...:` becomes a derivative function and a call of evolve_run."""
    out = []
    for st in body:
        for f in ("body", "else_body", "final_body"):
            if isinstance(getattr(st, f, None), list):
                setattr(st, f, lower_evolve(getattr(st, f)))
        if isinstance(st, A.If):
            st.branches = [(c, lower_evolve(b)) for c, b in st.branches]
        if isinstance(st, A.Try):
            st.handlers = [(k, n, lower_evolve(b)) for k, n, b in st.handlers]
        if isinstance(st, A.Match):
            st.cases = [(p, g, lower_evolve(b)) for p, g, b in st.cases]
        if isinstance(st, A.ClassDef):
            st.body = lower_evolve(st.body)
        if not isinstance(st, A.Evolve):
            out.append(st)
            continue
        _EV[0] += 1
        n = _EV[0]
        line = getattr(st, "line", 0)
        dname = f"evolve_deriv_{n}"
        names = list(st.states)
        dvars = {s_: f"d_{s_}_{n}" for s_ in names}
        fbody = []
        for x in lower_evolve(st.body):
            if isinstance(x, A.Deriv):
                a = A.Let([dvars[x.name]], None, x.expr, True)
                a.line = getattr(x, "line", line)
                fbody.append(a)
            else:
                fbody.append(x)
        for s_ in names:
            if not any(isinstance(x, A.Deriv) and x.name == s_ for x in st.body):
                raise NativeError(f"evolve: no derivative for {s_} (add a line {s_}' = ...)", st)
        fbody.append(A.Return(A.ListLit([A.Name(dvars[s_]) for s_ in names])))
        fn = A.FnDef(dname, None, [A.Param(st.tvar, None, None, None)] + [A.Param(s_, None, None, None) for s_ in names],
                     None, fbody, False, [], False)
        fn.line = line
        out.append(fn)
        if isinstance(st.range, A.Range):
            t0, t1 = st.range.start, st.range.end
        else:
            t0, t1 = A.Attr(st.range, "start"), A.Attr(st.range, "end")
        call = A.Call(A.Name("evolve_run"), [
            A.ListLit([A.Str(s_) for s_ in names]), A.ListLit([A.Name(s_) for s_ in names]), t0, t1, st.step,
            A.Str(st.method), st.every if st.every is not None else A.Num(1, "1", None), A.Bool(bool(st.into)),
            A.Name(dname)], [("tol", st.tol)] if st.tol is not None else [])
        res = f"evolve_result_{n}"
        let = A.Let([res], None, call, False)
        let.line = line
        out.append(let)
        for k, s_ in enumerate(names):
            a = A.Assign(A.Name(s_), A.Index(A.Index(A.Name(res), A.Num(0, "0", None)), A.Num(k, str(k), None)), [])
            a.line = line
            out.append(a)
        if st.into:
            a = A.Let([st.into], None, A.Index(A.Name(res), A.Num(1, "1", None)), False)
            a.line = line
            out.append(a)
    return out


def _mangle_private(body, cls):
    """Python's private names: inside class C, obj.__x is obj._C__x (`use pycompat`)."""
    def walk(n, cls):
        if isinstance(n, A.ClassDef):
            own = n.name.lstrip("_") or n.name

            def private(name):
                return isinstance(name, str) and name.startswith("__") and not name.endswith("__")
            for x in n.body:                            # the definitions too: def __new(...) is _C__new
                if isinstance(x, A.FnDef) and private(x.name):
                    x.name = f"_{own}{x.name}"
                elif isinstance(x, A.Let):
                    x.targets = [f"_{own}{t}" if private(t) else t for t in x.targets]
                elif isinstance(x, A.FieldDef) and private(x.name):
                    x.name = f"_{own}{x.name}"
                walk(x, own)
            for x in (n.bases or []) + (n.decorators or []):
                walk(x, cls)
            return
        if isinstance(n, A.Attr) and cls and n.name.startswith("__") and not n.name.endswith("__"):
            n.name = f"_{cls}{n.name}"
        if isinstance(n, A.AST):
            for f in n._fields:
                v = getattr(n, f)
                if isinstance(v, (list, tuple)):
                    for x in v:
                        walk(x, cls)
                else:
                    walk(v, cls)
        elif isinstance(n, (list, tuple)):
            for x in n:
                walk(x, cls)
    for st in body:
        walk(st, cls)


def _local_class_super(body):
    """In a class made inside a function, super() becomes super(C, first_param): the method then reads C through
    a closure (C is a local of the function, not a global). Classes at module level keep super() as it is."""
    def fix(e, cls, me):
        if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.id == "super" and not e.args and not e.kwargs:
            e.args = [A.Name(cls, line=e.line, col=e.col), A.Name(me, line=e.line, col=e.col)]
        if isinstance(e, (A.FnDef, A.ClassDef, A.Lambda)):
            return                                       # (their own super() is theirs)
        if isinstance(e, A.AST):
            for f in e._fields:
                fix(getattr(e, f), cls, me)
        elif isinstance(e, (list, tuple)):
            for x in e:
                fix(x, cls, me)

    def walk(n, in_fn):
        if isinstance(n, A.ClassDef):
            for x in n.body:
                if in_fn and isinstance(x, A.FnDef) and x.params and not x.is_expr:
                    for st in x.body:
                        fix(st, n.name, x.params[0].name)
                elif in_fn and isinstance(x, A.FnDef) and x.params:
                    fix(x.body, n.name, x.params[0].name)
                walk(x, in_fn)
            return
        if isinstance(n, A.FnDef):
            for x in (n.body if isinstance(n.body, list) else [n.body]):
                walk(x, True)
            return
        if isinstance(n, A.AST):
            for f in n._fields:
                walk(getattr(n, f), in_fn)
        elif isinstance(n, (list, tuple)):
            for x in n:
                walk(x, in_fn)
    walk(body, False)


class Analyzer:
    """Walks the tree once: finds each function's bound and used names, renames comprehension variables apart,
    then works out cells and free variables."""

    def __init__(self, use_names=None):
        self.scopes = {}
        self.comp_n = 0
        self.use_names = use_names or (lambda s: [])
        self.maybe_unbound = set()     # names deleted, or declared without a value under `use pycompat`: loads check
        self.pyc = False

    def run(self, prog):
        prog.body = lower_evolve(prog.body)

        def lower_fns(body):
            for st in body:
                if isinstance(st, A.FnDef) and not st.is_expr:
                    st.body = lower_evolve(st.body)
                    lower_fns(st.body)
        lower_fns(prog.body)
        mod = Scope(prog, None, "module")
        self.scopes[id(prog)] = mod
        from ..checker import is_python_mode
        self.pyc = is_python_mode(prog)          # `use pycompat`: Python's late-binding closures, no per-iteration copy
        if self.pyc:
            _mangle_private(prog.body, None)
        _local_class_super(prog.body)
        self.block(prog.body, mod)
        self.resolve_plain(mod)
        self.resolve(mod)
        return mod

    def resolve_plain(self, sc):
        """`x = v` in a function, with no let / var of x there, sets the variable x of the nearest enclosing
        function that declares it, else the module's x when the module has one, else makes a local (as apsi run)."""
        if sc.kind == "fn":
            for name in sc.plain:
                if name in sc.bound or name in sc.globals_ or name in sc.nonlocals:
                    continue
                p = sc.parent.fn_scope() if sc.parent else None
                where = None
                while p is not None:
                    if p.kind == "module":
                        if name in p.bound:
                            where = "global"
                        break
                    if name in p.bound or name in p.nonlocals:
                        where = "nonlocal"
                        break
                    p = p.parent.fn_scope() if p.parent else None
                if where == "nonlocal":
                    sc.nonlocals.add(name)
                elif where == "global":
                    sc.globals_.add(name)
                else:
                    sc.bind(name)
        for c in sc.children:
            self.resolve_plain(c)

    # ---- binding
    def bind_pattern(self, p, sc):
        if isinstance(p, str):
            sc.bind(p)
        elif isinstance(p, tuple) and len(p) == 2 and p[0] == "*":
            sc.bind(p[1])
        elif isinstance(p, list):
            for x in p:
                self.bind_pattern(x, sc)

    def bind_target(self, t, sc, plain=False):
        if isinstance(t, A.Name):
            if plain and sc.kind == "fn":
                if t.id not in sc.plain:
                    sc.plain.append(t.id)
            else:
                sc.bind(t.id)
        elif isinstance(t, (A.TupleLit, A.ListLit)):
            for x in t.items:
                self.bind_target(x, sc, plain)
        elif isinstance(t, A.Spread):
            self.bind_target(t.value, sc, plain)
        else:
            self.expr(t, sc)

    def block(self, body, sc):
        for s in body:
            self.stmt(s, sc)

    def stmt(self, s, sc):
        k = type(s).__name__
        if k == "Let":
            if s.value is not None:
                self.expr(s.value, sc)
            elif self.pyc:
                self.maybe_unbound |= {t for t in s.targets if isinstance(t, str)}
            for t in s.targets:
                self.bind_pattern(t, sc)
                if not s.mutable and sc.loop_names:
                    self.loop_declare(t, sc)
        elif k == "Declare":
            for n in s.names:
                sc.bind(n)
        elif k == "Assign":
            self.expr(s.value, sc)
            for t in [s.target] + list(s.more or []):
                self.bind_target(t, sc, plain=True)
        elif k == "AugAssign":
            self.expr(s.value, sc)
            if isinstance(s.target, A.Name):
                sc.used.add(s.target.id)
                self.bind_target(s.target, sc, plain=True)
            else:
                self.expr(s.target, sc)
        elif k == "ExprStmt":
            self.expr(s.expr, sc)
        elif k in ("FnDef",):
            for d in s.decorators or []:
                self.expr(d, sc)
            sc.bind(s.name)
            self.function(s, s.params, s.body if not s.is_expr else None, s.body if s.is_expr else None, sc)
        elif k in ("StructDef", "ClassDef"):
            sc.bind(s.name)
            for b in getattr(s, "bases", None) or []:
                self.expr(b, sc)
            for d in getattr(s, "decorators", None) or []:
                self.expr(d, sc)
            cs = Scope(s, sc, "class")
            self.scopes[id(s)] = cs
            if k == "StructDef":
                for f in s.fields:
                    if f.default is not None:
                        self.expr(f.default, sc)
                for m in s.methods:
                    self.function(m, m.params, m.body if not m.is_expr else None, m.body if m.is_expr else None, sc)
            else:
                for item in s.body:
                    if isinstance(item, A.FnDef):
                        for d in item.decorators or []:
                            self.expr(d, sc)
                        self.function(item, item.params, item.body if not item.is_expr else None,
                                      item.body if item.is_expr else None, sc)
                    elif isinstance(item, A.FieldDef):
                        if item.value is not None:
                            self.expr(item.value, sc)
                    elif isinstance(item, A.Let):
                        if item.value is not None:
                            self.expr(item.value, sc)
                    elif isinstance(item, A.Assign):
                        self.expr(item.value, sc)
                    elif isinstance(item, (A.Pass, A.ExprStmt)):
                        pass
                    else:
                        raise NativeError(f"a {type(item).__name__} in a class body is not supported natively", item)
        elif k == "If":
            for c, b in s.branches:
                self.expr(c, sc)
                self.block(b, sc)
            self.block(s.else_body or [], sc)
        elif k == "While":
            self.expr(s.cond, sc)
            sc.loop_names.append(set())
            self.block(s.body, sc)
            sc.loop_names.pop()
            self.block(s.else_body or [], sc)
        elif k == "For":
            self.expr(s.iter, sc)
            sc.loop_names.append(set())
            for t in s.targets:
                self.bind_pattern(t, sc)
                self.loop_declare(t, sc)
            self.block(s.body, sc)
            sc.loop_names.pop()
            self.block(s.else_body or [], sc)
        elif k == "Return":
            if s.value is not None:
                self.expr(s.value, sc)
        elif k in ("Break", "Continue", "Pass", "Test"):
            pass
        elif k == "Try":
            self.block(s.body, sc)
            for kinds, name, body in s.handlers:
                if kinds is not None:
                    for x in (kinds if isinstance(kinds, list) else [kinds]):
                        if isinstance(x, str):
                            sc.used.add(x)
                        else:
                            self.expr(x, sc)
                if name:
                    sc.bind(name)
                self.block(body, sc)
            self.block(s.else_body or [], sc)
            self.block(s.final_body or [], sc)
        elif k == "Raise":
            if s.value is not None:
                self.expr(s.value, sc)
        elif k == "Yield":
            sc.fn_scope().is_gen = True
            if s.value is not None:
                self.expr(s.value, sc)
        elif k == "Assert":
            self.expr(s.cond, sc)
            if s.msg is not None:
                self.expr(s.msg, sc)
        elif k == "Global":
            (sc.nonlocals if s.nonlocal_ else sc.globals_).update(s.names)
        elif k == "Del":
            for t in s.targets:
                self.expr(t, sc)
                if isinstance(t, A.Name):
                    self.maybe_unbound.add(t.id)
        elif k == "With":
            for e, t in s.items:
                self.expr(e, sc)
                if t is not None:
                    self.bind_pattern(t, sc) if not isinstance(t, A.AST) else self.bind_target(t, sc)
            self.block(s.body, sc)
        elif k == "Use":
            for n in self.use_names(s):
                sc.bind(n)
        elif k == "Import":
            for n in self.use_names(s):                   # (the generator answers for `import "file"` too)
                sc.bind(n)
        elif k == "Match":
            self.expr(s.subject, sc)
            for pat, guard, body in s.cases:
                self.pattern(pat, sc)
                if guard is not None:
                    self.expr(guard, sc)
                self.block(body, sc)
        else:
            raise NativeError(f"'{k}' is not supported by the native backend yet", s)

    def pattern(self, p, sc):
        k = p[0]
        if k == "capture":
            sc.bind(p[1])
        elif k == "star" and p[1]:
            sc.bind(p[1])
        elif k == "as":
            self.pattern(p[1], sc)
            sc.bind(p[2])
        elif k in ("or", "seq"):
            for x in p[1]:
                self.pattern(x, sc)
        elif k == "map":
            for key, v in p[1]:
                if isinstance(key, A.AST):
                    self.expr(key, sc)
                self.pattern(v, sc)
            if p[2]:
                sc.bind(p[2])
        elif k == "class":
            sc.used.add(p[1].split(".")[0])
            for x in p[2]:
                self.pattern(x, sc)
            for _, x in p[3]:
                self.pattern(x, sc)
        elif k == "value":
            sc.used.add(p[1].split(".")[0])
        elif k == "lit":
            if isinstance(p[1], A.AST):
                self.expr(p[1], sc)

    def loop_declare(self, p, sc):
        if isinstance(p, str):
            sc.loop_names[-1].add(p)
        elif isinstance(p, tuple) and len(p) == 2 and p[0] == "*":
            sc.loop_names[-1].add(p[1])
        elif isinstance(p, list):
            for x in p:
                self.loop_declare(x, sc)

    def function(self, node, params, body, expr_body, sc):
        fs = Scope(node, sc, "fn")
        if getattr(node, "is_async", False):
            fs.is_gen = True               # a coroutine: a generator the event loop drives
            fs.is_coro = True
        self.scopes[id(node)] = fs
        sc.fn_scope().children.append(fs) if sc.kind != "class" else sc.parent.fn_scope().children.append(fs)
        for p in params:
            if p.default is not None:
                self.expr(p.default, sc)
            fs.bind(p.name)
        for sp in shape_syms(node):
            fs.bind(sp)
        if body is not None:
            self.block(body, fs)
        else:
            self.expr(expr_body, fs)
        return fs

    # ---- expressions
    def comp(self, e, sc):
        """Rename the comprehension's variables apart: they are the enclosing function's slots afterwards."""
        clauses = [(e.targets, e.iter, e.cond)] + list(e.more or [])
        ren = {}
        sc.fn_scope().loop_names.append(set())
        try:
            self._comp(e, sc, clauses, ren)
        finally:
            sc.fn_scope().loop_names.pop()

    def _comp(self, e, sc, clauses, ren):
        for i, (targets, it, cond) in enumerate(clauses):
            self.expr(it, sc) if not ren else self.expr(self.rename(it, ren), sc)
            new_t = [self.rename_pat(t, ren) for t in targets]
            for t in new_t:
                self.bind_pattern(t, sc)
                self.loop_declare(t, sc.fn_scope())
            clauses[i] = (new_t, self.rename(it, ren) if i else it, cond)
            clauses[i] = (new_t, clauses[i][1], self.rename(cond, ren) if cond is not None else None)
        e.targets, e.iter, e.cond = clauses[0]
        e.more = clauses[1:]
        for cl in e.more:
            if cl[2] is not None:
                self.expr(cl[2], sc)
        if e.cond is not None:
            self.expr(e.cond, sc)
        for f in ("elem", "key", "value"):
            if hasattr(e, f) and getattr(e, f) is not None:
                setattr(e, f, self.rename(getattr(e, f), ren))
                self.expr(getattr(e, f), sc)

    def rename_pat(self, p, ren):
        if isinstance(p, str):
            self.comp_n += 1
            ren[p] = f"{p}${self.comp_n}"
            return ren[p]
        if isinstance(p, tuple) and len(p) == 2 and p[0] == "*":
            return ("*", self.rename_pat(p[1], ren))
        if isinstance(p, A.AST):                   # for b.v in ...: an attribute or an item is the target
            return self.rename(p, ren)
        return [self.rename_pat(x, ren) for x in p]

    def rename(self, e, ren):
        """A copy-free rename: Name nodes inside are rewritten in place (lambdas keep their own parameters)."""
        if not ren or e is None:
            return e
        if isinstance(e, A.Name):
            if e.id in ren:
                e.id = ren[e.id]
            return e
        if isinstance(e, (A.ListComp, A.SetComp, A.GenExp, A.DictComp)):
            # a comprehension inside: its own variables shadow the names being renamed (after the first iterable)
            cur = dict(ren)
            for targets, it, cond in [(e.targets, e.iter, e.cond)] + list(e.more or []):
                self.rename(it, cur)
                for t in targets:
                    if isinstance(t, A.AST):
                        self.rename(t, cur)
                    for nm in _pat_names(t):
                        cur.pop(nm, None)
                self.rename(cond, cur)
            for f in ("elem", "key", "value"):
                self.rename(getattr(e, f, None), cur)
            return e
        if isinstance(e, A.Lambda):
            for p in e.params:                     # defaults are evaluated outside: the comprehension's names
                if p.default is not None:
                    self.rename(p.default, ren)
            inner = {k: v for k, v in ren.items() if k not in {p.name for p in e.params}}
            self.rename(e.body, inner)
            return e
        if isinstance(e, A.AST):
            for f in e._fields:
                v = getattr(e, f)
                if isinstance(v, A.AST):
                    self.rename(v, ren)
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, A.AST):
                            self.rename(x, ren)
                        elif isinstance(x, tuple):
                            for y in x:
                                if isinstance(y, A.AST):
                                    self.rename(y, ren)
        return e

    def expr(self, e, sc):
        if e is None:
            return
        k = type(e).__name__
        if k == "Name":
            sc.used.add(e.id)
        elif k in ("ListComp", "DictComp", "SetComp", "GenExp"):
            self.comp(e, sc)
        elif k == "Lambda":
            fs = self.function(e, e.params, None, e.body, sc)
            if not getattr(self, "pyc", False):
                for names in sc.fn_scope().loop_names:
                    fs.snap |= names
        elif k == "NamedExpr":
            sc.bind(e.name)
            self.expr(e.value, sc)
        elif k == "YieldExpr":
            sc.fn_scope().is_gen = True
            if e.value is not None:
                self.expr(e.value, sc)
        elif k == "Await":
            fs = sc.fn_scope()
            if fs.kind != "fn" or not getattr(fs, "is_coro", False):
                raise NativeError("'await' outside an async fn", e)
            self.expr(e.value, sc)
        elif k == "FStr":
            for p in e.parts:
                if isinstance(p, tuple):
                    self.expr(p[0], sc)
                    if isinstance(p[1], A.AST):
                        self.expr(p[1], sc)
        elif k == "Call":
            self.expr(e.func, sc)
            for a in e.args:
                self.expr(a, sc)
            for _, v in e.kwargs:
                self.expr(v, sc)
        elif k == "DictLit":
            for kk, v in e.pairs:
                self.expr(kk, sc)
                self.expr(v, sc)
        elif isinstance(e, A.AST):
            for f in e._fields:
                v = getattr(e, f)
                if isinstance(v, A.AST):
                    self.expr(v, sc)
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, A.AST):
                            self.expr(x, sc)

    # ---- cells and free variables
    def resolve(self, mod):
        def visit(fs):
            for c in fs.children:
                visit(c)
            # names read by inner functions and not bound by them are free there; walk up to the binder
            if fs.kind == "fn":
                for name in sorted(self.reads(fs)):
                    if name in fs.snap and name not in fs.bound:
                        if name not in fs.free:
                            fs.free.append(name)          # its value now, in a cell of its own
                        continue
                    self.capture(fs, name)

        visit(mod)

    def reads(self, fs):
        own = set(fs.bound) - fs.globals_ - fs.nonlocals
        r = (fs.used - own) | fs.nonlocals
        for c in fs.children:
            r |= set(c.free) - own
        return r - fs.globals_

    def capture(self, fs, name):
        p = fs.parent.fn_scope() if fs.parent else None
        while p is not None and p.kind != "module":
            if name in p.bound and name not in p.globals_ and name not in p.nonlocals:
                p.cells.add(name)
                if name not in fs.free:
                    fs.free.append(name)
                return
            p = p.parent.fn_scope() if p.parent else None
        # a global or a built-in: nothing to capture


# ======================================================================= code generation
class Fn:
    def __init__(self, cname, scope, name):
        self.cname, self.scope, self.name = cname, scope, name
        self.lines = []
        self.ind = 1
        self.slots = {}          # local name -> slot
        self.nlocal = 1          # slot 0: the function object itself
        self.t = 0               # temporaries in use (above the locals)
        self.tmax = 0
        self.loops = []          # [(break_label_flag, depth_of_try_stack)]
        self.trys = []           # active try contexts: (handler var, finally body or None, kind)
        self.uid = 0

    def local(self, name):
        if name not in self.slots:
            self.slots[name] = self.nlocal
            self.nlocal += 1
        return self.slots[name]


class CGen:
    py_needed = ()                        # pyimport of a Python module: the program needs the Python host

    def __init__(self, filename="<program>", source=""):
        self.filename = filename
        self.import_chain = []   # files of `import "file"` being compiled, innermost last
        self.cyclic = set()      # files imported again while they were still being compiled (an import cycle)
        self.uses_mo = False     # an `import "file" as m`: the program keeps module objects (MO)
        self.py_mods = {}        # name -> (module, its names) of `let name = pyimport("m")` with a native stand-in
        self.source = source
        self.fns = []
        self.consts = {}         # (kind, value) -> index in K
        self.const_init = []
        self.globals = {}        # module name -> index in G
        self.fn = None
        self.fn_n = 0
        self.mod_scope = None
        self.analyzer = None
        self.mod_id = 0              # which file's globals: 0 the program, 1.. its modules
        self.mod_info = {}           # module id -> (file, source or None, part of Apsi's own library)
        self.base_dir = os.path.dirname(os.path.abspath(filename)) if filename else "."
        self.local_mods = {}         # path -> (id, init function, public names)
        self.dotted_names = set()          # names written as name.attr in the file being compiled (_dotted)
        self.compiling = set()       # module files being compiled now
        self.c_sources = []          # C / C++ files cload() builds into the program
        self.thunks = []             # C code: one caller per C function signature
        self.llvm_natives = {}       # id(FnDef) -> @native machine code (aot/llvm_native.py)
        self.gpu_kernels = {}        # id(FnDef) -> @gpu PTX variants (aot/gpu_kernels.py)
        self.native_loops = {}       # id(For) -> parallel for of ordinary code as machine code (aot/native_loops.py)
        self.native_support = False
        self.gemm_done = set()       # loop nests already given their matrix-product fast path
        self.n_mods = 0

    # ---- output helpers
    def emit(self, s):
        m = _SLOT_COPY.match(s)
        if m:                     # a value moved between slots: field by field (see A_CP in apsi_rt.h)
            s = f"A_CP({m.group(1)}, {m.group(2)});"
        self.fn.lines.append("    " * self.fn.ind + s)

    def tmp(self):
        f = self.fn
        k = f.t
        f.t += 1
        f.tmax = max(f.tmax, f.t)
        return f"S[T+{k}]"

    def label(self, p="L"):
        self.fn.uid += 1
        return f"{p}{self.fn.uid}"

    def k_str(self, s):
        key = ("s", s)
        if key not in self.consts:
            self.consts[key] = len(self.consts)
            self.const_init.append(f"K[{self.consts[key]}] = a_strn({cstr(s)}, {len(s.encode('utf-8'))});")
        return f"K[{self.consts[key]}]"

    def k_builtin(self, name):
        key = ("b", name)
        if key not in self.consts:
            self.consts[key] = len(self.consts)
            self.const_init.append(f"K[{self.consts[key]}] = a_global_builtin({cstr(name)});")
        return f"K[{self.consts[key]}]"

    def gslot(self, name, mod=None):
        key = (self.mod_id if mod is None else mod, name)
        if key not in self.globals:
            self.globals[key] = len(self.globals)
        return self.globals[key]

    def py_need(self, name, at=None):
        """pyimport / import of a Python module that has a native stand-in: the same permission apsi run asks for
        (none for modules that only compute; --allow-python, or --allow-python=all for os, sys …)."""
        from ..interop import PURE_MODULES
        from ..guard import ESCAPE_MODULES, SAFE_SUBMODULES
        name = str(name)
        if name in PURE_MODULES or name == "asyncio":
            return
        root = name.split(".")[0]
        flag = "--allow-python=all" if (root in ESCAPE_MODULES or root.startswith("_")) and \
            name not in SAFE_SUBMODULES else "--allow-python"
        call = f"a_py_need({cstr('pyimport(' + chr(34) + name + chr(34) + ')')}, {int(flag.endswith('=all'))});"
        stmt = getattr(self, "stmt_pos", None)
        if at is not None and getattr(at, "line", 0) and stmt is not None:
            ln, cl = A.err_pos(at)
            pos = (ln << 12) | min(cl or 0, 4095)
            if pos != stmt:
                call = f"fr.pos = {pos}; {call} fr.pos = {stmt};"     # at the call, as apsi run points
        self.emit(call)

    # ---- modules
    def resolve_use(self, s):
        """('native', module, {name: builtin}) | ('local', path)"""
        from ..apsil import local_module
        lib = os.path.join(os.path.dirname(__file__), "lib", s.path.replace(".", os.sep) + ".apsi")
        if s.py and s.path in PY_NATIVE:
            lib = os.path.join(os.path.dirname(__file__), "lib", PY_NATIVE[s.path].replace("/", os.sep) + ".apsi")
        if s.py and s.path in PY_NATIVE and os.path.isfile(lib):
            return ("local", os.path.abspath(lib))          # pyimport("types") is Python's, never a types.apsi nearby
        if os.path.isfile(lib) and not s.py and local_module(s.path, self.base_dir) is None:
            return ("local", os.path.abspath(lib))
        if s.path in NATIVE_MODULES and not s.py:
            return ("native", s.path, NATIVE_MODULES[s.path])
        local = local_module(s.path, self.base_dir)
        if local is not None:
            return ("local", local)
        if s.path in NATIVE_MODULES:
            return ("native", s.path, NATIVE_MODULES[s.path])
        libs = sorted(f[:-5] for f in os.listdir(os.path.join(os.path.dirname(__file__), "lib"))
                      if f.endswith(".apsi") and not f.startswith("_"))
        have = sorted(set(NATIVE_MODULES) | set(libs))
        if s.path == "python" or getattr(s, "py", None) and s.path not in have:
            raise NativeError(f"module '{s.path}' runs Python code, so this program runs on the Python host (`apsi "
                              f"run` does that by itself); a native executable (apsi build --native) cannot contain "
                              f"Python", s)
        import difflib
        near = difflib.get_close_matches(s.path, have, n=1)
        hint = f" Did you mean '{near[0]}'?" if near else ""
        raise NativeError(f"module '{s.path}' is not available in native programs.{hint} Native modules: "
                          f"{', '.join(have)}, and the program's own files. `apsi run` has every module.", s)

    def use_names(self, s):
        if isinstance(s, A.Import):
            return self.import_names(s)
        if s.path == "ffi" and not s.py:
            return [a for n, a in (s.names or []) if a and a != n]
        r = self.resolve_use(s)
        if s.names is not None:
            return [a or n for n, a in s.names]
        if s.alias:
            return [s.alias]
        if r[0] == "native":
            return list(r[2]) + ([s.path] if "." not in s.path else [])
        from ..parser import parse, static_public
        with open(r[1], encoding="utf-8-sig") as fh:
            names = list(static_public(parse(fh.read())))
        return names + ([s.path] if "." not in s.path and s.path not in names and (s.path in self.dotted_names or (
            s.path not in BUILTINS and s.path not in prelude_names())) else [])

    def import_path(self, s):
        """the file of `import "file.apsi"`: relative to the importing file, one module however it is spelled"""
        p = s.path if os.path.isabs(s.path) else os.path.join(self.base_dir or ".", s.path)
        p = os.path.abspath(os.path.normpath(p))
        if not os.path.isfile(p):
            raise NativeError(f"cannot find file '{s.path}'", s)
        return p

    def import_names(self, s):
        if s.names is not None:
            return [a or n for n, a in s.names]
        if s.alias:
            return [s.alias]
        from ..parser import parse, static_public
        with open(self.import_path(s), encoding="utf-8-sig") as fh:
            return list(static_public(parse(fh.read())))

    def module_names(self, path):
        """every top-level name of a module file (for the module object of `import "f" as m`)"""
        from ..parser import parse, static_names
        with open(path, encoding="utf-8-sig") as fh:
            return static_names(parse(fh.read()))

    def s_Import(self, s):
        path = self.import_path(s)
        top = self.fn is None or str(getattr(self.fn, "name", "")).startswith("<module")
        # an import inside a function runs when it is called, once the module around it has started: a new chain
        saved = self.import_chain
        if not top:
            self.import_chain = [None]
        chain = ([os.path.abspath(self.filename)] if self.import_chain[:1] != [None] else []) + \
            [p for p in self.import_chain if p]
        if path in chain and s.alias is None and s.names is None:
            # `import "f"` (every public name) in a cycle: refused, as apsi run does (the names cannot all exist yet)
            seq = chain[1:] + [path, chain[1]] if path == chain[0] and len(chain) > 1 else \
                chain[chain.index(path):] + [path]
            raise NativeError("circular import: " + " -> ".join(os.path.basename(p) for p in seq)
                              + "; move the shared code into a third file that both import", s)
        if path in chain:
            # an import cycle, as Python allows: the module is the one still starting (its names bound so far);
            # its module object gets the rest once its body has run (below, where it was first imported)
            self.cyclic.add(path)
        else:
            self.import_chain = self.import_chain + [path]
        try:
            mid, cname, pub = self.local_module(path)
        finally:
            self.import_chain = saved
        self.emit(f"if (!M[{mid}]) {{ M[{mid}] = 1; {cname}(NULL, 0, NULL, NULL); }}")
        if path in self.cyclic and path not in chain:
            names = self.module_names(path)
            self.uses_mo = True
            arr = ", ".join(cstr(n) for n in names) or "NULL"
            slots = ", ".join(f"G[{self.gslot(n, mid)}]" for n in names) or "A_NONE"
            self.emit(f"if (MO[{mid}].t == T_OBJ) {{ static const char *nm[] = {{{arr}}}; "
                      f"a_module_fill(MO[{mid}], {len(names)}, nm, (AV[]){{{slots}}}); }}")
        vals = [(n, f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})") for n in pub]
        if s.names is not None:
            every = self.module_names(path)
            for n, a in s.names:
                if n not in pub and n not in every:
                    raise NativeError(f"'{s.path}' has no '{n}'", s)
                self.store(a or n, f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})")
            return
        if s.alias:
            # one live-ish module object per file: filled at every import, after the body has run, from the
            # names bound so far (inside an import cycle a module can be imported before it is complete)
            names = self.module_names(path)
            self.uses_mo = True
            arr = ", ".join(cstr(n) for n in names) or "NULL"
            slots = ", ".join(f"G[{self.gslot(n, mid)}]" for n in names) or "A_NONE"
            self.emit(f"{{ static const char *nm[] = {{{arr}}}; if (MO[{mid}].t != T_OBJ) MO[{mid}] = "
                      f"a_module({cstr(os.path.basename(s.path))}, 0, NULL, NULL); "
                      f"a_module_fill(MO[{mid}], {len(names)}, nm, (AV[]){{{slots}}}); }}")
            self.store(s.alias, f"MO[{mid}]")
            return
        for n, v in vals:
            self.store(n, v)

    def local_module(self, path):
        if path in self.local_mods:
            return self.local_mods[path]
        from ..parser import static_public
        with open(path, encoding="utf-8-sig") as fh:
            text = fh.read()
            prog = exact_rewrite(ffi_rewrite(_own_parse(text)))
        self.n_mods += 1
        mid = self.n_mods
        cname = f"mod{mid}_body"
        pub = list(static_public(prog))
        self.local_mods[path] = (mid, cname, pub)
        aot_dir = os.path.dirname(os.path.abspath(__file__))
        internal = os.path.abspath(path).startswith(os.path.join(aot_dir, "lib") + os.sep) or \
            os.path.abspath(path) == os.path.abspath(PRELUDE)
        self.mod_info[mid] = (path, None if internal else text, internal)
        self.compiling.add(path)
        saved = (self.fn, self.mod_scope, self.analyzer, self.mod_id, self.base_dir, self.dotted_names)
        self.fn = None
        self.mod_id = mid
        self.base_dir = os.path.dirname(path)
        self.dotted_names = _dotted(prog)
        try:
            if not internal and getattr(self, "_natsrc", None) is not None and \
                    os.environ.get("APSI_NATIVE_LLVM", "1") != "0" and os.environ.get("APSI_NATIVE_MODULES", "1") != "0":
                from .llvm_native import program_table
                _native_fns(prog.body, self, self._natsrc, program_table(prog.body))   # its functions: machine code
            self.analyzer = Analyzer(self.use_names)
            self.mod_scope = self.analyzer.run(prog)
            self.function_body(cname, self.mod_scope, f"<module {os.path.basename(path)}>", None, prog.body, None)
        except NativeError as e:
            if not getattr(e, "file", None):               # say which file: the error is in an imported module
                e.file = path
                e.args = (f"{path}: {e.args[0]}",)
            raise
        self.fn, self.mod_scope, self.analyzer, self.mod_id, self.base_dir, self.dotted_names = saved
        self.compiling.discard(path)
        return self.local_mods[path]

    def s_Use(self, s):
        if s.path == "ffi" and not s.py:
            for n, a in (s.names or []):
                if n not in FFI_NAMES or n == "cload":
                    raise NativeError(f"use ffi ({n}): import cload as `use ffi` and call ffi.cload(...)", s)
                if a and a != n:
                    self.store(a, self.k_builtin(n))
            return
        r = self.resolve_use(s)
        if getattr(s, "py", None) and s.path in PY_NATIVE:
            self.py_need(s.path)
        if r[0] == "native":
            members = r[2]
            if s.names is not None:
                for n, a in s.names:
                    if n not in members:
                        raise NativeError(f"module '{s.path}' has no '{n}' natively", s)
                    self.store(a or n, self.k_builtin(members[n]))
                return
            if s.alias or "." not in s.path:
                mod = self.module_obj(s.path, [(n, self.k_builtin(b)) for n, b in members.items()])
                self.store(s.alias or s.path, mod)
                if s.alias:
                    return
            for n, b in members.items():
                self.store(n, self.k_builtin(b))
            return
        mid, cname, pub = self.local_module(r[1])
        self.emit(f"if (!M[{mid}]) {{ M[{mid}] = 1; {cname}(NULL, 0, NULL, NULL); }}")
        vals = [(n, f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})") for n in pub]
        if s.names is not None:
            for n, a in s.names:
                self.store(a or n, f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})")
            return
        if s.alias:
            self.store(s.alias, self.module_obj(s.path, vals))
            return
        if getattr(s, "py", None) and "." not in s.path:   # Python's `import random`: the module by its name only
            self.store(s.path, self.module_obj(s.path, vals))
            return
        for n, v in vals:
            self.store(n, v)
        if "." not in s.path and s.path not in pub and s.path not in BUILTINS and s.path not in prelude_names():
            self.store(s.path, self.module_obj(s.path, vals))      # (`use log` keeps log() the logarithm, as apsi run)
        elif "." not in s.path and s.path not in pub and s.path in self.dotted_names:
            # a module named as a function, and the program writes log.info(...): the module, called as the function
            if s.path in BUILTINS:
                f = self.k_builtin(s.path)
            else:
                pm = self.local_module(os.path.abspath(PRELUDE))[0]
                self.emit(f"if (!M[{pm}]) {{ M[{pm}] = 1; mod{pm}_body(NULL, 0, NULL, NULL); }}")
                f = f"G[{self.gslot(s.path, pm)}]"
            self.store(s.path, self.module_obj(s.path, vals + [("__call__", f)]))

    def module_obj(self, name, items):
        base = self.block_of([v for _, v in items]) if items else "S[0]"
        arr = ", ".join(cstr(n) for n, _ in items) or "NULL"
        t = self.tmp()
        self.emit(f"{{ static const char *nm[] = {{{arr}}}; {t} = a_module({cstr(name)}, {len(items)}, nm, &{base}); }}")
        return t

    # ---- name access
    def where(self, name):
        """('local', slot) | ('cell', slot) | ('free', index) | ('global', index) | ('builtin', K)"""
        f = self.fn
        sc = f.scope
        if sc.kind == "fn" and name not in sc.globals_:
            if name in sc.nonlocals:
                return ("free", sc.free.index(name))
            if name in sc.bound:
                return ("cell" if name in sc.cells else "local", f.local(name))
            if name in sc.free:
                return ("free", sc.free.index(name))
        if name in self.mod_scope.bound or name in sc.globals_:
            return ("global", self.gslot(name))
        if name in BUILTINS:
            return ("builtin", self.k_builtin(name))
        if name in prelude_names() and os.path.abspath(PRELUDE) not in self.compiling:
            mid = self.local_module(os.path.abspath(PRELUDE))[0]
            return ("prelude", mid, self.gslot(name, mid))
        if name in AUTO_LIB:
            lib = os.path.abspath(os.path.join(os.path.dirname(__file__), "lib", AUTO_LIB[name] + ".apsi"))
            if lib not in self.compiling:
                mid = self.local_module(lib)[0]
                return ("prelude", mid, self.gslot(name, mid))
        return ("global", self.gslot(name))      # bound at run time later (or a NameError then)

    def load(self, name, node=None):
        w = self.where(name)
        if name in self.analyzer.maybe_unbound and w[0] in ("local", "cell"):   # deleted, or `var z` (pycompat)
            v = f"S[{w[1]}]" if w[0] == "local" else f"((ACell *)S[{w[1]}].o)->v"
            return f"a_lload({v}, {cstr(name)})"
        if w[0] == "local":
            return f"S[{w[1]}]"
        if w[0] == "cell":
            return f"((ACell *)S[{w[1]}].o)->v"
        if w[0] == "free":
            return f"self->cells[{w[1]}]->v"
        if w[0] == "global":
            return f"a_gload(G[{w[1]}], {cstr(name)})"
        if w[0] == "prelude":
            self.emit(f"if (!M[{w[1]}]) {{ M[{w[1]}] = 1; mod{w[1]}_body(NULL, 0, NULL, NULL); }}")
            return f"G[{w[2]}]"
        return w[1]

    def store(self, name, val):
        w = self.where(name)
        if w[0] == "local":
            self.emit(f"S[{w[1]}] = {val};")
        elif w[0] == "cell":
            self.emit(f"((ACell *)S[{w[1]}].o)->v = {val};")
        elif w[0] == "free":
            self.emit(f"self->cells[{w[1]}]->v = {val};")
        elif w[0] == "global":
            self.emit(f"G[{w[1]}] = {val};")
        else:
            self.emit(f"G[{self.gslot(name)}] = {val};")

    # ---- program
    def program(self, prog):
        prog = exact_rewrite(ffi_rewrite(prog))
        self.dotted_names = _dotted(prog)
        self.analyzer = Analyzer(self.use_names)
        self.mod_scope = self.analyzer.run(prog)
        main = self.function_body("apsi_main", self.mod_scope, "<module>", None, prog.body, None)
        out = ['#include "apsi_rt.h"', "#include <stdio.h>", ""]
        out.append(f"static AV G[{max(1, len(self.globals))}];")
        out.append(f"static AV K[{max(1, len(self.consts))}];")
        out.append(f"static char M[{self.n_mods + 1}];")
        if self.uses_mo:
            out.append(f"static AV MO[{self.n_mods + 1}];                /* module objects of import \"file\" as m */")
        for fn in self.fns:
            out.append(f"static A_CC AV {fn.cname}(AFunc *self, int n, AV *args, ADict *kw);")
        out.append("#include <stdint.h>")
        out.extend(self.thunks)
        out.append("")
        for fn in self.fns:
            out.extend(fn.text)
            out.append("")
        out.append("int main(int argc, char **argv) {")
        out.append("    a_init(argc, argv);")
        out.append(f"    a_file = {cstr(self.filename)};")
        out.append(f"    a_source = {cstr(self.source)};")
        if self.mod_info:
            n = max(self.mod_info) + 1
            files = ["NULL"] * n
            srcs = ["NULL"] * n
            libs = ["0"] * n
            for mid, (path, text, internal) in self.mod_info.items():
                files[mid] = cstr(os.path.relpath(path) if not internal else os.path.basename(path))
                srcs[mid] = cstr(text) if text is not None else "NULL"
                libs[mid] = "1" if internal else "0"
            out.append(f"    static const char *mf[] = {{{', '.join(files)}}}; static const char *ms[] = {{{', '.join(srcs)}}};")
            out.append(f"    static const unsigned char ml[] = {{{', '.join(libs)}}}; a_modules(mf, ms, ml, {n});")
        from ..units import _DISPLAY_MAP
        names = [f"{{{self.dim_c(d)}, {cstr(n)}}}" for d, n in _DISPLAY_MAP.items()]
        out.append(f"    static const AUnitName un[] = {{{', '.join(names)}}};")
        out.append(f"    a_unit_names(un, {len(names)});")
        from ..units import _DIM_TO_NAME
        dn = [f"{{{self.dim_c(d)}, {cstr(n)}}}" for d, n in _DIM_TO_NAME.items()]
        out.append(f"    static const AUnitName dn[] = {{{', '.join(dn)}}};")
        out.append(f"    a_dim_names(dn, {len(dn)});")
        out.append(f"    for (int i = 0; i < {max(1, len(self.globals))}; i++) {{ G[i].tw = 255; G[i].i = 0; }}")
        out.append(f"    a_root(G, {max(1, len(self.globals))});")
        out.append(f"    a_root(K, {max(1, len(self.consts))});")
        if self.uses_mo:
            out.append(f"    a_root(MO, {self.n_mods + 1});")
        for line in self.const_init:
            out.append("    " + line)
        out.append(f"    {main.cname}(NULL, 0, NULL, NULL);")
        out.append("    fflush(stdout);")
        out.append("    return 0;")
        out.append("}")
        return "\n".join(out) + "\n"

    def function_body(self, cname, scope, name, params, body, expr_body):
        """Compile one function into self.fns; returns its Fn."""
        outer = self.fn
        fn = Fn(cname, scope, name)
        fn.mod = self.mod_id
        self.fn = fn
        self.fns.append(fn)
        self.params(params or [])
        checks = {"Int": ("an Int", "(({v}).t == T_INT || a_is({v}, O_BIG))"), "Str": ("a Str", "a_is({v}, O_STR)"),
                  "Bool": ("a Bool", "({v}).t == T_BOOL")}
        for p in params or []:                 # x: Int / Str / Bool: checked when called, as apsi run does
            t = getattr(p, "type", None)
            if p.star or p.default is not None or not isinstance(t, A.TName) or t.args or t.name not in checks:
                continue
            what, cond = checks[t.name]
            v = self.load(p.name)
            line = getattr(scope.node, "line", 0) or 0
            col = getattr(scope.node, "col", 0) or 0
            self.emit(f"if (!({cond.format(v=v)})) {{ fr.pos = {(line << 12) | min(col, 4095)}; "
                      f"a_error(\"TypeError\", \"argument '%s' of %s() must be {what}, got %s\", {cstr(p.name)}, "
                      f"{cstr(name.split('.')[-1])}, a_type_label({v})); }}")
        for sp in shape_syms(scope.node):     # fn f[B](x: Tensor[B, _]) or fn f(x: Tensor[n, f64]): from x's shape
            for p in params or []:
                args = getattr(p.type, "args", None) or []
                hit = [i for i, a in enumerate(args) if getattr(a, "name", None) == sp]
                if hit:
                    shp = self.hold(f"a_call({self.k_builtin('shape')}, 1, &{self.load(p.name)}, NULL)")
                    self.store(sp, f"a_getitem({shp}, a_int({hit[0]}))")
                    break
        if scope.kind == "fn":
            for nm in scope.bound:          # cells exist from the start, so closures made early see later values
                if nm in scope.cells and nm not in {p.name for p in (params or [])}:
                    self.emit(f"S[{fn.local(nm)}] = a_obj(a_cell(A_NONE));")
        self.emit("a_gc_safe();")
        if expr_body is not None:
            saved = getattr(self, "stmt_pos", None)
            self.stmt_pos = None
            if getattr(expr_body, "line", 0):
                self.stmt_pos = (expr_body.line << 12) | min(getattr(expr_body, 'col', 0) or 0, 4095)
                self.emit(f"fr.pos = {self.stmt_pos};")
            v = self.expr(expr_body)
            self.stmt_pos = saved
            self.ret(v)
        else:
            self.block(body)
        self.emit("a_frame = fr.prev;")
        self.emit("return A_NONE;")
        nslots = fn.nlocal + fn.tmax
        head = [f"static A_CC AV {cname}(AFunc *self, int n, AV *args, ADict *kw) {{",
                f"    AV S[{nslots}]; enum {{ T = {fn.nlocal} }};",
                "    memset(S, 0, sizeof S); A_FRAME_SLOTS(S);",
                "    if (self) S[0] = a_obj(self);",
                f"    AFrame fr = {{a_frame, {nslots}, S, {cstr(name)}, 0, {fn.mod}}}; a_frame = &fr; A_STACK_CHECK(&fr);",
                "    (void)n; (void)args; (void)kw;"]
        fn.text = head + fn.lines + ["}"]
        self.fn = outer
        return fn

    def params(self, params):
        if not params:
            return
        fn = self.fn
        sc = fn.scope
        npos = 0
        for p in params:
            if p.star:
                break
            npos += 1
        has_star = any(p.star == "*" for p in params)
        if not has_star:
            self.emit(f"if (n > {npos}) a_error(\"TypeError\", \"{fn.name}() takes {npos} positional "
                      f"argument{'s' if npos != 1 else ''} but %d were given\", n);")
        di = 0
        pos = 0
        kwonly = False
        names = [p.name for p in params if not p.star]
        for p in params:
            slot = fn.local(p.name)
            if p.star == "*":
                self.emit(f"S[{slot}] = a_rest_args(n, args, {npos});")
                if getattr(self.analyzer, "pyc", False):           # Python: *args is a tuple
                    self.emit(f"S[{slot}].o->kind = O_TUPLE;")
                kwonly = True
            elif p.star == "**":
                arr = ", ".join(cstr(x) for x in names) or "NULL"
                self.emit(f"{{ static const char *nm[] = {{{arr}}}; S[{slot}] = a_obj(a_rest_kw(kw, {len(names)}, nm)); }}")
            else:
                if p.name is None:
                    raise NativeError("a '/' marker in the parameters is not supported natively", p)
                key = self.k_str(p.name)
                pos_part = f"if (n > {pos}) S[{slot}] = args[{pos}]; else " if not kwonly else ""
                if p.default is not None:
                    tail = f"S[{slot}] = self->defaults[{di}];"
                    di += 1
                else:
                    tail = f"a_error(\"TypeError\", \"{fn.name}() missing argument '{p.name}'\");"
                self.emit(f"{pos_part}if (!(kw && a_dict_get(kw, {key}, &S[{slot}]))) {tail}")
                if not kwonly:
                    pos += 1
            if p.name in sc.cells:
                self.emit(f"S[{slot}] = a_obj(a_cell(S[{slot}]));")

    # ---- making function objects
    def make_function(self, node, params, body, expr_body, name):
        scope = self.analyzer.scopes[id(node)]
        self.fn_n += 1
        cname = f"f{self.fn_n}_{re.sub(r'[^A-Za-z0-9_]', '_', name)[:40]}"
        defaults = [p.default for p in params if p.default is not None]
        dvals = []
        for d in defaults:                      # defaults are evaluated where the function is defined
            v = self.expr(d)
            t = self.tmp()
            self.emit(f"{t} = {v};")
            dvals.append(t)
        if scope.is_gen:
            self.function_body(cname + "_body", scope, name, params, body, expr_body)
            wrap = Fn(cname, scope, name)
            wrap.text = [f"static A_CC AV {cname}(AFunc *self, int n, AV *args, ADict *kw) {{",
                         f"    return a_{'coro' if getattr(scope, 'is_coro', False) else 'gen'}_new(self, {cname}_body, n, args, kw);", "}"]
            self.fns.append(wrap)
        else:
            self.function_body(cname, scope, name, params, body, expr_body)
        t = self.tmp()
        self.emit(f"{t} = a_func({cstr(name)}, {cname}, {len(scope.free)}, {len(defaults)});")
        nreq = 0
        for p in params:
            if p.star:
                break
            if p.default is None:
                nreq += 1
        self.emit(f"((AFunc *){t}.o)->nreq = {nreq};")
        for i, nm in enumerate(scope.free):
            if nm in scope.snap:
                self.emit(f"((AFunc *){t}.o)->cells[{i}] = a_cell({self.load(nm)});")
            else:
                self.emit(f"((AFunc *){t}.o)->cells[{i}] = {self.cell_ref(nm)};")
        for i, d in enumerate(dvals):
            self.emit(f"((AFunc *){t}.o)->defaults[{i}] = {d};")
        return t

    def cell_ref(self, name):
        w = self.where(name)
        if w[0] == "cell":
            return f"(ACell *)S[{w[1]}].o"
        if w[0] == "free":
            return f"self->cells[{w[1]}]"
        raise NativeError(f"internal: '{name}' is not a cell here")

    # ---- statements
    def block(self, body):
        for s in body:
            self.stmt(s)

    def stmt(self, s):
        t0 = self.fn.t
        saved = getattr(self, "stmt_pos", None)
        if getattr(s, "line", 0):
            self.stmt_pos = (s.line << 12) | min(getattr(s, 'col', 0) or 0, 4095)
            self.emit(f"fr.pos = {self.stmt_pos};")
        getattr(self, "s_" + type(s).__name__, self.s_unknown)(s)
        self.stmt_pos = saved
        self.fn.t = t0

    def s_unknown(self, s):
        raise NativeError(f"'{type(s).__name__}' is not supported by the native backend yet", s)

    def s_Pass(self, s):
        pass

    def s_Test(self, s):
        pass                                 # test blocks run under `apsi test`, not in a built program

    def s_ExprStmt(self, s):
        v = self.expr(s.expr)
        self.emit(f"(void)({v});")

    def s_Declare(self, s):
        pass

    def s_Global(self, s):
        pass

    def s_Let(self, s):
        if s.value is None:
            if getattr(self.analyzer, "pyc", False):   # Python: a name declared but not given a value is unbound
                for t in s.targets:
                    if isinstance(t, str):
                        self.store(t, "a_undef()")
            return
        if len(s.targets) == 1:
            t, v = s.targets[0], s.value
            if isinstance(t, str) and isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.id == "pyimport" \
                    and len(v.args) == 1 and isinstance(v.args[0], A.Str) and v.args[0].value in PY_NATIVE \
                    and self.mod_id in (0, None) and (self.fn is None or str(self.fn.name).startswith("<module")):
                # let m = pyimport("contextlib"): what the native stand-in has is known, so m.name it lacks is
                # found now (and apsi run takes the Python host) instead of failing while the program runs
                r = self.resolve_use(A.Use(v.args[0].value, None, None, True))
                if r[0] == "local":
                    mid = self.local_module(r[1])[0]
                    self.py_mods[t] = (v.args[0].value, set(self.module_names(r[1])), mid)
            self.assign_pattern(t, self.expr(v))
            return
        self.assign_many(s.targets, s.value)

    def bridge_call(self, fn, vals, need):
        """_bridge.fn(*vals): a Python object through the bridge process (lib/_py/_bridge.apsi)"""
        self.py_needed.append(need)
        r = self.resolve_use(A.Use("_bridge", None, None, True))
        mid, cname, pub = self.local_module(r[1])
        self.emit(f"if (!M[{mid}]) {{ M[{mid}] = 1; {cname}(NULL, 0, NULL, NULL); }}")
        fv = self.hold(f"a_gload(G[{self.gslot(fn, mid)}], {cstr(fn)})")
        t = self.tmp()
        self.emit(f"{{ AV it[] = {{{', '.join(vals)}}}; {t} = a_call({fv}, {len(vals)}, it, NULL); }}")
        return t

    def py_mod_check(self, e):
        """m.name of a native stand-in module (see s_Let) that it does not have: needs the Python host"""
        if isinstance(e, A.Attr) and isinstance(e.obj, A.Name) and e.obj.id in self.py_mods and \
                not (e.name.startswith("__") and e.name.endswith("__")) and self.where(e.obj.id)[0] == "global":
            mod, names, mid = self.py_mods[e.obj.id]
            if e.name not in names:
                # a name the native stand-in lacks: Python's own, through the bridge
                return self.bridge_call("py_from", [self.k_str(mod), self.k_str(e.name)], f"pyfrom({mod!r}, {e.name!r})")
            # math.sqrt: the stand-in's own global, read directly (live, as Python's module attribute)
            return f"a_gload(G[{self.gslot(e.name, mid)}], {cstr(e.name)})"
        return None

    def assign_many(self, targets, value):
        if isinstance(value, A.TupleLit) and len(value.items) == len(targets) and \
                not any(isinstance(x, A.Spread) for x in value.items):
            temps, rest = [], value.items
            if all(isinstance(tg, A.Attr) for tg in targets):
                # `self.a, self.b = a, b`: values that are locals or constants are not changed by setting
                # attributes, so they are set straight from where they are (no copies first)
                vs = []
                for x in value.items:
                    vs.append(self.expr(x))
                    if not self._simple(vs[-1]):
                        break
                if len(vs) == len(value.items) and self._simple(vs[-1]):
                    for tg, v in zip(targets, vs):
                        self.assign_target(tg, v)
                    return
                for v in vs:
                    t = self.tmp()
                    self.emit(f"{t} = {v};")
                    temps.append(t)
                rest = value.items[len(vs):]
            for x in rest:
                v = self.expr(x)
                t = self.tmp()
                self.emit(f"{t} = {v};")
                temps.append(t)
            for tg, t in zip(targets, temps):
                self.assign_pattern(tg, t)
            return
        self.assign_pattern(list(targets), self.expr(value))

    def assign_pattern(self, p, val):
        """p: a name, a list of patterns, or ('*', name)."""
        if isinstance(p, str):
            self.store(p, val)
            return
        if isinstance(p, A.AST):
            self.assign_target(p, val)
            return
        items = list(p)
        stars = [i for i, x in enumerate(items) if (isinstance(x, tuple) and len(x) == 2 and x[0] == "*") or
                 isinstance(x, A.Spread)]
        f = self.fn
        base = f.t
        f.t += len(items)
        f.tmax = max(f.tmax, f.t)
        src = self.tmp()
        self.emit(f"{src} = {val};")
        if stars:
            i = stars[0]
            self.emit(f"a_unpack_star({src}, {i}, {len(items) - i - 1}, &S[T+{base}]);")
        else:
            self.emit(f"a_unpack({src}, {len(items)}, &S[T+{base}]);")
        for i, x in enumerate(items):
            if isinstance(x, tuple) and len(x) == 2 and x[0] == "*":
                x = x[1]
            elif isinstance(x, A.Spread):
                x = x.value
            self.assign_pattern(x, f"S[T+{base + i}]")

    def assign_target(self, t, val):
        if isinstance(t, A.Name):
            self.store(t.id, val)
        elif isinstance(t, (A.TupleLit, A.ListLit)):
            self.assign_pattern(list(t.items), val)
        elif isinstance(t, A.Attr):
            v = self.hold(val)
            o = self.expr(t.obj)
            ln, cl = getattr(t, "line", 0), getattr(t, "ncol", None) or getattr(t, "col", 0)
            k = self.k_str(t.name)
            if ln and cl and _slot_ref(o) and _slot_ref(v) and _slot_ref(k):   # (through pointers: read where used)
                self.emit(f"a_setattrk_atp(&{o}, &{k}, &{v}, {(ln << 12) | min(cl, 4095)});")
            elif ln and cl:                                   # (its place: the entry found there last time)
                self.emit(f"a_setattrk_at({o}, {k}, {v}, {(ln << 12) | min(cl, 4095)});")
            else:
                self.emit(f"a_setattrk({o}, {self.k_str(t.name)}, {v});")
        elif isinstance(t, A.Index):
            v = self.hold(val)
            o = self.hold(self.expr(t.obj))
            if self._pair(t.index):
                i = self.hold(self.expr(t.index.items[0]))
                j = self.hold(self.expr(t.index.items[1]))
                self.emit(f"a_setitem2({o}, {i}, {j}, {v});")
                return
            i = self.index(t.index)
            self.emit(f"a_setitem({o}, {i}, {v});")
        else:
            raise NativeError("cannot assign to this expression", t)

    _AT = {"a_add", "a_sub", "a_mul", "a_mod", "a_floordiv", "a_binop", "a_binop_tmp", "a_cmpv", "a_getitem",
           "a_getitem2", "a_attrk"}

    def hold_at(self, e, v, col=None):
        """hold(v) for an operation that can fail, written with its place (an operator at its sign, an index at its
        '[', an attribute at its name) as the last argument of the _at form of the call: the fast path is the same,
        the general path records the place while it runs, so an error is reported there, as apsi run does."""
        stmt = getattr(self, "stmt_pos", None)
        ln = getattr(e, "line", 0)
        cl = col if col is not None else getattr(e, "col", 0)
        m = re.match(r"(\w+)\((.*)\)$", v, re.S)
        if not ln or not cl or stmt is None or not m or m.group(1) not in self._AT:
            return self.hold(v)
        pos = (ln << 12) | min(cl, 4095)
        if pos == stmt:
            return self.hold(v)
        if m.group(1) == "a_attrk":                           # o.k of a frame slot: through pointers
            ok = m.group(2).split(", ")
            if len(ok) == 2 and _slot_ref(ok[0]) and _slot_ref(ok[1]):
                return self.hold(f"a_attrk_atp(&{ok[0]}, &{ok[1]}, {pos})")
        return self.hold(f"{m.group(1)}_at({m.group(2)}, {pos})")

    @staticmethod
    def _simple(v):
        """a slot, a constant: kept where it is (hold makes no copy of it)"""
        return re.fullmatch(r"S\[(T\+)?\d+\]|K\[\d+\]|a_int\(-?\d+\)|A_NONE|a_bool\([01]\)", v) is not None

    def hold(self, v):
        """Keep a value in a temporary slot (values are only safe in slots across calls)."""
        if self._simple(v):
            return v
        t = self.tmp()
        self.emit(f"{t} = {v};")
        return t

    def s_Assign(self, s):
        targets = [s.target] + list(s.more or [])
        t, v = s.target, s.value
        if not s.more and isinstance(t, A.Index) and isinstance(t.obj, A.Name) and isinstance(t.index, A.Name) and \
                isinstance(v, A.Binary) and v.op == "+" and isinstance(v.left, A.Call) and \
                isinstance(v.left.func, A.Attr) and v.left.func.name == "get" and \
                isinstance(v.left.func.obj, A.Name) and v.left.func.obj.id == t.obj.id and len(v.left.args) == 2 and \
                not v.left.kwargs and isinstance(v.left.args[0], A.Name) and v.left.args[0].id == t.index.id and \
                isinstance(v.left.args[1], (A.Num, A.Str)) and isinstance(v.right, (A.Num, A.Name, A.Str)):
            # d[k] = d.get(k, c) + r (counting): one look-up of k
            d = self.hold(self.load(t.obj.id))
            k = self.hold(self.load(t.index.id))
            c = self.hold(self.expr(v.left.args[1]))
            r = self.hold(self.expr(v.right))
            self.emit(f"a_dict_bump({d}, {k}, {c}, {r}, {self.k_str('get')});")
            return
        if len(targets) == 1 and isinstance(s.target, A.TupleLit) and isinstance(s.value, A.TupleLit) and \
                len(s.target.items) == len(s.value.items) and \
                not any(isinstance(x, A.Spread) for x in s.target.items + s.value.items):
            self.assign_many(s.target.items, s.value)
            return
        v = self.expr(s.value)
        if len(targets) > 1:
            v = self.hold(v)
        for t in targets:
            self.assign_target(t, v)

    def s_AugAssign(self, s):
        op = BINOPS[s.op.rstrip("=")] if s.op.endswith("=") and s.op != "==" else BINOPS[s.op]
        t = s.target
        if isinstance(t, A.Name):
            cur = self.load(t.id)
            v = self.expr(s.value)
            self.store(t.id, f"a_inplace({op}, {cur}, {v})")
        elif isinstance(t, A.Attr):
            o = self.hold(self.expr(t.obj))
            k = self.k_str(t.name)
            cur = self.hold(f"a_attrk({o}, {k})")
            v = self.expr(s.value)
            self.emit(f"a_setattrk({o}, {k}, a_inplace({op}, {cur}, {v}));")
        elif isinstance(t, A.Index):
            o = self.hold(self.expr(t.obj))
            if self._pair(t.index):
                i = self.hold(self.expr(t.index.items[0]))
                j = self.hold(self.expr(t.index.items[1]))
                cur = self.hold(f"a_getitem2({o}, {i}, {j})")
                v = self.expr(s.value)
                r = self.hold(f"a_inplace({op}, {cur}, {v})")
                self.emit(f"a_setitem2({o}, {i}, {j}, {r});")
                return
            i = self.hold(self.index(t.index))
            cur = self.hold(f"a_getitem({o}, {i})")
            v = self.expr(s.value)
            r = self.hold(f"a_inplace({op}, {cur}, {v})")
            self.emit(f"a_setitem({o}, {i}, {r});")
        else:
            raise NativeError("cannot assign to this expression", t)

    def s_If(self, s):
        first = True
        closes = 0
        for cond, body in s.branches:
            t0 = self.fn.t
            c = self.cond(cond)
            self.emit(f"if ({c}) {{")
            self.fn.ind += 1
            self.block(body)
            self.fn.ind -= 1
            self.fn.t = t0
            if s.else_body or cond is not s.branches[-1][0]:
                self.emit("} else {")
                self.fn.ind += 1
                closes += 1
            else:
                self.emit("}")
            first = False
        if s.else_body:
            self.block(s.else_body)
        for _ in range(closes):
            self.fn.ind -= 1
            self.emit("}")
        del first

    def loop(self, head_lines, body, else_body, pre_body=None):
        f = self.fn
        flag = None
        if else_body:
            flag = self.label("brk")
            self.emit(f"int {flag} = 0;")
        for h in head_lines:
            self.emit(h)
        self.fn.ind += 1
        f.loops.append((flag, len(f.trys)))
        if pre_body:
            pre_body()
        self.block(body)
        f.loops.pop()
        self.fn.ind -= 1
        self.emit("}")
        if else_body:
            self.emit(f"if (!{flag}) {{")
            self.fn.ind += 1
            self.block(else_body)
            self.fn.ind -= 1
            self.emit("}")

    def s_While(self, s):
        def pre():
            t0 = self.fn.t
            c = self.cond(s.cond)
            self.emit(f"if (!({c})) break;")
            self.fn.t = t0
        self.loop(["for (;;) {", "    a_gc_safe();"], s.body, s.else_body, pre)

    def _async_for(self, s):
        """async for x in it: body  ==  ait = it.__aiter__(); loop: x = await ait.__anext__() until
        StopAsyncIteration; else_body when the loop ran out (not after a break), as Python."""
        self.n_with = getattr(self, "n_with", 0) + 1
        k = self.n_with
        src, ait, item, done = f"__afor_src{k}", f"__afor_it{k}", f"__afor_item{k}", f"__afor_done{k}"
        for nm in (src, ait, item, done):
            self.fn.scope.bind(nm)
        self.store(src, self.hold(self.expr(s.iter)))
        tmpl = _own_parse(f"""{ait} = {src}.__aiter__()
{done} = false
while true:
    try:
        {item} = await {ait}.__anext__()
    except StopAsyncIteration:
        {done} = true
        break
    pass
if {done}:
    pass
""").body
        tmpl = [t for t in tmpl if not isinstance(t, A.Declare)]
        bind = _BindPattern(s.targets[0] if len(s.targets) == 1 else list(s.targets), item, s.line, s.col)
        loop = tmpl[2]
        loop.body = [loop.body[0], bind] + list(s.body)
        if s.else_body:
            tmpl[3].branches = [(tmpl[3].branches[0][0], list(s.else_body))]
        else:
            tmpl = tmpl[:3]
        for st in tmpl:
            if not getattr(st, "line", 0):
                st.line, st.col = s.line, s.col
            self.stmt(st)

    def s__BindPattern(self, s):
        v = self.hold(self.load(s.item))
        p = s.pattern
        self.assign_pattern(p, v) if not isinstance(p, A.AST) else self.assign_target(p, v)

    def s_For(self, s):
        if getattr(s, "is_async", False):
            return self._async_for(s)
        nl = self.native_loops.get(id(s))
        if nl is not None and id(s) not in self.gemm_done:
            k = self.native_loop_table(nl)
            vals = [self.hold(self.expr(A.Name(n, line=s.line, col=s.col))) for n in nl["names"]]
            r = self.tmp()
            self.emit(f"if (({{ AV nv[{len(vals)}] = {{{', '.join(vals)}}}; a_native_loop({len(nl['variants'])}, nl_{k}, "
                      f"{len(vals)}, nv, &{r}); }})) {{")
            self.fn.ind += 1
            if nl["red"]:
                self.store(nl["red"], r)
            self.fn.ind -= 1
            self.emit("} else {")
            self.fn.ind += 1
            self.gemm_done.add(id(s))
            try:
                self.s_For(s)
            finally:
                self.gemm_done.discard(id(s))
            self.fn.ind -= 1
            self.emit("}")
            return
        if id(s) not in self.gemm_done:
            from ..idioms import match_gemm, ENABLED
            g = match_gemm(s) if ENABLED else None
            if g is not None:                    # a matrix product written as loops: apsi_gemm.c, the loops otherwise
                args = [self.hold(self.expr(A.Name(n))) for n in (g.a, g.b, g.c)] + \
                       [self.hold(self.expr(e)) for e in (g.M, g.N, g.K)]
                self.emit(f"if (!a_idiom_gemm({g.mode}, {', '.join(args)})) {{")
                self.fn.ind += 1
                self.gemm_done.add(id(s))
                try:
                    self.s_For(s)
                finally:
                    self.gemm_done.discard(id(s))
                self.fn.ind -= 1
                self.emit("}")
                return
            from ..idioms import match_reduce
            rd = match_reduce(s) if ENABLED else None
            if rd is not None:                   # a sum / dot product as a loop: one compiled pass, same order
                sv = self.hold(self.expr(A.Name(rd.s)))
                av = self.hold(self.expr(A.Name(rd.a)))
                bv = self.hold(self.expr(A.Name(rd.b))) if rd.b else "A_NONE"
                nv = self.hold(self.expr(rd.N))
                r = self.tmp()
                self.emit(f"{r} = a_idiom_reduce({sv}, {av}, {bv}, {nv});")
                self.emit(f"if ({r}.t == T_NONE) {{")
                self.fn.ind += 1
                self.gemm_done.add(id(s))
                try:
                    self.s_For(s)
                finally:
                    self.gemm_done.discard(id(s))
                self.fn.ind -= 1
                self.emit("} else {")
                self.fn.ind += 1
                self.store(rd.s, r)
                self.fn.ind -= 1
                self.emit("}")
                return
            from ..idioms import match_gemv
            v = match_gemv(s) if ENABLED else None
            if v is not None:                    # a matrix times a vector written as loops
                args = [self.hold(self.expr(A.Name(n))) for n in (v.a, v.x, v.y)] + \
                       [self.hold(self.expr(e)) for e in (v.M, v.N)]
                self.emit(f"if (!a_idiom_gemv({v.mode}, {int(v.trans)}, {', '.join(args)})) {{")
                self.fn.ind += 1
                self.gemm_done.add(id(s))
                try:
                    self.s_For(s)
                finally:
                    self.gemm_done.discard(id(s))
                self.fn.ind -= 1
                self.emit("}")
                return
        self.for_tpos = getattr(s, "tpos", None)
        if s.parallel:
            pass                                  # a parallel for runs in order natively
        targets = s.targets
        it = s.iter
        if isinstance(it, A.Range):
            a = self.hold(self.expr(it.start))
            b = self.hold(self.expr(it.end))
            st = self.tmp()
            self.emit(f"{st} = (({a}.t == T_INT || {a}.t == T_BOOL) && ({b}.t == T_INT || {b}.t == T_BOOL)) ? A_NONE "
                      f": a_iter(a_range_val({a}, {b}, {int(bool(it.inclusive))}));")
            c = self.label("i")
            e = self.label("e")
            cur = self.tmp()
            self.emit(f"int64_t {c} = {a}.i, {e} = {b}.i + {int(bool(it.inclusive))};")

            def pre():
                self.emit(f"if ({st}.t == T_NONE) {{ if ({c} >= {e}) break; {cur} = a_int({c}++); }}")
                self.emit(f"else if (!a_next({st}, &{cur})) break;")
                self.bind_for(targets, cur)
            self.loop(["for (;;) {", "    a_gc_safe();"], s.body, s.else_body, pre)
            return
        if (isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and not it.kwargs
                and 1 <= len(it.args) <= 3 and not any(isinstance(x, A.Spread) for x in it.args)
                and self.where("range")[0] == "builtin"):
            # for i in range(a, b, c): a C integer loop when the bounds are integers (else the range object, as before)
            vals = [self.hold(self.expr(x)) for x in it.args]
            lo, hi, step = (("a_int(0)", vals[0], "a_int(1)") if len(vals) == 1 else
                            (vals[0], vals[1], "a_int(1)") if len(vals) == 2 else tuple(vals))
            ints = " && ".join(f"({v}.t == T_INT || {v}.t == T_BOOL)" for v in vals)
            st = self.tmp()
            base = self.block_of(vals)
            self.emit(f"{st} = ({ints} && {step}.i != 0) ? A_NONE : a_iter(a_call({self.k_builtin('range')}, "
                      f"{len(vals)}, &{base}, NULL));")
            c, e, d = self.label("i"), self.label("e"), self.label("d")
            cur = self.tmp()
            self.emit(f"int64_t {c} = {lo}.i, {e} = {hi}.i, {d} = {step}.i;")

            def pre():
                self.emit(f"if ({st}.t == T_NONE) {{ if ({d} > 0 ? {c} >= {e} : {c} <= {e}) break; {cur} = a_int({c}); {c} += {d}; }}")
                self.emit(f"else if (!a_next({st}, &{cur})) break;")
                self.bind_for(targets, cur)
            self.loop(["for (;;) {", "    a_gc_safe();"], s.body, s.else_body, pre)
            return
        src = self.hold(self.expr(it))
        itv = self.tmp()
        self.emit(f"{itv} = a_iter({src});")
        cur = self.tmp()
        unpacks = len(targets) > 1 or isinstance(targets[0], list)
        if unpacks:
            flag = self.label("fromdict")
            self.emit(f"int {flag} = a_is({src}, O_DICT);")

        def pre():
            self.emit(f"if (!a_next({itv}, &{cur})) break;")
            if unpacks:
                self.emit(f"a_unpack_from_dict = {flag};")    # an error then says how to get keys and values
            self.bind_for(targets, cur)
            if unpacks:
                self.emit("a_unpack_from_dict = 0;")
        self.loop(["for (;;) {", "    a_gc_safe();"], s.body, s.else_body, pre)

    def bind_for(self, targets, cur):
        pat = targets[0] if len(targets) == 1 else list(targets)
        tpos = getattr(self, "for_tpos", None)
        stmt = getattr(self, "stmt_pos", None)
        here = (tpos[0] << 12) | min(tpos[1], 4095) if tpos else None
        if isinstance(pat, list) and here is not None and stmt is not None and here != stmt:
            self.emit(f"fr.pos = {here};")              # an item of another size: the error is at the targets
            self.assign_pattern(pat, cur)
            self.emit(f"fr.pos = {stmt};")
        else:
            self.assign_pattern(pat, cur)

    def unwind(self, depth):
        """Leave the try blocks above depth (innermost first): pop handlers, run finally bodies."""
        f = self.fn
        saved = list(f.trys)
        for i in range(len(f.trys) - 1, depth - 1, -1):
            h, final, kind = f.trys[i]
            self.emit(f"a_handler = {h}.prev;")
            if final is not None and kind == "final":
                f.trys = saved[:i]
                self.block(final)
                f.trys = saved
        f.trys = saved

    def s_Break(self, s):
        f = self.fn
        if not f.loops:
            raise NativeError("break outside a loop", s)
        flag, depth = f.loops[-1]
        self.unwind(depth)
        self.emit(f"{flag + ' = 1; ' if flag else ''}break;")

    def s_Continue(self, s):
        f = self.fn
        if not f.loops:
            raise NativeError("continue outside a loop", s)
        self.unwind(f.loops[-1][1])
        self.emit("continue;")

    def ret(self, v):
        v = self.hold(v)
        self.unwind(0)
        self.emit(f"a_frame = fr.prev; return {v};")

    def s_Return(self, s):
        self.ret(self.expr(s.value) if s.value is not None else "A_NONE")

    def s_FnDef(self, s):
        params = s.params
        vk = getattr(self, "vk_shaders", {}).get(id(s))
        if vk is not None and vk[1].kind != "kernel":    # @vertex / @fragment: its SPIR-V (bytes) for a pipeline
            self.store(s.name, self.e_Bytes(A.Bytes(vk[0])))
            return
        if vk is not None:                    # @kernel: kernel(n, args...) on the GPU (Vulkan), the body per index otherwise
            decos, s.decorators = s.decorators, []
            try:
                t = self.make_function(s, params, None if s.is_expr else s.body, s.body if s.is_expr else None, s.name)
            finally:
                s.decorators = decos
            pair = self.tmp()
            self.emit(f"{{ AV pr[1] = {{{t}}}; {pair} = a_tuple(1, pr); }}")
            self.store(s.name, self.hold(f"a_builtin({cstr(s.name)}, {self.vk_wrapper(s, vk)}, {pair})"))
            return
        t = self.make_function(s, params, None if s.is_expr else s.body, s.body if s.is_expr else None, s.name)
        gk = self.gpu_kernels.get(id(s))
        if gk is not None:                   # @gpu: the program's own PTX on the card (aot/gpu_kernels.py), this body otherwise
            rngs = [self.hold(self.expr(A.Name(p["helper"].name, line=s.line, col=s.col))) for p in gk]
            pair = self.tmp()
            self.emit(f"{{ AV pr[{len(gk) + 1}] = {{{', '.join([t] + rngs)}}}; {pair} = a_tuple({len(gk) + 1}, pr); }}")
            self.store(s.name, self.hold(f"a_builtin({cstr(s.name)}, {self.gpu_wrapper(s, gk)}, {pair})"))
            return
        nat = self.llvm_natives.get(id(s))
        if nat is not None:                  # @native: typed machine code (aot/llvm_native.py), this body otherwise
            w = self.native_wrapper(s, nat)      # (a function object still: name, arity, defaults as the body's)
            self.thunks.append(f"static A_CC AV {w}_f(AFunc *fn, int n, AV *a, ADict *kw) {{ return {w}(n, a, kw, fn->cells[0]->v); }}")
            self.store(s.name, self.hold(f"a_func_fast({t}, {w}_f)"))
            return
        for d in reversed(s.decorators or []):
            dv = self.expr(d)
            t2 = self.tmp()
            self.emit(f"{t2} = a_call({dv}, 1, &{t}, NULL);")
            t = t2
        self.store(s.name, t)

    def native_loop_table(self, nl):
        """The machine-code variants of a `parallel for` (aot/native_loops.py) as a C table: its number."""
        k = len(self.thunks)
        self.thunks.append("\n".join(f"extern int64_t {sym}(int64_t *);" for sym, _ in nl["variants"]) +
                           f"\nstatic const ANLoopVar nl_{k}[] = {{" +
                           ", ".join(f"{{{sym}, {cstr(code)}}}" for sym, code in nl["variants"]) + "};")
        return k

    def vk_wrapper(self, s, vk):
        """the C function of a @kernel: its SPIR-V through Vulkan (a_vk_kernel), the body per index otherwise"""
        code, st = vk
        k = len(self.thunks)
        words = [int.from_bytes(code[i:i + 4], "little") for i in range(0, len(code), 4)]
        from ..shader.types import size_align_std430
        kinds, offs = [], []
        off = 12
        bufs = {b[0]: b for b in st.buffers}
        for p in s.params[len(st.ids):]:
            if p.name in bufs:
                e = bufs[p.name][1]
                if e.kind not in ("f32", "i32"):
                    raise NativeError(f"GPU kernel {s.name}: Buffer[{e!r}] is not passed from Apsi yet", s)
                kinds.append("F" if e.kind == "f32" else "I")
                offs.append(0)
                continue
            t = dict(st.scalars).get(p.name)
            if t is None or t.kind not in ("f32", "i32"):
                raise NativeError(f"GPU kernel {s.name}: parameter {p.name} cannot be passed from Apsi yet", s)
            sz, al = size_align_std430(t)
            off = (off + al - 1) // al * al
            kinds.append("f" if t.kind == "f32" else "i")
            offs.append(off)
            off += sz
        written = "".join("1" if b[2] else "0" for b in st.buffers)
        lines = [f"static const uint32_t vkc_{k}[] = {{" + ", ".join(f"0x{w:08x}u" for w in words) + "};",
                 f"static const uint32_t vko_{k}[] = {{" + ", ".join(str(o) for o in offs or [0]) + "};",
                 f"static const AVkMeta vkm_{k} = {{{cstr(s.name)}, vkc_{k}, {len(code)}, {len(st.ids)}, "
                 f"{{{', '.join(str(x) for x in st.local_size)}}}, {off}, {len(kinds)}, {cstr(''.join(kinds))}, "
                 f"vko_{k}, {cstr(written)}}};",
                 f"static A_CC AV vkw_{k}(int n, AV *a, ADict *kw, AV self) {{",
                 f"    (void)kw; return a_vk_kernel(&vkm_{k}, n, a, a_getitem(self, a_int(0)));",
                 "}"]
        self.thunks.append("\n".join(lines))
        return f"vkw_{k}"

    def gpu_wrapper(self, s, parts):
        """The C function that runs a @gpu function's kernels on the card (a_gpu_kernels_run: every part, in order,
        or none) when the arguments match a variant and there is a card, and the ordinary compiled body (self[0])
        otherwise."""
        k = len(self.thunks)
        lines = []
        for pi, gk in enumerate(parts):
            for v, (ptx, code) in enumerate(gk["variants"]):
                chunks = [ptx[i:i + 4000] for i in range(0, len(ptx), 4000)]
                lines.append(f"static const char gk_ptx_{k}_{pi}_{v}[] =")
                lines.extend(f"    {cstr(c)}" for c in chunks)
                lines[-1] += ";"
            vars_ = ", ".join(f"{{gk_ptx_{k}_{pi}_{v}, {cstr(code)}}}" for v, (_, code) in enumerate(gk["variants"]))
            lines.append(f"static const AGkVar gk_vars_{k}_{pi}[] = {{{vars_}}};")
            written = "".join("1" if w else "0" for w in gk["written"])
            lines.append(f"static const AGk gk_{k}_{pi} = {{{cstr(s.name)}, {len(s.params)}, {len(gk['variants'])}, "
                         f"gk_vars_{k}_{pi}, {cstr(written)}, {gk['ret_red']}, {len(gk['red_types'])}, "
                         f"{cstr(gk['red_types'])}}};")
        lines.append(f"static const AGk *gk_{k}[] = {{{', '.join(f'&gk_{k}_{pi}' for pi in range(len(parts)))}}};")
        lines.append(f"static A_CC AV gpuw_{k}(int n, AV *a, ADict *kw, AV self) {{")
        lines.append(f"    if (n == {len(s.params)} && !kw) {{ AV r; if (a_gpu_kernels_run(gk_{k}, {len(parts)}, a, self, &r)) return r; }}")
        lines.append("    return a_call(a_getitem(self, a_int(0)), n, a, kw);")
        lines.append("}")
        self.thunks.append("\n".join(lines))
        return f"gpuw_{k}"

    def native_wrapper(self, s, nat):
        """The C function that calls an @native function's machine code with unboxed numbers when the arguments
        have the annotated types, and the ordinary compiled body (its `self`) otherwise."""
        from .llvm_native import error_codes
        k = len(self.thunks)
        cty = {"i": "int64_t", "b": "int64_t", "f": "double"}
        ret = {"i": "int64_t", "b": "int64_t", "f": "double", "n": "void"}[nat["ret"]]

        lines = []
        if not self.native_support:
            self.native_support = True
            lines.append("extern int64_t apsi_err[8];")
            lines.append("void *malloc(size_t); void free(void *);")
            lines.append("static _Noreturn void a_native_fail(const char *fn) {")
            lines.append("    int64_t code = apsi_err[0], x = apsi_err[3], y = apsi_err[4]; apsi_err[0] = 0;")
            lines.append("    switch (code) {")
            for code, fmt in error_codes().items():
                lines.append(f"    case {code}: a_error(\"RuntimeError\", {cstr(fmt)}, (long long)x, (long long)y);")
            lines.append("    }")
            lines.append("    a_error(\"RuntimeError\", \"native runtime error %lld in %s()\", (long long)code, fn);")
            lines.append("}")
        lines.append(f"static A_CC AV natw_{k}(int n, AV *a, ADict *kw, AV self) {{")
        lines.append(f"    if (n == {len(nat['kinds'])} && !kw) {{")
        for var in [nat] + list(nat.get("alts") or []):     # each compiled variant, in order: the first that fits
            kinds = var["kinds"]
            vret = {"i": "int64_t", "b": "int64_t", "f": "double", "n": "void"}[var["ret"]]
            def ct_of(x):
                if x in ("L", "M"):
                    return "double *, int64_t"
                if x == "K":
                    return "int64_t *, int64_t"
                if x[0] in "DW":
                    return ", ".join(["double *"] + ["int64_t"] * int(x[1:]))
                return cty[x]

            def arg_of(i, x):
                if x in ("L", "K", "M"):
                    return f"L{i}, ((AList *)a[{i}].o)->len"
                if x[0] in "DW":
                    return ", ".join([f"T{i}"] + [f"S{i}[{d}]" for d in range(int(x[1:]))])
                return f"a[{i}].{'f' if x == 'f' else 'i'}"
            vargs = ", ".join(ct_of(x) for x in kinds) or "void"
            self.thunks.append(f"extern {vret} {var['sym']}({vargs});")
            tests = " && ".join(f"(a_is(a[{i}], O_LIST) || a_is(a[{i}], O_TUPLE))" if x in ("L", "K") else
                                f"a_is(a[{i}], O_LIST)" if x == "M" else
                                f"a_tensor_f64_view(a[{i}], {int(x[1:])}, &T{i}, S{i})" if x[0] in "DW" else
                                f"a[{i}].t == {'T_INT' if x == 'i' else 'T_FLOAT' if x == 'f' else 'T_BOOL'}"
                                for i, x in enumerate(kinds))
            call = f"{var['sym']}(" + ", ".join(arg_of(i, x) for i, x in enumerate(kinds)) + ")"
            for i, x in enumerate(kinds):
                if x[0] in "DW":
                    lines.append(f"        double *T{i} = NULL; int64_t S{i}[8];")
            box = {"i": "a_int(r)", "b": "a_bool((int)r)", "f": "a_float(r)", "n": "A_NONE"}[var["ret"]]
            lines.append(f"        if ({tests or '1'}) {{")
            lines.append(f"            int ok = {'!apsi_native_off' if nat.get('auto') else '1'};")
            writ = [i for i, x in enumerate(kinds) if x[0] == "W"]
            for i, x in enumerate(kinds):     # a list read in place: every item of the type (else the next way)
                if x in ("L", "K", "M"):
                    ct, tag, fld = ("int64_t", "T_INT", "i") if x == "K" else ("double", "T_FLOAT", "f")
                    lines.append(f"            AList *l{i} = (AList *)a[{i}].o; {ct} *L{i} = l{i}->len ? &l{i}->v[0].{fld} : NULL;")
                    lines.append(f"            for (int64_t j = 0; ok && j < l{i}->len; j++) if (l{i}->v[j].t != {tag}) ok = 0;")
            lines.append("            if (ok) {")
            for i in [i for i, x in enumerate(kinds) if x == "M"]:   # a list it writes: its numbers kept
                lines.append(f"                int64_t m{i} = l{i}->len; double *B{i} = malloc(m{i} ? m{i} * 8 : 1);")
                lines.append(f"                if (!B{i}) return a_call(self, n, a, kw);")
                lines.append(f"                for (int64_t j = 0; j < m{i}; j++) B{i}[j] = l{i}->v[j].f;")
            for i in writ:                    # a tensor the function writes: kept, so a failure can be undone
                nd = int(kinds[i][1:])
                size = " * ".join(f"S{i}[{d}]" for d in range(nd)) or "1"
                lines.append(f"                size_t nb{i} = (size_t)({size}) * 8; void *B{i} = malloc(nb{i} ? nb{i} : 1);")
                lines.append(f"                if (!B{i}) return a_call(self, n, a, kw);")
                lines.append(f"                memcpy(B{i}, T{i}, nb{i});")
            lines.append("                apsi_err[0] = 0;")
            lines.append(f"                {'' if vret == 'void' else vret + ' r = '}{call};")
            mw = [i for i, x in enumerate(kinds) if x == "M"]
            if writ or mw:
                undo = " ".join(f"memcpy(T{i}, B{i}, nb{i});" for i in writ) + \
                    " ".join(f"for (int64_t j = 0; j < m{i}; j++) l{i}->v[j].f = B{i}[j];" for i in mw)
                frees = " ".join(f"free(B{i});" for i in writ + mw)
                lines.append(f"                if (apsi_err[0]) {{ {undo} }}")
                lines.append(f"                {frees}")
            if nat.get("auto"):
                from ..native.compiler import STACK_MARK
                from ..native.types import E_NORETURN
                lines.append(f"                if (apsi_err[0] == {E_NORETURN} && apsi_err[3] == {STACK_MARK}) {{ "
                             "apsi_err[0] = 0; apsi_native_off++; AV r = a_call(self, n, a, kw); apsi_native_off--; "
                             "return r; }")
                lines.append("                if (apsi_err[0]) { apsi_err[0] = 0; return a_call(self, n, a, kw); }")
            else:
                lines.append(f"                if (apsi_err[0]) a_native_fail({cstr(s.name)});")
            lines.append(f"                return {box};")
            lines.append("            }")
            lines.append("        }")
        lines.append("    }")
        lines.append("    return a_call(self, n, a, kw);")
        lines.append("}")
        self.thunks.append("\n".join(lines))
        return f"natw_{k}"

    def s_StructDef(self, s):
        fields = [f.name for f in s.fields]
        arr = ", ".join(cstr(x) for x in fields) or "NULL"
        c = self.tmp()
        self.emit(f"{{ static const char *fl[] = {{{arr}}}; {c} = a_class({cstr(s.name)}, A_NONE, 1, {len(fields)}, fl); }}")
        for f in s.fields:
            if f.default is not None:
                v = self.expr(f.default)
                self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(f.name)}, {v});")
        self.store(s.name, c)                   # methods see the struct by its name
        for m in s.methods:
            t0 = self.fn.t
            fv = self.make_function(m, m.params, None if m.is_expr else m.body, m.body if m.is_expr else None,
                                    f"{s.name}.{m.name}")
            self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(m.name)}, {fv});")
            self.fn.t = t0

    def class_scoped(self, e, cls_name, so_far):
        """e with each name the class body defined above it read from the class (Python: a class body sees its
        own names; functions and comprehensions inside it do not)"""
        if not so_far:
            return e

        def walk(x):
            if isinstance(x, A.Name):
                if x.id in so_far:
                    return A.Attr(A.Name(cls_name, line=x.line, col=x.col), x.id, None, line=x.line, col=x.col)
                return x
            if isinstance(x, (A.Lambda, A.ListComp, A.DictComp, A.SetComp, A.GenExp)):
                if isinstance(x, A.Lambda):
                    return x
                y = copy.copy(x)
                y.iter = walk(x.iter)                   # (only the first iterable is in the class's scope)
                return y
            if isinstance(x, A.AST):
                y = copy.copy(x)
                for f in x._fields:
                    setattr(y, f, walk(getattr(x, f)))
                return y
            if isinstance(x, list):
                return [walk(v) for v in x]
            if isinstance(x, tuple):
                return tuple(walk(v) for v in x)
            return x
        return walk(e)

    def s_ClassDef(self, s):
        if any(isinstance(b, A.Name) and b.id == "object" for b in s.bases) and "object" not in self.mod_scope.bound:
            # class C(object): every class starts from the root already (Python 2 style, common in libraries)
            s = copy.copy(s)
            s.bases = [b for b in s.bases if not (isinstance(b, A.Name) and b.id == "object")]
        if s.kwargs:                            # class C(metaclass=M) / class keywords: Python's object model
            raise NativeError(f"class {s.name}(... {', '.join(k for k, _ in s.kwargs)}=...): class keywords "
                              f"(metaclasses) need the Python host", s)
        if len(s.bases) > 1:                    # class C(A, B): a tuple of bases, ordered by C3 as in Python
            items = [self.hold(self.expr(b)) for b in s.bases]
            base = self.hold(f"a_tuple({len(items)}, (AV[]){{{', '.join(items)}}})")
        else:
            base = self.hold(self.expr(s.bases[0])) if s.bases else "A_NONE"
        fields = [x.name for x in s.body if isinstance(x, A.FieldDef)]
        has_init = any(isinstance(x, A.FnDef) and x.name == "__init__" for x in s.body)
        is_struct = int(bool(fields) and not has_init)
        arr = ", ".join(cstr(x) for x in fields) if is_struct else "NULL"
        c = self.tmp()
        self.emit(f"{{ static const char *fl[] = {{{arr or 'NULL'}}}; {c} = a_class({cstr(s.name)}, {base}, "
                  f"{is_struct}, {len(fields) if is_struct else 0}, fl); }}")
        self.store(s.name, c)
        so_far = set()                          # names the class body has defined (@name.setter reads them)
        for item in s.body:
            t0 = self.fn.t
            if isinstance(item, A.FnDef):
                fv = self.make_function(item, item.params, None if item.is_expr else item.body,
                                        item.body if item.is_expr else None, f"{s.name}.{item.name}")
                for d in reversed(item.decorators or []):
                    dname = d.id if isinstance(d, A.Name) else None
                    if dname in ("staticmethod",) and "staticmethod" not in self.mod_scope.bound:
                        continue                         # (with `use pycompat` it is a real staticmethod)
                    dv = self.expr(self.class_scoped(d, s.name, so_far))   # @packed.setter: the class's own
                    t2 = self.tmp()
                    self.emit(f"{t2} = a_call({dv}, 1, &{fv}, NULL);")
                    fv = t2
                self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(item.name)}, {fv});")
                so_far.add(item.name)
            elif isinstance(item, A.FieldDef):
                if item.value is not None:
                    v = self.expr(self.class_scoped(item.value, s.name, so_far))
                    self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(item.name)}, {v});")
                    so_far.add(item.name)
            elif isinstance(item, A.Let) and item.value is not None and len(item.targets) == 1 and \
                    isinstance(item.targets[0], str):
                v = self.expr(self.class_scoped(item.value, s.name, so_far))   # name = property(_get, _set)
                self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(item.targets[0])}, {v});")
                so_far.add(item.targets[0])
            elif isinstance(item, A.Assign) and isinstance(item.target, A.Name) and \
                    all(isinstance(t, A.Name) for t in (item.more or [])):
                v = self.hold(self.expr(self.class_scoped(item.value, s.name, so_far)))
                for t in [item.target] + list(item.more or []):      # e_add = e_sub = _bin: each of them
                    self.emit(f"a_dict_set(((AClass *){c}.o)->attrs, {self.k_str(t.id)}, {v});")
                    so_far.add(t.id)
            self.fn.t = t0
        if s.bases:                             # a base's __init_subclass__ (as Python, once the body is done)
            self.emit(f"a_class_ready({c});")
        for d in reversed(s.decorators or []):
            dv = self.expr(d)
            t2 = self.tmp()
            self.emit(f"{t2} = a_call({dv}, 1, &{c}, NULL);")
            self.store(s.name, t2)

    def s_Yield(self, s):
        if s.from_:
            src = self.hold(self.expr(s.value))
            it = self.tmp()
            cur = self.tmp()
            self.emit(f"{it} = a_iter({src});")
            self.emit(f"while (a_next({it}, &{cur})) a_yield({cur});")
            return
        v = self.expr(s.value) if s.value is not None else "A_NONE"
        self.emit(f"a_yield({v});")

    def e_Await(self, e):
        return self.hold(f"a_await({self.expr(e.value)})")

    def e_YieldExpr(self, e):
        if e.from_:                                   # r = yield from g(): g's return value
            return self.hold(f"a_yield_from({self.expr(e.value)})")
        v = self.expr(e.value) if e.value is not None else "A_NONE"
        return self.hold(f"a_yield({v})")

    _PTYPES = {"int": "a_is_int", "float": "a_is_float", "str": "a_is_str", "bool": "a_is_bool", "list": "a_is_list",
               "tuple": "a_is_tuple", "dict": "a_is_dict", "set": "a_is_set"}

    def s_Match(self, s):
        subj = self.hold(self.expr(s.subject))
        end = self.label("mend")
        for pat, guard, body in s.cases:
            fail = self.label("mfail")
            t0 = self.fn.t
            self.emit("{")
            self.fn.ind += 1
            self.pmatch(pat, subj, fail)
            if guard is not None:
                c = self.cond(guard)
                self.emit(f"if (!({c})) goto {fail};")
            self.block(body)
            self.emit(f"goto {end};")
            self.fn.ind -= 1
            self.emit("}")
            self.emit(f"{fail}:;")
            self.fn.t = t0
        self.emit(f"{end}:;")

    def dotted(self, name):
        parts = name.split(".")
        v = self.load(parts[0])
        for a in parts[1:]:
            v = self.hold(f"a_attrk({v}, {self.k_str(a)})")
        return v

    def pmatch(self, p, v, fail):
        k = p[0]
        if k == "wild":
            return
        if k == "capture":
            self.store(p[1], v)
            return
        if k == "as":
            self.pmatch(p[1], v, fail)
            self.store(p[2], v)
            return
        if k == "lit":
            lit = self.hold(self.expr(p[1]))
            op = "a_compare(OP_IS, " if isinstance(p[1], (A.NoneLit, A.Bool)) else "a_eq("
            self.emit(f"if (!{op}{v}, {lit})) goto {fail};")
            return
        if k == "value":
            val = self.dotted(p[1])
            self.emit(f"if (!a_eq({v}, {val})) goto {fail};")
            return
        if k == "or":
            ok = self.label("mor")
            for alt in p[1]:
                nxt = self.label("malt")
                self.pmatch(alt, v, nxt)
                self.emit(f"goto {ok};")
                self.emit(f"{nxt}:;")
            self.emit(f"goto {fail};")
            self.emit(f"{ok}:;")
            return
        if k == "seq":
            items = p[1]
            star = [i for i, x in enumerate(items) if x[0] == "star"]
            n = len(items) - len(star)
            self.emit(f"if (!(a_is({v}, O_LIST) || a_is({v}, O_TUPLE))) goto {fail};")
            ln = f"((AList *){v}.o)->len"
            self.emit(f"if ({ln} {'<' if star else '!='} {n}) goto {fail};")
            for i, x in enumerate(items):
                if x[0] == "star":
                    if x[1]:
                        after = len(items) - i - 1
                        sl = self.hold(f"a_slice(a_int({i}), a_int({ln} - {after}), A_NONE)")
                        self.store(x[1], f"a_list_of(a_getitem({v}, {sl}))")
                    continue
                idx = f"a_int({i})" if not star or i < star[0] else f"a_int({ln} - {len(items) - i})"
                el = self.hold(f"a_getitem({v}, {idx})")
                self.pmatch(x, el, fail)
            return
        if k == "map":
            self.emit(f"if (!a_is({v}, O_DICT)) goto {fail};")
            keys = []
            for key, sub in p[1]:
                kv = self.hold(self.dotted(key[1]) if isinstance(key, tuple) else self.expr(key))
                keys.append(kv)
                el = self.tmp()
                self.emit(f"if (!a_dict_get((ADict *){v}.o, {kv}, &{el})) goto {fail};")
                self.pmatch(sub, el, fail)
            if p[2]:
                rest = self.tmp()
                self.emit(f"{rest} = a_call(a_attrk({v}, {self.k_str('copy')}), 0, NULL, NULL);")
                for kv in keys:
                    self.emit(f"a_dict_del((ADict *){rest}.o, {kv});")
                self.store(p[2], rest)
            return
        if k == "class":
            name = p[1]
            if name in self._PTYPES and self.where(name)[0] == "builtin":
                self.emit(f"if (!a_match_type({v}, {cstr(name)})) goto {fail};")
                if p[2]:
                    self.pmatch(p[2][0], v, fail)
                return
            if name == "object" and "object" not in self.mod_scope.bound:
                pass                                           # object(x=…) / {x, y}: any value with these fields
            else:
                cls = self.dotted(name)
                self.emit(f"if (!a_isinstance({v}, {cls})) goto {fail};")
            for i, sub in enumerate(p[2]):
                el = self.hold(f"a_match_field({v}, {i})")
                self.pmatch(sub, el, fail)
            for an, sub in p[3]:
                el = self.tmp()
                self.emit(f"{el} = a_getattr({v}, {cstr(an)}); if ({el}.t == 255) goto {fail};")
                self.pmatch(sub, el, fail)
            return
        raise NativeError(f"unknown pattern {k}")

    def s_Raise(self, s):
        if s.value is None:
            self.emit("a_raise(a_exc);")
            return
        v = self.hold(self.expr(s.value))
        if getattr(s, "cause", None) is not None:          # raise X from Y: Y is X.__cause__
            c = self.expr(s.cause)
            self.emit(f"{v} = a_with_cause({v}, {c});")
        self.emit(f"a_raise({v});")

    def s_Assert(self, s):
        cond = s.cond
        if s.msg is None and isinstance(cond, A.Binary) and cond.op in ("==", "!=", "<", "<=", ">", ">=", "~="):
            # as apsi run: "assertion failed: 1 == 2" with the two values
            l = self.hold(self.expr(cond.left))
            r = self.hold(self.expr(cond.right))
            if cond.op == "~=":
                t = self.hold(f"a_call(a_global_builtin(\"op_approx\"), 2, (AV[]){{{l}, {r}}}, NULL)")
                test = f"a_test({t})"
            else:
                test = f"a_test(a_cmpv({CMPOPS[cond.op]}, {l}, {r}))"
            self.emit(f"if (!({test})) {{")
            self.fn.ind += 1
            m = self.hold(f"a_str(\"assertion failed: \")")
            m = self.hold(f"a_binop(OP_ADD, {m}, a_to_str({l}))")
            m = self.hold(f"a_binop(OP_ADD, {m}, a_str(\" {cond.op} \"))")
            m = self.hold(f"a_binop(OP_ADD, {m}, a_to_str({r}))")
            self.emit(f"a_raise(a_call(a_global_builtin(\"AssertionError\"), 1, (AV[]){{{m}}}, NULL));")
            self.fn.ind -= 1
            self.emit("}")
            return
        c = self.cond(cond)
        if s.msg is not None:
            self.emit(f"if (!({c})) {{")
            self.fn.ind += 1
            m = self.expr(s.msg)
            self.emit(f"a_raise(a_call(a_global_builtin(\"AssertionError\"), 1, (AV[]){{a_to_str({m})}}, NULL));")
            self.fn.ind -= 1
            self.emit("}")
        else:
            self.emit(f"if (!({c})) a_error(\"AssertionError\", \"assertion failed\");")

    def s_Del(self, s):
        for t in s.targets:
            if isinstance(t, A.Index):
                o = self.hold(self.expr(t.obj))
                i = self.index(t.index)
                self.emit(f"a_delitem({o}, {i});")
            elif isinstance(t, A.Name):
                self.store(t.id, "a_undef()")            # read again: NameError (UnboundLocalError in a function)
            elif isinstance(t, A.Attr):
                o = self.hold(self.expr(t.obj))
                self.emit(f"a_delattr({o}, {cstr(t.name)});")
            else:
                raise NativeError("cannot delete this", t)

    def s_Try(self, s):
        f = self.fn
        final = s.final_body or None
        if final:
            hf = self.label("hf")
            saved = self.tmp()
            self.emit(f"AHandler {hf};")
            self.emit(f"if (!A_TRY({hf})) {{")
            f.ind += 1
            f.trys.append((hf, final, "final"))
            self.try_except(s)
            f.trys.pop()
            self.emit(f"a_handler = {hf}.prev;")
            f.ind -= 1
            self.emit("} else {")
            f.ind += 1
            self.emit(f"{saved} = a_exc;")
            self.block(final)
            self.emit(f"a_raise({saved});")
            f.ind -= 1
            self.emit("}")
            self.block(final)
        else:
            self.try_except(s)

    def try_except(self, s):
        f = self.fn
        if not s.handlers:
            self.block(s.body)
            self.block(s.else_body or [])
            return
        h = self.label("h")
        self.emit(f"AHandler {h};")
        self.emit(f"if (!A_TRY({h})) {{")
        f.ind += 1
        f.trys.append((h, None, "except"))
        self.block(s.body)
        f.trys.pop()
        self.emit(f"a_handler = {h}.prev;")
        self.block(s.else_body or [])
        f.ind -= 1
        self.emit("} else {")
        f.ind += 1
        exc = self.tmp()
        self.emit(f"{exc} = a_exc;")
        first = True
        kpos = getattr(s, "kpos", None) or []
        for hi, (kinds, name, body) in enumerate(s.handlers):
            if not kinds:
                cond = "1"
            else:
                ks = kinds if isinstance(kinds, list) else [kinds]
                parts = []
                for ki, k in enumerate(ks):
                    if isinstance(k, str) and "." in k:          # except db.DatabaseError: a module's class
                        obj, *attrs = k.split(".")
                        node = A.Name(obj)
                        for at in attrs:
                            node = A.Attr(node, at)
                        kv = self.hold(self.expr(node))
                    else:
                        kv = self.load(k) if isinstance(k, str) else self.expr(k)
                    if isinstance(k, str) and self.where(k.split(".")[0])[0] != "builtin":
                        at = kpos[hi][ki] if hi < len(kpos) and ki < len(kpos[hi]) else (0, 0)
                        parts.append(f"a_exc_matches_named({exc}, {kv}, {cstr(k)}, {(at[0] << 12) | min(at[1], 4095)})")
                    else:
                        parts.append(f"a_exc_matches({exc}, {kv})")
                cond = " || ".join(parts)
            self.emit(f"{'if' if first else '} else if'} ({cond}) {{")
            f.ind += 1
            if name:
                self.store(name, exc)
            self.emit(f"a_exc = {exc};")
            self.block(body)
            f.ind -= 1
            first = False
        self.emit("} else {")
        self.emit(f"    a_raise({exc});")
        self.emit("}")
        f.ind -= 1
        self.emit("}")

    def s_With(self, s):
        """with M as v: body  ==  v = M.__enter__(); body; M.__exit__(...), as Python: an exception reaches
        __exit__(type, value, none) and is swallowed when it returns true; a normal end, return or break calls
        __exit__(none, none, none)."""
        if len(s.items) != 1:
            body = s.body
            for item in reversed(s.items[1:]):
                body = [A.With([item], body, s.is_async)]
            return self.s_With(A.With([s.items[0]], body, s.is_async))
        e, target = s.items[0]
        self.n_with = getattr(self, "n_with", 0) + 1
        k = self.n_with
        m, ok, ex = f"__with_mgr{k}", f"__with_ok{k}", f"__with_exc{k}"
        for nm in (m, ok, ex):
            self.fn.scope.bind(nm)
        mgr = self.hold(self.expr(e))
        self.store(m, mgr)
        val = self.tmp()
        aw = "await " if s.is_async else ""            # async with: __aenter__ / __aexit__, each awaited
        enter, leave = ("__aenter__", "__aexit__") if s.is_async else ("__enter__", "__exit__")
        call = f"a_call(a_attrk({mgr}, {self.k_str(enter)}), 0, NULL, NULL)"
        self.emit(f"{val} = {f'a_await({call})' if s.is_async else call};")
        if target is not None:
            self.assign_pattern(target, val) if not isinstance(target, A.AST) else self.assign_target(target, val)
        tmpl = _own_parse(f"""{ok} = true
try:
    pass
except BaseException as {ex}:
    {ok} = false
    if not ({aw}{m}.{leave}({ex}.__class__, {ex}, none)):
        raise
finally:
    if {ok}:
        {aw}{m}.{leave}(none, none, none)
""").body
        tmpl = [t for t in tmpl if not isinstance(t, A.Declare)]
        tmpl[1].body = s.body
        for st in tmpl:
            self.stmt(st)

    # ---- expressions: each returns a C expression; anything allocated is first put in a slot
    def expr(self, e):
        return getattr(self, "e_" + type(e).__name__, self.e_unknown)(e)

    def e_unknown(self, e):
        raise NativeError(f"'{type(e).__name__}' is not supported by the native backend yet", e)

    def e_Num(self, e):
        v = e.value
        if e.unit is not None:
            text, scale, dim = e.unit
            if dim.dimensionless:
                return f"a_float({float(v * scale)!r})"
            key = ("q", float(v * scale), self.dim_c(dim), text, float(scale))
            if key not in self.consts:
                self.consts[key] = len(self.consts)
                self.const_init.append(f"K[{self.consts[key]}] = a_qty({float(v * scale)!r}, "
                                       f"(const int16_t[]){self.dim_c(dim)}, {cstr(text)}, {float(scale)!r});")
            return f"K[{self.consts[key]}]"
        if isinstance(v, bool):
            return f"a_bool({int(v)})"
        if isinstance(v, int):
            if not -(2 ** 63) <= v < 2 ** 63:         # a big Int: made once at start-up, as any constant
                key = ("big", v)
                if key not in self.consts:
                    self.consts[key] = len(self.consts)
                    self.const_init.append(f'K[{self.consts[key]}] = a_big_parse("{v}");')
                return f"K[{self.consts[key]}]"
            return f"a_int({v}LL)" if abs(v) > 2 ** 31 else f"a_int({v})"
        f = float(v)
        if f != f:
            return "a_float(NAN)"
        if f in (float("inf"), float("-inf")):
            return "a_float(INFINITY)" if f > 0 else "a_float(-INFINITY)"
        return f"a_float({f!r})"

    @staticmethod
    def dim_c(dim):
        out = []
        for x in dim:
            y = x * 60
            if y.denominator != 1:
                raise NativeError("a unit exponent must be a multiple of 1/60 natively")
            out.append(str(int(y)))
        return "{" + ", ".join(out) + "}"

    def e_As(self, e):
        v = self.expr(e.expr)
        text, scale, dim = e.unit
        return self.hold(f"a_as_unit({v}, (const int16_t[]){self.dim_c(dim)}, {cstr(text)}, {float(scale)!r})")

    def e_Str(self, e):
        return self.k_str(e.value)

    def e_Bytes(self, e):
        b = bytes(e.value)
        key = ("y", b)
        if key not in self.consts:
            self.consts[key] = len(self.consts)
            lit = "".join(f"\\{ch:03o}" for ch in b)
            self.const_init.append(f'K[{self.consts[key]}] = a_bytes("{lit}", {len(b)});')
        return f"K[{self.consts[key]}]"

    def e_Bool(self, e):
        return f"a_bool({int(e.value)})"

    def e_NoneLit(self, e):
        return "A_NONE"

    def e_Name(self, e):
        if e.id == "__name__" and self.where("__name__")[0] in ("builtin", "global") and "__name__" not in self.mod_scope.bound:
            return self.k_str("__main__" if self.mod_id in (0, None) else os.path.splitext(os.path.basename(self.mod_info[self.mod_id][0]))[0])
        if e.id == "__file__" and "__file__" not in self.mod_scope.bound and self.where("__file__")[0] in ("builtin", "global"):
            # the main module: the program's own file where it runs (Python's __main__.__file__ is absolute);
            # a module it imports: its source file where it was when the program was built
            if self.mod_id in (0, None):
                return self.hold("a_exe_path()")
            path = self.filename if self.mod_id in (0, None) else self.mod_info[self.mod_id][0]
            return self.k_str(os.path.abspath(path))
        return self.load(e.id, e)

    def e_FStr(self, e):
        parts = []
        for p in e.parts:
            if isinstance(p, str):
                parts.append(self.k_str(p))
                continue
            ex, spec = p[0], p[1]
            conv = p[2] if len(p) > 2 else None
            v = self.hold(self.expr(ex))
            if conv == "r":
                v = self.hold(f"a_repr({v})")
            elif conv == "s":
                v = self.hold(f"a_to_str({v})")
            if isinstance(spec, A.FStr):
                sv = self.hold(self.expr(spec))
                v = self.hold(f"a_fmt_spec({v}, {sv})")
            elif spec:
                v = self.hold(f"a_format({v}, {cstr(spec)})")
            parts.append(v)
        if not parts:
            return self.k_str("")
        base = self.block_of(parts)
        t = self.tmp()
        self.emit(f"{t} = a_concat_strs({len(parts)}, &{base});")
        return t

    def block_of(self, vals):
        """Copy values into consecutive slots; returns the first slot."""
        f = self.fn
        base = f.t
        f.t += len(vals)
        f.tmax = max(f.tmax, f.t)
        for i, v in enumerate(vals):
            self.emit(f"S[T+{base + i}] = {v};")
        return f"S[T+{base}]"

    def e_Unary(self, e):
        v = self.expr(e.operand)
        if e.op == "not":
            return f"a_bool(!a_test({v}))"
        op = {"-": "OP_NEG", "+": "OP_POS", "~": "OP_INV"}[e.op]
        if e.op == "-" and isinstance(e.operand, A.Num) and e.operand.unit is None:
            return self.e_Num(A.Num(-e.operand.value, None, None))
        return self.hold(f"a_unop({op}, {v})")

    def e_Binary(self, e):
        a = self.hold(self.expr(e.left))
        b = self.expr(e.right)
        return self._binary(e, a, b)

    def _binary(self, e, a, b):
        hold = self.hold
        if (e.op in BINOPS or e.op in ("<", "<=", ">", ">=")):
            def hold(v):
                return self.hold_at(e, v)
        fresh = (isinstance(e.left, A.Binary) and e.left.op in ("+", "-", "*", "/")) or \
            (isinstance(e.left, A.Unary) and e.left.op == "-" and not isinstance(e.left.operand, A.Num))
        if fresh and e.op in ("+", "-", "*", "/"):
            # the left side was just made by an operator and nothing else holds it: reuse its buffer
            return hold(f"a_binop_tmp({BINOPS[e.op]}, {a}, {b})")
        if e.op in FAST_BIN:
            return hold(f"{FAST_BIN[e.op]}({a}, {b})")
        if e.op in ("<", "<=", ">", ">=", "==", "!="):
            return hold(f"a_cmpv({CMPOPS[e.op]}, {a}, {b})")
        if e.op in CMPOPS:
            return hold(f"a_bool({self.cmp_code(e.op, a, b)})")
        if e.op in ("~=", "±"):           # a ~= b: equal within 1e-6 (relative); a ± b: a measurement (use uncertain)
            c = A.Call(A.Name("op_approx" if e.op == "~=" else "plusminus"), [e.left, e.right], [])
            c.line, c.col = e.line, e.col
            c.func.line, c.func.col = e.line, e.col
            return self.expr(c)
        if e.op not in BINOPS:
            raise NativeError(f"operator {e.op} is not supported natively", e)
        return hold(f"a_binop({BINOPS[e.op]}, {a}, {b})")

    def cmp_code(self, op, a, b):
        if op in FAST_CMP:
            return f"{FAST_CMP[op]}({a}, {b})"
        return f"a_compare({CMPOPS[op]}, {a}, {b})"

    def e_Chain(self, e):
        r = self.tmp()
        end = self.label("ch")
        self.emit(f"{r} = a_bool(0);")
        self.emit("do {")
        self.fn.ind += 1
        a = self.hold(self.expr(e.operands[0]))
        for op, x in zip(e.ops, e.operands[1:]):
            b = self.hold(self.expr(x))
            self.emit(f"if (!{self.cmp_code(op, a, b)}) break;")
            a = b
        self.emit(f"{r} = a_bool(1);")
        self.fn.ind -= 1
        self.emit("} while (0);")
        del end
        return r

    def e_Logic(self, e):
        r = self.tmp()
        a = self.expr(e.left)
        self.emit(f"{r} = {a};")
        self.emit(f"if ({'' if e.op == 'and' else '!'}a_test({r})) {{")
        self.fn.ind += 1
        t0 = self.fn.t
        b = self.expr(e.right)
        self.emit(f"{r} = {b};")
        self.fn.t = t0
        self.fn.ind -= 1
        self.emit("}")
        return r

    def e_IfExpr(self, e):
        r = self.tmp()
        c = self.cond(e.cond)
        self.emit(f"if ({c}) {{")
        self.fn.ind += 1
        t0 = self.fn.t
        self.emit(f"{r} = {self.expr(e.a)};")
        self.fn.t = t0
        self.fn.ind -= 1
        self.emit("} else {")
        self.fn.ind += 1
        self.emit(f"{r} = {self.expr(e.b)};")
        self.fn.t = t0
        self.fn.ind -= 1
        self.emit("}")
        return r

    def cond(self, e):
        """A C int expression for a condition."""
        if isinstance(e, A.Binary) and e.op in CMPOPS:
            a = self.hold(self.expr(e.left))
            b = self.expr(e.right)
            return self.cmp_code(e.op, a, b)
        if isinstance(e, A.Unary) and e.op == "not":
            return f"!({self.cond(e.operand)})"
        if isinstance(e, A.Bool):
            return str(int(e.value))
        return f"a_test({self.expr(e)})"

    def e_NamedExpr(self, e):
        v = self.hold(self.expr(e.value))
        self.store(e.name, v)
        return v

    def e_ListLit(self, e):
        return self.seq(e.items, "a_list")

    def e_TupleLit(self, e):
        return self.seq(e.items, "a_tuple")

    def seq(self, items, ctor):
        if any(isinstance(x, A.Spread) for x in items):
            t = self.tmp()
            self.emit(f"{t} = a_list(0, NULL);")
            for x in items:
                if isinstance(x, A.Spread):
                    v = self.expr(x.value)
                    self.emit(f"a_inplace(OP_ADD, {t}, {v});")
                else:
                    v = self.expr(x)
                    self.emit(f"a_list_append((AList *){t}.o, {v});")
            if ctor == "a_tuple":
                self.emit(f"{t}.o->kind = O_TUPLE;")
            return t
        if not items:
            return self.hold(f"{ctor}(0, NULL)")
        vals = [self.hold(self.expr(x)) for x in items]
        base = self.block_of(vals)
        return self.hold(f"{ctor}({len(items)}, &{base})")

    def e_SetLit(self, e):
        t = self.tmp()
        self.emit(f"{t} = a_set();")
        for x in e.items:
            if isinstance(x, A.Spread):
                v = self.hold(self.expr(x.value))
                it = self.tmp()
                cur = self.tmp()
                self.emit(f"{it} = a_iter({v}); while (a_next({it}, &{cur})) a_dict_set((ADict *){t}.o, {cur}, A_NONE);")
            else:
                v = self.expr(x)
                self.emit(f"a_dict_set((ADict *){t}.o, {v}, A_NONE);")
        return t

    def e_DictLit(self, e):
        t = self.tmp()
        self.emit(f"{t} = a_dict();")
        for k, v in e.pairs:
            if k is None or isinstance(k, A.Spread):          # **other
                src = v if k is None else k.value
                if isinstance(src, A.Spread):
                    src = src.value
                sv = self.expr(src)
                self.emit(f"a_inplace(OP_OR, {t}, {sv});")
                continue
            kv = self.hold(self.expr(k))
            vv = self.expr(v)
            self.emit(f"a_dict_set((ADict *){t}.o, {kv}, {vv});")
        return t

    def comp_loops(self, e, inner):
        """Emit the nested loops of a comprehension; inner() emits the innermost body."""
        clauses = [(e.targets, e.iter, e.cond)] + list(e.more or [])
        opened = 0
        for targets, it, cond in clauses:
            src = self.hold(self.expr(it))
            itv = self.tmp()
            cur = self.tmp()
            self.emit(f"{itv} = a_iter({src});")
            self.emit("for (;;) {")
            self.fn.ind += 1
            opened += 1
            self.emit(f"if (!a_next({itv}, &{cur})) break;")
            self.bind_for(targets, cur)
            if cond is not None:
                c = self.cond(cond)
                self.emit(f"if (!({c})) continue;")
        t0 = self.fn.t
        inner()
        self.fn.t = t0
        for _ in range(opened):
            self.fn.ind -= 1
            self.emit("}")

    def e_ListComp(self, e):
        r = self.tmp()
        self.emit(f"{r} = a_list(0, NULL);")
        self.comp_loops(e, lambda: self.emit(f"a_list_append((AList *){r}.o, {self.expr(e.elem)});"))
        return r

    def e_GenExp(self, e):
        # natively a generator expression is evaluated eagerly; what it gives is an iterator (next() works)
        return self.hold(f"a_iter({self.e_ListComp(e)})")

    def e_SetComp(self, e):
        r = self.tmp()
        self.emit(f"{r} = a_set();")
        self.comp_loops(e, lambda: self.emit(f"a_dict_set((ADict *){r}.o, {self.expr(e.elem)}, A_NONE);"))
        return r

    def e_DictComp(self, e):
        r = self.tmp()
        self.emit(f"{r} = a_dict();")

        def inner():
            k = self.hold(self.expr(e.key))
            v = self.expr(e.value)
            self.emit(f"a_dict_set((ADict *){r}.o, {k}, {v});")
        self.comp_loops(e, inner)
        return r

    def e_Lambda(self, e):
        return self.make_function(e, e.params, None, e.body, "<lambda>")

    def e_Range(self, e):
        a = self.hold(self.expr(e.start))
        b = self.expr(e.end)
        return self.hold(f"a_range_val({a}, {b}, {int(bool(e.inclusive))})")

    def e_Attr(self, e):
        if isinstance(e.obj, A.Name) and e.obj.id == "u" and "u" not in self.mod_scope.bound and \
                (self.fn.scope.kind != "fn" or ("u" not in self.fn.scope.bound and "u" not in self.fn.scope.free)):
            from ..units import lookup_unit                    # u.km: the unit itself, as a constant
            found = lookup_unit(e.name)
            if found is None:
                raise NativeError(f"unknown unit u.{e.name}", e)
            scale, dim = found
            return self.e_Num(A.Num(1, "1", (e.name, scale, dim)))
        if self.is_super(e.obj):                        # super().name as a value
            return self.super_attr(e.obj, e.name, e)
        direct = self.py_mod_check(e)
        if direct is not None:
            return self.hold(direct)
        o = self.expr(e.obj)
        return self.hold_at(e, f"a_attrk({o}, {self.k_str(e.name)})", getattr(e, "ncol", None) or e.col)

    def index(self, ix):
        if isinstance(ix, A.Slice):
            lo = self.hold(self.expr(ix.lo) if ix.lo is not None else "A_NONE")
            hi = self.hold(self.expr(ix.hi) if ix.hi is not None else "A_NONE")
            st = self.expr(ix.step) if ix.step is not None else "A_NONE"
            return self.hold(f"a_slice({lo}, {hi}, {st})")
        if isinstance(ix, A.TupleLit):
            return self.e_TupleLit(ix)
        return self.expr(ix)

    @staticmethod
    def _pair(ix):
        """x[i, j] with two plain indices (no slices, no spreads): the runtime reads 2-d tensors without a tuple."""
        return isinstance(ix, A.TupleLit) and len(ix.items) == 2 and \
            not any(isinstance(x, (A.Slice, A.Spread)) for x in ix.items)

    def e_Index(self, e):
        o = self.hold(self.expr(e.obj))
        if self._pair(e.index):
            i = self.hold(self.expr(e.index.items[0]))
            j = self.hold(self.expr(e.index.items[1]))
            return self.hold_at(e, f"a_getitem2({o}, {i}, {j})")
        i = self.index(e.index)
        return self.hold_at(e, f"a_getitem({o}, {i})")

    def e_Slice(self, e):
        return self.index(e)

    def ffi_types(self, node):
        return isinstance(node, A.Name) and node.id in FFI and self.where(node.id)[0] in ("builtin", "global") \
            and node.id not in self.mod_scope.bound

    def e_Call(self, e):
        """A call; when it is not where its statement starts, the frame's position is set to the call just before
        it runs (after its arguments) and back to the statement after it, so an error inside it points at the call
        itself (several calls on one line: the one that failed)."""
        ln, cl = A.err_pos(e)
        pos = (ln << 12) | min(cl or 0, 4095) if ln else None
        stmt = getattr(self, "stmt_pos", None)
        n0 = len(self.fn.lines)
        r = self._e_call(e)
        if pos is not None and stmt is not None and pos != stmt and len(self.fn.lines) > n0:
            last = self.fn.lines.pop()
            ind = "    " * self.fn.ind
            self.fn.lines.append(f"{ind}fr.pos = {pos};")
            self.fn.lines.append(last)
            self.fn.lines.append(f"{ind}fr.pos = {stmt};")
        return r

    def _e_call(self, e):
        f = e.func
        if isinstance(f, A.Name) and f.id in ("str", "len") and len(e.args) == 1 and not e.kwargs and \
                not isinstance(e.args[0], A.Spread) and \
                self.where(f.id)[0] == "builtin":    # the built-in itself: common kinds without the call
            x = self.hold(self.expr(e.args[0]))
            return self.hold(f"a_{f.id}1({x}, {self.k_builtin(f.id)})")
        # pyimport("asyncio") / pyimport("math") / pyfrom("collections", "Counter"): the native stand-ins (lib/_py)
        if isinstance(f, A.Name) and f.id in ("pyimport", "pyfrom", "pystar") and f.id not in self.mod_scope.bound \
                and len(e.args) >= 1 and isinstance(e.args[0], A.Str) and e.args[0].value in PY_NATIVE \
                and (f.id == "pyimport" and len(e.args) == 1 or f.id == "pyfrom" and len(e.args) == 2
                     and isinstance(e.args[1], A.Str)
                     or f.id == "pystar" and all(isinstance(x, A.Str) for x in e.args[1:])):
            r = self.resolve_use(A.Use(e.args[0].value, None, None, True))
            self.py_need(e.args[0].value, e)
            mid, cname, pub = self.local_module(r[1])
            self.emit(f"if (!M[{mid}]) {{ M[{mid}] = 1; {cname}(NULL, 0, NULL, NULL); }}")
            if f.id == "pyfrom":
                n = e.args[1].value
                if n not in pub:      # not in the native stand-in: Python's own, through the bridge
                    return self.bridge_call("py_from", [self.k_str(e.args[0].value), self.k_str(n)],
                                            f"pyfrom({e.args[0].value!r}, {n!r})")
                return self.hold(f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})")
            if f.id == "pystar":                       # from math import *: the names, in order
                vals = []
                for a in e.args[1:]:
                    if a.value not in pub:
                        vals.append(self.hold(self.bridge_call("py_from", [self.k_str(e.args[0].value), self.k_str(a.value)],
                                                               f"pyfrom({e.args[0].value!r}, {a.value!r})")))
                        continue
                    vals.append(self.hold(f"a_gload(G[{self.gslot(a.value, mid)}], {cstr(a.value)})"))
                t = self.tmp()
                self.emit(f"{{ AV it[] = {{{', '.join(vals) or 'A_NONE'}}}; {t} = a_tuple({len(vals)}, it); }}")
                return t
            return self.module_obj(e.args[0].value, [(n, f"a_gload(G[{self.gslot(n, mid)}], {cstr(n)})") for n in pub])
        if isinstance(f, A.Name) and f.id in ("pyimport", "pyfrom") and f.id not in self.mod_scope.bound and \
                len(e.args) == (1 if f.id == "pyimport" else 2) and all(isinstance(x, A.Str) for x in e.args):
            # any other Python module: through the bridge (lib/_py/_bridge.apsi: a Python process beside the program,
            # its objects used from Apsi); apsi run still gives such a program to the Python host
            what = e.args[0].value
            self.py_needed.append(f"{f.id}({what!r})")
            vals = [self.hold(self.expr(x)) for x in e.args]
            r = self.resolve_use(A.Use("_bridge", None, None, True))
            mid, cname, pub = self.local_module(r[1])
            self.emit(f"if (!M[{mid}]) {{ M[{mid}] = 1; {cname}(NULL, 0, NULL, NULL); }}")
            fn = "py_import" if f.id == "pyimport" else "py_from"
            fv = self.hold(f"a_gload(G[{self.gslot(fn, mid)}], {cstr(fn)})")
            t = self.tmp()
            self.emit(f"{{ AV it[] = {{{', '.join(vals)}}}; {t} = a_call({fv}, {len(vals)}, it, NULL); }}")
            return t
        if isinstance(f, A.Name) and f.id in ("pyimport", "pyfrom", "pymodule", "pystar") and f.id not in self.mod_scope.bound:
            # a Python module: an error if the built program gets here; apsi run gives such a program to the host
            what = e.args[0].value if e.args and isinstance(e.args[0], A.Str) else "a module"
            for x in e.args:
                self.expr(x)
            self.py_needed.append(f"{f.id}({what!r})")
            msg = f"{f.id}({what!r}) uses a Python module: a native program has none; run it with apsi run"
            return self.hold(f"(a_error(\"RuntimeError\", \"%s\", {cstr(msg)}), A_NONE)")
        # cload("file.c"): a C / C++ source next to the program is compiled into it
        if isinstance(f, A.Name) and f.id == "cload" and "cload" not in self.mod_scope.bound and len(e.args) == 1 \
                and isinstance(e.args[0], A.Str):
            from .csource import is_source
            path = e.args[0].value
            if is_source(path):
                full = path if os.path.isabs(path) else os.path.join(self.base_dir, path)
                if not os.path.isfile(full):
                    raise NativeError(f"cload: no such C/C++ file '{path}'", e)
                if full not in self.c_sources:
                    self.c_sources.append(os.path.abspath(full))
                # compiled in, and still allowed only with --allow-ffi, as apsi run allows cload()
                return self.hold(f"(a_need(A_PERM_FFI, {cstr('cload(' + chr(34) + path + chr(34) + ')')}), a_cload(NULL))")
            return self.hold(f"a_cload({cstr(path)})")
        # lib.fn("name", [types], result): a typed C caller made at compile time (the C compiler gets the ABI right)
        if isinstance(f, A.Attr) and f.name == "fn" and len(e.args) >= 2 and isinstance(e.args[0], A.Str) and \
                isinstance(e.args[1], A.ListLit) and all(self.ffi_types(x) for x in e.args[1].items) and \
                (len(e.args) < 3 or self.ffi_types(e.args[2])):
            argt = [x.id for x in e.args[1].items]
            rett = e.args[2].id if len(e.args) >= 3 else "f64"
            if any(t == "void" for t in argt):
                raise NativeError("void is only a result type", e)
            k = len(self.thunks)
            proto = ", ".join(FFI[t][0] for t in argt) or "void"
            conv = ", ".join(FFI[t][1].format(f"a[{i}]") for i, t in enumerate(argt))
            name = e.args[0].value
            lines = [f"static A_CC AV cthunk{k}(int n, AV *a, ADict *kw, AV self) {{",
                     f"    (void)kw; if (n != {len(argt)}) a_error(\"TypeError\", \"{name}() takes {len(argt)} arguments, %d given\", n);",
                     f"    {FFI[rett][0]} (*fp)({proto}) = ({FFI[rett][0]} (*)({proto}))(intptr_t)self.i;"]
            if rett == "void":
                lines += [f"    fp({conv});", "    return A_NONE;", "}"]
            else:
                lines += [f"    {FFI[rett][0]} r = fp({conv});", f"    return {FFI[rett][2].format('r')};", "}"]
            self.thunks.append("\n".join(lines))
            lib = self.hold(self.expr(f.obj))
            return self.hold(f"a_builtin({cstr(name)}, cthunk{k}, a_int((int64_t)(intptr_t)a_csym({lib}, {cstr(name)})))")
        meth = None
        # super().name(...) inside a method
        if isinstance(f, A.Attr) and self.is_super(f.obj):
            fv = self.super_attr(f.obj, f.name, e)
        elif isinstance(f, A.Attr) and not (isinstance(f.obj, A.Name) and f.obj.id == "u"):
            # obj.method(...): a method found on the class is called with obj first, without making a bound method
            direct = self.py_mod_check(f)
            if direct is not None:
                fv = self.hold(direct)
            else:
                meth = (self.hold(self.expr(f.obj)), self.k_str(f.name))
                fv = None
        else:
            fv = self.hold(self.expr(f))
        if fv is None and (any(isinstance(a, A.Spread) for a in e.args) or any(k is None for k, _ in e.kwargs)):
            fv = self.hold(f"a_attrk({meth[0]}, {meth[1]})")
            meth = None
        dspread = [a.value for a in e.args if isinstance(a, A.Spread) and a.double]
        pargs = [a for a in e.args if not (isinstance(a, A.Spread) and a.double)]
        spread = any(isinstance(a, A.Spread) for a in pargs) or any(k is None for k, _ in e.kwargs) or dspread
        if spread:
            lst = self.seq(pargs, "a_tuple") if pargs else self.hold("a_tuple(0, NULL)")
            kw = "A_NONE"
            if e.kwargs or dspread:
                pairs = [(None if k is None else A.Str(k), v) for k, v in e.kwargs] + [(None, d) for d in dspread]
                kw = self.e_DictLit(A.DictLit(pairs))
            return self.hold(f"a_call_spread({fv}, {lst}, {kw})")
        kw = "NULL"
        if e.kwargs:
            d = self.e_DictLit(A.DictLit([(A.Str(k), v) for k, v in e.kwargs]))
            kw = f"(ADict *){d}.o"
        if not e.args:
            if meth is not None:
                return self.hold(f"a_callattr({meth[0]}, {meth[1]}, 0, NULL, {kw})")
            return self.hold(f"a_call({fv}, 0, NULL, {kw})")
        f_ = self.fn
        base = f_.t
        f_.t += len(e.args)
        f_.tmax = max(f_.tmax, f_.t)
        for i, a in enumerate(e.args):
            v = self.expr(a)
            self.emit(f"S[T+{base + i}] = {v};")
        if meth is not None:
            return self.hold(f"a_callattr({meth[0]}, {meth[1]}, {len(e.args)}, &S[T+{base}], {kw})")
        return self.hold(f"a_call({fv}, {len(e.args)}, &S[T+{base}], {kw})")

    def is_super(self, e):
        """super() or super(Class, obj), and `super` is the built-in"""
        return isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.id == "super" and \
            len(e.args) in (0, 2) and not e.kwargs and "super" not in self.mod_scope.bound

    def super_attr(self, call, name, node):
        if call.args:                                    # super(Class, obj): Class's next in type(obj)'s order
            c = self.hold(self.expr(call.args[0]))
            o = self.hold(self.expr(call.args[1]))
            return self.hold(f"a_super_attr({o}, {c}, {cstr(name)})")
        cls_name, self_name = self.method_owner(node)
        return self.hold(f"a_super_attr({self.load(self_name)}, {self.load(cls_name)}, {cstr(name)})")

    def method_owner(self, node):
        """For super(): the class being defined and the method's first parameter."""
        sc = self.fn.scope
        n = sc.node
        owner = None
        for s in self.analyzer.scopes.values():
            if s.kind == "class":
                body = s.node.body if isinstance(s.node, A.ClassDef) else s.node.methods
                if any(x is n for x in body):
                    owner = s.node.name
        if owner is None or not getattr(n, "params", None):
            raise NativeError("super() outside a method", node)
        return owner, n.params[0].name

    def e_Spread(self, e):
        raise NativeError("*x is only allowed in calls and literals", e)


def _pat_names(p):
    """the names a for / comprehension target binds"""
    if isinstance(p, str):
        return [p]
    if isinstance(p, tuple) and len(p) == 2 and p[0] == "*":
        return _pat_names(p[1])
    if isinstance(p, (list, tuple)):
        return [n for x in p for n in _pat_names(x)]
    return []


def _own_parse(text):
    """A parsed tree this compiler may change (comprehension names are renamed in place): a copy, so the tree the
    parser keeps for others (apsi run in this process, the on-disk compile cache) never sees those changes."""
    import copy
    from ..parser import parse
    return copy.deepcopy(parse(text))


_SHAPE_TENSORS = ("Tensor", "Vec", "Mat", "Matrix", "Vec2", "Vec3", "Vec4")
_SHAPE_DTYPES = ("f16", "f32", "f64", "i32", "i64", "bool", "bf16", "fp8_e4m3", "fp8_e5m2", "fp6_e3m2", "fp6_e2m3",
                 "fp4_e2m1", "int8", "int4", "fp8", "bf8", "fp4", "fp6", "i16", "u8", "u16", "u32", "u64", "c64", "c128")


def shape_syms(node):
    """The size names of a function: fn f[B](...) and the lower-case names in its parameters' tensor types
    (x: Tensor[n, f64] binds n to len(x)), as the checker reads them."""
    out = list(getattr(node, "shape_params", None) or [])
    if not isinstance(node, A.FnDef):
        return out
    pn = [p.name for p in node.params or [] if isinstance(p, A.Param)]
    for p in node.params or []:
        t = getattr(p, "type", None) if isinstance(p, A.Param) else None
        if isinstance(t, A.TName) and t.name in _SHAPE_TENSORS:
            for a in t.args or []:
                if isinstance(a, A.TName) and not a.args and a.name and "a" <= a.name[0] <= "z" \
                        and a.name not in _SHAPE_DTYPES and a.name not in out and a.name not in pn:
                    out.append(a.name)
    return out


_SHADER_DECOS = ("kernel", "vertex", "fragment")


def _shader_kind(fd):
    for d in fd.decorators or []:
        n = d.func.id if isinstance(d, A.Call) and isinstance(d.func, A.Name) else d.id if isinstance(d, A.Name) else None
        if n in _SHADER_DECOS:
            return n
    return None


def _gpu_shaders(prog):
    """id(FnDef) -> (SPIR-V bytes, Stage) of the program's @kernel / @vertex / @fragment functions (apsi/shader)"""
    fds = [st for st in prog.body if isinstance(st, A.FnDef) and _shader_kind(st)]
    if not fds:
        return {}
    from ..shader import library_source, parse_program
    from ..shader.lang import Front
    from ..shader.spirv import compile_stage
    lib = parse_program(library_source()).body if library_source().strip() else []
    names = {st.name for st in prog.body if isinstance(st, A.FnDef)}
    fr = Front(A.Program([st for st in prog.body if isinstance(st, (A.FnDef, A.StructDef))] +
                         [x for x in lib if not (isinstance(x, A.FnDef) and x.name in names)]))
    out, stages = {}, {}
    for fd in fds:
        try:
            stages[id(fd)] = fr.stage(fd.name)
        except Exception as e:                       # noqa: BLE001 - the error, where the function is
            raise NativeError(f"GPU function {fd.name}: {e}", fd)
    # drawing stages share one resource numbering across the program, so any @vertex goes with any @fragment
    # (gfx.draw pairs them at run time; the same name is the same resource)
    from ..shader.lang import link_numbering
    try:
        link_numbering([st for st in stages.values() if st.kind in ("vertex", "fragment")])
    except Exception as e:                           # noqa: BLE001
        raise NativeError(f"GPU functions: {e}", fds[0])
    for fd in fds:
        try:
            out[id(fd)] = (compile_stage(stages[id(fd)]), stages[id(fd)])
        except Exception as e:                       # noqa: BLE001 - the error, where the function is
            raise NativeError(f"GPU function {fd.name}: {e}", fd)
    return out


def machine_code_parts(prog, g, sources_out):
    """The parts of a program that run as machine code in a build (sources_out: the object files they add), into g:
    @kernel SPIR-V (g.vk_shaders), @gpu PTX with a helper function per kernel for its loop's bounds (put before the
    function in prog.body; g.gpu_kernels), `parallel for` loops (g.native_loops) and @native / typed functions
    (g.llvm_natives). Without a build (sources_out None): none, the ordinary compiled code runs."""
    # GPU functions: their SPIR-V with the other machine-code paths (a build); without it, ordinary compiled code
    g.vk_shaders = _gpu_shaders(prog) if sources_out is not None else {}
    if sources_out is not None and os.environ.get("APSI_NATIVE_LLVM", "1") != "0":
        from .llvm_native import compile_function, guess_kinds, native_options, program_table
        from ..compile_cache import cache_dir
        table = program_table(prog.body)
        from . import gpu_kernels as GK
        body = []
        for st in prog.body:                 # @gpu functions: their PTX, and a helper for the loop's bounds
            if isinstance(st, A.FnDef) and GK.gpu_options(st) is not None and os.environ.get("APSI_GPU_KERNELS", "1") != "0":
                parts = GK.build_parts(st, table)
                if parts:
                    body.extend(p["helper"] for p in parts)
                    g.gpu_kernels[id(st)] = parts
            body.append(st)
        prog.body[:] = body
        if os.environ.get("APSI_NATIVE_LOOPS", "1") != "0":
            from . import native_loops as NL
            for lp in NL.parallel_loops(prog.body, table):    # parallel for in ordinary code: on every core
                nl = NL.compile_loop(lp, table, os.path.join(cache_dir(), "aot", "native-objects"))
                if nl is not None:
                    g.native_loops[id(lp)] = nl
                    sources_out.extend(nl["objs"])
        g._natsrc = sources_out             # (the functions of the program's own modules: local_module)
        if os.environ.get("APSI_NATIVE_MODULES", "1") != "0":
            table.update(_module_tables(prog.body, g))   # mod.fn(...) and mod.K in machine code: calls, constants
        _native_fns(prog.body, g, sources_out, table)


def _native_fns(body_stmts, g, sources_out, table):
    """machine code for a body's top-level @native functions and functions with number parameters (typed, or
    guessed from the calls): the program's, and those of a module of its own it uses"""
    from .llvm_native import compile_function, guess_kinds, native_options
    from ..compile_cache import cache_dir
    prog_body = body_stmts
    if True:
        for st in prog_body:                 # top-level functions with Int / Float / Bool parameters
            if not isinstance(st, A.FnDef):
                continue
            explicit = len(st.decorators or []) == 1 and native_options(st) is not None
            auto = not st.decorators and all(getattr(p, "type", None) is not None for p in st.params)   # (no parameters: too)
            guess = None
            if not explicit and not auto and os.environ.get("APSI_NATIVE_GUESS", "1") != "0":
                guess = guess_kinds(st, prog_body, speculate=True)   # parameters without types: their likely
                auto = guess is not None                                 # types, checked per call
            spec = None
            if guess is not None and "?" in guess:   # parameters with no sign: Floats, and a second variant Ints
                spec = ["i" if x == "?" else x for x in guess]
                guess = ["f" if x == "?" else x for x in guess]
            if explicit or auto:
                # without @native the machine code is only a faster way to the same result: any error in it
                # (an Int past 64 bits, an index) runs the ordinary body instead, which behaves as apsi run
                nat = compile_function(st, os.path.join(cache_dir(), "aot", "native-objects"), auto=not explicit, table=table, guess=guess)
                if spec is not None:
                    alt = compile_function(st, os.path.join(cache_dir(), "aot", "native-objects"), auto=True,
                                           table=table, guess=spec)
                    if alt is not None and nat is None:
                        nat = alt
                    elif alt is not None:
                        nat["alts"] = [alt]
                        _add_obj(sources_out, alt["obj"])
                if nat is not None and guess is not None and "L" in nat["kinds"]:
                    alt = compile_function(st, os.path.join(cache_dir(), "aot", "native-objects"), auto=True,
                                           table=table, guess=["K" if x == "L" else x for x in guess])
                    if alt is not None:       # the same lists holding Ints
                        nat["alts"] = (nat.get("alts") or []) + [alt]
                        _add_obj(sources_out, alt["obj"])
                if nat is not None:
                    nat["auto"] = not explicit
                    g.llvm_natives[id(st)] = nat
                    _add_obj(sources_out, nat["obj"])


class _ModNS:
    """a module of the program's own (use NAME) as the native compiler sees it: its functions and constants"""

    def __init__(self, entries):
        for k, v in entries.items():
            if not k.startswith("\0"):
                setattr(self, k, v)


def _module_tables(body, g):
    """{name: _ModNS} for each `use NAME` of a module file of the program's own (not Apsi's library)"""
    from .llvm_native import program_table
    out = {}
    aot_dir = os.path.dirname(os.path.abspath(__file__))
    for st in body:
        if not isinstance(st, A.Use) or st.names is not None or getattr(st, "py", None) or "." in st.path:
            continue
        try:
            r = g.resolve_use(st)
        except Exception:                        # noqa: BLE001 - the ordinary compile reports it
            continue
        if r[0] != "local" or os.path.abspath(r[1]).startswith(os.path.join(aot_dir, "lib") + os.sep):
            continue
        try:
            with open(r[1], encoding="utf-8-sig") as fh:
                mprog = exact_rewrite(ffi_rewrite(_own_parse(fh.read())))
        except Exception:                        # noqa: BLE001
            continue
        out[st.alias or st.path] = _ModNS(program_table(mprog.body))
    return out


def _add_obj(sources_out, o):
    if o not in sources_out:                 # (the same function in two files: one object, one symbol)
        sources_out.append(o)


_AOT_DIR = os.path.dirname(os.path.abspath(__file__))     # (the prelude and the standard library)


def needs_gpu(src, modules):
    """the program's own code (not the prelude or the standard library) names the GPU: it is linked with the
    system's C library, which the GPU's driver needs; every other program statically, with Apsi's own"""
    texts = [src]
    for p in modules:
        if not os.path.abspath(p).startswith(_AOT_DIR + os.sep):
            try:
                with open(p, encoding="utf-8") as fh:
                    texts.append(fh.read())
            except OSError:
                pass
    return any("gpu" in t or "cuda" in t for t in texts)


def compile_c(src, filename="<program>", sources_out=None):
    _EV[0] = 0                               # evolve_deriv_1 … numbered per program: the same source, the same C
    prog = _own_parse(src)
    if os.environ.get("APSI_HOIST_LOOPS", "1") != "0":
        from .hoist import hoist_loops            # the script's own loops: functions, so they run natively
        hoist_loops(prog)
    g = CGen(filename, src)
    g.py_needed = []
    machine_code_parts(prog, g, sources_out)
    c = g.program(prog)
    if g.py_needed:                       # read by build(): `apsi run` gives this program to the Python host
        c = f"/* apsi: needs-python {g.py_needed[0]} */\n" + c
    if needs_gpu(src, g.local_mods):      # read by anx_build.wants_static: the GPU driver needs the system's C library
        c = "/* apsi: needs-system gpu */\n" + c
    if sources_out is not None:
        sources_out.extend(g.c_sources)
    return c
