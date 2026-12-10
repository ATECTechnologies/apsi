"""@native functions in programs built with Apsi's own runtime: typed machine code, as under the Python host.

The native compiler of the host (apsi/native/compiler.py: checked Apsi AST -> typed LLVM IR) is run at build time on
each top-level @native function whose parameters are all annotated Int, Float or Bool; llvmlite turns the IR into
an object file that is linked into the program. The program calls it directly with unboxed numbers when the
arguments have those types, and runs the ordinary compiled body otherwise, so @native never changes what a
program does. Functions the native compiler does not take (it says why under `apsi run --python`) keep the
ordinary body: this file only makes them faster.
"""
import hashlib
import os

from .. import ast as A

SCALAR = {"Int": "i", "Float": "f", "Bool": "b"}
# what the object may call: the C library, LLVM's intrinsics and the runtime's apsi_err / apsi_gemm (apsi_gemm.c)
_ALLOWED = {"malloc", "calloc", "free", "memset", "memcpy", "memmove", "apsi_gemm", "apsi_parallel",
            "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "expm1", "log",
            "log10", "log2", "log1p", "pow", "fmod", "cbrt", "hypot", "erf", "erfc", "sinf", "cosf", "tanf", "asinf",
            "acosf", "atanf", "atan2f", "sinhf", "coshf", "tanhf", "expf", "logf", "log10f", "log2f", "powf",
            "fmodf", "cbrtf", "exp2", "exp2f", "floor", "ceil", "trunc", "round", "nearbyint", "rint", "fmin",
            "fmax", "floorf", "ceilf", "truncf", "roundf"}


def native_options(fd):
    """The @native options of a function definition, or None when it is not @native."""
    for d in fd.decorators or []:
        if isinstance(d, A.Name) and d.id == "native":
            return {}
        if isinstance(d, A.Call) and isinstance(d.func, A.Name) and d.func.id == "native":
            opts = {}
            for x in d.args:
                if not isinstance(x, A.Str):
                    return None
                opts[x.value] = True
            if getattr(d, "kwargs", None):
                return None
            return opts
    return None


def _kinds(fd, guess=None):
    kinds = []
    if fd.shape_params or fd.is_async:
        return None
    for i, p in enumerate(fd.params):
        if not isinstance(p, A.Param) or p.default is not None or p.star:
            return None
        t = getattr(p, "type", None)
        if t is None and guess and guess[i]:
            kinds.append(guess[i])
            continue
        if not (isinstance(t, A.TName) and t.name in SCALAR):
            return None
        kinds.append(SCALAR[t.name])
    return kinds


def _children(n):
    def flat(v):
        if isinstance(v, A.AST):
            yield v
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from flat(x)
    for f in n._fields:
        yield from flat(getattr(n, f, None))


def _all(nodes):
    st = list(nodes) if isinstance(nodes, (list, tuple)) else [nodes]
    while st:
        n = st.pop()
        if not isinstance(n, A.AST):
            continue
        yield n
        st.extend(_children(n))


_INT_OPS = {"%", "//", "<<", ">>", "&", "|", "^"}


def guess_kinds(fd, prog_body=()):
    """The likely kinds ("i" Int, "f" Float) of a function's parameters that have no annotation, from how its body
    uses them (range(n), xs[n], n % 2, x * 1.5, ...) and from direct calls with number literals; None when some
    parameter gives no sign. Only a guess: the program checks the arguments' types at each call and runs the
    ordinary body when they differ, so a wrong guess costs one type test."""
    if fd.shape_params or fd.is_async or not fd.params or fd.decorators:
        return None
    names = []
    for p in fd.params:
        if not isinstance(p, A.Param) or p.default is not None or p.star:
            return None
        names.append(p.name if getattr(p, "type", None) is None else None)
    if not any(names):
        return None
    for n in _all(fd.body):                      # recursion: the ordinary body checks its depth, machine code not
        if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id == fd.name:
            return None
    local = {}                                   # names first bound to a number literal or a range() loop variable
    for n in _all(fd.body):
        if isinstance(n, A.Let) and isinstance(n.value, A.Num) and len(n.targets) == 1 and isinstance(n.targets[0], str):
            local.setdefault(n.targets[0], "f" if isinstance(n.value.value, float) else "i")
        elif isinstance(n, A.For) and len(n.targets) == 1 and isinstance(n.targets[0], str) and \
                isinstance(n.iter, A.Call) and isinstance(n.iter.func, A.Name) and n.iter.func.id == "range":
            local.setdefault(n.targets[0], "i")
    votes = {x: set() for x in names if x}

    def kind_of(e):
        if isinstance(e, A.Num) and e.unit is None:
            return "f" if isinstance(e.value, float) else "i"
        if isinstance(e, A.Name) and e.id in local and e.id not in votes:
            return local[e.id]
        return None

    for n in _all(fd.body):
        if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id == "range":
            for a in n.args:
                if isinstance(a, A.Name) and a.id in votes:
                    votes[a.id].add("i")
                elif isinstance(a, A.Binary) and a.op in ("+", "-"):
                    for x in (a.left, a.right):
                        if isinstance(x, A.Name) and x.id in votes:
                            votes[x.id].add("i")
        elif isinstance(n, A.Index) and isinstance(n.index, A.Name) and n.index.id in votes:
            votes[n.index.id].add("i")
        elif isinstance(n, (A.Binary, A.AugAssign)):
            pairs = [(n.left, n.right), (n.right, n.left)] if isinstance(n, A.Binary) else [(n.target, n.value)]
            for a, b in pairs:
                if isinstance(a, A.Name) and a.id in votes:
                    if n.op in _INT_OPS:
                        votes[a.id].add("i")
                    k = kind_of(b)
                    if k == "f":
                        votes[a.id].add("f")
                    elif k == "i" and n.op not in ("/", "**"):
                        votes[a.id].add("i")
        elif isinstance(n, A.Chain):
            ops = n.operands
            for i, a in enumerate(ops):
                if isinstance(a, A.Name) and a.id in votes:
                    for b in ops[max(0, i - 1):i] + ops[i + 1:i + 2]:
                        k = kind_of(b)
                        if k:
                            votes[a.id].add(k)
    calls = []
    for n in _all(prog_body):
        if isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id == fd.name and \
                len(n.args) == len(fd.params) and not n.kwargs:
            calls.append(n.args)
    for args in calls:
        for x, a in zip(names, args):
            if x and isinstance(a, A.Num) and a.unit is None:
                votes[x].add("f" if isinstance(a.value, float) else "i")
    out = []
    for x in names:
        if not x:
            out.append(None)
            continue
        v = votes[x]
        if not v:
            return None
        out.append("f" if "f" in v else "i")
    return out


class _TopFn:
    """A top-level function of the program as the native compiler's resolver sees one: its definition, and the
    program's other top-level functions as its globals (so @native code calls them natively too)."""

    def __init__(self, fd, table):
        self._apsi_def = fd
        self._apsi_free = None
        self.__globals__ = table


def program_table(prog_body):
    """{name: _TopFn} of every top-level function of a program (plain ones: no decorators other than @native)."""
    table = {}
    for st in prog_body:
        if isinstance(st, A.FnDef) and (not st.decorators or native_options(st) is not None) \
                and not st.shape_params and not st.is_async:
            table[st.name] = _TopFn(st, table)
    return table


def compile_function(fd, cache_dir, auto=False, table=None, guess=None):
    """{"sym", "kinds", "ret", "obj", "errors"} for a top-level @native function, or None (keeps the ordinary body).
    guess: kinds for parameters without an annotation (guess_kinds)."""
    opts = {} if auto else native_options(fd)
    if opts is None:
        return None
    kinds = _kinds(fd, guess)
    if kinds is None:
        return None
    try:
        from ..native import compiler as C
        from ..native.lower import lower
        from ..native import engine as E
        from ..units import DIMLESS
        if C.ir is None:
            return None
        ir = C.ir
        low = lower(fd)
        if getattr(low, "shape_params", None):
            return None
        mc = C.ModuleCtx(dict(opts))
        targs = [C.TV({"i": C.I64, "f": C.F64, "b": C.BOOL}[k], DIMLESS) for k in kinds]
        root = mc.spec(low, targs, C.Resolver(_TopFn(fd, table or {}), {}, dict(opts)))
        rt = root.ret.t if root.ret is not None else C.NONE
        if isinstance(fd.ret, A.TName) and fd.ret.name == "Int" and rt not in (C.I64, C.BOOL):
            return None
        if rt not in (C.I64, C.F64, C.F32, C.BOOL, C.NONE):
            return None
        dyn = rt != C.NONE and root.ret.npv is C.DYN      # (value, is-a-NumPy-scalar): natively just the value
        mc.emit_all()
        if mc.print_sites or mc.gslots or mc.assert_msgs:
            return None                      # print / globals / assert messages need the host's callbacks
        m = mc.module
        params = [C.i64t() if k in "ib" else ir.DoubleType() for k in kinds]
        ret_ll = {C.I64: C.i64t(), C.BOOL: C.i64t(), C.F64: ir.DoubleType(), C.F32: ir.DoubleType(),
                  C.NONE: ir.VoidType()}[rt]
        fn = ir.Function(m, ir.FunctionType(ret_ll, params), name="apsi_direct_HASH")
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        vals = [b.trunc(a, ir.IntType(1)) if k == "b" else a for k, a in zip(kinds, fn.args)]
        r = b.call(root.fn, vals)
        if dyn:
            r = b.extract_value(r, 0)
        if rt == C.NONE:
            b.ret_void()
        elif rt == C.BOOL:
            b.ret(b.zext(r, C.i64t()))
        elif rt == C.F32:
            b.ret(b.fpext(r, ir.DoubleType()))
        else:
            b.ret(r)
        text = str(m)
        tag = hashlib.sha256(text.encode()).hexdigest()[:20]
        sym = f"apsi_direct_{tag}"
        text = text.replace("apsi_direct_HASH", sym)
        for line in text.splitlines():           # nothing the runtime does not provide
            if line.startswith("declare"):
                name = line.split("@", 1)[1].split("(", 1)[0].strip('"')
                if not (name in _ALLOWED or name.startswith("llvm.")):
                    return None
            elif line.startswith("@") and " external " in line and not line.startswith('@"apsi_err"') \
                    and not line.startswith("@apsi_err"):
                return None
        eng = E.engine()
        llvm = eng.llvm
        triple = "x86_64-w64-windows-gnu" if os.name == "nt" and eng.triple.startswith("x86_64") else eng.triple
        key = hashlib.sha256((text + triple + eng.cpu + eng.features + eng.llvm_version).encode()).hexdigest()[:24]
        os.makedirs(cache_dir, exist_ok=True)
        obj = os.path.join(cache_dir, f"native-{key}.o")
        if not os.path.exists(obj):
            mod = llvm.parse_assembly(text)
            mod.triple = triple
            target = llvm.Target.from_triple(triple)
            tm = target.create_target_machine(cpu=eng.cpu, features=eng.features, opt=3,
                                              reloc="pic", codemodel="default")
            mod.data_layout = str(tm.target_data)
            mod.verify()
            eng.optimize(mod)
            data = tm.emit_object(mod)
            tmp = obj + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, obj)
        return {"sym": sym, "kinds": kinds, "ret": {C.I64: "i", C.BOOL: "b", C.F64: "f", C.F32: "f",
                                                     C.NONE: "n"}[rt], "obj": obj, "names": list(mc.fn_names)}
    except Exception:                            # noqa: BLE001 - Unsupported, no llvmlite, an LLVM error: the body
        return None


ERRORS = None


def error_codes():
    """{code: C printf format of the host's message} (apsi/native/__init__.py Specialization._error)."""
    from ..native import compiler as C
    return {C.E_INDEX: "index %lld is out of range for an axis of length %lld",
            C.E_OVERFLOW: "integer overflow: the result does not fit in 64 bits (native code uses 64-bit Int;"
                          " use Float or the bytecode engine for bigger integers)",
            C.E_ZERODIV: "division by zero",
            C.E_NEGEXP: "negative exponent %lld for an Int power in native code (write it as a Float)",
            C.E_SHAPE: "shapes do not match: an axis of length %lld cannot broadcast to %lld",
            C.E_NOMEM: "out of memory allocating %lld bytes",
            C.E_NEGSIZE: "negative tensor size %lld",
            C.E_EMPTY: "min/max/argmin/argmax of an empty tensor",
            C.E_CONVERT: "cannot convert NaN or infinity (or a too large number) to Int"}
