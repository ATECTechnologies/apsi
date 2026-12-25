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
_ALLOWED = {"malloc", "calloc", "free", "memset", "memcpy", "memmove", "apsi_gemm", "apsi_parallel", "apsi_sort_num",
            "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "expm1", "log",
            "log10", "log2", "log1p", "pow", "fmod", "cbrt", "hypot", "erf", "erfc", "sinf", "cosf", "tanf", "asinf",
            "acosf", "atanf", "atan2f", "sinhf", "coshf", "tanhf", "expf", "logf", "log10f", "log2f", "powf",
            "fmodf", "cbrtf", "exp2", "exp2f", "floor", "ceil", "trunc", "round", "nearbyint", "rint", "fmin",
            "fmax", "floorf", "ceilf", "truncf", "roundf", "apsi_round_digits"}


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


WHY = {}                                         # function name -> why it has no machine code (survey)


def _plain_value(fd, name):
    """parameter `name` is used only as a value (in arithmetic, comparisons, calls' arguments, returned): never
    indexed, iterated, called, given attributes, or rebound to something else"""
    for n in _all(fd.body):
        for sub, ctx in ((getattr(n, "obj", None), A.Attr), (getattr(n, "obj", None), A.Index),
                         (getattr(n, "iter", None), A.For), (getattr(n, "func", None), A.Call)):
            if isinstance(n, ctx) and isinstance(sub, A.Name) and sub.id == name:
                return False
    return True


def guess_kinds(fd, prog_body=(), speculate=False):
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
    # (recursion is guessed too: a function with typed parameters recurses natively already; machine-code frames
    # are small, so the depth the ordinary body allows fits the stack many times over)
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
    for x in votes:                              # a list only read (for v in xs, xs[i], len(xs)): an array of floats
        if not votes[x] and _read_only_list(fd, x):
            votes[x].add("L")
        elif not votes[x] and _read_only_list(fd, x, writable=True) and _tensor_use(fd, x) is None:
            votes[x].add("M")                    # a list of floats whose items the function sets
        elif not votes[x]:
            t = _tensor_use(fd, x)               # x[i, j] / x.shape: a float64 tensor of that rank
            if t is not None:
                votes[x].add(t)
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
        if not v and speculate and _plain_value(fd, x):
            out.append("?")                      # no sign: a Float first, an Int second (cgen: two variants)
            continue
        if not v:
            return None
        if "L" in v or "M" in v or any(k[0] in "DW" for k in v):
            if len(v) > 1:
                return None
            out.append(next(iter(v)))
            continue
        out.append("f" if "f" in v else "i")
    return out


def _tensor_use(fd, name):
    """"D<rank>" (read) / "W<rank>" (written) when parameter `name` is used as a tensor: indexed with the same
    number of indices everywhere (at least one use with two or more, or `.shape`), sizes from `.shape[k]` and
    len(); never passed elsewhere, rebound or called"""
    ranks, shape_used, written = set(), False, False
    ok_ids = set()
    for n in _all(fd.body):
        if isinstance(n, A.Index) and isinstance(n.obj, A.Name) and n.obj.id == name:
            ix = n.index
            if isinstance(ix, A.Slice) or (isinstance(ix, A.TupleLit) and any(isinstance(e, A.Slice) for e in ix.items)):
                return None
            ranks.add(len(ix.items) if isinstance(ix, A.TupleLit) else 1)
            ok_ids.add(id(n.obj))
        elif isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id == name:
            if n.name != "shape":
                return None
            shape_used = True
            ok_ids.add(id(n.obj))
        elif isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id == "len" and len(n.args) == 1 and \
                isinstance(n.args[0], A.Name) and n.args[0].id == name:
            ok_ids.add(id(n.args[0]))
    for n in _all(fd.body):
        if isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if isinstance(t, A.Index) and isinstance(t.obj, A.Name) and t.obj.id == name:
                    written = True
                elif isinstance(t, A.Name) and t.id == name:
                    return None
        elif isinstance(n, A.Let) and name in [t for t in n.targets if isinstance(t, str)]:
            return None
        elif isinstance(n, A.For) and name in [t for t in n.targets if isinstance(t, str)]:
            return None
        elif isinstance(n, A.Name) and n.id == name and id(n) not in ok_ids:
            return None
    if len(ranks) != 1:
        return None
    r = next(iter(ranks))
    if r > 8 or (r == 1 and not shape_used):
        return None                              # (one index without .shape: a list more likely)
    return ("W" if written else "D") + str(r)


def _read_only_list(fd, name, writable=False):
    """`name` is only iterated, indexed for reading, or given to len / sum / min / max, and never bound again
    (writable: items may also be set, `name[i] = v` / `name[i] += v`)."""
    used = False
    reads = set()
    wrote = False
    for n in _all(fd.body):
        if isinstance(n, A.For) and isinstance(n.iter, A.Name) and n.iter.id == name:
            used = True
            reads.add(id(n.iter))
        elif isinstance(n, A.Index) and isinstance(n.obj, A.Name) and n.obj.id == name:
            if isinstance(n.index, (A.TupleLit, A.Slice)):
                return False                     # (x[i, j]: a tensor, not a list)
            used = True
            reads.add(id(n.obj))
        elif isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id in ("len", "sum", "min", "max") \
                and len(n.args) == 1 and isinstance(n.args[0], A.Name) and n.args[0].id == name:
            used = True
            reads.add(id(n.args[0]))
    for n in _all(fd.body):
        if isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if writable and isinstance(t, A.Index) and isinstance(t.obj, A.Name) and t.obj.id == name and \
                        not isinstance(t.index, (A.TupleLit, A.Slice)):
                    wrote = True
                    continue
                r = t
                while isinstance(r, (A.Index, A.Attr)):
                    r = r.obj
                if isinstance(r, A.Name) and r.id == name:
                    return False
        elif isinstance(n, A.Let) and name in [t for t in n.targets if isinstance(t, str)]:
            return False
        elif isinstance(n, A.For) and name in [t for t in n.targets if isinstance(t, str)]:
            return False
        elif isinstance(n, A.Name) and n.id == name and id(n) not in reads:
            return False                         # used some other way (a call's argument, an attribute, returned)
    return used and (wrote or not writable)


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
    table.update(_constants(prog_body, table))
    from ..native.records import structs_of
    table["\0structs"] = structs_of(prog_body)  # (not a name: read by compile_function for struct values)
    return table


def _constants(prog_body, table):
    """{name: number} of the program's top-level `let NAME = <number expression>` bound once, before the program
    does anything else (so every call sees them): the machine code uses them as constants."""
    import math
    consts, bound = {}, {}
    for n in _all(prog_body):
        if isinstance(n, A.Let):
            for t in n.targets:
                if isinstance(t, str):
                    bound[t] = bound.get(t, 0) + 1
        elif isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if isinstance(t, A.Name):
                    bound[t.id] = bound.get(t.id, 0) + 2
        elif isinstance(n, A.For):
            for t in n.targets:
                if isinstance(t, str):
                    bound[t] = bound.get(t, 0) + 2

    def val(e):
        if isinstance(e, A.Num) and e.unit is None and isinstance(e.value, (int, float)) and \
                not isinstance(e.value, bool):
            return e.value
        if isinstance(e, A.Name) and e.id in consts:
            return consts[e.id]
        if isinstance(e, A.Name) and e.id in ("pi", "e", "tau") and e.id not in bound and e.id not in table:
            return {"pi": math.pi, "e": math.e, "tau": math.tau}[e.id]
        if isinstance(e, A.Unary) and e.op in ("-", "+"):
            v = val(e.operand)
            return None if v is None else (-v if e.op == "-" else v)
        if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "/"):
            x, y = val(e.left), val(e.right)
            if x is None or y is None or (e.op == "/" and y == 0):
                return None
            if e.op == "/":
                return float(x) / float(y)
            return x + y if e.op == "+" else x - y if e.op == "-" else x * y
        return None
    for st in prog_body:
        if isinstance(st, A.FnDef) or type(st).__name__ in ("StructDef", "Use", "Import", "Declare"):
            continue
        if isinstance(st, A.Let) and not st.mutable and st.type is None and len(st.targets) == 1 and \
                isinstance(st.targets[0], str) and bound.get(st.targets[0]) == 1:
            v = val(st.value)
            if v is not None and (isinstance(v, float) or -2 ** 63 <= v < 2 ** 63):
                consts[st.targets[0]] = v
                continue
        break                                    # the program starts doing things: no constants after this
    return {k: v for k, v in consts.items() if k not in table}


def compile_function(fd, cache_dir, auto=False, table=None, guess=None):
    from ..native import jam as _jam
    old = _jam.FOR_ANX
    _jam.FOR_ANX = backend_choice() == "apsi"           # (ANX's register budget for jammed loops; this call only)
    try:
        return _compile_function_top(fd, cache_dir, auto, table, guess)
    finally:
        _jam.FOR_ANX = old


def _compile_function_top(fd, cache_dir, auto=False, table=None, guess=None):
    """(see _compile_function_any) A function whose jammed loops became vectors that the back end has no
    instructions for (ANX's x86-64 and ARM64 code takes scalars) is made again with the lanes kept scalar: still
    machine code, where it used to fall back to the C body (nbody-dense 2000x10: 20 s against C's 51 ms)."""
    r = _compile_function_any(fd, cache_dir, auto, table, guess)
    why = WHY.get(fd.name, "")
    if r is None and "<" in why and " x " in why and os.environ.get("APSI_JAM_VEC") != "0":
        old = os.environ.get("APSI_JAM_VEC")
        os.environ["APSI_JAM_VEC"] = "0"
        try:
            r = _compile_function_any(fd, cache_dir, auto, table, guess)
        finally:
            if old is None:
                os.environ.pop("APSI_JAM_VEC", None)
            else:
                os.environ["APSI_JAM_VEC"] = old
    return r


def _compile_function_any(fd, cache_dir, auto=False, table=None, guess=None):
    """(see _compile_function) with loops made parallel where that changes no result (auto_parallel); when that
    version cannot be made, the sequential one"""
    if auto and os.environ.get("APSI_AUTO_PARALLEL", "1") != "0":
        made = []
        r = _compile_function(fd, cache_dir, auto, table, guess, par=made)
        if r is not None or not made:
            return r
    return _compile_function(fd, cache_dir, auto, table, guess)


def _compile_function(fd, cache_dir, auto=False, table=None, guess=None, par=None):
    """{"sym", "kinds", "ret", "obj", "errors"} for a top-level @native function, or None (keeps the ordinary body).
    guess: kinds for parameters without an annotation (guess_kinds)."""
    opts = {} if auto else native_options(fd)
    if opts is None:
        return None
    if auto and os.environ.get("APSI_NATIVE_FAST", "0") not in ("", "0"):
        opts = {"fastfp": True}           # apsi run --fast: float sums may be reordered (SIMD), the last bits change
    if guess:
        opts = dict(opts, pyelems=True)   # its lists are Python lists: Python's rules for their items
    if auto:
        opts = dict(opts, fallback=True)  # errors (raise too) run the ordinary body instead
    kinds = _kinds(fd, guess)
    if kinds is None:
        return None
    try:
        from ..native import compiler as C
        from ..native.lower import lower
        from ..native import engine as E  # noqa: F401 - loads llvmlite into the compiler (C.ir)
        from ..units import DIMLESS
        if C.ir is None:
            return None
        ir = C.ir
        structs = (table or {}).get("\0structs")
        if structs:                              # struct values made and used inside: their fields as locals
            from ..native.records import scalarize
            fd2, extra = scalarize(fd, structs)
            if fd2 is not fd:
                table = dict(table)
                for k, f in extra.items():
                    table[k] = _TopFn(f, table)
                fd = fd2
        low = lower(fd)
        if getattr(low, "shape_params", None):
            return None
        if par is not None:
            from ..native.lower import auto_parallel
            if auto_parallel(low):
                par.append(True)
        mc = C.ModuleCtx(dict(opts))
        # "L": a list of floats, read in place: (address of the first item's number, length); the runtime's values
        # are 16 bytes (tag, number), so the numbers are 2 doubles apart
        # ("K": a list of Ints, the same way)
        larr = {"L": C.ARR(C.SCALAR_ELEM[C.F64], 1, False), "K": C.ARR(C.SCALAR_ELEM[C.I64], 1, False),
                "M": C.ARR(C.SCALAR_ELEM[C.F64], 1, False)}     # ("M": floats set in place)
        def tv(k):
            if k in larr:
                return larr[k]
            if k[0] in "DW":                     # a float64 tensor of rank int(k[1:]), contiguous
                return C.ARR(C.SCALAR_ELEM[C.F64], int(k[1:]), True)
            return {"i": C.I64, "f": C.F64, "b": C.BOOL}[k]
        targs = [C.TV(tv(k), DIMLESS) for k in kinds]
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
        params = []
        for k in kinds:
            if k[0] in "DW":
                params += [ir.DoubleType().as_pointer()] + [C.i64t()] * int(k[1:])
                continue
            params += [ir.DoubleType().as_pointer(), C.i64t()] if k in ("L", "M") else \
                [C.i64t().as_pointer(), C.i64t()] if k == "K" else \
                [C.i64t() if k in "ib" else ir.DoubleType()]
        ret_ll = {C.I64: C.i64t(), C.BOOL: C.i64t(), C.F64: ir.DoubleType(), C.F32: ir.DoubleType(),
                  C.NONE: ir.VoidType()}[rt]
        fn = ir.Function(m, ir.FunctionType(ret_ll, params), name="apsi_direct_HASH")
        b = ir.IRBuilder(fn.append_basic_block("entry"))
        vals, ai = [], 0
        for k in kinds:
            a = fn.args[ai]
            if k[0] in "DW":                     # (pointer, shape...): strides of the row-major layout
                nd = int(k[1:])
                sh = [fn.args[ai + 1 + d] for d in range(nd)]
                st = ir.Constant(C.arr_ll(C.SCALAR_ELEM[C.F64], nd), ir.Undefined)
                st = b.insert_value(st, a, 0)
                st = b.insert_value(st, ir.Constant(C.i8p(), None), 1)
                stride = ir.Constant(C.i64t(), 1)
                strides = [None] * nd
                for d in range(nd - 1, -1, -1):
                    strides[d] = stride
                    stride = b.mul(stride, sh[d])
                for d in range(nd):
                    st = b.insert_value(st, sh[d], [2, d])
                    st = b.insert_value(st, strides[d], [3, d])
                vals.append(st)
                ai += 1 + nd
                continue
            if k in larr:
                st = ir.Constant(C.arr_ll(larr[k][1], 1), ir.Undefined)
                st = b.insert_value(st, a, 0)
                st = b.insert_value(st, ir.Constant(C.i8p(), None), 1)
                st = b.insert_value(st, fn.args[ai + 1], [2, 0])
                st = b.insert_value(st, ir.Constant(C.i64t(), 2), [3, 0])
                vals.append(st)
                ai += 2
                continue
            vals.append(b.trunc(a, ir.IntType(1)) if k == "b" else a)
            ai += 1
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
        dump = os.environ.get("APSI_DUMP_IR")                 # (a folder: each function's IR, for diagnosis)
        if dump:
            os.makedirs(dump, exist_ok=True)
            with open(os.path.join(dump, f"{fd.name}-{tag}.ll"), "w", encoding="utf-8") as fh:
                fh.write(text)
        for line in text.splitlines():           # nothing the runtime does not provide
            if line.startswith("declare"):
                name = line.split("@", 1)[1].split("(", 1)[0].strip('"')
                if not (name in _ALLOWED or name.startswith("llvm.")):
                    return None
            elif line.startswith("@") and " external " in line and not line.startswith(
                    ('@"apsi_err"', "@apsi_err", '@"apsi_native_stack_floor"', "@apsi_native_stack_floor")):
                return None
        obj = emit_object(text, cache_dir, "native", module=m, rename={"apsi_direct_HASH": sym})
        return {"sym": sym, "kinds": kinds, "ret": {C.I64: "i", C.BOOL: "b", C.F64: "f", C.F32: "f",
                                                     C.NONE: "n"}[rt], "obj": obj, "names": list(mc.fn_names)}
    except Exception as e:                       # noqa: BLE001 - Unsupported, no llvmlite, an LLVM error: the body
        WHY[fd.name] = f"{type(e).__name__}: {e}"
        if os.environ.get("APSI_ANX_TRACE"):          # (which functions ANX left to the C compiler, and why)
            import sys
            print(f"ANX: {fd.name} stays C: {WHY[fd.name]}", file=sys.stderr)
            if os.environ.get("APSI_ANX_TRACE") == "2":
                import traceback
                traceback.print_exc()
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


def _clang():
    """The C compiler apsi build uses, when it is clang (it reads LLVM IR): the object maker without llvmlite."""
    from .build import find_cc
    import subprocess
    try:
        cc = find_cc()
    except Exception:                            # noqa: BLE001
        return None
    if cc.lower().endswith("cl.exe"):
        return None
    try:
        v = subprocess.run([cc, "--version"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return (cc, v.splitlines()[0] if v else "") if "clang" in v.lower() else None


def backend_choice():
    """The back end that makes machine code: APSI_NATIVE_OBJ, else apsi.toml [build] backend, else ANX (Apsi Native
    eXecution, Apsi's own; named "anx", or "apsi" as before; on x86-64). "llvm" (llvmlite's LLVM, then clang) and "clang" are the second choice a user can pick; on other
    processors (ARM) LLVM is used, as Apsi's own back end makes x86-64 code only."""
    w = os.environ.get("APSI_NATIVE_OBJ", "").strip().lower()
    if not w:
        try:
            from ..project import load_project
            _root, cfg = load_project()
            w = str(((cfg or {}).get("build", {}) if isinstance(cfg, dict) else {}).get("backend", "")).lower()
        except BaseException:                    # noqa: BLE001 - no project: the default
            w = ""
    if w in ("", "auto", "anx", "apsi", "own"):              # ANX (Apsi Native eXecution): Apsi's own back end
        if target_arch() in ANX_ARCHES:
            return "apsi"
        return "llvm"
    return "clang" if w == "clang" else "llvm"


ANX_ARCHES = ("x86_64", "aarch64")


def target_arch():
    """the processor the machine code is for: APSI_TARGET's (a cross build: apsi build --native --target T), else
    this machine's"""
    t = os.environ.get("APSI_TARGET", "").strip().lower()
    a = t.split("-")[0] if t else ""
    if a in ("windows", "linux", "macos", "darwin", "mingw", "win64", "apple"):
        a = os.environ.get("APSI_ANX_ARCH", "")  # (--target windows: a system, no processor named: this one's)
    if not a:
        import platform
        import sys
        a = platform.machine().lower()
        if sys.platform == "darwin" and a == "arm64" and os.environ.get("APSI_ANX_ARCH") == "x86_64":
            a = "x86_64"                         # (ANX's x86-64 Mach-O programs, run by Rosetta 2)
    return {"amd64": "x86_64", "x64": "x86_64", "arm64": "aarch64", "armv8": "aarch64"}.get(a, a)


def target_id():
    """What an object's code depends on besides its IR: the back end that makes it and the processor."""
    choice = backend_choice()
    if choice == "apsi":
        return ("apsi", ("apsi-" + target_arch(), "1"), None)
    if choice != "clang":
        try:
            from ..native import engine as E
            eng = E.engine()
            triple = "x86_64-w64-windows-gnu" if os.name == "nt" and eng.triple.startswith("x86_64") else eng.triple
            return ("llvmlite", triple, eng)
        except Exception:                        # noqa: BLE001 - no llvmlite binary: clang reads the IR
            pass
    c = _clang()
    if c is None:
        import platform
        if platform.machine().lower() in ("x86_64", "amd64"):
            return ("apsi", ("apsi-x64", "1"), None)        # Apsi's own x86-64 back end (apsi/native/x64.py)
        raise RuntimeError("no llvmlite and no clang to make machine code")
    return ("clang", c, None)


_X64V = []


def _x64_version():
    """the back end's own source (x64.py, x64opt.py): a changed back end makes new objects (and new links)"""
    if not _X64V:
        h = hashlib.sha256()
        d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
        for n in ("x64.py", "x64opt.py", "a64.py"):
            with open(os.path.join(d, n), "rb") as fh:
                h.update(fh.read())
        _X64V.append("apsi-x64-" + h.hexdigest()[:16])
    return _X64V[0]


def emit_object(text, cache_dir, prefix, module=None, rename=None):
    """The object file of LLVM IR text (cached): with llvmlite's LLVM when installed, otherwise with the clang that
    builds the program (llvm-mingw on Windows, the system clang elsewhere), so llvmlite is not needed for builds."""
    how, info, eng = target_id()
    if how == "apsi" and target_arch() == "aarch64":
        if module is None:
            raise RuntimeError("ANX needs the IR module")
        from ..native import a64
        knobs = "".join(f"{k}={v};" for k, v in sorted(os.environ.items()) if k.startswith("APSI_X64_"))
        key = hashlib.sha256((text + _x64_version() + "aarch64-elf" + knobs).encode()).hexdigest()[:24]
        os.makedirs(cache_dir, exist_ok=True)
        obj = os.path.join(cache_dir, f"{prefix}-{key}.o")
        if not os.path.exists(obj):
            try:
                import sys as _s
                data = a64.compile_module(module, rename or {}, apple=_s.platform == "darwin" or
                                          os.environ.get("APSI_ANX_TARGET") == "macos")
            except Exception as e:               # noqa: BLE001 - reported for tests, then the function's C body
                if os.environ.get("APSI_ANX_TRACE"):
                    import sys
                    import traceback
                    print(f"ANX aarch64: {prefix}: {type(e).__name__}: {e}", file=sys.stderr)
                    if os.environ.get("APSI_ANX_TRACE") == "2":
                        traceback.print_exc()
                raise
            tmp = obj + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, obj)
        return obj
    if how == "apsi":
        if module is None:
            raise RuntimeError("Apsi's x86-64 back end needs the IR module")
        from ..native import x64
        anx_t = os.environ.get("APSI_ANX_TARGET")                  # (a cross build's system)
        fmt = os.environ.get("APSI_X64_FORMAT") or ("coff" if (anx_t == "windows" if anx_t else os.name == "nt")
                                                    else "elf")   # (tests: coff)
        from .anx_build import _avx
        avx = fmt == ("coff" if os.name == "nt" else "elf") and _avx()   # (made for this machine; not cross)
        knobs = "".join(f"{k}={v};" for k, v in sorted(os.environ.items()) if k.startswith("APSI_X64_"))
        key = hashlib.sha256((text + _x64_version() + os.name + fmt + ("avx" if avx else "") + knobs).encode()
                             ).hexdigest()[:24]
        os.makedirs(cache_dir, exist_ok=True)
        obj = os.path.join(cache_dir, f"{prefix}-{key}.o")
        if not os.path.exists(obj):
            data = x64.compile_module(module, rename or {}, fmt, avx=avx)
            tmp = obj + f".{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, obj)
        return obj
    if how == "llvmlite":
        ident = info + eng.cpu + eng.features + eng.llvm_version
    else:
        ident = info[0] + info[1] + ("" if os.environ.get("APSI_PORTABLE") else "native")
    key = hashlib.sha256((text + how + ident).encode()).hexdigest()[:24]
    os.makedirs(cache_dir, exist_ok=True)
    obj = os.path.join(cache_dir, f"{prefix}-{key}.o")
    if os.path.exists(obj):
        return obj
    tmp = obj + f".{os.getpid()}.tmp"
    if how == "llvmlite":
        llvm = eng.llvm
        mod = llvm.parse_assembly(text)
        mod.triple = info
        tm = llvm.Target.from_triple(info).create_target_machine(cpu=eng.cpu, features=eng.features, opt=3,
                                                                 reloc="pic", codemodel="default")
        mod.data_layout = str(tm.target_data)
        mod.verify()
        eng.optimize(mod)
        with open(tmp, "wb") as fh:
            fh.write(tm.emit_object(mod))
    else:
        import subprocess
        ll = tmp + ".ll"
        text = "\n".join(l for l in text.splitlines()
                         if not l.startswith(("target triple", "target datalayout")))
        with open(ll, "w", encoding="utf-8") as fh:
            fh.write(text)
        cmd = [info[0], "-O3", "-w", "-fPIC", "-c", "-x", "ir", ll, "-o", tmp]
        if not os.environ.get("APSI_PORTABLE"):
            cmd[1:1] = ["-march=native"]
        if os.name == "nt":
            cmd.remove("-fPIC")
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            os.remove(ll)
        except OSError:
            pass
        if r.returncode != 0:
            raise RuntimeError("clang could not compile the IR: " + r.stderr[-500:])
    os.replace(tmp, obj)
    return obj
