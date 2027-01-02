"""The compile-time part of @gpu (apsi/native/gpu.py's analysis and NPTX, no device): a function's `parallel for`
split into kernels, their IR and their NPTX through apsi/native/nptx.py. gpu.py runs them on the card; the AOT
build (aot/gpu_kernels.py, apsi_plan) only compiles them, with no CUDA driver, ctypes or threads."""
import os

from .. import ast as A

ALLOWED_DECL = ("llvm.sqrt.", "llvm.fabs.", "llvm.floor.", "llvm.ceil.", "llvm.copysign.", "llvm.minnum.",
                "llvm.maxnum.", "llvm.minimum.", "llvm.maximum.", "llvm.sadd.with.overflow", "llvm.ssub.with.overflow",
                "llvm.smul.with.overflow", "llvm.fptosi.sat.", "llvm.roundeven.", "llvm.nvvm.", "llvm.rint.",
                "llvm.fma.", "llvm.trunc.", "llvm.smax.", "llvm.smin.")


# ----------------------------------------------------------------------------- analysis
def split_parts(fd):
    """A function with several top-level `parallel for` loops as one function per loop (each: the `let` / `var`
    lines before it, the loop, and for the last a final `return`), or None. Each part is a whole computation on the
    same arguments, so running the parts in order is running the function."""
    if fd.is_expr:
        return None
    body = fd.body
    loops = [k for k, s in enumerate(body) if isinstance(s, A.For) and s.parallel]
    if len(loops) <= 1:
        return None
    lets, parts = [], []
    for k, s in enumerate(body):
        if isinstance(s, (A.Let, A.Pass, A.Assert)):
            lets.append(s)
        elif isinstance(s, A.For) and s.parallel:
            tail = []
            if k == loops[-1]:
                tail = body[k + 1:]
                if tail and (len(tail) != 1 or not isinstance(tail[0], A.Return)):
                    return None
            parts.append(A.FnDef(f"{fd.name}__part{len(parts)}", fd.shape_params, fd.params, fd.ret if tail else None,
                                 list(lets) + [s] + list(tail), False, fd.decorators, fd.is_async,
                                 line=fd.line, col=fd.col))
        elif isinstance(s, A.Return) and k > loops[-1]:
            continue
        else:
            return None
    return parts


def kernel_shape(fd):
    """(prelude statements, the parallel for, reduction variable returned or None) or raise Unsupported."""
    from .compiler import Unsupported
    body = fd.body if not fd.is_expr else None
    if body is None:
        raise Unsupported("a GPU function needs a parallel for loop", fd)
    loops = [k for k, s in enumerate(body) if isinstance(s, A.For) and s.parallel]
    if len(loops) != 1:
        raise Unsupported("a GPU function needs exactly one top-level parallel for", fd)
    k = loops[0]
    prelude, loop, rest = body[:k], body[k], body[k + 1:]
    for s in prelude:
        if not isinstance(s, (A.Let, A.Pass, A.Assert)):
            raise Unsupported("only let/var lines may come before the parallel for in a GPU function", s)
    ret = None
    if rest:
        if len(rest) != 1 or not isinstance(rest[0], A.Return) or not isinstance(rest[0].value, A.Name):
            raise Unsupported("after the parallel for, a GPU function may only `return` a reduction variable",
                              rest[0])
        ret = rest[0].value.id
    if len(loop.targets) != 1:
        raise Unsupported("the parallel for needs a single loop variable", loop)
    return prelude, loop, ret


def collapse(fd):
    """GPU kernels get one thread per iteration of the parallel for. When its body is exactly one inner counting loop
    whose iterations are independent (`c[i, j] = …`), both loops become one loop over i×j iterations, so a GPU gets
    millions of threads instead of one per row (OpenMP calls this collapse(2)). Returns (fndef, info) where info is
    None when nothing was changed. The CPU version of the function keeps the original loops."""
    try:
        prelude, loop, ret = kernel_shape(fd)
    except Exception:                                      # noqa: BLE001
        return fd, None
    if len(loop.body) != 1 or not isinstance(loop.body[0], A.For):
        return fd, None
    inner = loop.body[0]
    if inner.parallel or inner.else_body or inner.is_async or len(inner.targets) != 1 \
            or not isinstance(inner.targets[0], str):
        return fd, None
    i, j = loop.targets[0], inner.targets[0]
    if not isinstance(i, str) or i == j:
        return fd, None
    lo_i, hi_i, st_i = _range_parts(loop)
    lo_j, hi_j, st_j = _range_parts(inner)
    if not (_is_one(st_i) and _is_one(st_j)):
        return fd, None
    body = inner.body
    declared = {t for n in _walk(body) if isinstance(n, A.Let) for t in n.targets if isinstance(t, str)}
    declared |= {t for n in _walk(body) if isinstance(n, A.For) for t in n.targets if isinstance(t, str)}
    outer_vars = {t for n in prelude if isinstance(n, A.Let) for t in n.targets if isinstance(t, str)}
    # the inner bounds may not depend on the outer variable or on anything the loop body changes
    used = set()
    for e in (lo_j, hi_j):
        for n in _walk([e]):
            if isinstance(n, A.Name):
                used.add(n.id)
            elif isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in _PURE):
                return fd, None
    if i in used or used & declared:
        return fd, None
    writes = {}                                            # array name -> the index text every access must use
    for n in _walk(body):
        if isinstance(n, (A.Break, A.Continue, A.Return, A.Yield, A.YieldExpr)):
            return fd, None
        if isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in _PURE):
            return fd, None
        if isinstance(n, (A.Assign, A.AugAssign)):
            t = n.target
            if isinstance(n, A.Assign) and n.more:
                return fd, None
            if isinstance(t, A.Name):
                if t.id in declared:
                    continue
                if isinstance(n, A.AugAssign) and n.op == "+" and t.id in outer_vars:
                    continue                               # a reduction: added up across all threads anyway
                return fd, None
            if not (isinstance(t, A.Index) and isinstance(t.obj, A.Name) and isinstance(t.index, A.TupleLit)):
                return fd, None
            names = [x.id for x in t.index.items if isinstance(x, A.Name)]
            if i not in names or j not in names:
                return fd, None
            key = repr(t.index)
            if writes.setdefault(t.obj.id, key) != key:
                return fd, None
    if writes:                                             # written tensors are read only at the same element
        for n in _walk(body):
            if isinstance(n, A.Index) and isinstance(n.obj, A.Name) and n.obj.id in writes \
                    and repr(n.index) != writes[n.obj.id]:
                return fd, None
        for n in _walk(body):                              # a written tensor used whole (e.g. passed on) is unsafe
            if isinstance(n, A.Call):
                for a in n.args:
                    if isinstance(a, A.Name) and a.id in writes:
                        return fd, None
    L, C = loop.line, loop.col

    def nm(x):
        return A.Name(x, line=L, col=C)

    def bi(op, a, b):
        return A.Binary(op, a, b, line=L, col=C)

    def nonneg(e):
        return A.Call(nm("max"), [A.Num(0, "0", None, line=L, col=C), e], [], line=L, col=C)
    t = "__apsi_flat"
    n_inner = nonneg(bi("-", hi_j, lo_j))
    total = bi("*", nonneg(bi("-", hi_i, lo_i)), n_inner)
    lets = [A.Let([i], None, bi("+", lo_i, bi("//", nm(t), n_inner)), False, line=L, col=C),
            A.Let([j], None, bi("+", lo_j, bi("%", nm(t), n_inner)), False, line=L, col=C)]
    flat = A.For([t], A.Range(A.Num(0, "0", None, line=L, col=C), total, False, line=L, col=C),
                 lets + list(body), True, None, None, line=L, col=C)
    new_body = [flat if s is loop else s for s in fd.body]
    nfd = A.FnDef(fd.name, fd.shape_params, fd.params, fd.ret, new_body, fd.is_expr, fd.decorators, fd.is_async,
                  line=fd.line, col=fd.col)
    return nfd, {"outer": i, "inner": j, "n_inner": n_inner, "outer_start": lo_i}


def _is_one(e):
    return isinstance(e, A.Num) and e.value == 1 and e.unit is None


def _range_parts(loop):
    """AST for (start, stop, step) of the parallel for."""
    from .compiler import Unsupported
    it = loop.iter
    one = A.Num(1, "1", None, line=loop.line, col=loop.col)
    if isinstance(it, A.Range):
        stop = A.Binary("+", it.end, one, line=loop.line, col=loop.col) if it.inclusive else it.end
        return it.start, stop, one
    if isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and not it.kwargs \
            and 1 <= len(it.args) <= 3:
        a = it.args
        zero = A.Num(0, "0", None, line=loop.line, col=loop.col)
        if len(a) == 1:
            return zero, a[0], one
        if len(a) == 2:
            return a[0], a[1], one
        return a[0], a[1], a[2]
    raise Unsupported("the parallel for of a GPU function must count over a range", loop)


def _written_arrays(body, loopvar):
    """{array name: True when every write is `name[loopvar, ...]` (so rows can be split across GPUs)}."""
    out = {}
    for n in _walk(body):
        tgt = None
        if isinstance(n, (A.Assign, A.AugAssign)):
            tgt = n.target
        if isinstance(tgt, A.Index):
            base = tgt
            while isinstance(base.obj, A.Index):
                base = base.obj
            if isinstance(base.obj, A.Name):
                first = base.index.items[0] if isinstance(base.index, A.TupleLit) else base.index
                rowwise = isinstance(first, A.Name) and first.id == loopvar
                out[base.obj.id] = out.get(base.obj.id, True) and rowwise
        if isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in _PURE):
            for a in n.args:                                   # a called function might write a tensor argument
                if isinstance(a, A.Name):
                    out[a.id] = False
    return out


_PURE = {"len", "sqrt", "abs", "floor", "ceil", "min", "max", "where", "clip", "float", "int", "bool", "round",
         "shape", "ndim"}


def _walk(nodes):
    from .compiler import _walk as w
    return w(nodes)


# ----------------------------------------------------------------------------- the kernel
def build_kernel(gf, key):
    """(nptx text, root spec, module ctx) for these argument types."""
    from . import compiler as C
    fd = gf.gpu_fndef
    _, loop, _ = kernel_shape(fd)
    opts = dict(gf.cpu.options)
    opts["gpu"] = True
    opts.pop("auto", None)
    mc = C.ModuleCtx(opts)
    mc.module.triple = "nvptx64-nvidia-cuda"
    mc.gpu_loop = loop
    pyfn = getattr(gf.fn, "_apsi_e", None) or gf.fn
    resolver = C.Resolver(pyfn, gf._apsi_free, opts)
    targs = [C.TV(C.ARR(t[1], t[2], True) if t[0] == "a" else t, d) for t, d in key]   # device copies are dense
    root = mc.spec(fd, targs, resolver)
    if any(s.globals for s in mc.order):
        raise Unsupported_("global tensors inside a GPU kernel (pass them as arguments)")
    mc.emit_all()
    ir = C.ir
    fn = ir.Function(mc.module, ir.FunctionType(ir.VoidType(), [C.i64t().as_pointer()]), name="apsi_kernel")
    fn.calling_convention = "nptx_kernel"
    b = ir.IRBuilder(fn.append_basic_block("entry"))
    pos = [0]

    def slot():
        p = b.gep(fn.args[0], [ir.Constant(C.i64t(), pos[0])])
        pos[0] += 1
        return b.load(p, align=8)
    from . import _unpack
    vals = [_unpack(b, t, slot, C) for t, _ in [(a.t, a.d) for a in targs]]
    C.call_spec(b, root.fn, vals)
    b.ret_void()
    mc.seal()
    ren = _gpu_math_map()
    text = str(mc.module)
    for line in text.splitlines():
        if line.startswith("declare"):
            name = line.split("@", 1)[1].split("(", 1)[0].strip('"')
            if name in ren:
                continue
            if not name.startswith(ALLOWED_DECL) and not name.startswith("apsi_gpu_"):
                what = name.replace("llvm.", "").split(".")[0]
                raise Unsupported_(f"{what}() is not available inside GPU kernels yet")
    from .nptx import compile_modules
    # exp, log, sin ... : Apsi's own (gpu_math.c, compiled by ANX C), there is no libm on the card
    return compile_modules([mc.module, _gpu_math_module()], "sm_75", entries=["apsi_kernel"], calls=ren), \
        root, mc, targs


_MATH1 = ("exp", "log", "log10", "log2", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "cbrt",
          "expm1", "log1p", "exp2")


def _gpu_math_map():
    """the kernel's calls of math functions -> Apsi's GPU versions (LLVM intrinsics and C library names)"""
    ren = {}
    for n in _MATH1:
        ren[f"llvm.{n}.f64"] = f"apsi_gpu_{n}"
        ren[f"llvm.{n}.f32"] = f"apsi_gpu_{n}f"
        ren[n] = f"apsi_gpu_{n}"
        ren[n + "f"] = f"apsi_gpu_{n}f"
    ren.update({"llvm.pow.f64": "apsi_gpu_pow", "llvm.pow.f32": "apsi_gpu_powf", "pow": "apsi_gpu_pow",
                "powf": "apsi_gpu_powf", "atan2": "apsi_gpu_atan2", "atan2f": "apsi_gpu_atan2f"})
    return ren


_MATH_MOD = []


def _gpu_math_module():
    """gpu_math.c as an IR module (ANX C), made once a process"""
    if not _MATH_MOD:
        from ..anxc import compile_file
        path = os.environ.get("APSI_GPU_MATH_C") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_math.c")
        _MATH_MOD.append(compile_file(path))
    return _MATH_MOD[0]


def Unsupported_(msg):
    from .compiler import Unsupported
    return Unsupported(msg)
