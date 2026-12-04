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


def _kinds(fd):
    kinds = []
    if fd.shape_params or fd.is_async:
        return None
    for p in fd.params:
        if not isinstance(p, A.Param) or p.default is not None or p.star:
            return None
        t = getattr(p, "type", None)
        if not (isinstance(t, A.TName) and t.name in SCALAR):
            return None
        kinds.append(SCALAR[t.name])
    return kinds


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


def compile_function(fd, cache_dir, auto=False, table=None):
    """{"sym", "kinds", "ret", "obj", "errors"} for a top-level @native function, or None (keeps the ordinary body)."""
    opts = {} if auto else native_options(fd)
    if opts is None:
        return None
    kinds = _kinds(fd)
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
