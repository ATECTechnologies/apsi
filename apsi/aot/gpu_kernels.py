"""@gpu functions in programs built with Apsi's own runtime: their PTX is made at build time (no Python at run time).

The kernel compiler of the host (apsi/native/gpu.py: one GPU thread per iteration of the `parallel for`, LLVM
NVPTX) runs on each top-level @gpu function while the program is built, for the argument types the function is
called with: every tensor parameter float32 (tensors on the card always are) or every one float64, scalars as
annotated (Int / Float / Bool; an unannotated parameter that is never indexed is a Float). The PTX goes into the
program; at run time the runtime loads it into the card once, copies host tensors over, launches one thread per
iteration, copies written tensors back and adds up `+=` reductions. Arguments of other types, no card, or a
function the kernel compiler does not take: the function's ordinary body runs on every processor core, as before.
"""
import copy

from .. import ast as A

ELEM_CODE = {"f4": "S", "f8": "D"}


def gpu_options(fd):
    """The @gpu options of a function definition (its only decorator), or None."""
    ds = fd.decorators or []
    if len(ds) != 1:
        return None
    d = ds[0]
    if isinstance(d, A.Name) and d.id == "gpu":
        return {}
    if isinstance(d, A.Call) and isinstance(d.func, A.Name) and d.func.id == "gpu" and not d.kwargs \
            and all(isinstance(x, A.Str) for x in d.args):
        return {x.value: True for x in d.args if x.value in ("fast",)}
    return None


def _walk(nodes):
    from ..native.compiler import _walk as w
    return w(nodes)


def _param_kinds(fd):
    """[("i"|"f"|"b", None) | ("a", ndim)] per parameter, or None when a parameter's kind cannot be told."""
    nd = {}
    for n in _walk(fd.body):
        if isinstance(n, A.Index):
            base, depth = n, 0
            while isinstance(base, A.Index):
                k = len(base.index.items) if isinstance(base.index, A.TupleLit) else 1
                depth += k
                base = base.obj
            if isinstance(base, A.Name):
                nd[base.id] = max(nd.get(base.id, 0), depth)
    out = []
    for p in fd.params:
        if not isinstance(p, A.Param) or p.default is not None or p.star:
            return None
        t = getattr(p, "type", None)
        if isinstance(t, A.TName) and t.name in ("Int", "Float", "Bool"):
            out.append(({"Int": "i", "Float": "f", "Bool": "b"}[t.name], None))
        elif t is None and p.name in nd:
            out.append(("a", nd[p.name]))
        elif t is None:
            out.append(("f", None))
        else:
            return None
    return out


class _GF:
    """What apsi.native.gpu.build_kernel reads of a GPU function."""


def build(fd, table, kinds=None):
    """{"variants": [(ptx, kinds)], "written": [bool per param], "ret_red", "red_types", "helper": FnDef} for a
    top-level @gpu function, or None (its ordinary body runs)."""
    opts = gpu_options(fd)
    if opts is None or fd.is_expr or fd.shape_params or fd.is_async:
        return None
    kinds = kinds or _param_kinds(fd)
    if kinds is None:
        return None
    try:
        from ..native import compiler as C, gpu as G
        from ..units import DIMLESS
        from .llvm_native import _TopFn
        if C.ir is None:
            return None
        gf = _GF()
        gf.gpu_fndef, gf.collapsed = G.collapse(fd)
        prelude, loop, ret = G.kernel_shape(gf.gpu_fndef)

        class _Cpu:
            options = dict(opts)
        gf.cpu = _Cpu()
        gf.fn = _TopFn(fd, table)
        gf._apsi_free = None
        variants, reds, red_types = [], None, None
        elems = ("f4", "f8") if any(k == "a" for k, _ in kinds) else ("f4",)
        for el in elems:
            key = tuple(((("a", el, nd, True) if k == "a" else {"i": C.I64, "f": C.F64, "b": C.BOOL}[k]), DIMLESS)
                        for k, nd in kinds)
            try:
                ptx, root, mc, _ = G.build_kernel(gf, key)
            except Exception:                      # noqa: BLE001 - this variant is not a kernel: the body runs
                continue
            code = "".join((ELEM_CODE[el] + str(nd)) if k == "a" else k for k, nd in kinds)
            variants.append((ptx, code))
            if reds is None:
                reds = [k for k, _ in mc.gpu_reds]
                red_types = "".join("i" if t == C.I64 else "f" for _, t in mc.gpu_reds)
                names = []
                for key_ in reds:                  # slot keys -> the declared names (as GpuPlan._slot_name)
                    if key_[0] == "param":
                        names.append(gf.gpu_fndef.params[key_[1]].name)
                        continue
                    nm = None
                    for n in _walk(gf.gpu_fndef.body):
                        if id(n) == key_[1] and isinstance(n, A.Let):
                            nm = n.targets[key_[2]]
                    names.append(nm)
        if not variants:
            return None
        ret_red = -1
        if ret is not None:
            if ret not in names:
                return None
            ret_red = names.index(ret)
        written = G._written_arrays(loop.body, loop.targets[0])
        start, stop, step = G._range_parts(loop)
        L, Cc = loop.line, loop.col
        items = [start, stop, step] + ([A.Name(ret, line=L, col=Cc)] if ret else [])
        helper = A.FnDef(fd.name + "__gpu_range", [], copy.deepcopy(fd.params), None,
                         copy.deepcopy(list(prelude)) + [A.Return(A.TupleLit(copy.deepcopy(items), line=L, col=Cc),
                                                                  line=L, col=Cc)],
                         False, [], line=fd.line, col=fd.col)
        return {"variants": variants, "written": [p.name in written for p in fd.params], "ret_red": ret_red,
                "red_types": red_types or "", "helper": helper}
    except Exception:                              # noqa: BLE001 - no llvmlite / NVPTX, an analysis problem
        return None


def build_parts(fd, table):
    """A @gpu function as kernels: [build(...)] with one entry, or one entry per `parallel for` when the function
    has several (scalar `let` / `var` lines may come before and between them; the last may be followed by
    `return` of a reduction). None: the ordinary body runs."""
    if gpu_options(fd) is None or fd.is_expr:
        return None
    body = fd.body
    loops = [k for k, s in enumerate(body) if isinstance(s, A.For) and s.parallel]
    if len(loops) <= 1:
        one = build(fd, table)
        return [one] if one is not None else None
    lets = []
    parts = []
    for k, s in enumerate(body):
        if isinstance(s, (A.Let, A.Pass, A.Assert)):
            lets.append(s)
            continue
        if isinstance(s, A.For) and s.parallel:
            tail = []
            if k == loops[-1] and k + 1 < len(body):
                rest = body[k + 1:]
                if len(rest) != 1 or not isinstance(rest[0], A.Return):
                    return None
                tail = rest
            elif k == loops[-1]:
                pass
            sub = A.FnDef(f"{fd.name}__part{len(parts)}", fd.shape_params, fd.params, fd.ret,
                          list(lets) + [s] + list(tail), False, fd.decorators, fd.is_async, line=fd.line, col=fd.col)
            info = build(sub, table, _param_kinds(fd))
            if info is None:
                return None
            info["helper"].name = f"{fd.name}__gpu_range{len(parts)}"
            parts.append(info)
            continue
        if isinstance(s, A.Return) and k > loops[-1]:
            continue
        return None                                  # anything else between the loops: the body runs
    codes = [set(c for _, c in p["variants"]) for p in parts]
    common = set.intersection(*codes)
    if not common:
        return None
    for p in parts:                                  # only variants every part has: all run on the card, or none
        p["variants"] = [v for v in p["variants"] if v[1] in common]
    return parts
