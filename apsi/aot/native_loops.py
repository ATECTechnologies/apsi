"""`parallel for` in ordinary code, on every core, in programs built with Apsi's own runtime.

Ordinary code runs on one interpreter state (one collector, one frame stack), so its iterations cannot run on
several threads. Each `parallel for` outside @native / @gpu functions is therefore also compiled, at build time,
as machine code by the native compiler (apsi/native/compiler.py), whose parallel for runs on every core: the loop
becomes a function of the values it reads from around it (tensors of floats, Int and Float numbers) and of at most
one `+=` reduction variable. At run time the loop's values are checked; when every one has the type compiled for
(float64 or float32 tensors on the processor, numbers), the machine code runs and the reduction is stored back;
otherwise, or when the machine code stops with an error (an index out of range), the ordinary loop runs as before
and reports what it always reported.
"""
import copy
import hashlib
import os

from .. import ast as A


def _walk(nodes):
    from ..native.compiler import _walk as w
    return w(nodes if isinstance(nodes, list) else [nodes])


def _bound_inside(loop):
    names = {t for t in loop.targets if isinstance(t, str)}
    for n in _walk(loop.body):
        if isinstance(n, A.Let):
            names |= {t for t in n.targets if isinstance(t, str)}
        elif isinstance(n, A.For):
            names |= {t for t in n.targets if isinstance(t, str)}
    return names


def analyse(loop, table):
    """(free names in order, their kinds, reduction name or None) for a parallel for, or None."""
    from ..native.compiler import NATIVE_BUILTINS
    if not isinstance(loop, A.For) or not loop.parallel or loop.else_body or loop.is_async or len(loop.targets) != 1 \
            or not isinstance(loop.targets[0], str):
        return None
    inside = _bound_inside(loop)
    called = set()
    for n in _walk([loop]):
        if isinstance(n, A.Call) and isinstance(n.func, A.Name):
            called.add(n.func.id)
        if isinstance(n, (A.Return, A.Break, A.Yield, A.YieldExpr, A.Await, A.Lambda, A.ListComp, A.DictComp,
                          A.GenExp, A.SetComp, A.Try, A.With, A.Global, A.Del, A.ClassDef, A.FnDef)):
            return None
    for c in called:
        if c not in NATIVE_BUILTINS and c not in table and c not in inside:
            return None
    names, order = {}, []
    for n in _walk([loop]):
        if isinstance(n, A.Name) and n.id not in inside and n.id not in called and n.id not in NATIVE_BUILTINS:
            if n.id not in names:
                names[n.id] = 0
                order.append(n.id)
    depth = {}
    for n in _walk([loop]):
        if isinstance(n, A.Index):
            base, d = n, 0
            while isinstance(base, A.Index):
                d += len(base.index.items) if isinstance(base.index, A.TupleLit) else 1
                base = base.obj
            if isinstance(base, A.Name):
                depth[base.id] = max(depth.get(base.id, 0), d)
    red = None
    for n in _walk(loop.body):                       # free names assigned in the loop: one += reduction at most
        tgt = n.target if isinstance(n, (A.Assign, A.AugAssign)) else None
        if isinstance(tgt, A.Name) and tgt.id not in inside:
            if not (isinstance(n, A.AugAssign) and n.op == "+") or (red is not None and red != tgt.id):
                return None
            red = tgt.id
        if isinstance(n, A.Assign) and n.more:
            return None
    ints = set()                                     # numbers used to count or index: Int
    for e in _walk([loop.iter]):
        if isinstance(e, A.Name):
            ints.add(e.id)
    for n in _walk(loop.body):
        if isinstance(n, A.For):
            for e in _walk([n.iter]):
                if isinstance(e, A.Name):
                    ints.add(e.id)
        if isinstance(n, A.Index):
            items = n.index.items if isinstance(n.index, A.TupleLit) else [n.index]
            for it in items:
                for e in _walk([it]):
                    if isinstance(e, A.Name):
                        ints.add(e.id)
    kinds = []
    for nm in order:
        if nm in depth:
            kinds.append(("a", depth[nm]))
        elif nm == red:
            kinds.append(("f", None))
        else:
            kinds.append(("i" if nm in ints else "f", None))
    if red is not None and kinds[order.index(red)][0] != "f":
        return None
    if not order:
        return None
    return order, kinds, red


def compile_loop(loop, table, cache_dir):
    """{"sym", "obj", "names", "variants": [(sym, kinds code)], "red"} or None."""
    info = analyse(loop, table)
    if info is None:
        return None
    order, kinds, red = info
    try:
        from ..native import compiler as C
        from ..native import engine as E
        from ..native import _unpack
        from ..units import DIMLESS
        from .llvm_native import _TopFn, _ALLOWED
        if C.ir is None:
            return None
        ir = C.ir
        L, Col = loop.line, loop.col
        params = [A.Param(nm + "__in" if nm == red else nm, None, None, None, line=L, col=Col) for nm in order]
        body = []
        if red is not None:
            body.append(A.Let([red], None, A.Name(red + "__in", line=L, col=Col), True, line=L, col=Col))
        body.append(copy.deepcopy(loop))
        body.append(A.Return(A.Name(red, line=L, col=Col) if red else A.Num(0, "0", None, line=L, col=Col),
                             line=L, col=Col))
        fd = A.FnDef(f"__ploop_{L}", [], params, None, body, False, [], False, line=L, col=Col)
        eng = E.engine()
        llvm = eng.llvm
        triple = "x86_64-w64-windows-gnu" if os.name == "nt" and eng.triple.startswith("x86_64") else eng.triple
        variants = []
        objs = []
        elems = ("f8", "f4") if any(k == "a" for k, _ in kinds) else ("f8",)
        for el in elems:
            key = [(("a", el, nd, True) if k == "a" else {"i": C.I64, "f": C.F64}[k]) for k, nd in kinds]
            mc = C.ModuleCtx({})
            try:
                root = mc.spec(fd, [C.TV(t, DIMLESS) for t in key], C.Resolver(_TopFn(fd, table), {}, {}))
                rt = root.ret.t if root.ret is not None else C.NONE
                if rt not in (C.I64, C.F64):
                    continue
                mc.emit_all()
            except Exception:                       # noqa: BLE001 - this variant does not compile
                continue
            if mc.print_sites or mc.gslots or mc.assert_msgs:
                continue
            m = mc.module
            fn = ir.Function(m, ir.FunctionType(C.i64t(), [C.i64t().as_pointer()]), name="apsi_ploop_HASH")
            b = ir.IRBuilder(fn.append_basic_block("entry"))
            pos = [0]

            def slot():
                p = b.gep(fn.args[0], [ir.Constant(C.i64t(), pos[0])])
                pos[0] += 1
                return b.load(p, align=8)
            vals = [_unpack(b, t, slot, C) for t in key]
            r = b.call(root.fn, vals)
            if root.ret.npv is C.DYN:
                r = b.extract_value(r, 0)
            b.ret(b.bitcast(r, C.i64t()) if rt == C.F64 else r)
            text = str(m)
            ok = True
            for line in text.splitlines():
                if line.startswith("declare"):
                    name = line.split("@", 1)[1].split("(", 1)[0].strip('"')
                    if not (name in _ALLOWED or name.startswith("llvm.")):
                        ok = False
                elif line.startswith("@") and " external " in line and "apsi_err" not in line:
                    ok = False
            if not ok:
                continue
            tag = hashlib.sha256((text + triple).encode()).hexdigest()[:20]
            sym = f"apsi_ploop_{tag}"
            text = text.replace("apsi_ploop_HASH", sym)
            key_h = hashlib.sha256((text + triple + eng.cpu + eng.features + eng.llvm_version).encode()).hexdigest()[:24]
            os.makedirs(cache_dir, exist_ok=True)
            obj = os.path.join(cache_dir, f"ploop-{key_h}.o")
            if not os.path.exists(obj):
                mod = llvm.parse_assembly(text)
                mod.triple = triple
                tm = llvm.Target.from_triple(triple).create_target_machine(cpu=eng.cpu, features=eng.features, opt=3,
                                                                           reloc="pic", codemodel="default")
                mod.data_layout = str(tm.target_data)
                mod.verify()
                eng.optimize(mod)
                data = tm.emit_object(mod)
                tmp = obj + f".{os.getpid()}.tmp"
                with open(tmp, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, obj)
            code = "".join(({"f8": "D", "f4": "S"}[el] + str(nd)) if k == "a" else ("F" if nm == red else k)
                           for (k, nd), nm in zip(kinds, order))   # F: the total must already be a Float
            variants.append((sym, code))
            objs.append(obj)
        if not variants:
            return None
        return {"names": order, "variants": variants, "objs": objs, "red": red}
    except Exception:                                # noqa: BLE001 - no llvmlite, an LLVM error: the loop as is
        return None


def parallel_loops(prog_body, table):
    """Every parallel for of the program outside @native / @gpu functions."""
    out = []

    def compiled(fd):
        for d in fd.decorators or []:
            f = d.func if isinstance(d, A.Call) else d
            if isinstance(f, A.Name) and f.id in ("native", "gpu"):
                return True
        return False

    def visit(stmts):
        if not isinstance(stmts, list):
            return
        for s in stmts:
            if isinstance(s, A.FnDef):
                if not compiled(s) and not s.is_expr:
                    visit(s.body)
                continue
            if isinstance(s, A.For) and s.parallel:
                out.append(s)
                continue
            for attr in ("body", "else_body", "final_body"):
                sub = getattr(s, attr, None)
                if isinstance(sub, list):
                    visit([x for x in sub if isinstance(x, A.AST)])
            if isinstance(s, A.If):
                for _, b in s.branches:
                    visit(b)
            for m in getattr(s, "methods", None) or []:
                if isinstance(m, A.FnDef) and not m.is_expr and not compiled(m):
                    visit(m.body)
    visit(prog_body)
    return out
