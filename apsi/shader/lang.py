"""Apsi's shader language: the front end.

GPU code is written as ordinary Apsi functions with a decorator:

    @kernel                 # compute: one thread per index, i = 0 .. n-1
    fn saxpy(i: Int, a: Float, x: Buffer[Float], y: Buffer[Float]):
        y[i] = a * x[i] + y[i]

    @vertex                 # its parameters are the vertex's attributes (and uniforms / textures)
    fn vs(pos: Vec3, normal: Vec3, scene: Uniform[Scene]):
        return (scene.view_proj * vec4(pos, 1.0), normal)       # clip position, then what the fragment gets

    @fragment               # its parameters: what the vertex stage returned after the position
    fn fs(normal: Vec3, scene: Uniform[Scene]) -> Vec4:
        return vec4(lambert(normal, scene.light_dir) * scene.color, 1.0)

Other functions (without a decorator) are helpers, inlined where they are called. `struct` declares the layout of
uniform data. The front end checks types and lowers everything to a small typed tree that the SPIR-V (Vulkan) and
GLSL (OpenGL) writers share."""
from .. import ast as A
from .types import (T, VOID, BOOL, F32, F64, I32, U32, TEXTURE, NAMED, vec, mat, buffer, uniform)


class ShaderError(Exception):
    def __init__(self, msg, node=None):
        line = getattr(node, "line", 0) if node is not None else 0
        super().__init__(f"line {line}: {msg}" if line else msg)


class E:
    """a typed expression"""
    __slots__ = ("op", "t", "args", "x")

    def __init__(self, op, t, args=(), x=None):
        self.op, self.t, self.args, self.x = op, t, list(args), x

    def __repr__(self):
        return f"E({self.op}, {self.t!r}, {self.args}, {self.x!r})"


SWZ = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3, "s": 0, "t": 1, "p": 2, "q": 3}

# builtin functions: name -> (GLSL.std.450 number or a core op name, how the result type follows)
GLSL450 = {"round": 1, "trunc": 3, "fabs": 4, "sabs": 5, "fsign": 6, "floor": 8, "ceil": 9, "fract": 10,
           "sin": 13, "cos": 14, "tan": 15, "asin": 16, "acos": 17, "atan": 18, "sinh": 19, "cosh": 20,
           "tanh": 21, "atan2": 25, "pow": 26, "exp": 27, "log": 28, "exp2": 29, "log2": 30, "sqrt": 31,
           "inversesqrt": 32, "fmin": 37, "smin": 39, "fmax": 40, "smax": 42, "fclamp": 43, "sclamp": 45,
           "mix": 46, "step": 48, "smoothstep": 49, "fma": 50, "length": 66, "distance": 67, "cross": 68,
           "normalize": 69, "reflect": 71, "refract": 72}
UNARY_F = ("floor", "ceil", "fract", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "exp",
           "log", "exp2", "log2", "sqrt", "inversesqrt", "round", "trunc", "normalize")


class Stage:
    """a compiled entry point: kind ('kernel' | 'vertex' | 'fragment'), body, interface"""

    def __init__(self, kind, name):
        self.kind, self.name = kind, name
        self.body = []
        self.ids = []                   # kernel: the index parameters (1-3)
        self.local_size = (64, 1, 1)
        self.scalars = []               # kernel: (name, type) passed by value (push constants)
        self.buffers = []               # (name, element type, written)
        self.uniforms = []              # (name, struct type)
        self.textures = []              # names
        self.inputs = []                # vertex / fragment: (name, type) by location
        self.outputs = []               # (type) by location (vertex: after the position)
        self.ret = VOID
        self.uses_f64 = False
        self.bindings = None            # name -> binding shared by a pipeline's stages (link_stages), else in order

    def binding(self, name, default):
        return self.bindings.get(name, default) if self.bindings else default


def link_numbering(stages):
    """one numbering of the resources of several drawing stages (buffers, uniforms, textures; first seen first);
    the same name must be the same kind of resource everywhere"""
    order, kinds = [], {}
    for kind in ("buffers", "uniforms", "textures"):
        for st in stages:
            for item in getattr(st, kind):
                name = item if isinstance(item, str) else item[0]
                what = kind if kind != "uniforms" else "uniform " + item[1].name
                if name in kinds and kinds[name] != what:
                    raise ShaderError(f"{name} is a {kinds[name]} in one stage and a {what} in {st.name}")
                if name not in kinds:
                    kinds[name] = what
                    order.append(name)
    m = {n: k for k, n in enumerate(order)}
    for st in stages:
        st.bindings = m
    return order


def link_stages(vs, fs):
    """one descriptor numbering for a vertex and a fragment stage (the same name is the same resource): buffers,
    then uniforms, then textures, the vertex stage's first; checks that what vs gives is what fs takes"""
    order = []
    for kind in ("buffers", "uniforms", "textures"):
        for st in (vs, fs):
            if st is None:
                continue
            for item in getattr(st, kind):
                name = item if isinstance(item, str) else item[0]
                if name not in [n for n, _ in order]:
                    order.append((name, kind))
    for st in (vs, fs):
        if st is None:
            continue
        for item in st.uniforms:
            for other in (vs, fs):
                if other is not None and other is not st:
                    for o in other.uniforms:
                        if o[0] == item[0] and o[1].name != item[1].name:
                            raise ShaderError(f"uniform {item[0]} is {item[1].name} in {st.name} but "
                                              f"{o[1].name} in {other.name}")
    m = {n: k for k, (n, _) in enumerate(order)}
    for st in (vs, fs):
        if st is not None:
            st.bindings = m
    if vs is not None and fs is not None:
        outs, ins = list(vs.outputs), [t for _, t in fs.inputs]
        if len(outs) < len(ins):
            raise ShaderError(f"{fs.name} takes {len(ins)} values from the vertex stage but {vs.name} gives "
                              f"{len(outs)} (after the position)")
        for k, (a, b) in enumerate(zip(outs, ins)):
            if str(a) != str(b):
                raise ShaderError(f"value {k + 1} from {vs.name} is {a} but {fs.name} takes {fs.inputs[k][0]}: {b}")
    return [(n, kind) for n, kind in order]


class Front:
    def __init__(self, prog):
        self.structs = {}
        self.fns = {}
        for s in prog.body:
            if isinstance(s, A.StructDef):
                fields = []
                for p in s.fields:
                    fields.append((p.name, self.type_of(p.type, s)))
                self.structs[s.name] = T("struct", name=s.name, fields=fields)
            elif isinstance(s, A.FnDef):
                self.fns[s.name] = s
        self.tmp = 0

    # ------------------------------------------------------------------ types
    def type_of(self, te, node=None):
        if te is None:
            return None
        if isinstance(te, A.TName):
            if te.name == "Buffer":
                return buffer(self.type_of(te.args[0], node))
            if te.name == "Uniform":
                st = self.type_of(te.args[0], node)
                if st.kind != "struct":
                    raise ShaderError("Uniform[...] takes a struct", node)
                return uniform(st)
            if te.name in NAMED:
                return NAMED[te.name]
            if te.name in self.structs:
                return self.structs[te.name]
        raise ShaderError(f"unknown GPU type {getattr(te, 'name', te)}", node)

    # ------------------------------------------------------------------ entry points
    def stage(self, name):
        fd = self.fns.get(name)
        if fd is None:
            raise ShaderError(f"no function {name}")
        kind, opts = None, {}
        for d in fd.decorators or []:
            dn = d.func.id if isinstance(d, A.Call) and isinstance(d.func, A.Name) else \
                d.id if isinstance(d, A.Name) else None
            if dn in ("kernel", "vertex", "fragment", "gpu"):
                kind = "kernel" if dn == "gpu" else dn
                if isinstance(d, A.Call):
                    if d.args:
                        opts["size"] = d.args[0]
                    for k, v in d.kwargs or []:
                        opts[k] = v
        if kind is None:
            raise ShaderError(f"{name} has no @kernel, @vertex or @fragment", fd)
        st = Stage(kind, name)
        self.st = st
        self.scope = [{}]
        self.loops = []
        self.leave = []
        dims = 1
        if "dims" in opts:
            dims = self.const_int(opts["dims"])
        size = None
        if "size" in opts:
            v = opts["size"]
            size = [self.const_int(x) for x in v.items] if isinstance(v, A.TupleLit) else [self.const_int(v)]
            if dims == 1 and len(size) > 1:
                dims = len(size)
        for k, p in enumerate(fd.params):
            t = self.type_of(p.type, fd) if p.type is not None else None
            if t is None:
                raise ShaderError(f"parameter {p.name} of a GPU function needs a type", fd)
            if kind == "kernel" and k < dims:
                if t != I32:
                    raise ShaderError(f"the index parameter {p.name} must be Int", fd)
                st.ids.append(p.name)
                self.bind(p.name, E("id", I32, x=k))
                continue
            if t.kind == "buffer":
                st.buffers.append([p.name, t.elem, False])
                self.bind(p.name, E("buffer", t, x=p.name))
            elif t.kind == "uniform":
                st.uniforms.append((p.name, t.elem))
                self.bind(p.name, E("uniform", t, x=p.name))
            elif t == TEXTURE:
                st.textures.append(p.name)
                self.bind(p.name, E("texture", t, x=p.name))
            elif kind == "kernel":
                if not (t.scalar or t.kind in ("vec", "mat")):
                    raise ShaderError(f"kernel parameter {p.name}: {t!r} cannot be passed by value", fd)
                st.scalars.append((p.name, t))
                self.bind(p.name, E("pc", t, x=p.name))
            else:
                st.inputs.append((p.name, t))
                self.bind(p.name, E("in", t, x=len(st.inputs) - 1))
        if kind == "kernel":
            st.local_size = tuple((size or ([64] if dims == 1 else [8, 8] if dims == 2 else [4, 4, 4])) +
                                  [1] * (3 - len(size or ([64] if dims == 1 else [8, 8] if dims == 2 else [4, 4, 4]))))
        st.ret = self.type_of(fd.ret, fd) if fd.ret is not None else None
        self.entry_ret = []
        body = self.block(fd.body)
        if kind == "fragment" and not self.entry_ret:
            raise ShaderError("a fragment function returns its color (Vec4)", fd)
        if kind == "vertex" and not self.entry_ret:
            raise ShaderError("a vertex function returns its clip position (Vec4), then what goes to the fragment",
                              fd)
        st.body = body
        if kind == "vertex":
            t0 = self.entry_ret[0]
            parts = t0.fields if t0.kind == "tuple" else [t0]
            if parts[0] != vec(F32, 4):
                raise ShaderError("a vertex function returns the clip position (Vec4) first", fd)
            st.outputs = parts[1:]
        elif kind == "fragment":
            t0 = self.entry_ret[0]
            st.outputs = t0.fields if t0.kind == "tuple" else [t0]
        return st

    def const_int(self, e):
        if isinstance(e, A.Num) and isinstance(e.value, int):
            return e.value
        raise ShaderError("a whole number constant is needed here", e)

    # ------------------------------------------------------------------ scopes
    def bind(self, name, e):
        self.scope[-1][name] = e

    def look(self, name, node):
        for s in reversed(self.scope):
            if name in s:
                return s[name]
        raise ShaderError(f"unknown name {name} in GPU code", node)

    def fresh(self, base):
        self.tmp += 1
        return f"{base}_{self.tmp}"

    # ------------------------------------------------------------------ statements
    def block(self, stmts):
        out = []
        self.scope.append({})
        for s in stmts:
            self.stmt(s, out)
        self.scope.pop()
        return out

    def declare(self, name, e, out, node):
        """a new local (a Function variable), set to e"""
        if e.t.kind in ("buffer", "uniform", "texture", "tuple"):
            if e.t.kind == "tuple" and e.op == "tuple":
                raise ShaderError("unpack a tuple: let (a, b) = ...", node)
            self.bind(name, e)                              # (an alias of a resource)
            return
        v = self.fresh(name)
        out.append(("local", v, e.t, e))
        self.bind(name, E("local", e.t, x=v))

    def stmt(self, s, out):
        if isinstance(s, (A.Pass, A.Declare)):
            return
        if isinstance(s, A.Let):
            if s.value is None:
                raise ShaderError("a GPU variable needs a value", s)
            pre = []
            e = self.expr(s.value, pre)
            out.extend(pre)
            if s.type is not None:
                e = self.convert(e, self.type_of(s.type, s), s)
            tg = s.targets
            if len(tg) == 1 and isinstance(tg[0], str):
                return self.declare(tg[0], e, out, s)
            names = tg[0] if len(tg) == 1 and isinstance(tg[0], list) else tg
            if e.t.kind != "tuple" or len(names) != len(e.t.fields):
                raise ShaderError("unpacking needs a tuple of as many values", s)
            for k, n in enumerate(names):
                self.declare(n, e.args[k] if e.op == "tuple" else E("tget", e.t.fields[k], [e], k), out, s)
            return
        if isinstance(s, A.Assign):
            pre = []
            e = self.expr(s.value, pre)
            out.extend(pre)
            for tgt in [s.target] + list(s.more or []):
                self.assign(tgt, e, out, s)
            return
        if isinstance(s, A.AugAssign):
            pre = []
            cur = self.expr(s.target, pre)
            v = self.expr(s.value, pre)
            out.extend(pre)
            self.assign(s.target, self.binop(s.op, cur, v, s), out, s)
            return
        if isinstance(s, A.ExprStmt):
            pre = []
            e = self.expr(s.expr, pre)
            out.extend(pre)
            if e.op not in ("const", "local", "pc", "in", "id"):
                out.append(("expr", e))
            return
        if isinstance(s, A.If):
            self.if_chain(s.branches, s.else_body, out)
            return
        if isinstance(s, A.For):
            return self.for_(s, out)
        if isinstance(s, A.While):
            pre = []
            c = self.cond(s.cond, pre)
            self.loops.append(True)
            body = self.block(s.body)
            self.loops.pop()
            if pre:                                         # the condition needs statements: test inside
                out.append(("while", E("const", BOOL, x=True), pre + [("if", E("not", BOOL, [c]), [("break",)], [])]
                            + body))
            else:
                out.append(("while", c, body))
            return
        if isinstance(s, A.Break):
            if not self.loops:
                raise ShaderError("break outside a loop", s)
            out.append(("break",))
            return
        if isinstance(s, A.Continue):
            if not self.loops:
                raise ShaderError("continue outside a loop", s)
            out.append(("continue",))
            return
        if isinstance(s, A.Return):
            pre = []
            e = self.expr(s.value, pre) if s.value is not None else None
            out.extend(pre)
            if self.leave:                                  # inside an inlined helper
                var, rt, loops = self.leave[-1]
                if len(self.loops) != loops:
                    raise ShaderError("a GPU helper function cannot return from inside a loop", s)
                if e is not None:
                    out.append(("set", var, self.convert(e, rt, s) if rt is not None else e))
                out.append(("leave",))
                return
            if e is not None:
                if self.st.ret is not None:
                    e = self.convert(e, self.st.ret, s)
                self.entry_ret.append(e.t)
            out.append(("return", e))
            return
        if isinstance(s, A.Assert):
            return                                          # (no assertions on the GPU)
        raise ShaderError(f"{type(s).__name__} is not available in GPU code", s)

    def if_chain(self, branches, else_body, out):
        (c, body), rest = branches[0], branches[1:]
        pre = []
        ce = self.cond(c, pre)
        out.extend(pre)
        then = self.block(body)
        other = []
        if rest:
            self.if_chain(rest, else_body, other)
        elif else_body:
            other = self.block(else_body)
        out.append(("if", ce, then, other))

    def for_(self, s, out):
        if s.else_body:
            raise ShaderError("for ... else is not available in GPU code", s)
        if len(s.targets) != 1 or not isinstance(s.targets[0], str):
            raise ShaderError("a GPU for loop counts with one name", s)
        it = s.iter
        step = None
        if isinstance(it, A.Range):
            lo, hi, incl = it.start, it.end, it.inclusive
        elif isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and 1 <= len(it.args) <= 3:
            a = it.args
            lo, hi, incl = (A.Num(0, "0", None), a[0], False) if len(a) == 1 else (a[0], a[1], False)
            step = a[2] if len(a) == 3 else None
        else:
            raise ShaderError("a GPU for loop goes over a range (a..b, range(...))", s)
        pre = []
        elo = self.convert(self.expr(lo, pre), I32, s)
        ehi = self.convert(self.expr(hi, pre), I32, s)
        est = self.convert(self.expr(step, pre), I32, s) if step is not None else E("const", I32, x=1)
        out.extend(pre)
        if incl:
            ehi = E("bin", I32, [ehi, E("const", I32, x=1)], "+")
        hv = self.fresh("end")
        out.append(("local", hv, I32, ehi))
        v = self.fresh(s.targets[0])
        self.scope.append({s.targets[0]: E("local", I32, x=v)})
        self.loops.append(True)
        body = self.block(s.body)
        self.loops.pop()
        self.scope.pop()
        down = est.op == "const" and est.x < 0
        out.append(("for", v, elo, E("local", I32, x=hv), est, body, down))

    # ------------------------------------------------------------------ assignment
    def assign(self, tgt, e, out, node):
        if isinstance(tgt, A.Name):
            cur = self.look(tgt.id, tgt)
            if cur.op != "local":
                if cur.op in ("pc", "in", "id"):              # a parameter: a local copy from now on
                    self.declare(tgt.id, self.convert(e, cur.t, node), out, node)
                    return
                raise ShaderError(f"{tgt.id} cannot be assigned", node)
            out.append(("set", cur.x, self.convert(e, cur.t, node)))
            return
        if isinstance(tgt, A.Index):
            pre = []
            obj = self.expr(tgt.obj, pre)
            idx = self.convert(self.expr(tgt.index, pre), I32, node) if not isinstance(tgt.index, A.TupleLit) \
                else None
            out.extend(pre)
            if obj.op == "buffer":
                self.mark_written(obj.x)
                out.append(("store", obj.x, idx, self.convert(e, obj.t.elem, node)))
                return
            if obj.op == "local" and obj.t.kind in ("vec", "mat"):
                out.append(("set_comp", obj.x, idx, self.convert(e, obj.t.elem, node)))
                return
            raise ShaderError("only buffers, vectors and matrices take [ ] = ...", node)
        if isinstance(tgt, A.Attr):
            pre = []
            obj = self.expr(tgt.obj, pre)
            out.extend(pre)
            if obj.op == "local" and obj.t.kind == "vec" and len(tgt.name) == 1 and tgt.name in SWZ:
                k = SWZ[tgt.name]
                if k >= obj.t.n:
                    raise ShaderError(f"{obj.t!r} has no .{tgt.name}", node)
                out.append(("set_comp", obj.x, E("const", I32, x=k), self.convert(e, obj.t.elem, node)))
                return
            if obj.op == "bufget" and obj.t.kind == "struct":
                raise ShaderError("set a struct in a buffer field by field is not available yet", node)
            raise ShaderError("this cannot be assigned on the GPU", node)
        raise ShaderError("this cannot be assigned on the GPU", node)

    def mark_written(self, name):
        for b in self.st.buffers:
            if b[0] == name:
                b[2] = True

    # ------------------------------------------------------------------ expressions
    def cond(self, node, pre):
        e = self.expr(node, pre)
        if e.t != BOOL:
            if e.t.scalar and e.t.numeric:
                return self.cmp("!=", e, E("const", e.t, x=0), node)
            raise ShaderError(f"a condition must be Bool, not {e.t!r}", node)
        return e

    def convert(self, e, t, node):
        if t is None or e.t == t:
            return e
        if e.op == "const" and t.scalar and e.t.scalar:
            v = e.x
            if t.kind in ("f32", "f64"):
                return E("const", t, x=float(v))
            if t.kind in ("i32", "u32") and isinstance(v, int):
                return E("const", t, x=v)
        if e.t.scalar and t.scalar and e.t.numeric and t.numeric:
            if t.kind in ("f32", "f64") or e.t.kind in ("i32", "u32") and t.kind in ("i32", "u32"):
                return E("conv", t, [e])
            raise ShaderError(f"{e.t!r} is not turned into {t!r} by itself: use Int(x)", node)
        if t.kind == "vec" and e.t.scalar and e.t.numeric:
            s = self.convert(e, t.elem, node)
            return E("construct", t, [s] * t.n)
        if t.kind == "vec" and e.t.kind == "vec" and e.t.n == t.n:
            return E("conv", t, [e])
        if t.kind == "tuple" and e.t.kind == "tuple" and len(t.fields) == len(e.t.fields) and e.op == "tuple":
            return E("tuple", t, [self.convert(x, ft, node) for x, ft in zip(e.args, t.fields)])
        raise ShaderError(f"a {e.t!r} where a {t!r} is needed", node)

    def num(self, v, node):
        if isinstance(v, bool):
            return E("const", BOOL, x=v)
        if isinstance(v, int):
            if not -(1 << 31) <= v < (1 << 31):
                raise ShaderError("an Int on the GPU is 32-bit", node)
            return E("const", I32, x=v)
        return E("const", F32, x=float(v))

    def expr(self, n, pre):
        if isinstance(n, A.Num):
            if n.unit is not None:
                raise ShaderError("units are not available in GPU code", n)
            return self.num(n.value, n)
        if isinstance(n, A.Bool):
            return E("const", BOOL, x=bool(n.value))
        if isinstance(n, A.Name):
            if n.id == "pi":
                return E("const", F32, x=3.141592653589793)
            if n.id == "inf":
                return E("const", F32, x=float("inf"))
            return self.look(n.id, n)
        if isinstance(n, A.Unary):
            v = self.expr(n.operand, pre)
            if n.op == "-":
                if v.op == "const" and v.t.scalar:
                    return E("const", v.t, x=-v.x)
                if not v.t.numeric and v.t.kind != "mat":
                    raise ShaderError(f"-{v.t!r}", n)
                return E("neg", v.t, [v])
            if n.op == "+":
                return v
            if n.op == "not":
                c = self.convert_bool(v, n)
                return E("not", BOOL, [c])
            raise ShaderError(f"operator {n.op} on the GPU", n)
        if isinstance(n, A.Binary):
            a = self.expr(n.left, pre)
            b = self.expr(n.right, pre)
            if n.op in ("<", "<=", ">", ">=", "==", "!="):
                return self.cmp(n.op, a, b, n)
            return self.binop(n.op, a, b, n)
        if isinstance(n, A.Chain):
            vals = [self.expr(x, pre) for x in n.operands]
            out = None
            for k, op in enumerate(n.ops):
                c = self.cmp(op, vals[k], vals[k + 1], n)
                out = c if out is None else E("and", BOOL, [out, c])
            return out
        if isinstance(n, A.Logic):
            a = self.convert_bool(self.expr(n.left, pre), n)
            b = self.convert_bool(self.expr(n.right, pre), n)
            return E(n.op, BOOL, [a, b])
        if isinstance(n, A.IfExpr):
            c = self.convert_bool(self.expr(n.cond, pre), n)
            a = self.expr(n.a, pre)
            b = self.expr(n.b, pre)
            t = self.unify(a.t, b.t, n)
            return E("select", t, [c, self.convert(a, t, n), self.convert(b, t, n)])
        if isinstance(n, A.TupleLit):
            items = [self.expr(x, pre) for x in n.items]
            return E("tuple", T("tuple", fields=[x.t for x in items]), items)
        if isinstance(n, A.Attr):
            return self.attr(n, pre)
        if isinstance(n, A.Index):
            return self.index(n, pre)
        if isinstance(n, A.Call):
            return self.call(n, pre)
        raise ShaderError(f"{type(n).__name__} is not available in GPU code", n)

    def convert_bool(self, e, node):
        if e.t == BOOL:
            return e
        if e.t.scalar and e.t.numeric:
            return self.cmp("!=", e, E("const", e.t, x=0), node)
        raise ShaderError(f"a condition must be Bool, not {e.t!r}", node)

    def unify(self, a, b, node):
        if a == b:
            return a
        if a.scalar and b.scalar and a.numeric and b.numeric:
            if F64 in (a, b):
                return F64
            if F32 in (a, b):
                return F32
            return I32
        if a.kind == "vec" and b.scalar:
            return vec(self.unify(a.elem, b, node), a.n) if a.elem.kind != "bool" else a
        if b.kind == "vec" and a.scalar:
            return vec(self.unify(b.elem, a, node), b.n)
        if a.kind == "vec" and b.kind == "vec" and a.n == b.n:
            return vec(self.unify(a.elem, b.elem, node), a.n)
        raise ShaderError(f"{a!r} and {b!r} do not mix", node)

    def cmp(self, op, a, b, node):
        if a.t.kind == "vec" or b.t.kind == "vec":
            raise ShaderError("compare vectors with all(a == b) / any(...)", node)
        if a.t == BOOL and b.t == BOOL and op in ("==", "!="):
            return E("cmp", BOOL, [a, b], op)
        t = self.unify(a.t, b.t, node)
        return E("cmp", BOOL, [self.convert(a, t, node), self.convert(b, t, node)], op)

    def binop(self, op, a, b, node):
        ta, tb = a.t, b.t
        if op == "@" or (op == "*" and (ta.kind == "mat" or tb.kind == "mat")):
            if ta.kind == "mat" and tb.kind == "mat":
                return E("matmul", ta, [a, b])
            if ta.kind == "mat" and tb.kind == "vec" and tb.n == ta.n:
                return E("matvec", tb, [a, self.convert(b, vec(F32, ta.n), node)])
            if ta.kind == "vec" and tb.kind == "mat":
                return E("vecmat", ta, [self.convert(a, vec(F32, tb.n), node), b])
            if ta.kind == "mat" and tb.scalar:
                return E("matscale", ta, [a, self.convert(b, F32, node)])
            if tb.kind == "mat" and ta.scalar:
                return E("matscale", tb, [b, self.convert(a, F32, node)])
            raise ShaderError(f"{ta!r} @ {tb!r}", node)
        if op == "**":
            t = self.unify(ta, tb, node)
            if t.base in ("i32", "u32"):
                t = vec(F32, t.n) if t.kind == "vec" else F32
            if b.op == "const" and b.t.scalar and b.x == 2:
                x = self.convert(a, t, node)
                return E("bin", t, [x, x], "*")
            return E("ext", t, [self.convert(a, t, node), self.convert(b, t, node)], "pow")
        if op not in ("+", "-", "*", "/", "//", "%", "&", "|", "^", "<<", ">>"):
            raise ShaderError(f"operator {op} on the GPU", node)
        if op == "/":                                       # Apsi: / is true division (Float) also for Ints
            t = self.unify(ta, tb, node)
            if t.base in ("i32", "u32"):
                t = vec(F32, t.n) if t.kind == "vec" else F32
            return E("bin", t, [self.convert(a, t, node), self.convert(b, t, node)], "/")
        t = self.unify(ta, tb, node)
        if op in ("&", "|", "^", "<<", ">>") and t.base not in ("i32", "u32"):
            raise ShaderError(f"{op} needs Ints", node)
        return E("bin", t, [self.convert(a, t, node), self.convert(b, t, node)], op)

    def attr(self, n, pre):
        obj = self.expr(n.obj, pre)
        name = n.name
        t = obj.t
        if t.kind == "vec":
            if all(c in SWZ for c in name) and 1 <= len(name) <= 4:
                ks = [SWZ[c] for c in name]
                if any(k >= t.n for k in ks):
                    raise ShaderError(f"{t!r} has no .{name}", n)
                if len(ks) == 1:
                    return E("extract", t.elem, [obj], ks[0])
                return E("swizzle", vec(t.elem, len(ks)), [obj], ks)
        if t.kind == "uniform":
            for k, (fname, ft) in enumerate(t.elem.fields):
                if fname == name:
                    return E("ufield", ft, [obj], k)
            raise ShaderError(f"{t.elem.name} has no field {name}", n)
        if t.kind == "struct":
            for k, (fname, ft) in enumerate(t.fields):
                if fname == name:
                    return E("sfield", ft, [obj], k)
            raise ShaderError(f"{t.name} has no field {name}", n)
        if t.kind == "buffer" and name in ("len", "size"):
            return E("buflen", I32, [obj])
        raise ShaderError(f"{t!r} has no .{name}", n)

    def index(self, n, pre):
        obj = self.expr(n.obj, pre)
        if isinstance(n.index, A.TupleLit):
            raise ShaderError("index GPU data with one Int", n)
        idx = self.convert(self.expr(n.index, pre), I32, n)
        t = obj.t
        if t.kind == "buffer":
            return E("bufget", t.elem, [obj, idx])
        if t.kind == "vec":
            return E("vecget", t.elem, [obj, idx])
        if t.kind == "mat":
            return E("vecget", t.elem, [obj, idx])          # a column
        if t.kind == "tuple" and idx.op == "const":
            return E("tget", t.fields[idx.x], [obj], idx.x)
        raise ShaderError(f"{t!r} cannot be indexed", n)

    # ------------------------------------------------------------------ calls
    def call(self, n, pre):
        if isinstance(n.func, A.Attr) and isinstance(n.func.obj, A.Name) and n.func.obj.id in ("math", "gpu"):
            fname = n.func.name
        elif isinstance(n.func, A.Name):
            fname = n.func.id
        else:
            raise ShaderError("call a function by its name in GPU code", n)
        if n.kwargs:
            raise ShaderError("keyword arguments are not available in GPU code", n)
        args = [self.expr(x, pre) for x in n.args]
        if fname in self.fns and not any(
                (isinstance(d, A.Name) and d.id in ("kernel", "vertex", "fragment", "gpu")) or
                (isinstance(d, A.Call) and isinstance(d.func, A.Name) and d.func.id in ("kernel", "vertex", "fragment"))
                for d in (self.fns[fname].decorators or [])):
            return self.inline(self.fns[fname], args, pre, n)
        return self.builtin(fname, args, n)

    def inline(self, fd, args, pre, node):
        if len(args) != len(fd.params):
            raise ShaderError(f"{fd.name} takes {len(fd.params)} arguments", node)
        if getattr(self, "_depth", 0) > 32:
            raise ShaderError(f"{fd.name}: GPU helpers cannot call themselves", node)
        self._depth = getattr(self, "_depth", 0) + 1
        scope = {}
        for p, a in zip(fd.params, args):
            t = self.type_of(p.type, fd) if p.type is not None else a.t
            a = self.convert(a, t, node)
            if a.op in ("const", "buffer", "uniform", "texture") or a.t.kind in ("buffer", "uniform", "texture"):
                scope[p.name] = a
            else:
                v = self.fresh(p.name)
                pre.append(("local", v, a.t, a))
                scope[p.name] = E("local", a.t, x=v)
        rt = self.type_of(fd.ret, fd) if fd.ret is not None else None
        saved = self.scope, self.loops
        self.scope = [self.scope[0], scope]                 # (the helper sees the entry's parameters? no: its own)
        self.scope = [{}, scope]
        self.loops = []
        if fd.is_expr:
            e = self.expr(fd.body[0].value if isinstance(fd.body[0], A.Return) else fd.body[0].expr
                          if isinstance(fd.body[0], A.ExprStmt) else fd.body, pre) if isinstance(fd.body, list) else \
                self.expr(fd.body, pre)
            self.scope, self.loops = saved
            self._depth -= 1
            return self.convert(e, rt, node) if rt is not None else e
        body_stmts = fd.body
        # a single final return: no construct needed
        last = body_stmts[-1] if body_stmts else None
        simple = isinstance(last, A.Return) and not _has_return(body_stmts[:-1])
        if simple:
            for s in body_stmts[:-1]:
                self.stmt(s, pre)
            e = self.expr(last.value, pre) if last.value is not None else None
            self.scope, self.loops = saved
            self._depth -= 1
            if e is None:
                return E("const", BOOL, x=False)
            return self.convert(e, rt, node) if rt is not None else e
        if rt is None:
            raise ShaderError(f"{fd.name}: a GPU helper with several returns needs its return type (-> T)", fd)
        var = self.fresh("ret")
        pre.append(("local", var, rt, self.zero(rt)))
        self.leave.append((var, rt, 0))
        inner = []
        for s in body_stmts:
            self.stmt(s, inner)
        self.leave.pop()
        pre.append(("once", inner))
        self.scope, self.loops = saved
        self._depth -= 1
        return E("local", rt, x=var)

    def zero(self, t):
        if t.scalar:
            return E("const", t, x=False if t == BOOL else 0.0 if t.kind in ("f32", "f64") else 0)
        if t.kind == "vec":
            return E("construct", t, [self.zero(t.elem)] * t.n)
        if t.kind == "mat":
            return E("construct", t, [self.zero(t.elem)] * t.n)
        raise ShaderError(f"no zero value for {t!r}")

    def builtin(self, f, args, n):
        def need(k):
            if len(args) != k:
                raise ShaderError(f"{f} takes {k} arguments", n)
        if f in ("vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4"):
            size = int(f[-1])
            elem = I32 if f[0] == "i" else F32
            t = vec(elem, size)
            if len(args) == 1 and args[0].t.scalar:
                return E("construct", t, [self.convert(args[0], elem, n)] * size)
            parts = []
            for a in args:
                if a.t.kind == "vec":
                    for k in range(a.t.n):
                        parts.append(self.convert(E("extract", a.t.elem, [a], k), elem, n))
                else:
                    parts.append(self.convert(a, elem, n))
            if len(parts) != size:
                raise ShaderError(f"{f} needs {size} numbers", n)
            return E("construct", t, parts)
        if f in ("mat2", "mat3", "mat4"):
            size = int(f[-1])
            t = mat(size)
            if len(args) == 1 and args[0].t.scalar:          # a diagonal
                d = self.convert(args[0], F32, n)
                z = E("const", F32, x=0.0)
                cols = [E("construct", t.elem, [d if r == c else z for r in range(size)]) for c in range(size)]
                return E("construct", t, cols)
            if len(args) == size and all(a.t == t.elem for a in args):
                return E("construct", t, args)
            if len(args) == size * size:
                fl = [self.convert(a, F32, n) for a in args]
                cols = [E("construct", t.elem, fl[c * size:(c + 1) * size]) for c in range(size)]
                return E("construct", t, cols)
            raise ShaderError(f"{f} takes one number, {size} columns or {size * size} numbers (by column)", n)
        if f in ("Float", "float"):
            need(1)
            return self.convert(args[0], F32, n) if args[0].t.scalar else E("conv", vec(F32, args[0].t.n), args)
        if f in ("Float64",):
            need(1)
            return E("conv", F64, args)
        if f in ("Int", "int"):
            need(1)
            a = args[0]
            if a.t.kind in ("f32", "f64"):
                return E("ftoi", I32, [a])
            return self.convert(a, I32, n)
        if f == "abs":
            need(1)
            return E("ext", args[0].t, args, "fabs" if args[0].t.floating else "sabs")
        if f in ("min", "max"):
            if len(args) < 2:
                raise ShaderError(f"{f} takes 2 or more arguments", n)
            acc = args[0]
            for b in args[1:]:
                t = self.unify(acc.t, b.t, n)
                acc = E("ext", t, [self.convert(acc, t, n), self.convert(b, t, n)],
                        ("f" if t.floating else "s") + f)
            return acc
        if f == "clamp":
            need(3)
            t = self.unify(self.unify(args[0].t, args[1].t, n), args[2].t, n)
            return E("ext", t, [self.convert(a, t, n) for a in args], "fclamp" if t.floating else "sclamp")
        if f in ("mix", "lerp"):
            need(3)
            t = self.unify(args[0].t, args[1].t, n)
            if t.base == "i32":
                t = vec(F32, t.n) if t.kind == "vec" else F32
            w = args[2]
            w = self.convert(w, t if w.t.kind == "vec" else F32, n) if not (w.t == t) else w
            if w.t != t:
                w = self.convert(w, t, n)
            return E("ext", t, [self.convert(args[0], t, n), self.convert(args[1], t, n), w], "mix")
        if f in ("step",):
            need(2)
            t = self.unify(args[0].t, args[1].t, n)
            return E("ext", t, [self.convert(a, t, n) for a in args], "step")
        if f == "smoothstep":
            need(3)
            t = args[2].t if args[2].t.kind == "vec" else F32
            return E("ext", t, [self.convert(a, t, n) for a in args], "smoothstep")
        if f in ("atan2",):
            need(2)
            t = self.unify(args[0].t, args[1].t, n)
            t = F32 if t.scalar else t
            return E("ext", t, [self.convert(a, t, n) for a in args], "atan2")
        if f == "atan" and len(args) == 2:
            return self.builtin("atan2", args, n)
        if f == "pow":
            need(2)
            t = self.unify(args[0].t, args[1].t, n)
            if t.base == "i32":
                t = F32
            return E("ext", t, [self.convert(a, t, n) for a in args], "pow")
        if f in UNARY_F or f == "sign":
            need(1)
            t = args[0].t
            if t.base in ("i32", "u32"):
                t = vec(F32, t.n) if t.kind == "vec" else F32
            if f == "normalize" and t.kind != "vec":
                raise ShaderError("normalize takes a vector", n)
            return E("ext", t, [self.convert(args[0], t, n)], "fsign" if f == "sign" else f)
        if f in ("dfdx", "dfdy", "fwidth"):
            # how fast a value changes from one pixel to the next (fragment stage): fwidth(x) = |dfdx| + |dfdy|,
            # for edges as sharp as a pixel at any distance (anti-aliased lines, grids, procedural detail)
            need(1)
            t = args[0].t
            if t.base != "f32":
                raise ShaderError(f"{f} takes Float or a float vector, not {t!r}", n)
            return E("deriv", t, [args[0]], f)
        if f in ("rsqrt",):
            need(1)
            return E("ext", F32 if args[0].t.scalar else args[0].t, [self.convert(args[0], F32, n)
                                                                     if args[0].t.scalar else args[0]], "inversesqrt")
        if f in ("length",):
            need(1)
            return E("ext", F32, args, "length")
        if f in ("distance",):
            need(2)
            return E("ext", F32, args, "distance")
        if f == "dot":
            need(2)
            if args[0].t.kind != "vec" or args[0].t != args[1].t:
                raise ShaderError("dot takes two vectors of one size", n)
            return E("dot", args[0].t.elem, args)
        if f == "cross":
            need(2)
            t = vec(F32, 3)
            return E("ext", t, [self.convert(a, t, n) for a in args], "cross")
        if f == "reflect":
            need(2)
            return E("ext", args[0].t, args, "reflect")
        if f == "refract":
            need(3)
            return E("ext", args[0].t, [args[0], args[1], self.convert(args[2], F32, n)], "refract")
        if f == "fma":
            need(3)
            t = self.unify(args[0].t, args[1].t, n)
            return E("ext", t, [self.convert(a, t, n) for a in args], "fma")
        if f == "transpose":
            need(1)
            return E("transpose", args[0].t, args)
        if f in ("sample", "texture"):
            need(2)
            if args[0].t != TEXTURE:
                raise ShaderError("sample(texture, uv)", n)
            return E("sample", vec(F32, 4), [args[0], self.convert(args[1], vec(F32, 2), n)])
        if f in ("sample_lod",):
            need(3)
            return E("sample", vec(F32, 4), [args[0], self.convert(args[1], vec(F32, 2), n),
                                             self.convert(args[2], F32, n)])
        if f in ("sample_grad",):
            # sample(tex, uv) with the uv's rates of change given (dx, dy: what dfdx / dfdy of a smooth uv would
            # be): the mip level and the anisotropic footprint come from them, also where the uv itself jumps
            # (parallax mapping, wrapped atlases), so edges there do not alias
            need(4)
            return E("sample", vec(F32, 4), [args[0], self.convert(args[1], vec(F32, 2), n),
                                             self.convert(args[2], vec(F32, 2), n), self.convert(args[3], vec(F32, 2), n)])
        if f in ("all", "any"):
            need(1)
            return E(f, BOOL, args)
        if f in ("len",):
            need(1)
            if args[0].t.kind == "buffer":
                return E("buflen", I32, args)
            if args[0].t.kind == "vec":
                return E("const", I32, x=args[0].t.n)
        if f in ("radians", "degrees"):
            need(1)
            k = 3.141592653589793 / 180.0 if f == "radians" else 180.0 / 3.141592653589793
            t = F32 if args[0].t.scalar else args[0].t
            return E("bin", t, [self.convert(args[0], t, n), self.convert(E("const", F32, x=k), t, n)], "*")
        if f == "barrier":
            return E("barrier", VOID, [])
        raise ShaderError(f"unknown GPU function {f}", n)


def _has_return(stmts):
    for s in stmts:
        if isinstance(s, A.Return):
            return True
        for f in ("body", "else_body"):
            b = getattr(s, f, None) if f in getattr(s, "_fields", ()) else None
            if isinstance(b, list) and _has_return(b):
                return True
        if isinstance(s, A.If):
            if any(_has_return(b) for _, b in s.branches):
                return True
    return False


def parse_program(src):
    from ..parser import parse
    return parse(src)
