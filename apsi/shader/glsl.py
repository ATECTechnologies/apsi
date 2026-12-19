"""GLSL 4.50 from Apsi's shader language: for OpenGL 4.3+ ("gl") and for tools that take Vulkan GLSL ("vulkan").

The resource numbering is the SPIR-V writer's: bindings 0.. the Buffers, then the Uniforms, then the Textures;
a kernel's by-value parameters are a push-constant block (Vulkan) or a uniform block after the others (OpenGL)."""
from .lang import ShaderError
from .types import F32, I32, U32, BOOL, F64, vec, field_offsets, size_align_std430

GL_NAMES = {"fabs": "abs", "sabs": "abs", "fsign": "sign", "fmin": "min", "smin": "min", "fmax": "max",
            "smax": "max", "fclamp": "clamp", "sclamp": "clamp", "atan2": "atan"}


def tname(t):
    k = t.kind
    if k == "f32":
        return "float"
    if k == "f64":
        return "double"
    if k == "i32":
        return "int"
    if k == "u32":
        return "uint"
    if k == "bool":
        return "bool"
    if k == "vec":
        return {"f32": "vec", "i32": "ivec", "u32": "uvec", "bool": "bvec", "f64": "dvec"}[t.elem.kind] + str(t.n)
    if k == "mat":
        return f"mat{t.n}"
    if k == "struct":
        return t.name
    raise ShaderError(f"no GLSL type for {t!r}")


def lit(t, v):
    if t.kind == "bool":
        return "true" if v else "false"
    if t.kind in ("f32", "f64"):
        r = repr(float(v))
        if r in ("inf", "-inf", "nan"):
            return {"inf": "(1.0/0.0)", "-inf": "(-1.0/0.0)", "nan": "(0.0/0.0)"}[r]
        return r + ("lf" if t.kind == "f64" else "")
    if t.kind == "u32":
        return f"{int(v)}u"
    return str(int(v))


class GL:
    def __init__(self, st, flavor):
        self.st, self.flavor = st, flavor
        self.out = []
        self.ind = 1
        self.names = {}

    def line(self, s):
        self.out.append("    " * self.ind + s)

    def header(self):
        st = self.st
        h = ["#version 450"]
        structs, seen = [], set()

        def need(t):
            if t.kind == "struct" and t.name not in seen:
                for _, ft in t.fields:
                    need(ft)
                seen.add(t.name)
                structs.append(t)
        for _, s in st.uniforms:
            need(s)
        for b in st.buffers:
            need(b[1])
        for s in structs:
            h.append(f"struct {s.name} {{")
            for name, ft in s.fields:
                h.append(f"    {tname(ft)} {name};")
            h.append("};")
        vk = self.flavor == "vulkan"
        binding = 0
        for name, elem, written in st.buffers:
            ro = "" if written else "readonly "
            set_ = "set = 0, " if vk else ""
            h.append(f"layout({set_}binding = {st.binding(name, binding)}, std430) {ro}buffer B_{name} {{ {tname(elem)} data[]; }} b_{name};")
            binding += 1
        for name, s in st.uniforms:
            set_ = "set = 0, " if vk else ""
            h.append(f"layout({set_}binding = {st.binding(name, binding)}, std140) uniform U_{name} {{")
            for fname, ft in s.fields:
                h.append(f"    {tname(ft)} {fname};")
            h.append(f"}} u_{name};")
            binding += 1
        for name in st.textures:
            set_ = "set = 0, " if vk else ""
            h.append(f"layout({set_}binding = {st.binding(name, binding)}) uniform sampler2D t_{name};")
            binding += 1
        if st.kind == "kernel":
            ls = st.local_size
            h.append(f"layout(local_size_x = {ls[0]}, local_size_y = {ls[1]}, local_size_z = {ls[2]}) in;")
            fields = ["uint n0;", "uint n1;", "uint n2;"] + [f"{tname(t)} p_{n};" for n, t in st.scalars]
            if vk:
                h.append("layout(push_constant, std430) uniform Params { " + " ".join(fields) + " } pc;")
            else:
                h.append(f"layout(binding = {binding}, std140) uniform Params {{ " + " ".join(fields) + " } pc;")
        else:
            for k, (name, t) in enumerate(st.inputs):
                flat = "flat " if st.kind == "fragment" and t.base in ("i32", "u32") else ""
                h.append(f"layout(location = {k}) {flat}in {tname(t)} in_{name};")
            for k, t in enumerate(st.outputs):
                flat = "flat " if st.kind == "vertex" and t.base in ("i32", "u32") else ""
                h.append(f"layout(location = {k}) {flat}out {tname(t)} out_{k};")
        return h

    def emit(self):
        st = self.st
        body = self.header()
        body.append("int apsi_div(int a, int b) {   // floor division, as Apsi's (GLSL leaves negatives undefined)")
        body.append("    int q = abs(a) / abs(b);")
        body.append("    if ((a < 0) != (b < 0)) { q = -q; if (q * b != a) q -= 1; }")
        body.append("    return q;")
        body.append("}")
        body.append("int apsi_mod(int a, int b) { return a - b * apsi_div(a, b); }")
        body.append("void main() {")
        if st.kind == "kernel":
            for d, n in enumerate(st.ids):
                c = "xyz"[d]
                self.line(f"if (gl_GlobalInvocationID.{c} >= pc.n{d}) return;")
            self.ids = [f"int(gl_GlobalInvocationID.{'xyz'[d]})" for d in range(len(st.ids))]
        self.oncedepth = 0
        self.stmts(st.body)
        body.extend(self.out)
        body.append("}")
        return "\n".join(body) + "\n"

    # ---------------------------------------------------------------- statements
    def var(self, name):
        return "v_" + name.replace(".", "_")

    def stmts(self, ss):
        for s in ss:
            self.stmt(s)

    def stmt(self, s):
        k = s[0]
        if k == "local":
            _, name, t, e = s
            self.line(f"{tname(t)} {self.var(name)} = {self.expr(e)};")
        elif k == "set":
            self.line(f"{self.var(s[1])} = {self.expr(s[2])};")
        elif k == "set_comp":
            self.line(f"{self.var(s[1])}[{self.expr(s[2])}] = {self.expr(s[3])};")
        elif k == "store":
            self.line(f"b_{s[1]}.data[{self.expr(s[2])}] = {self.expr(s[3])};")
        elif k == "expr":
            self.line(self.expr(s[1]) + ";")
        elif k == "if":
            self.line(f"if ({self.expr(s[1])}) {{")
            self.ind += 1
            self.stmts(s[2])
            self.ind -= 1
            if s[3]:
                self.line("} else {")
                self.ind += 1
                self.stmts(s[3])
                self.ind -= 1
            self.line("}")
        elif k == "for":
            _, v, lo, hi, step, body, down = s
            vn = self.var(v)
            self.line(f"for (int {vn} = {self.expr(lo)}; {vn} {'>' if down else '<'} {self.expr(hi)}; "
                      f"{vn} += {self.expr(step)}) {{")
            self.ind += 1
            self.stmts(body)
            self.ind -= 1
            self.line("}")
        elif k == "while":
            self.line(f"while ({self.expr(s[1])}) {{")
            self.ind += 1
            self.stmts(s[2])
            self.ind -= 1
            self.line("}")
        elif k == "once":
            self.line("do {")
            self.ind += 1
            self.stmts(s[1])
            self.ind -= 1
            self.line("} while (false);")
        elif k in ("leave", "break"):
            self.line("break;")
        elif k == "continue":
            self.line("continue;")
        elif k == "return":
            e = s[1]
            st = self.st
            if e is not None and st.kind in ("vertex", "fragment"):
                parts = e.args if e.op == "tuple" else [e]
                if st.kind == "vertex":
                    self.line(f"gl_Position = {self.expr(parts[0])};")
                    parts = parts[1:]
                for k2, p in enumerate(parts):
                    self.line(f"out_{k2} = {self.expr(p)};")
            self.line("return;")
        else:
            raise ShaderError(f"statement {k}")

    # ---------------------------------------------------------------- expressions
    def expr(self, e):
        op, t = e.op, e.t
        if op == "const":
            return lit(t, e.x)
        if op == "local":
            return self.var(e.x)
        if op == "id":
            return self.ids[e.x]
        if op == "pc":
            return f"pc.p_{e.x}"
        if op == "in":
            return f"in_{self.st.inputs[e.x][0]}"
        if op == "bufget":
            return f"b_{e.args[0].x}.data[{self.expr(e.args[1])}]"
        if op == "buflen":
            return f"b_{e.args[0].x}.data.length()"
        if op == "ufield":
            return f"u_{e.args[0].x}.{e.args[0].t.elem.fields[e.x][0]}"
        if op == "sfield":
            return f"{self.expr(e.args[0])}.{e.args[0].t.fields[e.x][0]}"
        if op == "tget":
            return self.expr(e.args[0].args[e.x])
        if op == "extract":
            return f"{self.expr(e.args[0])}[{e.x}]"
        if op == "swizzle":
            return f"{self.expr(e.args[0])}.{''.join('xyzw'[k] for k in e.x)}"
        if op == "vecget":
            return f"{self.expr(e.args[0])}[{self.expr(e.args[1])}]"
        if op == "construct":
            return f"{tname(t)}({', '.join(self.expr(a) for a in e.args)})"
        if op == "neg":
            return f"(-{self.expr(e.args[0])})"
        if op == "not":
            return f"(!{self.expr(e.args[0])})"
        if op in ("and", "or"):
            return f"({self.expr(e.args[0])} {'&&' if op == 'and' else '||'} {self.expr(e.args[1])})"
        if op == "select":
            return f"({self.expr(e.args[0])} ? {self.expr(e.args[1])} : {self.expr(e.args[2])})"
        if op == "cmp":
            a, b = e.args
            if e.x == "!=" and a.t.floating:
                return f"!({self.expr(a)} == {self.expr(b)})"          # (unordered: NaN != NaN)
            return f"({self.expr(a)} {e.x} {self.expr(b)})"
        if op == "bin":
            a, b = (self.expr(x) for x in e.args)
            o = e.x
            if t.floating:
                if o == "//":
                    return f"floor({a} / {b})"
                if o == "%":
                    return f"({a} - {b} * floor({a} / {b}))"           # (the sign of b, as Apsi's)
                return f"({a} {o} {b})"
            if o in ("//", "%") and t.kind != "i32":
                raise ShaderError("// and % on integer vectors: one component at a time")
            if o == "//":
                return f"apsi_div({a}, {b})"
            if o == "%":
                return f"apsi_mod({a}, {b})"
            return f"({a} {o} {b})"
        if op == "conv":
            return f"{tname(t)}({self.expr(e.args[0])})"
        if op == "ftoi":
            return f"int({self.expr(e.args[0])})"
        if op == "ext":
            name = GL_NAMES.get(e.x, e.x)
            return f"{name}({', '.join(self.expr(a) for a in e.args)})"
        if op == "dot":
            return f"dot({self.expr(e.args[0])}, {self.expr(e.args[1])})"
        if op in ("matvec", "vecmat", "matmul", "matscale"):
            return f"({self.expr(e.args[0])} * {self.expr(e.args[1])})"
        if op == "transpose":
            return f"transpose({self.expr(e.args[0])})"
        if op == "deriv":
            return f"{ {'dfdx': 'dFdx', 'dfdy': 'dFdy', 'fwidth': 'fwidth'}[e.x]}({self.expr(e.args[0])})"
        if op in ("all", "any"):
            return f"{op}({self.expr(e.args[0])})"
        if op == "sample":
            if len(e.args) == 4:
                return f"textureGrad(t_{e.args[0].x}, {self.expr(e.args[1])}, {self.expr(e.args[2])}, {self.expr(e.args[3])})"
            if len(e.args) == 3 or self.st.kind != "fragment":
                lod = self.expr(e.args[2]) if len(e.args) == 3 else "0.0"
                return f"textureLod(t_{e.args[0].x}, {self.expr(e.args[1])}, {lod})"
            return f"texture(t_{e.args[0].x}, {self.expr(e.args[1])})"
        if op == "barrier":
            return "barrier()"
        raise ShaderError(f"expression {op}")


def emit(st, flavor="vulkan"):
    return GL(st, flavor).emit()
