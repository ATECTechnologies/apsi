"""HLSL (Direct3D 12 / DXIL through dxc, and Vulkan through dxc -spirv), MSL (Metal) and WGSL (WebGPU) from Apsi's
shader language, beside SPIR-V (spirv.py) and GLSL (glsl.py).

One stage becomes one entry point, named `main` (`main0` in Metal, where `main` is reserved). The resource
numbering is the SPIR-V writer's: binding 0.. the Buffers, then the Uniforms, then the Textures; a kernel's by-value
parameters and its sizes (n0 n1 n2) are one constant block after them (a push constant for Vulkan HLSL).

  HLSL  buffers u<n> (read-only ones t<n>), uniforms b<n>, textures t<n> with a sampler s<n>; [[vk::binding(n)]]
        on each, so dxc -spirv keeps Vulkan's numbers. Matrices stay column-major (mul(m, v) is Apsi's m @ v).
  MSL   buffers and uniforms [[buffer(n)]], textures [[texture(n)]] with [[sampler(n)]]; a buffer's length is a
        uint at [[buffer(n + 16)]] (Metal pointers have none).
  WGSL  @group(0) @binding(n); a texture's sampler is @group(1) @binding(n). WGSL has no 64-bit floats.

Each stage's body is written into its entry point: a `return` there builds the stage's outputs (the position and
the varyings, or the colour targets) and returns them."""
from .lang import ShaderError
from .glsl import GL_NAMES

# ---------------------------------------------------------------------------------------------------- types


def _scalar(lang, k):
    if lang == "wgsl":
        if k == "f64":
            raise ShaderError("WGSL has no 64-bit floats (Float64): use Float")
        return {"f32": "f32", "i32": "i32", "u32": "u32", "bool": "bool"}[k]
    if lang == "msl" and k == "f64":
        raise ShaderError("Metal has no 64-bit floats (Float64): use Float")
    return {"f32": "float", "f64": "double", "i32": "int", "u32": "uint", "bool": "bool"}[k]


def tname(lang, t):
    k = t.kind
    if k in ("f32", "f64", "i32", "u32", "bool"):
        return _scalar(lang, k)
    if k == "vec":
        if lang == "wgsl":
            return f"vec{t.n}<{_scalar(lang, t.elem.kind)}>"
        return f"{_scalar(lang, t.elem.kind)}{t.n}"
    if k == "mat":
        return f"mat{t.n}x{t.n}<f32>" if lang == "wgsl" else f"float{t.n}x{t.n}"
    if k == "struct":
        return t.name
    raise ShaderError(f"no {lang.upper()} type for {t!r}")


def lit(lang, t, v):
    if t.kind == "bool":
        return "true" if v else "false"
    if t.kind in ("f32", "f64"):
        r = repr(float(v))
        if r in ("inf", "-inf", "nan"):
            if lang == "wgsl":
                bits = {"inf": "0x7f800000u", "-inf": "0xff800000u", "nan": "0x7fc00000u"}[r]
                return f"bitcast<f32>({bits})"
            return {"inf": "(1.0/0.0)", "-inf": "(-1.0/0.0)", "nan": "(0.0/0.0)"}[r]
        if lang == "hlsl" and t.kind == "f64":
            return r + "L"
        return r if lang == "wgsl" else r + ("" if t.kind == "f64" else "f")
    if t.kind == "u32":
        return f"{int(v)}u"
    if lang == "wgsl":
        return f"i32({int(v)})" if int(v) < 0 else str(int(v))
    return str(int(v))


NAMES = {
    "hlsl": {"mix": "lerp", "fract": "frac", "inversesqrt": "rsqrt", "fma": "mad", "atan2": "atan2"},
    "msl": {"inversesqrt": "rsqrt", "atan2": "atan2"},
    "wgsl": {"inversesqrt": "inverseSqrt", "atan2": "atan2"},
}
DERIV = {
    "hlsl": {"dfdx": "ddx", "dfdy": "ddy", "fwidth": "fwidth"},
    "msl": {"dfdx": "dfdx", "dfdy": "dfdy", "fwidth": "fwidth"},
    "wgsl": {"dfdx": "dpdx", "dfdy": "dpdy", "fwidth": "fwidth"},
}


class Text:
    def __init__(self, st, lang):
        if lang not in ("hlsl", "msl", "wgsl"):
            raise ShaderError(f"no shader language {lang!r} (hlsl, msl, wgsl; glsl and spirv have their own)")
        self.st, self.lang = st, lang
        self.out = []
        self.ind = 1

    def T(self, t):
        return tname(self.lang, t)

    def line(self, s):
        self.out.append("    " * self.ind + s)

    # ------------------------------------------------------------------------------------------- the frame
    def bindings(self):
        """[(kind, name, type or None, written, binding)] in the SPIR-V writer's order"""
        st, out, b = self.st, [], 0
        for name, elem, written in st.buffers:
            out.append(("buffer", name, elem, written, st.binding(name, b)))
            b += 1
        for name, s in st.uniforms:
            out.append(("uniform", name, s, False, st.binding(name, b)))
            b += 1
        for name in st.textures:
            out.append(("texture", name, None, False, st.binding(name, b)))
            b += 1
        return out, b

    def structs(self):
        st, structs, seen = self.st, [], set()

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
        return structs

    def helpers(self):
        if self.lang == "wgsl":
            return ["fn apsi_div(a: i32, b: i32) -> i32 {   // floor division, as Apsi's",
                    "    var q: i32 = abs(a) / abs(b);",
                    "    if ((a < 0) != (b < 0)) { q = -q; if (q * b != a) { q = q - 1; } }",
                    "    return q;",
                    "}",
                    "fn apsi_mod(a: i32, b: i32) -> i32 { return a - b * apsi_div(a, b); }"]
        return ["int apsi_div(int a, int b) {   // floor division, as Apsi's",
                "    int q = abs(a) / abs(b);",
                "    if ((a < 0) != (b < 0)) { q = -q; if (q * b != a) q -= 1; }",
                "    return q;",
                "}",
                "int apsi_mod(int a, int b) { return a - b * apsi_div(a, b); }"]

    def params_fields(self):
        st = self.st
        return [("n0", "u32"), ("n1", "u32"), ("n2", "u32")] + [(f"p_{n}", t) for n, t in st.scalars]

    def emit(self):
        st, lang = self.st, self.lang
        res, nres = self.bindings()
        h = []
        if lang == "msl":
            h += ["#include <metal_stdlib>", "using namespace metal;", ""]
        for s in self.structs():
            if lang == "wgsl":
                h.append(f"struct {s.name} {{")
                for name, ft in s.fields:
                    h.append(f"    {name}: {self.T(ft)},")
                h.append("};")
            else:
                h.append(f"struct {s.name} {{")
                for name, ft in s.fields:
                    h.append(f"    {self.T(ft)} {name};")
                h.append("};")
        if st.kind == "kernel":
            pf = self.params_fields()
            pt = lambda t: self.T(t) if not isinstance(t, str) else _scalar(lang, t)  # noqa: E731
            if lang == "wgsl":
                h.append("struct Params {")
                for n, t in pf:
                    h.append(f"    {n}: {pt(t)},")
                h.append("};")
            else:
                h.append("struct Params {")
                for n, t in pf:
                    h.append(f"    {pt(t)} {n};")
                h.append("};")
        h += self.helpers()
        args = []                                     # (Metal: the entry point's resource arguments)
        for kind, name, t, written, b in res:
            if kind == "buffer":
                if lang == "hlsl":
                    reg = f"u{b}" if written else f"t{b}"
                    cls = "RWStructuredBuffer" if written else "StructuredBuffer"
                    h.append(f"[[vk::binding({b}, 0)]] {cls}<{self.T(t)}> b_{name} : register({reg});")
                    h.append(f"uint apsi_len_{name}() {{ uint n, s; b_{name}.GetDimensions(n, s); return n; }}")
                elif lang == "wgsl":
                    acc = "read_write" if written else "read"
                    h.append(f"@group(0) @binding({b}) var<storage, {acc}> b_{name}: array<{self.T(t)}>;")
                else:
                    q = "device" if written else "const device"
                    args.append(f"{q} {self.T(t)}* b_{name} [[buffer({b})]]")
                    args.append(f"constant uint& apsi_len_{name} [[buffer({b + 16})]]")
            elif kind == "uniform":
                if lang == "hlsl":
                    h.append(f"[[vk::binding({b}, 0)]] ConstantBuffer<{t.name}> u_{name} : register(b{b});")
                elif lang == "wgsl":
                    h.append(f"@group(0) @binding({b}) var<uniform> u_{name}: {t.name};")
                else:
                    args.append(f"constant {t.name}& u_{name} [[buffer({b})]]")
            else:
                if lang == "hlsl":
                    h.append(f"[[vk::binding({b}, 0)]] Texture2D<float4> t_{name} : register(t{b});")
                    h.append(f"[[vk::binding({b}, 1)]] SamplerState s_{name} : register(s{b});")
                elif lang == "wgsl":
                    h.append(f"@group(0) @binding({b}) var t_{name}: texture_2d<f32>;")
                    h.append(f"@group(1) @binding({b}) var s_{name}: sampler;")
                else:
                    args.append(f"texture2d<float> t_{name} [[texture({b})]]")
                    args.append(f"sampler s_{name} [[sampler({b})]]")
        if st.kind == "kernel":
            if lang == "hlsl":
                h.append(f"[[vk::push_constant]] ConstantBuffer<Params> pc : register(b{nres});")
            elif lang == "wgsl":
                h.append(f"@group(0) @binding({nres}) var<uniform> pc: Params;")
            else:
                args.append(f"constant Params& pc [[buffer({nres})]]")
        h += self.entry(args)
        self.oncedepth = 0
        self.stmts(st.body)
        h += self.out
        h.append("}")
        return "\n".join(h) + "\n"

    def entry(self, args):
        """the entry point's head (and the input / output structs before it)"""
        st, lang = self.st, self.lang
        h = []
        if st.kind == "kernel":
            ls = st.local_size
            dims = "xyz"
            if lang == "hlsl":
                h.append(f"[numthreads({ls[0]}, {ls[1]}, {ls[2]})]")
                h.append("void main(uint3 apsi_gid : SV_DispatchThreadID) {")
            elif lang == "wgsl":
                h.append(f"@compute @workgroup_size({ls[0]}, {ls[1]}, {ls[2]})")
                h.append("fn main(@builtin(global_invocation_id) apsi_gid: vec3<u32>) {")
            else:
                h.append("kernel void main0(" + ", ".join(["uint3 apsi_gid [[thread_position_in_grid]]"] + args) + ") {")
            for d, _ in enumerate(st.ids):
                h.append(f"    if (apsi_gid.{dims[d]} >= pc.n{d}) {{ return; }}")
            cast = "i32" if lang == "wgsl" else "int"
            self.ids = [f"{cast}(apsi_gid.{dims[d]})" for d in range(len(st.ids))]
            return h
        vert = st.kind == "vertex"
        ins, outs = st.inputs, st.outputs
        flat_in = lambda t: not vert and t.base in ("i32", "u32")   # noqa: E731
        flat_out = lambda t: vert and t.base in ("i32", "u32")      # noqa: E731
        if lang == "wgsl":
            h.append("struct SIn {")
            for k, (name, t) in enumerate(ins):
                fl = " @interpolate(flat)" if flat_in(t) else ""
                h.append(f"    @location({k}){fl} {name}: {self.T(t)},")
            if not ins:
                h.append("    @builtin(" + ("vertex_index" if vert else "position") + ") apsi_unused: "
                         + ("u32," if vert else "vec4<f32>,"))
            h.append("};")
            h.append("struct SOut {")
            if vert:
                h.append("    @builtin(position) pos: vec4<f32>,")
            for k, t in enumerate(outs):
                fl = " @interpolate(flat)" if flat_out(t) else ""
                h.append(f"    @location({k}){fl} o{k}: {self.T(t)},")
            h.append("};")
            h.append(f"@{st.kind}")
            h.append("fn main(apsi_in: SIn) -> SOut {")
        elif lang == "hlsl":
            h.append("struct SIn {")
            if not vert:
                h.append("    float4 apsi_pos : SV_Position;")
            for k, (name, t) in enumerate(ins):
                fl = "nointerpolation " if flat_in(t) else ""
                h.append(f"    {fl}{self.T(t)} {name} : TEXCOORD{k};")
            h.append("};")
            h.append("struct SOut {")
            if vert:
                h.append("    float4 pos : SV_Position;")
            for k, t in enumerate(outs):
                fl = "nointerpolation " if flat_out(t) else ""
                sem = f"TEXCOORD{k}" if vert else f"SV_Target{k}"
                h.append(f"    {fl}{self.T(t)} o{k} : {sem};")
            h.append("};")
            h.append("SOut main(SIn apsi_in) {")
        else:
            h.append("struct SIn {")
            for k, (name, t) in enumerate(ins):
                attr = f"attribute({k})" if vert else f"user(locn{k})" + (", flat" if flat_in(t) else "")
                h.append(f"    {self.T(t)} {name} [[{attr}]];")
            h.append("};")
            h.append("struct SOut {")
            if vert:
                h.append("    float4 pos [[position]];")
            for k, t in enumerate(outs):
                attr = f"user(locn{k})" + (", flat" if flat_out(t) else "") if vert else f"color({k})"
                h.append(f"    {self.T(t)} o{k} [[{attr}]];")
            h.append("};")
            h.append(f"{'vertex' if vert else 'fragment'} SOut main0(" +
                     ", ".join(["SIn apsi_in [[stage_in]]"] + args) + ") {")
        return h

    # ------------------------------------------------------------------------------------------- statements
    def var(self, name):
        return "v_" + name.replace(".", "_")

    def stmts(self, ss):
        for s in ss:
            self.stmt(s)

    def block(self, head, body, tail="}"):
        self.line(head)
        self.ind += 1
        self.stmts(body)
        self.ind -= 1
        self.line(tail)

    def stmt(self, s):
        k, w = s[0], self.lang == "wgsl"
        if k == "local":
            _, name, t, e = s
            if w:
                self.line(f"var {self.var(name)}: {self.T(t)} = {self.expr(e)};")
            else:
                self.line(f"{self.T(t)} {self.var(name)} = {self.expr(e)};")
        elif k == "set":
            self.line(f"{self.var(s[1])} = {self.expr(s[2])};")
        elif k == "set_comp":
            self.line(f"{self.var(s[1])}[{self.expr(s[2])}] = {self.expr(s[3])};")
        elif k == "store":
            self.line(f"b_{s[1]}[{self.expr(s[2])}] = {self.expr(s[3])};")
        elif k == "expr":
            e = s[1]
            if w and e.op != "barrier":
                self.line(f"_ = {self.expr(e)};")
            else:
                self.line(self.expr(e) + ";")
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
            decl = f"var {vn}: i32" if w else f"int {vn}"
            self.block(f"for ({decl} = {self.expr(lo)}; {vn} {'>' if down else '<'} {self.expr(hi)}; "
                       f"{vn} = {vn} + {self.expr(step)}) {{", body)
        elif k == "while":
            self.block(f"while ({self.expr(s[1])}) {{", s[2])
        elif k == "once":
            if w:
                self.line("loop {")
                self.ind += 1
                self.stmts(s[1])
                self.line("break;")
                self.ind -= 1
                self.line("}")
            else:
                self.block("do {", s[1], "} while (false);")
        elif k in ("leave", "break"):
            self.line("break;")
        elif k == "continue":
            self.line("continue;")
        elif k == "return":
            e = s[1]
            st = self.st
            if st.kind == "kernel" or e is None:
                self.line("return;")
                return
            parts = e.args if e.op == "tuple" else [e]
            self.line("{")
            self.ind += 1
            self.line("var apsi_out: SOut;" if w else "SOut apsi_out;")
            if st.kind == "vertex":
                self.line(f"apsi_out.pos = {self.expr(parts[0])};")
                parts = parts[1:]
            for k2, p in enumerate(parts):
                self.line(f"apsi_out.o{k2} = {self.expr(p)};")
            self.line("return apsi_out;")
            self.ind -= 1
            self.line("}")
        else:
            raise ShaderError(f"statement {k}")

    # ------------------------------------------------------------------------------------------- expressions
    def expr(self, e):
        op, t, lang = e.op, e.t, self.lang
        X = self.expr
        if op == "const":
            return lit(lang, t, e.x)
        if op == "local":
            return self.var(e.x)
        if op == "id":
            return self.ids[e.x]
        if op == "pc":
            return f"pc.p_{e.x}"
        if op == "in":
            return f"apsi_in.{self.st.inputs[e.x][0]}"
        if op == "bufget":
            return f"b_{e.args[0].x}[{X(e.args[1])}]"
        if op == "buflen":
            n = e.args[0].x
            if lang == "wgsl":
                return f"i32(arrayLength(&b_{n}))"
            if lang == "hlsl":
                return f"int(apsi_len_{n}())"
            return f"int(apsi_len_{n})"
        if op == "ufield":
            return f"u_{e.args[0].x}.{e.args[0].t.elem.fields[e.x][0]}"
        if op == "sfield":
            return f"{X(e.args[0])}.{e.args[0].t.fields[e.x][0]}"
        if op == "tget":
            return X(e.args[0].args[e.x])
        if op in ("extract", "vecget"):
            idx = str(e.x) if op == "extract" else X(e.args[1])
            base = X(e.args[0])
            if lang == "hlsl" and e.args[0].t.kind == "mat":
                base = f"transpose({base})"                      # (a column of Apsi's: a row of HLSL's)
            return f"{base}[{idx}]"
        if op == "swizzle":
            return f"{X(e.args[0])}.{''.join('xyzw'[k] for k in e.x)}"
        if op == "construct":
            c = f"{self.T(t)}({', '.join(X(a) for a in e.args)})"
            if lang == "hlsl" and t.kind == "mat":
                c = f"transpose({c})"                            # (Apsi lists columns, HLSL rows)
            return c
        if op == "neg":
            return f"(-{X(e.args[0])})"
        if op == "not":
            return f"(!{X(e.args[0])})"
        if op in ("and", "or"):
            return f"({X(e.args[0])} {'&&' if op == 'and' else '||'} {X(e.args[1])})"
        if op == "select":
            c, a, b = (X(x) for x in e.args)
            return f"select({b}, {a}, {c})" if lang == "wgsl" else f"({c} ? {a} : {b})"
        if op == "cmp":
            a, b = e.args
            if e.x == "!=" and a.t.floating:
                return f"!({X(a)} == {X(b)})"                    # (unordered: NaN != NaN)
            return f"({X(a)} {e.x} {X(b)})"
        if op == "bin":
            a, b = (X(x) for x in e.args)
            o = e.x
            if o == "**":
                return f"pow({a}, {b})"
            if t.floating:
                if o == "//":
                    return f"floor({a} / {b})"
                if o == "%":
                    return f"({a} - {b} * floor({a} / {b}))"     # (the sign of b, as Apsi's)
                return f"({a} {o} {b})"
            if o in ("//", "%") and t.kind != "i32":
                raise ShaderError("// and % on integer vectors: one component at a time")
            if o == "//":
                return f"apsi_div({a}, {b})"
            if o == "%":
                return f"apsi_mod({a}, {b})"
            return f"({a} {o} {b})"
        if op == "conv":
            return f"{self.T(t)}({X(e.args[0])})"
        if op == "ftoi":
            return f"{'i32' if lang == 'wgsl' else 'int'}({X(e.args[0])})"
        if op == "ext":
            name = NAMES[lang].get(e.x) or GL_NAMES.get(e.x, e.x)
            return f"{name}({', '.join(X(a) for a in e.args)})"
        if op == "dot":
            return f"dot({X(e.args[0])}, {X(e.args[1])})"
        if op in ("matvec", "vecmat", "matmul"):
            if lang == "hlsl":
                return f"mul({X(e.args[0])}, {X(e.args[1])})"
            return f"({X(e.args[0])} * {X(e.args[1])})"
        if op == "matscale":
            return f"({X(e.args[0])} * {X(e.args[1])})"
        if op == "transpose":
            return f"transpose({X(e.args[0])})"
        if op == "deriv":
            return f"{DERIV[lang][e.x]}({X(e.args[0])})"
        if op in ("all", "any"):
            return f"{op}({X(e.args[0])})"
        if op == "sample":
            tx = e.args[0].x
            uv = X(e.args[1])
            frag = self.st.kind == "fragment"
            if lang == "hlsl":
                if len(e.args) == 4:
                    return f"t_{tx}.SampleGrad(s_{tx}, {uv}, {X(e.args[2])}, {X(e.args[3])})"
                if len(e.args) == 3 or not frag:
                    lod = X(e.args[2]) if len(e.args) == 3 else "0.0f"
                    return f"t_{tx}.SampleLevel(s_{tx}, {uv}, {lod})"
                return f"t_{tx}.Sample(s_{tx}, {uv})"
            if lang == "wgsl":
                if len(e.args) == 4:
                    return f"textureSampleGrad(t_{tx}, s_{tx}, {uv}, {X(e.args[2])}, {X(e.args[3])})"
                if len(e.args) == 3 or not frag:
                    lod = X(e.args[2]) if len(e.args) == 3 else "0.0"
                    return f"textureSampleLevel(t_{tx}, s_{tx}, {uv}, {lod})"
                return f"textureSample(t_{tx}, s_{tx}, {uv})"
            if len(e.args) == 4:
                return f"t_{tx}.sample(s_{tx}, {uv}, gradient2d({X(e.args[2])}, {X(e.args[3])}))"
            if len(e.args) == 3 or not frag:
                lod = X(e.args[2]) if len(e.args) == 3 else "0.0f"
                return f"t_{tx}.sample(s_{tx}, {uv}, level({lod}))"
            return f"t_{tx}.sample(s_{tx}, {uv})"
        if op == "barrier":
            return {"hlsl": "GroupMemoryBarrierWithGroupSync()", "wgsl": "workgroupBarrier()",
                    "msl": "threadgroup_barrier(mem_flags::mem_threadgroup)"}[lang]
        raise ShaderError(f"expression {op}")


def emit(st, lang):
    return Text(st, lang).emit()
