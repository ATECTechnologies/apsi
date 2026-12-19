"""SPIR-V 1.3 (Vulkan 1.1 and newer, every vendor) from Apsi's shader language, written by Apsi itself.

Resource layout of a stage, the same for the Vulkan runner and the OpenGL (GLSL) writer:
  descriptor set 0: bindings 0.. the Buffer parameters, then the Uniform parameters, then the Textures, each group in
  parameter order;
  push constants (kernels): the grid size (n0, n1, n2 as UInt) then the by-value parameters (std430 offsets)."""
import struct

from .lang import E, Stage, ShaderError, GLSL450
from .types import T, VOID, BOOL, F32, F64, I32, U32, TEXTURE, vec, size_align_std430, field_offsets

OP = {"SourceExtension": 4, "Name": 5, "MemberName": 6, "ExtInstImport": 11, "ExtInst": 12, "MemoryModel": 14, "EntryPoint": 15,
      "ExecutionMode": 16, "Capability": 17, "TypeVoid": 19, "TypeBool": 20, "TypeInt": 21, "TypeFloat": 22,
      "TypeVector": 23, "TypeMatrix": 24, "TypeImage": 25, "TypeSampledImage": 27, "TypeArray": 28,
      "TypeRuntimeArray": 29, "TypeStruct": 30, "TypePointer": 32, "TypeFunction": 33, "ConstantTrue": 41,
      "ConstantFalse": 42, "Constant": 43, "ConstantComposite": 44, "Function": 54, "FunctionEnd": 56,
      "Variable": 59, "Load": 61, "Store": 62, "AccessChain": 65, "ArrayLength": 68, "Decorate": 71,
      "MemberDecorate": 72, "VectorExtractDynamic": 77, "VectorShuffle": 79, "CompositeConstruct": 80,
      "CompositeExtract": 81, "Transpose": 84, "ImageSampleImplicitLod": 87, "ImageSampleExplicitLod": 88,
      "ConvertFToS": 110, "ConvertSToF": 111, "ConvertUToF": 112, "UConvert": 113, "SConvert": 114,
      "FConvert": 115, "Bitcast": 124, "SNegate": 126, "FNegate": 127, "IAdd": 128, "FAdd": 129, "ISub": 130,
      "FSub": 131, "IMul": 132, "FMul": 133, "UDiv": 134, "SDiv": 135, "FDiv": 136, "UMod": 137, "SRem": 138,
      "SMod": 139, "FRem": 140, "FMod": 141, "VectorTimesScalar": 142, "MatrixTimesScalar": 143,
      "VectorTimesMatrix": 144, "MatrixTimesVector": 145, "MatrixTimesMatrix": 146, "Dot": 148, "Any": 154, "DPdx": 207, "DPdy": 208, "Fwidth": 209,
      "All": 155, "LogicalEqual": 164, "LogicalNotEqual": 165, "LogicalOr": 166, "LogicalAnd": 167,
      "LogicalNot": 168, "Select": 169, "IEqual": 170, "INotEqual": 171, "UGreaterThan": 172,
      "SGreaterThan": 173, "UGreaterThanEqual": 174, "SGreaterThanEqual": 175, "ULessThan": 176,
      "SLessThan": 177, "ULessThanEqual": 178, "SLessThanEqual": 179, "FOrdEqual": 180, "FUnordNotEqual": 183,
      "FOrdLessThan": 184, "FOrdGreaterThan": 186, "FOrdLessThanEqual": 188, "FOrdGreaterThanEqual": 190,
      "ShiftRightLogical": 194, "ShiftRightArithmetic": 195, "ShiftLeftLogical": 196, "BitwiseOr": 197,
      "BitwiseXor": 198, "BitwiseAnd": 199, "Not": 200, "ControlBarrier": 224, "LoopMerge": 246,
      "SelectionMerge": 247, "Label": 248, "Branch": 249, "BranchConditional": 250, "Return": 253,
      "ReturnValue": 254, "Unreachable": 255}
SC = {"UniformConstant": 0, "Input": 1, "Uniform": 2, "Output": 3, "Workgroup": 4, "Function": 7,
      "PushConstant": 9, "StorageBuffer": 12}
DEC = {"Block": 2, "ColMajor": 5, "ArrayStride": 6, "MatrixStride": 7, "BuiltIn": 11, "Flat": 14,
       "NonWritable": 24, "Location": 30, "Binding": 33, "DescriptorSet": 34, "Offset": 35}


def _str_words(s):
    b = s.encode() + b"\0"
    b += b"\0" * ((4 - len(b) % 4) % 4)
    return list(struct.unpack(f"<{len(b) // 4}I", b))


class Module:
    def __init__(self):
        self.bound = 1
        self.caps, self.ext_imports, self.entry, self.modes, self.names, self.decos = [], [], [], [], [], []
        self.types, self.funcs = [], []
        self.tcache, self.ccache = {}, {}

    def id(self):
        self.bound += 1
        return self.bound - 1

    @staticmethod
    def ins(sec, op, *words):
        sec.append(((len(words) + 1) << 16) | OP[op])
        sec.extend(words)

    def binary(self):
        out = [0x07230203, 0x00010300, 0x41505349, self.bound, 0]     # magic, 1.3, generator 'APSI', bound
        for sec in (self.caps, self.ext_imports, [], self.entry, self.modes, self.names, self.decos, self.types,
                    self.funcs):
            out.extend(sec)
        return struct.pack(f"<{len(out)}I", *out)

    # ---------------------------------------------------------------- types
    def t(self, t):
        if isinstance(t, tuple):
            key = t
        else:
            key = ("T",) + (t.key(),)
        if key in self.tcache:
            return self.tcache[key]
        if isinstance(t, tuple):
            raise KeyError(t)
        i = self.id()
        k = t.kind
        if k == "void":
            self.ins(self.types, "TypeVoid", i)
        elif k == "bool":
            self.ins(self.types, "TypeBool", i)
        elif k == "f32":
            self.ins(self.types, "TypeFloat", i, 32)
        elif k == "f64":
            self.ins(self.types, "TypeFloat", i, 64)
        elif k == "i32":
            self.ins(self.types, "TypeInt", i, 32, 1)
        elif k == "u32":
            self.ins(self.types, "TypeInt", i, 32, 0)
        elif k == "vec":
            e = self.t(t.elem)
            self.ins(self.types, "TypeVector", i, e, t.n)
        elif k == "mat":
            c = self.t(t.elem)
            self.ins(self.types, "TypeMatrix", i, c, t.n)
        elif k == "texture":
            img = self.id()
            self.ins(self.types, "TypeImage", img, self.t(F32), 1, 0, 0, 0, 1, 0)   # 2D, sampled, Unknown
            self.ins(self.types, "TypeSampledImage", i, img)
        else:
            raise ShaderError(f"no SPIR-V type for {t!r}")
        self.tcache[key] = i
        return i

    def ptr(self, sc, tid):
        key = ("P", sc, tid)
        if key not in self.tcache:
            i = self.id()
            self.ins(self.types, "TypePointer", i, SC[sc], tid)
            self.tcache[key] = i
        return self.tcache[key]

    def fn_type(self, ret):
        key = ("F", ret)
        if key not in self.tcache:
            i = self.id()
            self.ins(self.types, "TypeFunction", i, ret)
            self.tcache[key] = i
        return self.tcache[key]

    def const(self, t, v):
        key = (t.key(), v if not isinstance(v, float) else struct.pack("<d", v))
        if key in self.ccache:
            return self.ccache[key]
        i = self.id()
        tid = self.t(t)
        if t.kind == "bool":
            self.ins(self.types, "ConstantTrue" if v else "ConstantFalse", tid, i)
        elif t.kind == "f32":
            self.ins(self.types, "Constant", tid, i, struct.unpack("<I", struct.pack("<f", float(v)))[0])
        elif t.kind == "f64":
            lo, hi = struct.unpack("<II", struct.pack("<d", float(v)))
            self.ins(self.types, "Constant", tid, i, lo, hi)
        elif t.kind in ("i32", "u32"):
            self.ins(self.types, "Constant", tid, i, int(v) & 0xFFFFFFFF)
        else:
            raise ShaderError(f"constant of {t!r}")
        self.ccache[key] = i
        return i

    def struct_type(self, name, members, offsets, std140=False, block=True, matrix_members=()):
        i = self.id()
        self.ins(self.types, "TypeStruct", i, *members)
        if block:
            self.ins(self.decos, "Decorate", i, DEC["Block"])
        for k, off in enumerate(offsets):
            self.ins(self.decos, "MemberDecorate", i, k, DEC["Offset"], off)
        for k in matrix_members:
            self.ins(self.decos, "MemberDecorate", i, k, DEC["ColMajor"])
            self.ins(self.decos, "MemberDecorate", i, k, DEC["MatrixStride"], 16)
        self.ins(self.names, "Name", i, *_str_words(name))
        return i


class Gen:
    def __init__(self, st: Stage):
        self.st = st
        self.m = Module()
        m = self.m
        m.ins(m.caps, "Capability", 1)                       # Shader
        self.glsl = m.id()
        m.ins(m.ext_imports, "ExtInstImport", self.glsl, *_str_words("GLSL.std.450"))
        self.uses_f64 = False

    # ---------------------------------------------------------------- resources
    def layout_struct(self, st_t, std140):
        """an SPIR-V struct with offsets for a Uniform / buffer element struct"""
        m = self.m
        key = ("S", st_t.name, std140)
        if key in m.tcache:
            return m.tcache[key]
        members, offs, mats = [], [], []
        for k, (name, ft, off) in enumerate(field_offsets(st_t, std140)):
            if ft.kind == "struct":
                members.append(self.layout_struct(ft, std140))
            else:
                members.append(m.t(ft))
            offs.append(off)
            if ft.kind == "mat":
                mats.append(k)
        i = m.struct_type(st_t.name, members, offs, std140, block=False, matrix_members=mats)
        m.tcache[key] = i
        return i

    def setup(self):
        st, m = self.st, self.m
        binding = 0
        self.bufvars = {}
        self.unifvars = {}
        self.texvars = {}
        for name, elem, written in st.buffers:
            if elem.kind == "struct":
                et = self.layout_struct(elem, False)
                stride = size_align_std430(elem)[0]
            else:
                if elem.kind == "vec" and elem.n == 3:
                    raise ShaderError("a Buffer of Vec3 has 16-byte elements on the GPU: use Vec4")
                et = m.t(elem)
                stride = size_align_std430(elem)[0]
            arr = m.id()
            m.ins(m.types, "TypeRuntimeArray", arr, et)
            m.ins(m.decos, "Decorate", arr, DEC["ArrayStride"], stride)
            s = m.struct_type(f"B_{name}", [arr], [0])
            if not written:
                m.ins(m.decos, "MemberDecorate", s, 0, DEC["NonWritable"])
            p = m.ptr("StorageBuffer", s)
            v = m.id()
            m.ins(m.types, "Variable", p, v, SC["StorageBuffer"])
            m.ins(m.decos, "Decorate", v, DEC["DescriptorSet"], 0)
            m.ins(m.decos, "Decorate", v, DEC["Binding"], st.binding(name, binding))
            m.ins(m.names, "Name", v, *_str_words(name))
            self.bufvars[name] = (v, s, et, elem)
            binding += 1
        for name, st_t in st.uniforms:
            s0 = self.layout_struct(st_t, True)
            # the block itself: decorated Block (a copy of the struct type with Block)
            members, offs, mats = [], [], []
            for k, (fname, ft, off) in enumerate(field_offsets(st_t, True)):
                members.append(self.layout_struct(ft, True) if ft.kind == "struct" else m.t(ft))
                offs.append(off)
                if ft.kind == "mat":
                    mats.append(k)
            s = m.struct_type(f"U_{name}", members, offs, True, block=True, matrix_members=mats)
            p = m.ptr("Uniform", s)
            v = m.id()
            m.ins(m.types, "Variable", p, v, SC["Uniform"])
            m.ins(m.decos, "Decorate", v, DEC["DescriptorSet"], 0)
            m.ins(m.decos, "Decorate", v, DEC["Binding"], st.binding(name, binding))
            m.ins(m.names, "Name", v, *_str_words(name))
            self.unifvars[name] = (v, st_t)
            binding += 1
        for name in st.textures:
            p = m.ptr("UniformConstant", m.t(TEXTURE))
            v = m.id()
            m.ins(m.types, "Variable", p, v, SC["UniformConstant"])
            m.ins(m.decos, "Decorate", v, DEC["DescriptorSet"], 0)
            m.ins(m.decos, "Decorate", v, DEC["Binding"], st.binding(name, binding))
            m.ins(m.names, "Name", v, *_str_words(name))
            self.texvars[name] = v
            binding += 1
        self.iface = []
        if st.kind == "kernel":
            uv3 = vec(U32, 3)
            p = m.ptr("Input", m.t(uv3))
            self.gid = m.id()
            m.ins(m.types, "Variable", p, self.gid, SC["Input"])
            m.ins(m.decos, "Decorate", self.gid, DEC["BuiltIn"], 28)       # GlobalInvocationId
            self.iface.append(self.gid)
            # push constants: grid (3 x u32), then the parameters
            members, offs = [m.t(U32)] * 3, [0, 4, 8]
            off = 12
            mats = []
            self.pcidx = {}
            for name, t in st.scalars:
                s, a = size_align_std430(t)
                off = (off + a - 1) // a * a
                self.pcidx[name] = len(members)
                members.append(m.t(t))
                offs.append(off)
                if t.kind == "mat":
                    mats.append(len(members) - 1)
                off += s
            self.pc_size = off
            s = m.struct_type("Params", members, offs, block=True, matrix_members=mats)
            self.pcvar = m.id()
            m.ins(m.types, "Variable", m.ptr("PushConstant", s), self.pcvar, SC["PushConstant"])
        else:
            self.invars = []
            for k, (name, t) in enumerate(st.inputs):
                v = m.id()
                m.ins(m.types, "Variable", m.ptr("Input", m.t(t)), v, SC["Input"])
                m.ins(m.decos, "Decorate", v, DEC["Location"], k)
                if st.kind == "fragment" and t.base in ("i32", "u32"):
                    m.ins(m.decos, "Decorate", v, DEC["Flat"])
                m.ins(m.names, "Name", v, *_str_words(name))
                self.invars.append(v)
                self.iface.append(v)
            self.outvars = []
            if st.kind == "vertex":
                self.posvar = m.id()
                m.ins(m.types, "Variable", m.ptr("Output", m.t(vec(F32, 4))), self.posvar, SC["Output"])
                m.ins(m.decos, "Decorate", self.posvar, DEC["BuiltIn"], 0)   # Position
                self.iface.append(self.posvar)
            for k, t in enumerate(st.outputs):
                v = m.id()
                m.ins(m.types, "Variable", m.ptr("Output", m.t(t)), v, SC["Output"])
                m.ins(m.decos, "Decorate", v, DEC["Location"], k)
                if st.kind == "vertex" and t.base in ("i32", "u32"):
                    m.ins(m.decos, "Decorate", v, DEC["Flat"])
                self.outvars.append(v)
                self.iface.append(v)

    # ---------------------------------------------------------------- function body
    def emit(self, op, *words):
        self.m.ins(self.code, op, *words)

    def label(self, lid):
        self.emit("Label", lid)
        self.open = True

    def term(self, op, *words):
        if self.open:
            self.emit(op, *words)
            self.open = False

    def build(self):
        st, m = self.st, self.m
        self.setup()
        if st.kind in ("vertex", "fragment"):
            # the resources by binding, for the drawing runtime of compiled programs (apsi_gfxglue.c):
            # "apsi-resources;U name binding size field:type:offset ...;T name binding"
            info = resource_info(st)
            sec = []
            m.ins(sec, "SourceExtension", *_str_words(info))
            m.names[:0] = sec
        void = m.t(VOID)
        fn = m.id()
        self.code = []
        self.vars = []                                      # OpVariable words of the first block
        self.locals = {}                                    # name -> (var id, type)
        self.loopstack = []                                 # (merge, continue)
        self.oncestack = []
        entry = m.id()
        self.label(entry)
        if st.kind == "kernel":
            gid = self.load(self.gid, vec(U32, 3), "Input")
            self.gid_ids = []
            for d in range(len(st.ids)):
                g = self.val("CompositeExtract", U32, gid, d)
                n = self.load_pc(d, U32)
                out = self.val("UGreaterThanEqual", BOOL, g, n)
                ok, stop = m.id(), m.id()
                self.emit("SelectionMerge", ok, 0)
                self.emit("BranchConditional", out, stop, ok)
                self.label(stop)
                self.term("Return")
                self.label(ok)
                self.gid_ids.append(self.val("Bitcast", I32, g))
        self.stmts(st.body)
        if self.open:
            self.term("Return")
        body = []
        m.ins(body, "Function", void, fn, 0, m.fn_type(void))
        m.ins(body, "Label", entry)
        body.extend(self.vars)
        body.extend(self.code[2:])                          # (the first label is already written)
        m.ins(body, "FunctionEnd")
        m.funcs.extend(body)
        model = {"kernel": 5, "vertex": 0, "fragment": 4}[st.kind]
        m.ins(m.entry, "EntryPoint", model, fn, *_str_words("main"), *self.iface)
        if st.kind == "kernel":
            m.ins(m.modes, "ExecutionMode", fn, 17, *st.local_size)       # LocalSize
        elif st.kind == "fragment":
            m.ins(m.modes, "ExecutionMode", fn, 7)          # OriginUpperLeft
        if self.uses_f64:
            m.caps.extend([(2 << 16) | OP["Capability"], 10])   # Float64
        m.ins(m.ext_imports, "MemoryModel", 0, 1)           # Logical GLSL450
        return m.binary()

    def val(self, op, t, *words):
        i = self.m.id()
        self.emit(op, self.m.t(t), i, *words)
        return i

    def load(self, var, t, sc):
        return self.val("Load", t, var)

    def load_pc(self, member, t):
        p = self.m.ptr("PushConstant", self.m.t(t))
        a = self.m.id()
        self.emit("AccessChain", p, a, self.pcvar, self.m.const(I32, member))
        return self.val("Load", t, a)

    def local(self, name, t):
        if name not in self.locals:
            v = self.m.id()
            self.m.ins(self.vars, "Variable", self.m.ptr("Function", self.m.t(t)), v, SC["Function"])
            self.locals[name] = (v, t)
        return self.locals[name]

    # ---------------------------------------------------------------- statements
    def stmts(self, ss):
        for s in ss:
            if not self.open:
                return                                      # (dead code after a jump)
            self.stmt(s)

    def stmt(self, s):
        m = self.m
        k = s[0]
        if k == "local":
            _, name, t, e = s
            v, _t = self.local(name, t)
            self.emit("Store", v, self.expr(e))
        elif k == "set":
            v, t = self.locals[s[1]]
            self.emit("Store", v, self.expr(s[2]))
        elif k == "set_comp":
            v, t = self.locals[s[1]]
            idx = self.expr(s[2])
            p = m.ptr("Function", m.t(t.elem))
            a = m.id()
            self.emit("AccessChain", p, a, v, idx)
            self.emit("Store", a, self.expr(s[3]))
        elif k == "store":
            _, name, idx, e = s
            v, st_id, et, elem = self.bufvars[name]
            p = m.ptr("StorageBuffer", et)
            a = m.id()
            self.emit("AccessChain", p, a, v, m.const(I32, 0), self.expr(idx))
            self.emit("Store", a, self.expr(e))
        elif k == "expr":
            self.expr(s[1])
        elif k == "if":
            _, c, then, other = s
            cid = self.expr(c)
            merge, tl = m.id(), m.id()
            el = m.id() if other else merge
            self.emit("SelectionMerge", merge, 0)
            self.term("BranchConditional", cid, tl, el)
            self.label(tl)
            self.stmts(then)
            self.term("Branch", merge)
            if other:
                self.label(el)
                self.stmts(other)
                self.term("Branch", merge)
            self.label(merge)
        elif k == "for":
            _, var, lo, hi, step, body, down = s
            v, _t = self.local(var, I32)
            self.emit("Store", v, self.expr(lo))
            header, check, bl, cont, merge = (m.id() for _ in range(5))
            self.term("Branch", header)
            self.label(header)
            self.emit("LoopMerge", merge, cont, 0)
            self.term("Branch", check)
            self.label(check)
            i = self.load(v, I32, "Function")
            c = self.val("SGreaterThan" if down else "SLessThan", BOOL, i, self.expr(hi))
            self.term("BranchConditional", c, bl, merge)
            self.label(bl)
            self.loopstack.append((merge, cont))
            self.stmts(body)
            self.loopstack.pop()
            self.term("Branch", cont)
            self.label(cont)
            i2 = self.load(v, I32, "Function")
            self.emit("Store", v, self.val("IAdd", I32, i2, self.expr(step)))
            self.term("Branch", header)
            self.label(merge)
        elif k == "while":
            _, c, body = s
            header, check, bl, cont, merge = (m.id() for _ in range(5))
            self.term("Branch", header)
            self.label(header)
            self.emit("LoopMerge", merge, cont, 0)
            self.term("Branch", check)
            self.label(check)
            cid = self.expr(c)
            self.term("BranchConditional", cid, bl, merge)
            self.label(bl)
            self.loopstack.append((merge, cont))
            self.stmts(body)
            self.loopstack.pop()
            self.term("Branch", cont)
            self.label(cont)
            self.term("Branch", header)
            self.label(merge)
        elif k == "once":                                   # an inlined helper with several returns
            header, bl, cont, merge = (m.id() for _ in range(4))
            self.term("Branch", header)
            self.label(header)
            self.emit("LoopMerge", merge, cont, 0)
            self.term("Branch", bl)
            self.label(bl)
            self.oncestack.append(merge)
            self.loopstack.append((merge, cont))
            self.stmts(s[1])
            self.loopstack.pop()
            self.oncestack.pop()
            self.term("Branch", merge)
            self.label(cont)
            self.term("Branch", header)
            self.label(merge)
        elif k == "leave":
            self.term("Branch", self.oncestack[-1])
        elif k == "break":
            self.term("Branch", self.loopstack[-1][0])
        elif k == "continue":
            self.term("Branch", self.loopstack[-1][1])
        elif k == "return":
            e = s[1]
            st = self.st
            if e is not None and st.kind in ("vertex", "fragment"):
                ids = self.expr_multi(e)
                if st.kind == "vertex":
                    self.emit("Store", self.posvar, ids[0])
                    ids = ids[1:]
                for var, i in zip(self.outvars, ids):
                    self.emit("Store", var, i)
            self.term("Return")
        else:
            raise ShaderError(f"statement {k}")

    def expr_multi(self, e):
        if e.op == "tuple":
            return [self.expr(x) for x in e.args]
        if e.t.kind == "tuple":
            return self.tuple_ids(e)
        return [self.expr(e)]

    def tuple_ids(self, e):
        if e.op == "tuple":
            return [self.expr(x) for x in e.args]
        raise ShaderError("a tuple value is only returned or unpacked on the GPU")

    # ---------------------------------------------------------------- expressions
    def expr(self, e):
        m = self.m
        op, t = e.op, e.t
        if t.base == "f64" or (t.kind == "vec" and t.elem.kind == "f64"):
            self.uses_f64 = True
        if op == "const":
            return m.const(t, e.x)
        if op == "local":
            v, _t = self.locals[e.x]
            return self.load(v, t, "Function")
        if op == "id":
            return self.gid_ids[e.x]
        if op == "pc":
            return self.load_pc(self.pcidx[e.x], t)
        if op == "in":
            return self.load(self.invars[e.x], t, "Input")
        if op == "bufget":
            buf, idx = e.args
            v, s, et, elem = self.bufvars[buf.x]
            p = m.ptr("StorageBuffer", et)
            a = m.id()
            self.emit("AccessChain", p, a, v, m.const(I32, 0), self.expr(idx))
            if elem.kind == "struct":
                raise ShaderError("read a struct element field by field: buf[i].field")
            return self.val("Load", t, a)
        if op == "buflen":
            v = self.bufvars[e.args[0].x][0]
            n = self.val("ArrayLength", U32, v, 0)
            return self.val("Bitcast", I32, n)
        if op == "ufield":
            name = e.args[0].x
            v, st_t = self.unifvars[name]
            if t.kind == "struct":
                raise ShaderError("read a nested struct field by field")
            p = m.ptr("Uniform", m.t(t))
            a = m.id()
            self.emit("AccessChain", p, a, v, m.const(I32, e.x))
            return self.val("Load", t, a)
        if op == "sfield":
            return self.val("CompositeExtract", t, self.expr(e.args[0]), e.x)
        if op == "tget":
            src = e.args[0]
            return self.expr(src.args[e.x]) if src.op == "tuple" else self.tuple_ids(src)[e.x]
        if op == "tuple":
            raise ShaderError("a tuple value is only returned or unpacked on the GPU")
        if op == "extract":
            return self.val("CompositeExtract", t, self.expr(e.args[0]), e.x)
        if op == "swizzle":
            v = self.expr(e.args[0])
            return self.val("VectorShuffle", t, v, v, *e.x)
        if op == "vecget":
            v, idx = e.args
            if idx.op == "const":
                return self.val("CompositeExtract", t, self.expr(v), idx.x)
            return self.val("VectorExtractDynamic", t, self.expr(v), self.expr(idx))
        if op == "construct":
            parts = [self.expr(a) for a in e.args]
            return self.val("CompositeConstruct", t, *parts)
        if op == "neg":
            return self.val("FNegate" if t.floating else "SNegate", t, self.expr(e.args[0]))
        if op == "not":
            return self.val("LogicalNot", BOOL, self.expr(e.args[0]))
        if op in ("and", "or"):
            return self.val("LogicalAnd" if op == "and" else "LogicalOr", BOOL, self.expr(e.args[0]),
                            self.expr(e.args[1]))
        if op == "select":
            c = self.expr(e.args[0])
            a, b = self.expr(e.args[1]), self.expr(e.args[2])
            if t.kind == "vec":
                c = self.val("CompositeConstruct", vec(BOOL, t.n), *([c] * t.n))
            if t.kind in ("mat", "struct"):
                raise ShaderError("x if c else y of matrices: use an if")
            return self.val("Select", t, c, a, b)
        if op == "cmp":
            a, b = e.args
            at = a.t
            x, y = self.expr(a), self.expr(b)
            if at == BOOL:
                return self.val("LogicalEqual" if e.x == "==" else "LogicalNotEqual", BOOL, x, y)
            if at.floating:
                o = {"<": "FOrdLessThan", "<=": "FOrdLessThanEqual", ">": "FOrdGreaterThan",
                     ">=": "FOrdGreaterThanEqual", "==": "FOrdEqual", "!=": "FUnordNotEqual"}[e.x]
            elif at.base == "u32":
                o = {"<": "ULessThan", "<=": "ULessThanEqual", ">": "UGreaterThan", ">=": "UGreaterThanEqual",
                     "==": "IEqual", "!=": "INotEqual"}[e.x]
            else:
                o = {"<": "SLessThan", "<=": "SLessThanEqual", ">": "SGreaterThan", ">=": "SGreaterThanEqual",
                     "==": "IEqual", "!=": "INotEqual"}[e.x]
            return self.val(o, BOOL, x, y)
        if op == "bin":
            a, b = (self.expr(x) for x in e.args)
            o = e.x
            if t.floating:
                if o == "//":
                    q = self.val("FDiv", t, a, b)
                    return self.val("ExtInst", t, self.glsl, GLSL450["floor"], q)
                fo = {"+": "FAdd", "-": "FSub", "*": "FMul", "/": "FDiv", "%": "FMod"}.get(o)
                if fo is None:
                    raise ShaderError(f"{o} on floats")
                return self.val(fo, t, a, b)
            if o == "//":                                   # floor division: (a - a mod b) / b, exactly
                r = self.val("SMod", t, a, b)
                return self.val("SDiv", t, self.val("ISub", t, a, r), b)
            io = {"+": "IAdd", "-": "ISub", "*": "IMul", "%": "SMod", "&": "BitwiseAnd", "|": "BitwiseOr",
                  "^": "BitwiseXor", "<<": "ShiftLeftLogical", ">>": "ShiftRightArithmetic"}[o]
            return self.val(io, t, a, b)
        if op == "conv":
            src = e.args[0]
            x = self.expr(src)
            fb, tb = src.t.base, t.base
            if fb == tb:
                return x
            if tb in ("f32", "f64") and fb == "i32":
                return self.val("ConvertSToF", t, x)
            if tb in ("f32", "f64") and fb == "u32":
                return self.val("ConvertUToF", t, x)
            if tb in ("f32", "f64") and fb in ("f32", "f64"):
                return self.val("FConvert", t, x)
            if tb in ("i32", "u32") and fb in ("i32", "u32"):
                return self.val("Bitcast", t, x)
            if tb in ("f32", "f64") and fb == "bool":
                return self.val("Select", t, x, self.m.const(t, 1.0), self.m.const(t, 0.0))
            if tb == "i32" and fb == "bool":
                return self.val("Select", t, x, self.m.const(t, 1), self.m.const(t, 0))
            raise ShaderError(f"conversion {src.t!r} -> {t!r}")
        if op == "ftoi":
            return self.val("ConvertFToS", t, self.expr(e.args[0]))
        if op == "ext":
            args = [self.expr(a) for a in e.args]
            return self.val("ExtInst", t, self.glsl, GLSL450[e.x], *args)
        if op == "dot":
            return self.val("Dot", t, self.expr(e.args[0]), self.expr(e.args[1]))
        if op == "matvec":
            return self.val("MatrixTimesVector", t, self.expr(e.args[0]), self.expr(e.args[1]))
        if op == "vecmat":
            return self.val("VectorTimesMatrix", t, self.expr(e.args[0]), self.expr(e.args[1]))
        if op == "matmul":
            return self.val("MatrixTimesMatrix", t, self.expr(e.args[0]), self.expr(e.args[1]))
        if op == "matscale":
            return self.val("MatrixTimesScalar", t, self.expr(e.args[0]), self.expr(e.args[1]))
        if op == "transpose":
            return self.val("Transpose", t, self.expr(e.args[0]))
        if op == "deriv":                                       # screen-space rates of change (fragment stage)
            return self.val({"dfdx": "DPdx", "dfdy": "DPdy", "fwidth": "Fwidth"}[e.x], t, self.expr(e.args[0]))
        if op in ("all", "any"):
            return self.val("All" if op == "all" else "Any", BOOL, self.expr(e.args[0]))
        if op == "sample":
            tex = e.args[0]
            v = self.texvars[tex.x]
            img = self.load(v, TEXTURE, "UniformConstant")
            uv = self.expr(e.args[1])
            if len(e.args) == 4:
                return self.val("ImageSampleExplicitLod", t, img, uv, 4, self.expr(e.args[2]), self.expr(e.args[3]))   # Grad
            if len(e.args) == 3 or self.st.kind != "fragment":
                lod = self.expr(e.args[2]) if len(e.args) == 3 else m.const(F32, 0.0)
                return self.val("ImageSampleExplicitLod", t, img, uv, 2, lod)      # Lod
            return self.val("ImageSampleImplicitLod", t, img, uv)
        if op == "barrier":
            self.emit("ControlBarrier", m.const(U32, 2), m.const(U32, 2), m.const(U32, 0x108))
            return 0
        if op in ("buffer", "uniform", "texture"):
            raise ShaderError(f"{op} {e.x} used as a value")
        raise ShaderError(f"expression {op}")


def _flat_fields(t, base, prefix, out):
    from .types import field_offsets
    for name, ft, off in field_offsets(t, True):
        if ft.kind == "struct":
            _flat_fields(ft, base + off, prefix + name + ".", out)
        else:
            code = {"f32": "F", "i32": "I", "u32": "U", "bool": "B", "f64": "D"}.get(ft.kind)
            if ft.kind == "vec":
                code = {"f32": "V", "i32": "IV", "u32": "UV", "bool": "BV"}[ft.base] + str(ft.n)
            elif ft.kind == "mat":
                code = "M" + str(ft.n)
            if code is None:
                raise ShaderError(f"a uniform field of type {ft!r} ({prefix}{name}) cannot be filled from Apsi")
            out.append(f"{prefix}{name}:{code}:{base + off}")


def resource_info(st: Stage):
    from .types import size_align_std430
    parts = ["apsi-resources"]
    b = 0
    for name, _, _ in st.buffers:
        parts.append(f"B {name} {st.binding(name, b)}")
        b += 1
    for name, t in st.uniforms:
        fields = []
        _flat_fields(t, 0, "", fields)
        parts.append(f"U {name} {st.binding(name, b)} {size_align_std430(t, True)[0]} " + " ".join(fields))
        b += 1
    for name in st.textures:
        parts.append(f"T {name} {st.binding(name, b)}")
        b += 1
    return ";".join(parts)


def compile_stage(st: Stage):
    return Gen(st).build()
