"""ANX NPTX: Apsi's own back end for NVIDIA cards. IR modules (apsi/ir: the GPU kernel builders', the native
compiler's @gpu kernels, ANX C's for C files) in, NPTX text out; the CUDA driver compiles the NPTX for the card it
finds. No LLVM.

    text = compile_modules([m], target="sm_80")

Every function with a body goes through ANX's own optimiser (mem2reg, folding, value numbering; apsi/native/
x64opt.py), then:
  * values: one virtual register per SSA value (ptxas allocates the real ones): i1 in .pred, i8 and i16 and half
    in .b16, i32 in .b32, i64 and pointers in .b64, float in .f32, double in .f64; a vector or an aggregate in
    one register per element
  * control flow: NPTX's branches; a phi is set on each edge into its block (through temporaries: a parallel copy)
  * memory: ld/st in the pointer's state space (addrspace 1 global, 3 shared, 4 const, 5 local, 0 generic);
    vector loads and stores as .v2 / .v4 when aligned; allocas that stay in memory in a .local frame
  * kernels (calling convention nptx_kernel) are .entry, the rest .func with .param passing
  * inline assembly: the template with $N replaced by the operands' registers
"""
import struct

from .x64 import size_align, Unsupported

_AGG = ("LiteralStructType", "IdentifiedStructType", "ArrayType", "VectorType")


def _tn(t):
    n = type(t).__name__
    return "PointerType" if n == "_TypedPointerType" else n


def leaves(t, off=0, path=()):
    """[(index path, scalar type, byte offset)] of an aggregate or a vector"""
    n = _tn(t)
    if n in ("LiteralStructType", "IdentifiedStructType"):
        out, o = [], 0
        for k, e in enumerate(t.elements):
            s_, a = size_align(e) if _tn(e) != "VectorType" else _vsize(e)
            o = (o + a - 1) // a * a
            out += leaves(e, off + o, path + (k,))
            o += s_
        return out
    if n in ("ArrayType", "VectorType"):
        el = t.element
        s_ = _size(el)
        cnt = t.count
        if cnt > 256:
            raise Unsupported(f"a value of {cnt} elements in NPTX")
        out = []
        for k in range(cnt):
            out += leaves(el, off + k * s_, path + (k,))
        return out
    return [(path, t, off)]


def _vsize(t):
    s = _size(t.element) * t.count
    return s, min(s, 16)


def _size(t):
    if _tn(t) == "VectorType":
        return _vsize(t)[0]
    if _tn(t) == "HalfType":
        return 2
    return size_align(t)[0]


def rclass(t):
    """the register class of a scalar: p, rs, r, rd, f, fd"""
    n = _tn(t)
    if n == "IntType":
        w = t.width
        return "p" if w == 1 else "rs" if w <= 16 else "r" if w <= 32 else "rd" if w <= 64 else None
    if n == "PointerType":
        return "rd"
    if n == "FloatType":
        return "f"
    if n == "DoubleType":
        return "fd"
    if n == "HalfType":
        return "rs"
    if n == "VoidType":
        return None
    raise Unsupported(f"a value of type {t} in NPTX")


REG_DECL = {"p": ".pred", "rs": ".b16", "r": ".b32", "rd": ".b64", "f": ".f32", "fd": ".f64"}
BITS = {"p": 1, "rs": 16, "r": 32, "rd": 64, "f": 32, "fd": 64}


def flat(t):
    if _tn(t) in _AGG:
        return [rclass(lt) for _p, lt, _o in leaves(t)]
    c = rclass(t)
    return [] if c is None else [c]


def _w(t):
    return t.width if _tn(t) == "IntType" else 64 if _tn(t) == "PointerType" else None


def _space(ptype):
    a = getattr(ptype, "addrspace", 0) or 0
    return {0: "", 1: ".global", 3: ".shared", 4: ".const", 5: ".local"}.get(a, "")


def _f32hex(x):
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _f64hex(x):
    return "0d%016X" % struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def _f16bits(x):
    return struct.unpack("<H", struct.pack("<e", float(x)))[0]


# the intrinsics: name -> (NPTX instruction format, result class) for the simple ones
_SREG = {"tid": "%tid", "ntid": "%ntid", "ctaid": "%ctaid", "nctaid": "%nctaid"}
_F1 = {  # llvm.X.f32 / llvm.X.f64: one instruction
    "sqrt": "sqrt.rn", "fabs": "abs", "floor": "cvt.rmi", "ceil": "cvt.rpi", "trunc": "cvt.rzi", "rint": "cvt.rni",
    "nearbyint": "cvt.rni", "roundeven": "cvt.rni"}
_NVVM1 = {"ex2.approx.f": "ex2.approx.f32", "ex2.approx.ftz.f": "ex2.approx.ftz.f32", "lg2.approx.f": "lg2.approx.f32",
          "lg2.approx.ftz.f": "lg2.approx.ftz.f32", "rcp.approx.ftz.f": "rcp.approx.ftz.f32",
          "rcp.rn.f": "rcp.rn.f32", "sin.approx.f": "sin.approx.f32", "cos.approx.f": "cos.approx.f32",
          "sin.approx.ftz.f": "sin.approx.ftz.f32", "cos.approx.ftz.f": "cos.approx.ftz.f32",
          "sqrt.rn.f": "sqrt.rn.f32", "sqrt.approx.f": "sqrt.approx.f32", "rsqrt.approx.f": "rsqrt.approx.f32",
          "floor.f": "cvt.rmi.f32.f32", "ceil.f": "cvt.rpi.f32.f32", "fabs.f": "abs.f32",
          "ex2.approx.d": "ex2.approx.f64", "rcp.rn.d": "rcp.rn.f64", "sqrt.rn.d": "sqrt.rn.f64",
          "floor.d": "cvt.rmi.f64.f64", "ceil.d": "cvt.rpi.f64.f64", "fabs.d": "abs.f64"}


class _Fn:
    def __init__(self, mod, f, g):
        self.mod, self.f, self.g = mod, f, g
        self.out = []
        self.count = {c: 0 for c in REG_DECL}
        self.regs = {}                                   # id(value) -> register name or list of names
        self.label = {}
        self.kernel = getattr(f, "calling_convention", "") == "nptx_kernel"
        self.edge_k = 0

    # -- registers
    def new(self, c):
        k = self.count[c]
        self.count[c] = k + 1
        return f"%{c}{k}"

    def reg_of(self, v):
        r = self.regs.get(id(v))
        if r is None:
            t = v.type
            if _tn(t) in _AGG:
                r = [self.new(c) for c in flat(t)]
            else:
                r = self.new(rclass(t))
            self.regs[id(v)] = r
        return r

    def emit(self, s):
        self.out.append("\t" + s)

    # -- operands
    def opnd(self, v, want_reg=False):
        """a scalar's operand: its register, or an immediate (in a register when want_reg, or when NPTX takes none
        there)"""
        n = _tn(v)
        t = v.type
        if n == "_Reg":
            return v.name
        if n == "Constant":
            c = v.constant
            if c is None or _tn(c) == "_Undefined" or str(c) == "undef":
                c = 0
            if isinstance(c, bool):
                c = int(c)
            cl = rclass(t)
            if cl == "p":
                r = self.new("p")
                self.emit(f"setp.ne.u32 {r}, {self.imm_reg('r', int(c) & 1)}, 0;")
                return r
            if _tn(t) == "HalfType":
                r = self.new("rs")
                self.emit(f"mov.b16 {r}, {_f16bits(c)};")
                return r
            if cl == "f":
                imm = _f32hex(c)
            elif cl == "fd":
                imm = _f64hex(c)
            else:
                w = BITS[cl]
                x = int(c) & ((1 << w) - 1)
                if _tn(t) == "IntType" and t.width < w:
                    x &= (1 << t.width) - 1
                imm = str(x)
            if want_reg:
                r = self.new(cl)
                self.emit(f"mov.{'f32' if cl == 'f' else 'f64' if cl == 'fd' else 'b' + str(BITS[cl])} {r}, {imm};")
                return r
            return imm
        if n == "GlobalVariable":
            r = self.new("rd")
            self.emit(f"mov.u64 {r}, {self.mod.gname(v)};")
            if (getattr(v.type, "addrspace", 0) or 0) == 0:          # (a generic pointer: the global's address
                sp = "shared" if getattr(v, "_anx_shared", False) else "global"   # seen from the generic space)
                self.emit(f"cvta.{sp}.u64 {r}, {r};")
            return r
        if n == "Function":
            raise Unsupported(f"the address of {v.name}() in NPTX")
        r = self.reg_of(v)
        if isinstance(r, list):
            raise Unsupported("an aggregate where a scalar was expected")
        return r

    def imm_reg(self, c, x):
        r = self.new(c)
        self.emit(f"mov.b{BITS[c]} {r}, {x};")
        return r

    def parts(self, v):
        """the registers (or immediates) of an aggregate or vector value"""
        t = v.type
        if _tn(v) == "Constant":
            c = v.constant
            out = []
            for path, lt, _o in leaves(t):
                x = c
                for k in path:
                    if isinstance(x, (list, tuple)):
                        x = x[k]
                        x = getattr(x, "constant", x)
                    else:
                        x = 0
                if not isinstance(x, (int, float)) or x is None:
                    x = 0
                from .x64opt import Constant
                out.append(self.opnd(Constant(lt, x), want_reg=True))
            return out
        r = self.reg_of(v)
        if not isinstance(r, list):
            return [r]
        return r

    # -- types of instructions
    @staticmethod
    def ity(t, signed=None):
        w = _w(t)
        if w is None:
            raise Unsupported(f"an integer operation on {t}")
        w = 16 if w <= 16 else 32 if w <= 32 else 64
        return ("s" if signed else "u" if signed is False else "b") + str(w)

    @staticmethod
    def fty(t):
        n = _tn(t)
        return "f32" if n == "FloatType" else "f64" if n == "DoubleType" else "f16" if n == "HalfType" else None

    def canon(self, r, t):                                # an i8 (or other narrow Int) in a b16/b32: zero-extended
        w = _w(t)
        if w is not None and w not in (1, 16, 32, 64):
            c = "rs" if w < 16 else "r" if w < 32 else "rd"
            self.emit(f"and.b{BITS[c]} {r}, {r}, {(1 << w) - 1};")

    def sext_narrow(self, op, t):                         # a narrow Int operand sign-extended in its register
        w = _w(t)
        if w in (8,) and not op[0].isdigit():
            r = self.new("rs")
            self.emit(f"cvt.s16.s8 {r}, {op};")
            return r
        if w is not None and w not in (1, 8, 16, 32, 64):
            raise Unsupported(f"i{w} in NPTX")
        if w == 8:
            x = int(op) & 0xFF
            return str(x - 256 if x >= 128 else x)
        return op

    # -- control flow
    def blocks(self):
        g = self.g
        from .x64opt import succs
        for k, b in enumerate(g.blocks):
            self.label[id(b)] = f"$L__{self.mod.fn_index}_{k}"
        self.succ = succs

    def edge(self, src, dst):
        """the copies for the phis of dst on the edge from src: (list of lines, needed)"""
        phis = [i for i in dst.instructions if i.opname == "phi"]
        if not phis:
            return None
        saved, self.out = self.out, []
        pairs = []
        for p in phis:
            v = next((v for v, b in p.incomings if b is src), None)
            if v is None:
                raise Unsupported("a phi without this edge")
            if _tn(p.type) in _AGG:
                dst_r = self.reg_of(p)
                src_r = self.parts(v)
                pairs += list(zip(dst_r, src_r, [None] * len(dst_r)))
            else:
                pairs.append((self.reg_of(p), self.opnd(v), p.type))
        tmps = []
        for d, s_, t in pairs:                           # (all read, then all written)
            c = d[1:].rstrip("0123456789")
            tmp = self.new(c)
            self.emit(f"mov.{self.movty(c)} {tmp}, {s_};")
            tmps.append(tmp)
        for (d, _s, _t), tmp in zip(pairs, tmps):
            c = d[1:].rstrip("0123456789")
            self.emit(f"mov.{self.movty(c)} {d}, {tmp};")
        lines, self.out = self.out, saved
        return lines

    @staticmethod
    def movty(c):
        return {"p": "pred", "rs": "b16", "r": "b32", "rd": "b64", "f": "f32", "fd": "f64"}[c]

    def jump(self, src, dst):
        e = self.edge(src, dst)
        if e:
            self.out += e
        self.emit(f"bra.uni {self.label[id(dst)]};")

    def cjump(self, src, cond, a, b):
        ea, eb = self.edge(src, a), self.edge(src, b)
        c = self.opnd(cond)
        if ea:
            lab = f"$L__e{self.mod.fn_index}_{self.edge_k}"
            self.edge_k += 1
            self.emit(f"@{c} bra {lab};")
            self.jump(src, b)
            self.out.append(f"{lab}:")
            self.jump(src, a)
        else:
            self.emit(f"@{c} bra {self.label[id(a)]};")
            self.jump(src, b)

    # -- the function
    def build(self):
        g, f = self.g, self.f
        self.blocks()
        params = []
        pname = f"{self.mod.fname(f)}_param"
        k = 0
        body_head = []
        for a in g.args:
            t = a.type
            if _tn(t) in _AGG:
                if not self.kernel:
                    raise Unsupported(f"an aggregate parameter of {f.name}() in NPTX")
                size = _size(t)                          # (a struct passed by value: the launch's bytes)
                params.append(f"\t.param .align 8 .b8 {pname}_{k}[{size}]")
                regs = self.reg_of(a)
                for (_p, lt, off), r in zip(leaves(t), regs):
                    c = rclass(lt)
                    if c == "p":
                        tmp = self.new("rs")
                        body_head.append(f"\tld.param.u8 {tmp}, [{pname}_{k}+{off}];")
                        body_head.append(f"\tsetp.ne.b16 {r}, {tmp}, 0;")
                    else:
                        body_head.append(f"\tld.param.{self.memty(lt)} {r}, [{pname}_{k}+{off}];")
                k += 1
                continue
            c = rclass(t)
            pt = ".b32" if c == "p" else ".u64" if c == "rd" else ".f32" if c == "f" else ".f64" if c == "fd" \
                else ".b16" if c == "rs" else ".b32"
            params.append(f"\t.param {pt} {pname}_{k}")
            r = self.reg_of(a)
            if c == "p":
                tmp = self.new("r")
                body_head.append(f"\tld.param.b32 {tmp}, [{pname}_{k}];")
                body_head.append(f"\tsetp.ne.b32 {r}, {tmp}, 0;")
            else:
                body_head.append(f"\tld.param{pt} {r}, [{pname}_{k}];")
            k += 1
        self.retp = None
        rt = f.function_type.return_type
        if not self.kernel and _tn(rt) != "VoidType":
            if _tn(rt) in _AGG:
                raise Unsupported(f"an aggregate result of {f.name}() in NPTX")
            c = rclass(rt)
            self.retp = (c, ".b32" if c == "p" else ".u64" if c == "rd" else ".f32" if c == "f"
                         else ".f64" if c == "fd" else ".b16" if c == "rs" else ".b32")
        self.frame = 0
        self.slots = {}
        for b in g.blocks:
            for i in b.instructions:
                if i.opname == "alloca":
                    s_ = _size(i.allocated_type)
                    al = max(getattr(i, "align", 0) or 1, size_align(i.allocated_type)[1]
                             if _tn(i.allocated_type) != "VectorType" else _vsize(i.allocated_type)[1], 4)
                    n = 1
                    if i.operands:
                        c0 = getattr(i.operands[0], "constant", None)
                        if not isinstance(c0, int):
                            raise Unsupported("an alloca of a varying size in NPTX")
                        n = c0
                    self.frame = (self.frame + al - 1) // al * al
                    self.slots[id(i)] = self.frame
                    self.frame += s_ * n
        if self.frame:
            self.sp = self.new("rd")
            body_head.append(f"\tmov.u64 {self.sp}, __local_depot{self.mod.fn_index};")
            body_head.append(f"\tcvta.local.u64 {self.sp}, {self.sp};")
        for b in g.blocks:
            self.out.append(f"{self.label[id(b)]}:")
            for i in b.instructions:
                try:
                    self.instr(i, b)
                except Unsupported as e:
                    raise Unsupported(f"{e} ({i.opname} in {f.name})")
        head = []
        name = self.mod.fname(f)
        if self.kernel:
            head.append(f".visible .entry {name}(")
        else:
            rp = f"(.param {self.retp[1]} func_retval0) " if self.retp else ""
            head.append(f".{'visible' if not _local(f) else 'func'} .func {rp}{name}(".replace(
                ".func .func", ".func"))
        head.append(",\n".join(params))
        head.append(")")
        an = self.mod.annot.get(id(f), {})
        if self.kernel and ("maxntidx" in an or "maxntidy" in an):
            head.append(f".maxntid {an.get('maxntidx', 1)}, {an.get('maxntidy', 1)}, {an.get('maxntidz', 1)}")
        if self.kernel and "reqntidx" in an:
            head.append(f".reqntid {an.get('reqntidx', 1)}, {an.get('reqntidy', 1)}, {an.get('reqntidz', 1)}")
        if self.kernel and "minctasm" in an:
            head.append(f".minnctapersm {an['minctasm']}")
        if self.kernel and "maxnreg" in an:
            head.append(f".maxnreg {an['maxnreg']}")
        head.append("{")
        if self.frame:
            head.append(f"\t.local .align 16 .b8 __local_depot{self.mod.fn_index}[{self.frame}];")
        for c, n in self.count.items():
            if n:
                head.append(f"\t.reg {REG_DECL[c]} %{c}<{n}>;")
        return "\n".join(head + body_head + self.out + ["}", ""])

    def proto(self):
        f = self.f
        rt = f.function_type.return_type
        rp = ""
        if _tn(rt) != "VoidType":
            c = rclass(rt)
            rp = f"(.param {'.b32' if c == 'p' else '.u64' if c == 'rd' else '.f32' if c == 'f' else '.f64' if c == 'fd' else '.b16' if c == 'rs' else '.b32'} func_retval0) "
        ps = []
        for k, t in enumerate(f.function_type.args):
            c = rclass(t)
            ps.append(f".param {'.b32' if c == 'p' else '.u64' if c == 'rd' else '.f32' if c == 'f' else '.f64' if c == 'fd' else '.b16' if c == 'rs' else '.b32'} {self.mod.fname(f)}_param_{k}")
        vis = ".visible " if not _local(f) else ""
        return f"{vis}.func {rp}{self.mod.fname(f)}({', '.join(ps)});"

    # -- instructions
    def instr(self, i, blk):
        op = i.opname
        t = i.type
        e = self.emit
        if op == "phi":
            self.reg_of(i)
            return
        if op == "br":
            ops = i.operands
            if len(ops) == 1:
                return self.jump(blk, ops[0])
            return self.cjump(blk, ops[0], ops[1], ops[2])
        if op == "switch":
            v = i.operands[0]
            default = i.operands[1]
            cases = getattr(i, "cases", None) or []
            x = self.opnd(v, want_reg=True)
            ty = self.ity(v.type)
            for val, dst in cases:
                p = self.new("p")
                cv = getattr(val, "constant", val)
                e(f"setp.eq.{ty} {p}, {x}, {int(cv) & ((1 << BITS[x[1:].rstrip('0123456789')]) - 1)};")
                ed = self.edge(blk, dst)
                if ed:
                    lab = f"$L__e{self.mod.fn_index}_{self.edge_k}"
                    self.edge_k += 1
                    nxt = f"$L__e{self.mod.fn_index}_{self.edge_k}"
                    self.edge_k += 1
                    e(f"@{p} bra {lab};")
                    e(f"bra.uni {nxt};")
                    self.out.append(f"{lab}:")
                    self.out += ed
                    e(f"bra.uni {self.label[id(dst)]};")
                    self.out.append(f"{nxt}:")
                else:
                    e(f"@{p} bra {self.label[id(dst)]};")
            return self.jump(blk, default)
        if op in ("ret", "ret void"):
            if i.operands and self.retp:
                c, pt = self.retp
                v = self.opnd(i.operands[0])
                if c == "p":
                    tmp = self.new("r")
                    e(f"selp.u32 {tmp}, 1, 0, {v};")
                    v = tmp
                e(f"st.param{pt} [func_retval0], {v};")
            return e("ret;")
        if op == "unreachable":
            return e("trap;")
        if op == "alloca":
            r = self.reg_of(i)
            return e(f"add.s64 {r}, {self.sp}, {self.slots[id(i)]};")
        if op in ("add", "sub", "mul", "sdiv", "udiv", "srem", "urem", "and", "or", "xor", "shl", "lshr", "ashr"):
            return self.ibin(i)
        if op in ("fadd", "fsub", "fmul", "fdiv", "frem"):
            return self.fbin(i)
        if op == "fneg":
            if _tn(t) in _AGG:
                for d, s_ in zip(self.reg_of(i), self.parts(i.operands[0])):
                    e(f"neg.{self.fty(t.element)} {d}, {s_};")
                return
            return e(f"neg.{self.fty(t)} {self.reg_of(i)}, {self.opnd(i.operands[0], True)};")
        if op == "icmp":
            return self.icmp(i)
        if op == "fcmp":
            return self.fcmp(i)
        if op == "select":
            return self.select(i)
        if op == "freeze":
            return self.copy(i, i.operands[0])
        if op in ("trunc", "zext", "sext", "fptrunc", "fpext", "sitofp", "uitofp", "fptosi", "fptoui", "bitcast",
                  "ptrtoint", "inttoptr", "addrspacecast"):
            return self.cast(i)
        if op in ("load", "load atomic"):
            return self.load(i)
        if op in ("store", "store atomic"):
            return self.store(i)
        if op == "getelementptr":
            return self.gep(i)
        if op == "call":
            return self.call(i)
        if op in ("extractvalue", "extractelement"):
            agg = i.operands[0]
            lv = leaves(agg.type)
            if op == "extractelement":
                idx = getattr(i.operands[1], "constant", None)
                if not isinstance(idx, int):
                    return self.dyn_extract(i)
                idx = (idx,)
            else:
                idx = tuple(i.idx)
            src = self.parts(agg)
            sel = [src[k] for k, (path, _t, _o) in enumerate(lv) if path[:len(idx)] == idx]
            dst = self.reg_of(i)
            dst = dst if isinstance(dst, list) else [dst]
            for d, s_ in zip(dst, sel):
                e(f"mov.{self.movty(d[1:].rstrip('0123456789'))} {d}, {s_};")
            return
        if op in ("insertvalue", "insertelement"):
            agg = i.operands[0]
            v = i.operands[1]
            lv = leaves(agg.type)
            if op == "insertelement":
                idx = getattr(i.operands[2], "constant", None)
                if not isinstance(idx, int):
                    raise Unsupported("insertelement at a varying index in NPTX")
                idx = (idx,)
            else:
                idx = tuple(i.idx)
            src = self.parts(agg)
            new = self.parts(v) if _tn(v.type) in _AGG else [self.opnd(v)]
            dst = self.reg_of(i)
            it = iter(new)
            for k, (path, _t, _o) in enumerate(lv):
                s_ = next(it) if path[:len(idx)] == idx else src[k]
                d = dst[k]
                e(f"mov.{self.movty(d[1:].rstrip('0123456789'))} {d}, {s_};")
            return
        if op == "shufflevector":
            a, b = i.operands[0], i.operands[1]
            mask = i.operands[2]
            pa, pb = self.parts(a), self.parts(b)
            both = pa + pb
            ms = [getattr(x, "constant", x) for x in (mask.constant if isinstance(mask.constant, (list, tuple)) else [])]
            dst = self.reg_of(i)
            for d, m in zip(dst, ms):
                s_ = both[m] if isinstance(m, int) and m >= 0 else both[0]
                e(f"mov.{self.movty(d[1:].rstrip('0123456789'))} {d}, {s_};")
            return
        if op == "atomicrmw":
            return self.atomicrmw(i)
        if op == "cmpxchg":
            return self.cmpxchg(i)
        if op == "fence":
            return e("fence.sc.gpu;" if self.mod.sm >= 70 else "membar.gl;")
        raise Unsupported(f"{op} in NPTX")

    def copy(self, i, v):
        if _tn(i.type) in _AGG:
            for d, s_ in zip(self.reg_of(i), self.parts(v)):
                self.emit(f"mov.{self.movty(d[1:].rstrip('0123456789'))} {d}, {s_};")
            return
        d = self.reg_of(i)
        self.emit(f"mov.{self.movty(d[1:].rstrip('0123456789'))} {d}, {self.opnd(v)};")

    def dyn_extract(self, i):                             # an element at a varying index: a chain of selects
        agg, ix = i.operands
        src = self.parts(agg)
        d = self.reg_of(i)
        x = self.opnd(ix, want_reg=True)
        ty = self.ity(ix.type)
        c = d[1:].rstrip("0123456789")
        self.emit(f"mov.{self.movty(c)} {d}, {src[0]};")
        for k in range(1, len(src)):
            p = self.new("p")
            self.emit(f"setp.eq.{ty} {p}, {x}, {k};")
            self.emit(f"@{p} mov.{self.movty(c)} {d}, {src[k]};")

    def ibin(self, i):
        op = i.opname
        t = i.type
        e = self.emit
        if _tn(t) == "VectorType":
            return self.lanes(i)
        a, b = i.operands
        d = self.reg_of(i)
        if rclass(t) == "p":
            pa, pb = self.opnd(a), self.opnd(b)
            if op in ("and", "or", "xor"):
                return e(f"{op}.pred {d}, {pa}, {pb};")
            if op in ("add", "sub"):
                return e(f"xor.pred {d}, {pa}, {pb};")
            if op == "mul":
                return e(f"and.pred {d}, {pa}, {pb};")
            raise Unsupported(f"{op} on i1 in NPTX")
        signed = op in ("sdiv", "srem", "ashr")
        x = self.opnd(a, want_reg=True)
        y = self.opnd(b)
        if signed:
            x = self.sext_narrow(x, t)
            if op != "ashr":
                y = self.sext_narrow(y, t)
        w = BITS[rclass(t)]
        if op in ("shl", "lshr", "ashr"):
            if not y[0].isdigit() and not y.startswith("-"):
                yc = y[1:].rstrip("0123456789")
                if yc != "r":
                    tmp = self.new("r")
                    e(f"cvt.u32.{'u64' if yc == 'rd' else 'u16'} {tmp}, {y};")
                    y = tmp
            name = {"shl": f"shl.b{w}", "lshr": f"shr.u{w}", "ashr": f"shr.s{w}"}[op]
            e(f"{name} {d}, {x}, {y};")
        else:
            ty = self.ity(t, True if signed else False if op in ("udiv", "urem") else None)
            if op in ("add", "sub"):
                name = f"{op}.{ty.replace('b', 's')}"
            elif op == "mul":
                name = f"mul.lo.{ty.replace('b', 's')}"
            elif op in ("sdiv", "udiv"):
                name = f"div.{ty}"
            elif op in ("srem", "urem"):
                name = f"rem.{ty}"
            else:
                name = f"{op}.b{w}"
            e(f"{name} {d}, {x}, {y};")
        if op not in ("and", "or", "lshr", "udiv", "urem"):
            self.canon(d, t)

    def lanes(self, i):                                   # an operation on a vector: lane by lane
        from .x64opt import Instr
        a, b = i.operands
        pa, pb = self.parts(a), self.parts(b)
        d = self.reg_of(i)
        el = i.type.element
        for k in range(i.type.count):
            fake_a = _Reg(pa[k], el)
            fake_b = _Reg(pb[k], el)
            ni = Instr(i.opname, [fake_a, fake_b], el)
            self.regs[id(ni)] = d[k]
            if i.opname in ("fadd", "fsub", "fmul", "fdiv"):
                self.fbin(ni)
            else:
                self.ibin(ni)

    def fbin(self, i):
        op = i.opname
        t = i.type
        if _tn(t) == "VectorType":
            return self.lanes(i)
        a, b = i.operands
        d = self.reg_of(i)
        ft = self.fty(t)
        x, y = self.opnd(a, want_reg=True), self.opnd(b, want_reg=ft == "f16")
        if op == "frem":
            raise Unsupported("frem in NPTX")
        if ft == "f16":
            name = {"fadd": "add.f16", "fsub": "sub.f16", "fmul": "mul.f16"}.get(op)
            if name is None:                              # (a half division: in float)
                fx, fy, fr = self.new("f"), self.new("f"), self.new("f")
                self.emit(f"cvt.f32.f16 {fx}, {x};")
                self.emit(f"cvt.f32.f16 {fy}, {y};")
                self.emit(f"div.rn.f32 {fr}, {fx}, {fy};")
                return self.emit(f"cvt.rn.f16.f32 {d}, {fr};")
            return self.emit(f"{name} {d}, {x}, {y};")
        name = {"fadd": "add.rn", "fsub": "sub.rn", "fmul": "mul.rn", "fdiv": "div.rn"}[op]   # (IEEE: no fusing)
        self.emit(f"{name}.{ft} {d}, {x}, {y};")

    def icmp(self, i):
        a, b = i.operands
        p = i.op
        d = self.reg_of(i)
        if _tn(a.type) == "VectorType":
            raise Unsupported("a vector comparison in NPTX")
        if rclass(a.type) == "p":
            x, y = self.opnd(a), self.opnd(b)
            if p in ("eq", "ne"):
                self.emit(f"xor.pred {d}, {x}, {y};")
                if p == "eq":
                    self.emit(f"not.pred {d}, {d};")
                return
            raise Unsupported(f"icmp {p} on i1 in NPTX")
        signed = p in ("slt", "sgt", "sle", "sge")
        x = self.opnd(a, want_reg=True)
        y = self.opnd(b)
        if signed:
            x = self.sext_narrow(x, a.type)
            y = self.sext_narrow(y, a.type)
        cmp = {"eq": "eq", "ne": "ne", "slt": "lt", "sgt": "gt", "sle": "le", "sge": "ge", "ult": "lt", "ugt": "gt",
               "ule": "le", "uge": "ge"}[p]
        ty = self.ity(a.type, True if signed else False if p[0] == "u" else None)
        if ty[0] == "b":
            ty = "u" + ty[1:] if p in ("eq", "ne") else ty
        self.emit(f"setp.{cmp}.{ty} {d}, {x}, {y};")

    def fcmp(self, i):
        a, b = i.operands
        p = i.op
        d = self.reg_of(i)
        ft = self.fty(a.type)
        x, y = self.opnd(a, want_reg=True), self.opnd(b, want_reg=ft == "f16")
        m = {"oeq": "eq", "one": "ne", "olt": "lt", "ole": "le", "ogt": "gt", "oge": "ge", "ueq": "equ", "une": "neu",
             "ult": "ltu", "ule": "leu", "ugt": "gtu", "uge": "geu", "ord": "num", "uno": "nan"}
        if p in ("true", "false"):
            r = self.imm_reg("r", 1 if p == "true" else 0)
            return self.emit(f"setp.ne.u32 {d}, {r}, 0;")
        self.emit(f"setp.{m[p]}.{ft} {d}, {x}, {y};")

    def select(self, i):
        c, a, b = i.operands
        t = i.type
        pc = self.opnd(c)
        if _tn(t) in _AGG:
            for d, x, y in zip(self.reg_of(i), self.parts(a), self.parts(b)):
                cl = d[1:].rstrip("0123456789")
                if cl == "p":
                    self.sel_pred(d, pc, x, y)
                else:
                    self.emit(f"selp.{self.movty(cl).replace('pred', 'b32')} {d}, {x}, {y}, {pc};")
            return
        d = self.reg_of(i)
        cl = rclass(t)
        x, y = self.opnd(a), self.opnd(b)
        if cl == "p":
            return self.sel_pred(d, pc, x, y)
        ty = {"rs": "b16", "r": "b32", "rd": "b64", "f": "f32", "fd": "f64"}[cl]
        self.emit(f"selp.{ty} {d}, {x}, {y}, {pc};")

    def sel_pred(self, d, c, x, y):
        t1, t2, nc = self.new("p"), self.new("p"), self.new("p")
        self.emit(f"and.pred {t1}, {c}, {x};")
        self.emit(f"not.pred {nc}, {c};")
        self.emit(f"and.pred {t2}, {nc}, {y};")
        self.emit(f"or.pred {d}, {t1}, {t2};")

    def cast(self, i):
        op = i.opname
        v = i.operands[0]
        st, dt = v.type, i.type
        e = self.emit
        if op == "bitcast" and (_tn(st) in _AGG or _tn(dt) in _AGG):
            return self.bitcast_parts(i)
        if _tn(dt) in _AGG or _tn(st) in _AGG:
            return self.cast_lanes(i)
        d = self.reg_of(i)
        sc, dc = rclass(st), rclass(dt)
        s_ = self.opnd(v, want_reg=True)
        if op in ("ptrtoint", "inttoptr", "bitcast"):
            if op == "bitcast" and sc == dc:
                return e(f"mov.{self.movty(dc)} {d}, {s_};")
            if op == "addrspacecast":
                pass
            if BITS[sc] == BITS[dc]:
                return e(f"mov.b{BITS[dc]} {d}, {s_};")
            if op == "ptrtoint":
                e(f"cvt.u{BITS[dc]}.u64 {d}, {s_};")
                return self.canon(d, dt)
            if op == "inttoptr":
                return e(f"cvt.u64.u{BITS[sc]} {d}, {s_};")
            raise Unsupported(f"bitcast {st} to {dt} in NPTX")
        if op == "addrspacecast":
            sa, da = getattr(st, "addrspace", 0) or 0, getattr(dt, "addrspace", 0) or 0
            nm = {1: "global", 3: "shared", 4: "const", 5: "local"}
            if sa == da:
                return e(f"mov.b64 {d}, {s_};")
            if sa == 0:
                return e(f"cvta.to.{nm[da]}.u64 {d}, {s_};")
            if da == 0:
                return e(f"cvta.{nm[sa]}.u64 {d}, {s_};")
            tmp = self.new("rd")
            e(f"cvta.{nm[sa]}.u64 {tmp}, {s_};")
            return e(f"cvta.to.{nm[da]}.u64 {d}, {tmp};")
        sw, dw = _w(st), _w(dt)
        if op == "trunc":
            if dc == "p":
                tmp = self.new(sc)
                e(f"and.b{BITS[sc]} {tmp}, {s_}, 1;")
                return e(f"setp.eq.b{BITS[sc]} {d}, {tmp}, 1;")
            if sc == dc:
                e(f"mov.b{BITS[dc]} {d}, {s_};")
            else:
                e(f"cvt.u{BITS[dc]}.u{BITS[sc]} {d}, {s_};")
            return self.canon(d, dt)
        if op in ("zext", "sext"):
            if sc == "p":
                if op == "zext":
                    return e(f"selp.u{BITS[dc]} {d}, 1, 0, {s_};")
                return e(f"selp.s{BITS[dc]} {d}, -1, 0, {s_};")
            if op == "zext":
                if sc == dc:
                    return e(f"mov.b{BITS[dc]} {d}, {s_};")
                return e(f"cvt.u{BITS[dc]}.u{BITS[sc]} {d}, {s_};")
            srct = f"s{sw}" if sw in (8, 16, 32, 64) else None
            if srct is None:
                raise Unsupported(f"sext from i{sw} in NPTX")
            e(f"cvt.s{BITS[dc]}.{srct} {d}, {s_};")
            return self.canon(d, dt)
        ftd, fts = self.fty(dt), self.fty(st)
        if op == "fpext":
            return e(f"cvt.{ftd}.{fts} {d}, {s_};")
        if op == "fptrunc":
            return e(f"cvt.rn.{ftd}.{fts} {d}, {s_};")
        if op in ("sitofp", "uitofp"):
            if sc == "p":
                tmp = self.new("r")
                e(f"selp.u32 {tmp}, {1 if op == 'uitofp' else -1}, 0, {s_};")
                s_, sc, sw = tmp, "r", 32
                return e(f"cvt.rn.{ftd}.s32 {d}, {s_};")
            if op == "sitofp":
                s_ = self.sext_narrow(s_, st)
            it = ("s" if op == "sitofp" else "u") + str(max(sw, 16) if sw < 16 else sw if sw in (16, 32, 64) else BITS[sc])
            if sw == 8:
                it = "s16" if op == "sitofp" else "u16"
            return e(f"cvt.rn.{ftd}.{it} {d}, {s_};")
        if op in ("fptosi", "fptoui"):
            it = ("s" if op == "fptosi" else "u") + str(BITS[dc])
            e(f"cvt.rzi.{it}.{fts} {d}, {s_};")
            return self.canon(d, dt)
        raise Unsupported(f"{op} in NPTX")

    def cast_lanes(self, i):
        from .x64opt import Instr
        v = i.operands[0]
        src = self.parts(v)
        dst = self.reg_of(i)
        se, de = v.type.element, i.type.element
        for k in range(len(dst)):
            ni = Instr(i.opname, [_Reg(src[k], se)], de)
            self.regs[id(ni)] = dst[k]
            self.cast(ni)

    def bitcast_parts(self, i):
        """a bitcast that involves a vector: split into pieces of the narrowest element, then regroup"""
        v = i.operands[0]
        st, dt = v.type, i.type
        sl = [rclass(lt) for _p, lt, _o in leaves(st)] if _tn(st) in _AGG else [rclass(st)]
        dl = [rclass(lt) for _p, lt, _o in leaves(dt)] if _tn(dt) in _AGG else [rclass(dt)]
        src = self.parts(v) if _tn(st) in _AGG else [self.opnd(v, want_reg=True)]
        dst = self.reg_of(i)
        dst = dst if isinstance(dst, list) else [dst]
        w = min(BITS[c] for c in sl + dl)
        pc = {16: "rs", 32: "r", 64: "rd"}[w]
        pieces = []
        for r, c in zip(src, sl):
            n = BITS[c] // w
            if n == 1:
                if c == pc:
                    pieces.append(r)
                else:
                    tmp = self.new(pc)
                    self.emit(f"mov.b{w} {tmp}, {r};")
                    pieces.append(tmp)
            else:
                ps = [self.new(pc) for _ in range(n)]
                self.emit(f"mov.b{BITS[c]} {{{', '.join(ps)}}}, {r};")
                pieces += ps
        k = 0
        for r, c in zip(dst, dl):
            n = BITS[c] // w
            if n == 1:
                self.emit(f"mov.b{w} {r}, {pieces[k]};")
            else:
                self.emit(f"mov.b{BITS[c]} {r}, {{{', '.join(pieces[k:k + n])}}};")
            k += n

    # -- memory
    @staticmethod
    def memty(t):
        n = _tn(t)
        if n == "IntType":
            w = t.width
            return "u8" if w <= 8 else "b16" if w <= 16 else "b32" if w <= 32 else "b64"
        if n == "PointerType":
            return "b64"
        if n == "FloatType":
            return "f32"
        if n == "DoubleType":
            return "f64"
        if n == "HalfType":
            return "b16"
        raise Unsupported(f"a load or store of {t} in NPTX")

    def addr(self, p):
        """[address] of a pointer operand, folding a constant offset"""
        base = self.opnd(p, want_reg=True)
        return base

    def load(self, i):
        p = i.operands[0]
        sp = _space(p.type)
        vol = ".volatile" if getattr(i, "volatile", False) or i.opname == "load atomic" else ""
        if vol and sp in (".const",):
            vol = ""
        a = self.addr(p)
        t = i.type
        if _tn(t) in _AGG:
            lv = leaves(t)
            dst = self.reg_of(i)
            al = getattr(i, "align", 0) or 0
            tot = _size(t)
            if _tn(t) == "VectorType" and len(lv) in (2, 4) and al >= tot and tot in (8, 16) and not vol:
                mt = self.memty(lv[0][1])
                if mt != "u8":
                    return self.emit(f"ld{sp}.v{len(lv)}.{mt} {{{', '.join(dst)}}}, [{a}];")
            for (_p, lt, off), d in zip(lv, dst):
                self.ld1(d, lt, sp + vol, a, off)
            return
        self.ld1(self.reg_of(i), t, sp + vol, a, 0)

    def ld1(self, d, t, sp, a, off):
        mt = self.memty(t)
        at = f"[{a}+{off}]" if off else f"[{a}]"
        if rclass(t) == "p":
            tmp = self.new("rs")
            self.emit(f"ld{sp}.u8 {tmp}, {at};")
            self.emit(f"and.b16 {tmp}, {tmp}, 1;")
            return self.emit(f"setp.eq.b16 {d}, {tmp}, 1;")
        self.emit(f"ld{sp}.{mt} {d}, {at};")

    def store(self, i):
        v, p = i.operands[0], i.operands[1]
        sp = _space(p.type)
        vol = ".volatile" if getattr(i, "volatile", False) or i.opname == "store atomic" else ""
        a = self.addr(p)
        t = v.type
        if _tn(t) in _AGG:
            lv = leaves(t)
            src = self.parts(v)
            al = getattr(i, "align", 0) or 0
            tot = _size(t)
            if _tn(t) == "VectorType" and len(lv) in (2, 4) and al >= tot and tot in (8, 16) and not vol:
                mt = self.memty(lv[0][1])
                if mt != "u8":
                    return self.emit(f"st{sp}.v{len(lv)}.{mt} [{a}], {{{', '.join(src)}}};")
            for (_p, lt, off), s_ in zip(lv, src):
                self.st1(s_, lt, sp + vol, a, off)
            return
        self.st1(self.opnd(v, want_reg=True), t, sp + vol, a, 0)

    def st1(self, s_, t, sp, a, off):
        at = f"[{a}+{off}]" if off else f"[{a}]"
        if rclass(t) == "p":
            tmp = self.new("rs")
            self.emit(f"selp.u16 {tmp}, 1, 0, {s_};")
            return self.emit(f"st{sp}.u8 {at}, {tmp};")
        self.emit(f"st{sp}.{self.memty(t)} {at}, {s_};")

    def gep(self, i):
        base, idx = i.operands[0], i.operands[1:]
        t = i.source_etype
        d = self.reg_of(i)
        cur = self.opnd(base, want_reg=True)
        const = 0
        terms = []
        first = True
        for x in idx:
            if first:
                step = _size(t)
                first = False
            else:
                n = _tn(t)
                if n in ("LiteralStructType", "IdentifiedStructType"):
                    k = int(x.constant)
                    o = 0
                    for e_ in t.elements[:k]:
                        s_, a = size_align(e_)
                        o = (o + a - 1) // a * a + s_
                    a = size_align(t.elements[k])[1]
                    const += (o + a - 1) // a * a
                    t = t.elements[k]
                    continue
                t = t.element
                step = _size(t)
            c = getattr(x, "constant", None) if _tn(x) == "Constant" else None
            if isinstance(c, int):
                w = _w(x.type)
                if w and w < 64 and c >= 1 << (w - 1):
                    c -= 1 << w
                const += c * step
            else:
                terms.append((x, step))
        for x, step in terms:
            r = self.opnd(x, want_reg=True)
            cl = r[1:].rstrip("0123456789")
            tmp = self.new("rd")
            if cl == "r":
                self.emit(f"mul.wide.s32 {tmp}, {r}, {step};")
            elif cl == "rs":
                t2 = self.new("r")
                self.emit(f"cvt.s32.s16 {t2}, {r};")
                self.emit(f"mul.wide.s32 {tmp}, {t2}, {step};")
            else:
                self.emit(f"mul.lo.s64 {tmp}, {r}, {step};")
            nxt = self.new("rd")
            self.emit(f"add.s64 {nxt}, {cur}, {tmp};")
            cur = nxt
        const = ((const + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
        if const:
            self.emit(f"add.s64 {d}, {cur}, {const};")
        else:
            self.emit(f"mov.b64 {d}, {cur};")

    def atomicrmw(self, i):
        p, v = i.operands
        sp = _space(p.type)
        o = i.operation
        t = v.type
        d = self.reg_of(i)
        a = self.addr(p)
        x = self.opnd(v, want_reg=True)
        ft = self.fty(t)
        if o == "fadd":
            return self.emit(f"atom{sp}.add.{ft} {d}, [{a}], {x};")
        w = BITS[rclass(t)]
        ty = {"add": f"u{w}", "sub": f"u{w}", "xchg": f"b{w}", "and": f"b{w}", "or": f"b{w}", "xor": f"b{w}",
              "max": f"s{w}", "min": f"s{w}", "umax": f"u{w}", "umin": f"u{w}"}.get(o)
        if ty is None:
            raise Unsupported(f"atomicrmw {o} in NPTX")
        name = {"xchg": "exch", "umax": "max", "umin": "min"}.get(o, o)
        if o == "sub":
            neg = self.new(rclass(t))
            self.emit(f"neg.s{w} {neg}, {x};")
            x, name = neg, "add"
        self.emit(f"atom{sp}.{name}.{ty} {d}, [{a}], {x};")

    def cmpxchg(self, i):
        p, cmp, new = i.operands
        sp = _space(p.type)
        d = self.reg_of(i)                                # {old, success}
        a = self.addr(p)
        w = BITS[rclass(cmp.type)]
        c, n = self.opnd(cmp, want_reg=True), self.opnd(new, want_reg=True)
        self.emit(f"atom{sp}.cas.b{w} {d[0]}, [{a}], {c}, {n};")
        self.emit(f"setp.eq.b{w} {d[1]}, {d[0]}, {c};")

    # -- calls
    def call(self, i):
        f = i.callee
        e = self.emit
        if _tn(f) == "InlineAsm":
            return self.inline_asm(i, f)
        name = getattr(f, "name", None) if _tn(f) == "Function" else None
        if name is None:
            raise Unsupported("a call through a pointer in NPTX")
        args = list(i.operands)
        if name in self.mod.calls:
            tgt = self.mod.fns.get(self.mod.calls[name])
            if tgt is None:
                raise Unsupported(f"{self.mod.calls[name]}() is not defined for the card")
            f, name = tgt, tgt.name
        elif name.startswith("llvm."):
            return self.intrinsic(i, name[5:], args)
        if name.startswith("__nvvm_"):                    # (ANX C's view of clang's builtins)
            return self.intrinsic(i, "nvvm." + name[7:].replace("_", "."), args)
        callee = self.mod.fns.get(self.mod.key(f))
        if callee is None:
            raise Unsupported(f"{name}() is not defined for the card")
        self.mod.need(self.mod.key(f))
        ps = []
        e("{")
        for k, a in enumerate(args):
            c = rclass(a.type)
            pt = ".b32" if c == "p" else ".b64" if c == "rd" else ".f32" if c == "f" else ".f64" if c == "fd" \
                else ".b16" if c == "rs" else ".b32"
            r = self.opnd(a, want_reg=True)
            if c == "p":
                tmp = self.new("r")
                e(f"selp.u32 {tmp}, 1, 0, {r};")
                r = tmp
            e(f".param {pt} param{k};")
            e(f"st.param{pt} [param{k}], {r};")
            ps.append(f"param{k}")
        rt = i.type
        if _tn(rt) != "VoidType":
            c = rclass(rt)
            pt = ".b32" if c == "p" else ".b64" if c == "rd" else ".f32" if c == "f" else ".f64" if c == "fd" \
                else ".b16" if c == "rs" else ".b32"
            e(f".param {pt} retval0;")
            e(f"call.uni (retval0), {self.mod.fname(f)}, ({', '.join(ps)});")
            d = self.reg_of(i)
            if c == "p":
                tmp = self.new("r")
                e(f"ld.param.b32 {tmp}, [retval0];")
                e(f"setp.ne.b32 {d}, {tmp}, 0;")
            else:
                e(f"ld.param{pt} {d}, [retval0];")
        else:
            e(f"call.uni {self.mod.fname(f)}, ({', '.join(ps)});")
        e("}")

    def intrinsic(self, i, name, args):
        e = self.emit
        p = name.split(".")
        rt = i.type
        if p[0] in ("lifetime", "assume", "dbg", "experimental", "prefetch", "donothing"):
            return
        if p[0] == "nvvm":
            rest = ".".join(p[1:])
            if rest.startswith("read.ptx.sreg."):
                s = p[4]
                d = self.reg_of(i)
                if s in _SREG and len(p) > 5:
                    return e(f"mov.u32 {d}, {_SREG[s]}.{p[5]};")
                if s in ("laneid", "warpid", "nwarpid", "smid", "nsmid", "gridid", "lanemask_eq", "lanemask_lt",
                         "clock", "clock64", "globaltimer"):
                    ty = "u64" if s in ("clock64", "globaltimer") else "u32"
                    return e(f"mov.{ty} {d}, %{s};")
                if s in _SREG:
                    return e(f"mov.u32 {d}, {_SREG[s]}.x;")
                raise Unsupported(f"the special register {s}")
            if rest in ("barrier0", "bar.sync", "barrier.sync"):
                if args:
                    return e(f"bar.sync {self.opnd(args[0])};")
                return e("bar.sync 0;")
            if rest in ("membar.gl", "membar.cta", "membar.sys"):
                return e(rest.replace("membar.", "membar.") + ";")
            if rest in ("atom.add.gen.f", "atom.add.gen.i", "atom.add.gen.l"):
                ty = {"f": "f32", "i": "u32", "l": "u64"}[rest[-1]]
                return e(f"atom.add.{ty} {self.reg_of(i)}, [{self.opnd(args[0], True)}], {self.opnd(args[1], True)};")
            if rest == "activemask":
                return e(f"activemask.b32 {self.reg_of(i)};")
            if rest.startswith("shfl.sync."):
                kind = p[3]                               # bfly, down, up, idx
                ty = p[4] if len(p) > 4 else "i32"
                mask, val, lane, clamp = args
                d = self.reg_of(i)
                v = self.opnd(val, want_reg=True)
                e(f"shfl.sync.{kind}.b32 {d}, {v}, {self.opnd(lane)}, {self.opnd(clamp)}, {self.opnd(mask)};")
                return
            if rest in _NVVM1:
                return e(f"{_NVVM1[rest]} {self.reg_of(i)}, {self.opnd(args[0], True)};")
            if rest in ("fmax.f", "fmin.f", "fmax.d", "fmin.d"):
                ty = "f32" if rest.endswith("f") else "f64"
                return e(f"{rest[:4]}.{ty} {self.reg_of(i)}, {self.opnd(args[0], True)}, {self.opnd(args[1])};"
                         .replace("fmax.", "max.").replace("fmin.", "min."))
            raise Unsupported(f"the intrinsic llvm.{name}")
        base = p[0]
        if base in _F1:
            ft = self.fty(rt)
            ins = _F1[base]
            d = self.reg_of(i)
            x = self.opnd(args[0], True)
            if ins.startswith("cvt"):
                return e(f"{ins}.{ft}.{ft} {d}, {x};")
            return e(f"{ins}.{ft} {d}, {x};")
        if base in ("fma", "fmuladd"):
            ft = self.fty(rt)
            d = self.reg_of(i)
            return e(f"fma.rn.{ft} {d}, {self.opnd(args[0], True)}, {self.opnd(args[1])}, {self.opnd(args[2])};")
        if base in ("maxnum", "minnum", "maximum", "minimum"):
            ft = self.fty(rt)
            d = self.reg_of(i)
            nm = "max" if "max" in base else "min"
            nan = ".NaN" if base in ("maximum", "minimum") else ""
            return e(f"{nm}{nan}.{ft} {d}, {self.opnd(args[0], True)}, {self.opnd(args[1])};")
        if base == "copysign":
            ft = self.fty(rt)
            d = self.reg_of(i)
            return e(f"copysign.{ft} {d}, {self.opnd(args[1], True)}, {self.opnd(args[0], True)};")
        if base in ("smax", "smin", "umax", "umin"):
            d = self.reg_of(i)
            ty = self.ity(rt, base[0] == "s")
            return e(f"{base[1:]}.{ty} {d}, {self.opnd(args[0], True)}, {self.opnd(args[1])};")
        if base in ("ctpop", "ctlz", "cttz"):
            d = self.reg_of(i)
            w = BITS[rclass(rt)]
            x = self.opnd(args[0], True)
            tmp = self.new("r")
            if base == "ctpop":
                e(f"popc.b{w} {tmp}, {x};")
            elif base == "ctlz":
                e(f"clz.b{w} {tmp}, {x};")
            else:
                rv = self.new(rclass(rt))
                e(f"brev.b{w} {rv}, {x};")
                e(f"clz.b{w} {tmp}, {rv};")
            if w == 64:
                return e(f"cvt.u64.u32 {d}, {tmp};")
            return e(f"mov.b32 {d}, {tmp};")
        if base in ("memcpy", "memmove", "memset"):
            return self.memop(base, args)
        if base in ("sadd", "ssub", "uadd", "usub", "smul", "umul") and "with" in name:
            return self.overflow(i, base, args)
        if base in ("fptosi", "fptoui") and "sat" in name:    # (NPTX's cvt saturates, NaN -> 0)
            d = self.reg_of(i)
            w = BITS[rclass(rt)]
            return e(f"cvt.rzi.{'s' if base == 'fptosi' else 'u'}{w}.{self.fty(args[0].type)} {d}, "
                     f"{self.opnd(args[0], True)};")
        raise Unsupported(f"the intrinsic llvm.{name}")

    def overflow(self, i, base, args):
        """llvm.*.with.overflow: {result, overflowed}"""
        a, b = args
        t = a.type
        w = BITS[rclass(t)]
        r, of = self.reg_of(i)
        x, y = self.opnd(a, True), self.opnd(b, True)
        e = self.emit
        if base in ("sadd", "ssub"):
            e(f"{base[1:]}.s{w} {r}, {x}, {y};")
            t1, t2 = self.new(rclass(t)), self.new(rclass(t))
            if base == "sadd":                             # ((a ^ r) & (b ^ r)) < 0
                e(f"xor.b{w} {t1}, {x}, {r};")
                e(f"xor.b{w} {t2}, {y}, {r};")
            else:                                          # ((a ^ b) & (a ^ r)) < 0
                e(f"xor.b{w} {t1}, {x}, {y};")
                e(f"xor.b{w} {t2}, {x}, {r};")
            e(f"and.b{w} {t1}, {t1}, {t2};")
            return e(f"setp.lt.s{w} {of}, {t1}, 0;")
        if base == "uadd":
            e(f"add.s{w} {r}, {x}, {y};")
            return e(f"setp.lt.u{w} {of}, {r}, {x};")
        if base == "usub":
            e(f"sub.s{w} {r}, {x}, {y};")
            return e(f"setp.lt.u{w} {of}, {x}, {y};")
        hi = self.new(rclass(t))
        e(f"mul.lo.s{w} {r}, {x}, {y};")
        if base == "smul":                                 # the high half is the low half's sign
            e(f"mul.hi.s{w} {hi}, {x}, {y};")
            sg = self.new(rclass(t))
            e(f"shr.s{w} {sg}, {r}, {w - 1};")
            return e(f"setp.ne.b{w} {of}, {hi}, {sg};")
        e(f"mul.hi.u{w} {hi}, {x}, {y};")
        return e(f"setp.ne.b{w} {of}, {hi}, 0;")

    def memop(self, base, args):
        """a memcpy / memset of a constant length: byte by byte (the kernels' are small)"""
        d, s_, n = args[:3]
        ln = getattr(n, "constant", None)
        if not isinstance(ln, int) or ln > 4096:
            raise Unsupported(f"{base} of a varying or large length in NPTX")
        dp = self.opnd(d, True)
        dsp = _space(d.type)
        if base == "memset":
            v = self.opnd(s_, True)
            for k in range(ln):
                self.emit(f"st{dsp}.u8 [{dp}+{k}], {v};")
            return
        sp = self.opnd(s_, True)
        ssp = _space(s_.type)
        regs = []
        for k in range(ln):
            r = self.new("rs")
            self.emit(f"ld{ssp}.u8 {r}, [{sp}+{k}];")
            regs.append(r)
        for k, r in enumerate(regs):
            self.emit(f"st{dsp}.u8 [{dp}+{k}], {r};")

    def inline_asm(self, i, f):
        cons = [c.strip() for c in f.constraint.split(",") if c.strip()]
        outs = [c for c in cons if c.startswith("=")]
        ins = [c for c in cons if not c.startswith("=") and not c.startswith("~")]
        ops = []
        if outs:
            d = self.reg_of(i)
            ops += d if isinstance(d, list) else [d]
        for c, a in zip(ins, i.operands):
            if c in ("n", "i"):
                ops.append(str(int(a.constant)))
            else:
                ops.append(self.opnd(a, want_reg=True))
        text = f.asm
        for k in range(len(ops) - 1, -1, -1):             # ($10 before $1)
            text = text.replace(f"${k}", ops[k])
        for line in text.split("\n"):
            line = line.strip()
            if line:
                self.emit(line)


class _Reg:
    """a register standing for an operand (the lanes of a vector operation)"""

    def __init__(self, name, t):
        self.name, self.type = name, t


def _local(g):
    return getattr(g, "linkage", "") in ("internal", "private")


class _Module:
    def __init__(self, modules, target, calls=None):
        self.sm = int(target.replace("sm_", "").rstrip("a"))
        self.fns, self.globals, self.keyof = {}, {}, {}
        self.fn_index = 0
        for k, m in enumerate(modules):
            for g in m.globals.values():
                key = (k, g.name) if _local(g) else g.name
                self.keyof[id(g)] = key
                if _tn(g) == "Function":
                    if g.blocks:
                        self.fns[key] = g
                elif _tn(g) == "GlobalVariable":
                    old = self.globals.get(key)
                    if old is None or (old.initializer is None and g.initializer is not None):
                        self.globals[key] = g
        self.calls = calls or {}
        self.alias_ids = {}                              # id(called declaration) -> key of its body
        for m in modules:
            for g in m.globals.values():
                if _tn(g) == "Function" and g.name in self.calls:
                    self.alias_ids[id(g)] = self.calls[g.name]
        self.names = {}
        self.taken = set()
        self.used = set()
        self.annot = {}                                  # id(function) -> {maxntidx: n, minctasm: n}
        for m in modules:
            nm = getattr(m, "namedmetadata", {}).get("nvvm.annotations")
            for md in (nm.operands if nm else []):
                ops = getattr(md, "operands", [])
                if len(ops) == 3 and _tn(ops[0]) == "Function" and hasattr(ops[1], "string"):
                    self.annot.setdefault(id(ops[0]), {})[ops[1].string] = int(ops[2].constant)

    def key(self, obj):
        return self.keyof.get(id(obj), obj.name)

    def _name(self, k):
        if k not in self.names:
            base = k if isinstance(k, str) else k[1]
            base = "".join(ch if ch.isalnum() or ch in "_$" else "_" for ch in base)
            if base[:1].isdigit():
                base = "_" + base
            name, n = base, 1
            while name in self.taken:
                name = f"{base}_{n}"
                n += 1
            self.taken.add(name)
            self.names[k] = name
        return self.names[k]

    def fname(self, f):
        return self._name(self.key(f))

    def gname(self, g):
        k = self.key(g)
        self.used.add(("g", k))
        return self._name(k)

    def need(self, key):
        self.used.add(("f", key))


def _global_decl(mod, key, g):
    name = mod.gname(g)
    sp = getattr(g, "addrspace", 0) or 0
    if getattr(g, "_anx_shared", False):
        sp = 3
    space = {3: ".shared", 4: ".const"}.get(sp, ".global")
    t = g.value_type
    al = max(getattr(g, "align", None) or 0, size_align(t)[1] if _tn(t) != "VectorType" else 16, 4)
    vis = "" if _local(g) else ".visible "
    if sp == 3:
        if g.initializer is None and _tn(t) == "ArrayType" and t.count == 0:
            return f".extern .shared .align 16 .b8 {name}[];"
        return f"{vis}.shared .align {al} .b8 {name}[{max(_size(t), 1)}];"
    from .x64 import _data_of
    (_n, data, align, _w_, _l, defined, rel, _tls), = _data_of([g])
    if rel:
        raise Unsupported(f"addresses inside {g.name} in NPTX")
    if not defined:
        return f".extern {space} .align {al} .b8 {name}[{max(_size(t), 1)}];"
    init = ", ".join(str(b) for b in data)
    if not any(data):
        return f"{vis}{space} .align {al} .b8 {name}[{max(len(data), 1)}];"
    return f"{vis}{space} .align {al} .b8 {name}[{len(data)}] = {{{init}}};"


class _Bodies(dict):
    """the functions that can be opened in their callers (everything with a body but a kernel), by the id of any
    object that names them (a declaration in another module too; a renamed call's intrinsic)"""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.src = {}
        for m_obj_id, key in mod.keyof.items():
            f = mod.fns.get(key)
            if f is not None and getattr(f, "calling_convention", "") != "nptx_kernel" and \
                    not getattr(getattr(f, "function_type", None), "var_arg", False):
                self.src[m_obj_id] = f
        for alias_id, target in mod.alias_ids.items():
            f = mod.fns.get(target)
            if f is not None:
                self.src[alias_id] = f

    def __contains__(self, k):
        if k in self.src and not dict.__contains__(self, k):
            from .x64opt import convert, simplify
            try:
                b = convert(self.src[k])
                simplify(b)
                self[k] = b
            except Exception:                              # noqa: BLE001 - called then
                self.src.pop(k)
        return dict.__contains__(self, k)


def _const_offset(i):
    """the constant byte offset a gep adds, or None"""
    t = i.source_etype
    off = 0
    first = True
    for x in i.operands[1:]:
        c = getattr(x, "constant", None) if _tn(x) == "Constant" else None
        if not isinstance(c, int):
            return None
        if first:
            off += c * _size(t)
            first = False
            continue
        if _tn(t) in ("LiteralStructType", "IdentifiedStructType"):
            o = 0
            for e_ in t.elements[:c]:
                s_, a = size_align(e_)
                o = (o + a - 1) // a * a + s_
            a = size_align(t.elements[c])[1]
            off += (o + a - 1) // a * a
            t = t.elements[c]
        else:
            t = t.element
            off += c * _size(t)
    return off


def forward_aggregate_slots(g):
    """a slot that holds one aggregate value stored once (a struct passed by value, copied to memory by the C
    front end) and is only read at constant offsets: each read becomes a part of the value, so no frame is left"""
    from .x64opt import Instr, Constant
    from .. import ir as air
    allocas = [i for b in g.blocks for i in b.instructions if i.opname == "alloca" and not i.operands
               and _tn(i.allocated_type) in _AGG and _tn(i.allocated_type) != "VectorType"]
    if not allocas:
        return False
    uses = {}
    for b in g.blocks:
        for i in b.instructions:
            ops = [v for v, _ in i.incomings] if i.opname == "phi" else i.operands
            for k, o in enumerate(ops):
                uses.setdefault(id(o), []).append((i, k))
    changed = False
    for a in allocas:
        ptrs = {id(a): 0}
        work = [a]
        loads, stores, derived, ok = [], [], [], True
        while work and ok:
            p = work.pop()
            for i, k in uses.get(id(p), []):
                if i.opname == "getelementptr" and k == 0:
                    off = _const_offset(i)
                    if off is None:
                        ok = False
                        break
                    ptrs[id(i)] = ptrs[id(p)] + off
                    derived.append(i)
                    work.append(i)
                elif i.opname == "bitcast":
                    ptrs[id(i)] = ptrs[id(p)]
                    derived.append(i)
                    work.append(i)
                elif i.opname == "load" and k == 0:
                    loads.append((i, ptrs[id(p)]))
                elif i.opname == "store" and k == 1 and p is a and i.operands[0].type == a.allocated_type:
                    stores.append(i)
                else:
                    ok = False
                    break
        if not ok or len(stores) != 1:
            continue
        st = stores[0]
        entry = g.blocks[0]
        if st not in entry.instructions or any(li.parent is entry and entry.instructions.index(li) <
                                               entry.instructions.index(st) for li, _ in loads):
            continue
        agg = st.operands[0]
        lv = leaves(agg.type)
        plan = []
        for li, off in loads:
            t = li.type
            if _tn(t) in _AGG:
                ok = False
                break
            sz = _size(t)
            hit = next(((k, path, lt, lo) for k, (path, lt, lo) in enumerate(lv)
                        if lo <= off and off + sz <= lo + _size(lt)), None)
            if hit is None or (_size(hit[2]) != sz and _tn(hit[2]) != "IntType"):
                ok = False
                break
            plan.append((li, off, hit))
        if not ok:
            continue
        for li, off, (k, path, lt, lo) in plan:
            blk = li.parent
            pos = blk.instructions.index(li)
            new = []
            v = Instr("extractvalue", [agg], lt, idx=list(path))
            new.append(v)
            t = li.type
            if _size(lt) != _size(t):
                sh = 8 * (off - lo)
                if sh:
                    v = Instr("lshr", [v, Constant(lt, sh)], lt)
                    new.append(v)
                it = air.IntType(8 * _size(t))
                v = Instr("trunc", [v], it)
                new.append(v)
                lt = it
            if _tn(lt) != _tn(t) or (_tn(t) == "IntType" and lt.width != t.width):
                if _tn(t) == "PointerType":
                    opn = "inttoptr" if _tn(lt) == "IntType" else "bitcast"
                elif _tn(lt) == "PointerType":
                    opn = "ptrtoint" if _tn(t) == "IntType" else "bitcast"
                else:
                    opn = "bitcast"
                v = Instr(opn, [v], t)
                new.append(v)
            for x in new:
                x.parent = blk
            blk.instructions[pos:pos + 1] = new
            for u, kk in uses.get(id(li), []):
                if u.opname == "phi":
                    u.incomings = [(v if x is li else x, bb) for x, bb in u.incomings]
                else:
                    u.operands[kk] = v
        for x in [st] + derived + [a]:
            x.parent.instructions.remove(x) if x in x.parent.instructions else None
        changed = True
    return changed


def optimize_for_card(f, bodies=None):
    from .x64opt import convert, simplify, mem2reg, gvn, inline, split_slots
    g = convert(f)
    g.optional_done = set()
    if bodies is not None:
        rounds = 0
        while rounds < 12 and sum(len(b.instructions) for b in g.blocks) < 60000 and inline(g, bodies, limit=1500):
            rounds += 1
    simplify(g)
    for b in g.blocks:
        for i in b.instructions:
            i.parent = b
    if forward_aggregate_slots(g):
        simplify(g)
    split_slots(g)                                        # (a union's or a struct's slot: its parts, then
    mem2reg(g)                                            # registers)
    simplify(g)
    gvn(g)
    simplify(g)
    for b in g.blocks:
        for i in b.instructions:
            i.parent = b
    g.function_type = f.function_type
    return g


def compile_modules(modules, target="sm_75", version=None, entries=None, calls=None):
    """NPTX text for the kernels (nptx_kernel functions, or those named in entries) and what they call; calls:
    {name called: name of the function that answers} (llvm.exp.f64 -> apsi_gpu_exp)"""
    mod = _Module(modules, target, calls or {})
    kernels = [k for k, f in mod.fns.items()
               if (entries is None and getattr(f, "calling_convention", "") == "nptx_kernel")
               or (entries is not None and (k if isinstance(k, str) else k[1]) in entries)]
    for k in kernels:
        mod.fns[k].calling_convention = "nptx_kernel"
    done, order, bodies = set(), list(kernels), {}
    inl = _Bodies(mod)
    while order:
        k = order.pop(0)
        if k in done:
            continue
        done.add(k)
        f = mod.fns[k]
        mod.fn_index += 1
        fn = _Fn(mod, f, optimize_for_card(f, inl))
        before = set(mod.used)
        bodies[k] = (fn, fn.build())
        for kind, key in mod.used - before:
            if kind == "f" and key not in done:
                order.append(key)
    ver = version or ("7.0" if mod.sm >= 80 else "6.5" if mod.sm >= 75 else "6.0")
    out = ["//", "// Generated by ANX NPTX (Apsi)", "//", "", f".version {ver}", f".target {target}",
           ".address_size 64", ""]
    for kind, key in sorted(mod.used, key=str):
        if kind == "g":
            out.append(_global_decl(mod, key, mod.globals.get(key) or _find_global(mod, key)))
    out.append("")
    for k, (fn, _text) in bodies.items():
        if k not in kernels:
            out.append(fn.proto())
    out.append("")
    for k in kernels:
        pass
    for k, (fn, text) in bodies.items():
        out.append(text)
    return "\n".join(out) + "\n"


def _find_global(mod, key):
    raise Unsupported(f"the global {key} is not defined")
