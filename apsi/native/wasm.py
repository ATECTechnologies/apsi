"""ANX wasm: Apsi's own WebAssembly back end. IR modules (apsi/ir: the native compiler's, and ANX C's for C files
such as Apsi's mathematics library) in, one WebAssembly module (the binary format) out. No LLVM, no wasm-ld.

    data = compile_modules([m1, m2], exports={"f": "apsi_direct_..."}, extra_exports=["last_error"])

The functions go through ANX's own optimiser (apsi/native/x64opt.py: inlining off, mem2reg, folding, value
numbering), then:
  * control flow: structured along the dominator tree (loops at their headers, a block before each place two
    paths meet), as "Beyond Relooper" (Ramsey, 2022) describes; an irreducible graph is refused
  * values: one local per SSA value; an Int of 8 or 16 bits lives in an i32 kept zero-extended; a pointer is an
    i64 holding an address in the 32-bit linear memory, so structs have x86-64's layout (what the front ends
    assume)
  * a phi: set on each edge into its block (all incoming values on the stack first: a parallel copy)
  * memory: the globals from 1 KB, then a shadow stack of 1 MB for allocas (global 0, growing down), then the
    heap (wasm_malloc.c, grown by memory.grow); a function's address: its index in the table
"""
import struct

from .x64 import size_align, Unsupported, _data_of

STACK_SIZE = 1 << 20
DATA_BASE = 1 << 10


# ------------------------------------------------------------------------------------------------- encoding
def uleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and not b & 0x40) or (n == -1 and b & 0x40):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def vec(items):
    return uleb(len(items)) + b"".join(items)


def name_(s):
    b = s.encode()
    return uleb(len(b)) + b


I32, I64, F32, F64 = 0x7F, 0x7E, 0x7D, 0x7C


def _tn(t):
    return type(t).__name__


def wtype(t):
    n = _tn(t)
    if n == "IntType":
        if t.width <= 32:
            return I32
        if t.width == 64:
            return I64
        raise Unsupported(f"i{t.width} in WebAssembly")
    if n == "PointerType":
        return I64
    if n == "DoubleType":
        return F64
    if n == "FloatType":
        return F32
    if n == "VoidType":
        return None
    raise Unsupported(f"a value of type {t} in WebAssembly")


_AGG = ("LiteralStructType", "IdentifiedStructType", "ArrayType")


def leaves(t, off=0, path=()):
    """an aggregate's scalars: [(index path, type, byte offset)] in x86-64's layout"""
    n = _tn(t)
    if n in ("LiteralStructType", "IdentifiedStructType"):
        out, o = [], 0
        for k, e in enumerate(t.elements):
            s_, a = size_align(e)
            o = (o + a - 1) // a * a
            out += leaves(e, off + o, path + (k,))
            o += s_
        return out
    if n == "ArrayType":
        s_ = size_align(t.element)[0]
        if t.count > 64:
            raise Unsupported(f"an array value of {t.count} elements in WebAssembly")
        out = []
        for k in range(t.count):
            out += leaves(t.element, off + k * s_, path + (k,))
        return out
    return [(path, t, off)]


def flat(t):
    """the WebAssembly types of a value of type t (several for an aggregate, none for void)"""
    if _tn(t) in _AGG:
        return [wtype(lt) for _p, lt, _o in leaves(t)]
    w = wtype(t)
    return [] if w is None else [w]


def _sub(t, idx):
    for k in idx:
        t = t.elements[k] if _tn(t) != "ArrayType" else t.element
    return t


def _width(t):
    return t.width if _tn(t) == "IntType" else 64


# opcodes
OP = dict(unreachable=0x00, nop=0x01, block=0x02, loop=0x03, if_=0x04, else_=0x05, end=0x0B, br=0x0C, br_if=0x0D,
          return_=0x0F, call=0x10, call_indirect=0x11, drop=0x1A, select=0x1B, local_get=0x20, local_set=0x21,
          local_tee=0x22, global_get=0x23, global_set=0x24, i32_const=0x41, i64_const=0x42, f32_const=0x43,
          f64_const=0x44)
LOAD = {(I32, 8): 0x2D, (I32, 16): 0x2F, (I32, 32): 0x28, (I64, 64): 0x29, (F32, 32): 0x2A, (F64, 64): 0x2B}
STORE = {(I32, 8): 0x3A, (I32, 16): 0x3B, (I32, 32): 0x36, (I64, 64): 0x37, (F32, 32): 0x38, (F64, 64): 0x39}
IBIN = {"add": (0x6A, 0x7C), "sub": (0x6B, 0x7D), "mul": (0x6C, 0x7E), "sdiv": (0x6D, 0x7F), "udiv": (0x6E, 0x80),
        "srem": (0x6F, 0x81), "urem": (0x70, 0x82), "and": (0x71, 0x83), "or": (0x72, 0x84), "xor": (0x73, 0x85),
        "shl": (0x74, 0x86), "ashr": (0x75, 0x87), "lshr": (0x76, 0x88), "rotl": (0x77, 0x89)}
ICMP = {"eq": (0x46, 0x51), "ne": (0x47, 0x52), "slt": (0x48, 0x53), "ult": (0x49, 0x54), "sgt": (0x4A, 0x55),
        "ugt": (0x4B, 0x56), "sle": (0x4C, 0x57), "ule": (0x4D, 0x58), "sge": (0x4E, 0x59), "uge": (0x4F, 0x5A)}
FBIN = {"fadd": (0x92, 0xA0), "fsub": (0x93, 0xA1), "fmul": (0x94, 0xA2), "fdiv": (0x95, 0xA3)}
FCMP = {"eq": (0x5B, 0x61), "ne": (0x5C, 0x62), "lt": (0x5D, 0x63), "gt": (0x5E, 0x64), "le": (0x5F, 0x65),
        "ge": (0x60, 0x66)}
FUN = {"sqrt": (0x91, 0x9F), "fabs": (0x8B, 0x99), "floor": (0x8E, 0x9C), "ceil": (0x8D, 0x9B),
       "trunc": (0x8F, 0x9D), "nearbyint": (0x90, 0x9E), "rint": (0x90, 0x9E), "roundeven": (0x90, 0x9E)}


# ------------------------------------------------------------------------------------------------- one function
class _Fn:
    def __init__(self, mod, f, g):
        self.mod, self.f, self.g = mod, f, g
        self.code = bytearray()
        self.locals = []                                  # wasm types of the locals after the params
        self.idx = {}                                     # id(value) -> local index
        self.nparams = 0

    # -- locals
    def new_local(self, wt):
        k = self.nparams + len(self.locals)
        self.locals.append(wt)
        return k

    def local_of(self, v):
        return self.idx[id(v)]

    def e(self, *bs):
        self.code.extend(bs)

    def op(self, name):
        self.code.append(OP[name])

    def lget(self, k):
        self.e(OP["local_get"]); self.code += uleb(k)

    def lset(self, k):
        self.e(OP["local_set"]); self.code += uleb(k)

    # -- values
    def const(self, t, c):
        wt = wtype(t)
        if c is None or _tn(c) == "_Undefined" or (hasattr(c, "__class__") and type(c).__name__ == "Undef"):
            c = 0
        if isinstance(c, bool):
            c = int(c)
        if wt == I32:
            v = int(c) & ((1 << _width(t)) - 1) if _tn(t) == "IntType" else int(c)
            v = v - (1 << 32) if v >= 1 << 31 else v
            self.e(OP["i32_const"]); self.code += sleb(v)
        elif wt == I64:
            v = int(c) & ((1 << 64) - 1)
            v = v - (1 << 64) if v >= 1 << 63 else v
            self.i64c(v)
        elif wt == F32:
            self.e(OP["f32_const"]); self.code += struct.pack("<f", float(c))
        else:
            self.e(OP["f64_const"]); self.code += struct.pack("<d", float(c))

    def get(self, v):
        n = _tn(v)
        if n == "Constant":
            c = v.constant
            if _tn(v.type) in _AGG:
                for path, lt, _o in leaves(v.type):
                    x = c
                    for k in path:
                        if isinstance(x, (list, tuple)):
                            x = x[k]
                            x = getattr(x, "constant", x)
                        else:
                            x = 0
                    self.const(lt, 0 if x is None or not isinstance(x, (int, float)) else x)
                return
            if _tn(c) in ("Undef", "_Undefined") or str(c) == "undef":
                c = 0
            return self.const(v.type, c)
        if n == "GlobalVariable":
            self.i64c(self.mod.addr_of(v))
            return
        if n == "Function":
            self.i64c(self.mod.table_index(self.mod.key(v)))
            return
        k = self.local_of(v)
        if isinstance(k, list):
            for x in k:
                self.lget(x)
        else:
            self.lget(k)

    def put(self, v):                                     # the value(s) on the stack into v's local(s)
        k = self.local_of(v)
        if isinstance(k, list):
            for x in reversed(k):
                self.lset(x)
        else:
            self.lset(k)

    def sx32(self, w):                                    # the i32 on the stack: its low w bits sign-extended
        if w < 32:
            self.const_i32(32 - w); self.e(0x74)
            self.const_i32(32 - w); self.e(0x75)

    def mask(self, w):                                    # ... zero-extended (the canonical form)
        if w < 32:
            self.const_i32((1 << w) - 1); self.e(0x71)

    def i64c(self, v):
        v &= (1 << 64) - 1
        self.e(OP["i64_const"]); self.code += sleb(v - (1 << 64) if v >> 63 else v)

    def const_i32(self, v):
        self.e(OP["i32_const"]); self.code += sleb(v)

    def getx(self, v, signed):                            # an Int operand, extended as the operation needs
        self.get(v)
        w = _width(v.type)
        if signed and _tn(v.type) == "IntType" and w < 32:
            self.sx32(w)

    def addr(self, p):                                    # a pointer as the i32 address load and store take
        self.get(p)
        self.e(0xA7)                                      # i32.wrap_i64

    # -- the control flow
    def structure(self):
        g = self.g
        blocks = g.blocks
        from .x64opt import succs
        self.succ = {id(b): succs(b) for b in blocks}
        order, seen = [], set()

        def dfs(b):                                       # postorder (iterative)
            stack = [(b, iter(self.succ[id(b)]))]
            seen.add(id(b))
            while stack:
                x, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    order.append(x)
                    stack.pop()
                elif id(nxt) not in seen:
                    seen.add(id(nxt))
                    stack.append((nxt, iter(self.succ[id(nxt)])))
        dfs(blocks[0])
        rpo = order[::-1]
        self.rpo = {id(b): k for k, b in enumerate(rpo)}
        preds = {id(b): [] for b in rpo}
        for b in rpo:
            for s_ in self.succ[id(b)]:
                if id(s_) in preds:
                    preds[id(s_)].append(b)
        self.preds = preds
        idom = {id(rpo[0]): rpo[0]}                       # Cooper, Harvey, Kennedy

        def inter(a, b):
            while a is not b:
                while self.rpo[id(a)] > self.rpo[id(b)]:
                    a = idom[id(a)]
                while self.rpo[id(b)] > self.rpo[id(a)]:
                    b = idom[id(b)]
            return a
        changed = True
        while changed:
            changed = False
            for b in rpo[1:]:
                ps = [p for p in preds[id(b)] if id(p) in idom]
                if not ps:
                    continue
                d = ps[0]
                for p in ps[1:]:
                    d = inter(p, d)
                if idom.get(id(b)) is not d:
                    idom[id(b)] = d
                    changed = True
        self.idom = idom

        def dominates(a, b):
            while True:
                if a is b:
                    return True
                if b is rpo[0]:
                    return False
                b = idom[id(b)]
        self.loop_header = set()
        for b in rpo:
            for s_ in self.succ[id(b)]:
                if self.rpo[id(s_)] <= self.rpo[id(b)]:
                    if not dominates(s_, b):
                        raise Unsupported("an irreducible loop (WebAssembly needs structured control flow)")
                    self.loop_header.add(id(s_))
        self.merge = {id(b) for b in rpo
                      if sum(1 for p in preds[id(b)] if self.rpo[id(p)] < self.rpo[id(b)]) >= 2}
        self.children = {id(b): [] for b in rpo}
        for b in rpo[1:]:
            self.children[id(idom[id(b)])].append(b)
        return rpo[0]

    def do_tree(self, x, ctx):
        ys = sorted((c for c in self.children[id(x)] if id(c) in self.merge), key=lambda c: -self.rpo[id(c)])
        if id(x) in self.loop_header:
            self.e(OP["loop"], 0x40)
            self.node_within(x, ys, ctx + [("loop", x)])
            self.op("end")
        else:
            self.node_within(x, ys, ctx)

    def node_within(self, x, ys, ctx):
        if ys:
            y0, rest = ys[0], ys[1:]
            self.e(OP["block"], 0x40)
            self.node_within(x, rest, ctx + [("block", y0)])
            self.op("end")
            self.do_tree(y0, ctx)
            return
        ins = x.instructions
        for i in ins[:-1]:
            self.instr(i)
        t = ins[-1]
        op = t.opname
        if op == "br":
            if len(t.operands) == 1:
                self.branch(x, t.operands[0], ctx)
            else:
                c, a, b = t.operands
                self.get(c)
                self.e(OP["if_"], 0x40)
                self.branch(x, a, ctx + [("if", None)])
                self.op("else_")
                self.branch(x, b, ctx + [("if", None)])
                self.op("end")
        elif op in ("ret", "ret void"):
            if t.operands:
                self.get(t.operands[0])
            self.epilogue()
            self.op("return_")
        elif op == "unreachable":
            self.op("unreachable")
        else:
            self.instr(t)
            self.op("unreachable")

    def branch(self, src, dst, ctx):
        phis = [i for i in dst.instructions if i.opname == "phi"]
        if phis:                                          # the phis' values on this edge, set together
            vals = []
            for p in phis:
                v = next((v for v, b in p.incomings if b is src), None)
                if v is None:
                    raise Unsupported("a phi without this edge")
                vals.append((p, v))
            for p, v in vals:
                self.get(v)
            for p, v in reversed(vals):
                self.put(p)
        back = self.rpo[id(dst)] <= self.rpo[id(src)]
        if back or id(dst) in self.merge:
            kind = "loop" if back else "block"
            for depth, (k, b) in enumerate(reversed(ctx)):
                if k == kind and b is dst:
                    self.op("br"); self.code += uleb(depth)
                    return
            raise Unsupported("a branch with no enclosing target")
        self.do_tree(dst, ctx)

    # -- the frame
    def prologue(self):
        self.frame = 0
        self.slots = {}
        for b in self.g.blocks:
            for i in b.instructions:
                if i.opname == "alloca":
                    s, a = size_align(i.allocated_type)
                    n = 1
                    if i.operands:
                        c = getattr(i.operands[0], "constant", None)
                        if not isinstance(c, int):
                            raise Unsupported("an alloca of a varying size")
                        n = c
                    a = max(a, getattr(i, "align", 0) or 1)
                    self.frame = (self.frame + a - 1) // a * a
                    self.slots[id(i)] = self.frame
                    self.frame += s * n
        self.frame = (self.frame + 15) // 16 * 16
        if self.frame:
            self.fp = self.new_local(I32)
            self.e(OP["global_get"], 0)
            self.const_i32(self.frame); self.e(0x6B)
            self.e(OP["local_tee"]); self.code += uleb(self.fp)
            self.e(OP["global_set"], 0)

    def epilogue(self):
        if self.frame:
            self.lget(self.fp)
            self.const_i32(self.frame); self.e(0x6A)
            self.e(OP["global_set"], 0)

    # -- instructions
    def instr(self, i):
        op = i.opname
        t = i.type
        if op == "phi":
            return
        if op == "alloca":
            self.lget(self.fp); self.e(0xAD)              # i64.extend_i32_u
            self.i64c(self.slots[id(i)]); self.e(0x7C)
            return self.lset(self.local_of(i))
        if op in IBIN:
            a, b = i.operands
            wt = wtype(t)
            w = _width(t)
            signed = op in ("sdiv", "srem", "ashr")
            self.getx(a, signed); self.getx(b, signed and op != "ashr")
            self.e(IBIN[op][0 if wt == I32 else 1])
            if wt == I32 and w < 32 and op not in ("and", "or", "lshr", "udiv", "urem"):
                self.mask(w)
            return self.lset(self.local_of(i))
        if op in FBIN:
            a, b = i.operands
            self.get(a); self.get(b)
            self.e(FBIN[op][0 if wtype(t) == F32 else 1])
            return self.lset(self.local_of(i))
        if op == "fneg":
            self.get(i.operands[0]); self.e(0x8C if wtype(t) == F32 else 0x9A)
            return self.lset(self.local_of(i))
        if op == "frem":
            a, b = i.operands
            self.get(a); self.get(b)
            self.call_named("fmod" if wtype(t) == F64 else "fmodf")
            return self.lset(self.local_of(i))
        if op == "icmp":
            a, b = i.operands
            p = i.op
            wt = wtype(a.type)
            signed = p in ("slt", "sgt", "sle", "sge")
            self.getx(a, signed); self.getx(b, signed)
            self.e(ICMP[p][0 if wt == I32 else 1])
            return self.lset(self.local_of(i))
        if op == "fcmp":
            return self.fcmp(i)
        if op == "select":
            c, a, b = i.operands
            if _tn(t) in _AGG:
                self.get(c); self.e(OP["if_"], 0x40)
                self.get(a); self.put(i)
                self.op("else_")
                self.get(b); self.put(i)
                return self.op("end")
            self.get(a); self.get(b); self.get(c)
            self.op("select")
            return self.lset(self.local_of(i))
        if op in ("freeze",):
            self.get(i.operands[0])
            return self.put(i)
        if op in ("trunc", "zext", "sext", "fptrunc", "fpext", "sitofp", "uitofp", "fptosi", "fptoui", "bitcast",
                  "ptrtoint", "inttoptr"):
            return self.cast(i)
        if op in ("load", "load atomic"):
            return self.load(i)
        if op in ("store", "store atomic"):
            return self.store(i)
        if op == "getelementptr":
            return self.gep(i)
        if op == "call":
            return self.call(i)
        if op in ("extractvalue", "insertvalue"):
            agg = i.operands[0]
            lv = leaves(agg.type)
            idx = tuple(i.idx)
            sel = [k for k, (path, _t, _o) in enumerate(lv) if path[:len(idx)] == idx]
            if op == "extractvalue":
                self.get(agg)                             # (all of it, then the wanted part kept)
                tmp = [self.new_local(wtype(lt)) for _p, lt, _o in lv]
                for x in reversed(tmp):
                    self.lset(x)
                for k in sel:
                    self.lget(tmp[k])
                return self.put(i)
            v = i.operands[1]
            self.get(agg)
            tmp = [self.new_local(wtype(lt)) for _p, lt, _o in lv]
            for x in reversed(tmp):
                self.lset(x)
            self.get(v)
            for k in reversed(sel):
                self.lset(tmp[k])
            for x in tmp:
                self.lget(x)
            return self.put(i)
        if op == "atomicrmw":
            return self.atomicrmw(i)
        if op == "cmpxchg":
            raise Unsupported("cmpxchg in WebAssembly")
        if op == "fence":
            return
        raise Unsupported(f"{op} in WebAssembly")

    def fcmp(self, i):
        a, b = i.operands
        p = i.op
        k = 0 if wtype(a.type) == F32 else 1

        def cmp(x):
            self.get(a); self.get(b); self.e(FCMP[x][k])
        if p in ("oeq", "ogt", "oge", "olt", "ole"):
            cmp(p[1:])
        elif p == "une":
            cmp("ne")
        elif p in ("ugt", "uge", "ult", "ule"):          # not the ordered opposite
            cmp({"ugt": "le", "uge": "lt", "ult": "ge", "ule": "gt"}[p]); self.e(0x45)
        elif p in ("one", "ueq"):
            cmp("lt"); cmp("gt"); self.e(0x72)
            if p == "ueq":
                self.e(0x45)
        elif p in ("ord", "uno"):
            self.get(a); self.get(a); self.e(FCMP["eq"][k])
            self.get(b); self.get(b); self.e(FCMP["eq"][k])
            self.e(0x71)
            if p == "uno":
                self.e(0x45)
        elif p == "true":
            self.const_i32(1)
        elif p == "false":
            self.const_i32(0)
        else:
            raise Unsupported(f"fcmp {p}")
        self.lset(self.local_of(i))

    def cast(self, i):
        op = i.opname
        v = i.operands[0]
        st, dt = wtype(v.type), wtype(i.type)
        sw, dw = _width(v.type), _width(i.type)
        if op == "trunc":
            self.get(v)
            if st == I64:
                self.e(0xA7)
            self.mask(dw) if dw < 32 else None
        elif op == "zext":
            self.get(v)
            if dt == I64 and st == I32:
                self.e(0xAD)
        elif op == "sext":
            self.get(v)
            if st == I32:
                self.sx32(sw)
                if dt == I64:
                    self.e(0xAC)
                elif dw < 32:
                    self.mask(dw)
        elif op == "fptrunc":
            self.get(v); self.e(0xB6)
        elif op == "fpext":
            self.get(v); self.e(0xBB)
        elif op in ("sitofp", "uitofp"):
            self.getx(v, op == "sitofp")
            table = {(I32, F32): (0xB2, 0xB3), (I64, F32): (0xB4, 0xB5), (I32, F64): (0xB7, 0xB8),
                     (I64, F64): (0xB9, 0xBA)}
            self.e(table[(st, dt)][0 if op == "sitofp" else 1])
        elif op in ("fptosi", "fptoui"):
            self.get(v)
            sub = {(F32, I32): 0, (F64, I32): 2, (F32, I64): 4, (F64, I64): 6}[(st, dt)] + (op == "fptoui")
            self.e(0xFC); self.code += uleb(sub)              # i.trunc_sat_f*_*
            if dt == I32 and dw < 32:
                self.mask(dw)
        elif op == "bitcast":
            self.get(v)
            if st != dt:
                self.e({(I64, F64): 0xBF, (F64, I64): 0xBD, (I32, F32): 0xBE, (F32, I32): 0xBC}[(st, dt)])
        elif op == "ptrtoint":
            self.get(v)
            if dt == I32:
                self.e(0xA7)
                self.mask(dw) if dw < 32 else None
        elif op == "inttoptr":
            self.get(v)
            if st == I32:
                self.e(0xAD)
        self.lset(self.local_of(i))

    def _memop(self, t):
        n = _tn(t)
        if n == "IntType":
            w = t.width
            return (I32, 8) if w <= 8 else (I32, 16) if w <= 16 else (I32, 32) if w <= 32 else (I64, 64)
        if n == "PointerType":
            return (I64, 64)
        if n == "DoubleType":
            return (F64, 64)
        if n == "FloatType":
            return (F32, 32)
        raise Unsupported(f"a load or store of {t} in WebAssembly")

    def load(self, i):
        if _tn(i.type) in _AGG:
            for _p, lt, off in leaves(i.type):
                self.addr(i.operands[0])
                self.e(LOAD[self._memop(lt)]); self.code += uleb(0) + uleb(off)
                if _tn(lt) == "IntType" and lt.width < 8:
                    self.mask(lt.width)
            return self.put(i)
        self.addr(i.operands[0])
        k = self._memop(i.type)
        self.e(LOAD[k]); self.code += uleb(0) + uleb(0)           # (align hint 1, offset 0)
        if _tn(i.type) == "IntType" and i.type.width < 8:
            self.mask(i.type.width)
        self.lset(self.local_of(i))

    def store(self, i):
        v, p = i.operands[0], i.operands[1]
        if _tn(v.type) in _AGG:
            lv = leaves(v.type)
            self.get(v)
            tmp = [self.new_local(wtype(lt)) for _p, lt, _o in lv]
            for x in reversed(tmp):
                self.lset(x)
            for (_p, lt, off), x in zip(lv, tmp):
                self.addr(p)
                self.lget(x)
                self.e(STORE[self._memop(lt)]); self.code += uleb(0) + uleb(off)
            return
        self.addr(p)
        self.get(v)
        self.e(STORE[self._memop(v.type)]); self.code += uleb(0) + uleb(0)

    def gep(self, i):
        base, idx = i.operands[0], i.operands[1:]
        t = i.source_etype
        self.get(base)
        first = True
        for x in idx:
            if first:
                step = size_align(t)[0]
                first = False
                self._add_index(x, step)
                continue
            n = _tn(t)
            if n in ("LiteralStructType", "IdentifiedStructType"):
                k = int(x.constant)
                off = 0
                for e_ in t.elements[:k]:
                    s, a = size_align(e_)
                    off = (off + a - 1) // a * a + s
                a = size_align(t.elements[k])[1]
                off = (off + a - 1) // a * a
                if off:
                    self.i64c(off); self.e(0x7C)
                t = t.elements[k]
            else:
                t = t.element
                self._add_index(x, size_align(t)[0])
        self.lset(self.local_of(i))

    def _add_index(self, x, step):
        c = getattr(x, "constant", None) if _tn(x) == "Constant" else None
        if isinstance(c, int):
            if c * step:
                self.i64c(c * step); self.e(0x7C)
            return
        self.get(x)
        if wtype(x.type) == I32:
            self.sx32(_width(x.type)); self.e(0xAC)
        if step != 1:
            self.i64c(step); self.e(0x7E)
        self.e(0x7C)

    def atomicrmw(self, i):                           # (one thread: the plain operation)
        p, v = i.operands
        old = self.local_of(i)
        self.addr(p)
        self.e(LOAD[self._memop(v.type)]); self.code += uleb(0) + uleb(0)
        self.lset(old)
        self.addr(p)
        wt = wtype(v.type)
        o = i.operation
        if o == "xchg":
            self.get(v)
        else:
            self.lget(old); self.get(v)
            self.e(IBIN[{"add": "add", "sub": "sub", "and": "and", "or": "or", "xor": "xor"}[o]][0 if wt == I32 else 1])
        self.e(STORE[self._memop(v.type)]); self.code += uleb(0) + uleb(0)

    def call_named(self, name):
        self.op("call"); self.code += uleb(self.mod.func_index(name))

    def call(self, i):
        f = i.callee
        name = getattr(f, "name", "") if _tn(f) in ("Function",) else None
        args = list(i.args) if not getattr(i, "indirect", False) else i.operands[:-1]
        if name and name.startswith("llvm."):
            return self.intrinsic(i, name, args)
        if name in ("__wasm_memory_grow", "__wasm_memory_size", "__wasm_heap_base"):
            if name == "__wasm_memory_grow":
                self.get(args[0]); self.e(0xA7, 0x40, 0x00, 0xAC)      # memory.grow, i64.extend_i32_s
            elif name == "__wasm_memory_size":
                self.e(0x3F, 0x00, 0xAD)
            else:
                self.i64c(self.mod.end)
            return self.lset(self.local_of(i))
        for a in args:
            self.get(a)
        if name:
            self.call_named(self.mod.key(f))
        else:                                             # through a pointer: the table
            self.get(i.callee); self.e(0xA7)
            self.e(OP["call_indirect"])
            self.code += uleb(self.mod.type_index_of(i)) + uleb(0)
        if flat(i.type):
            self.put(i)

    def intrinsic(self, i, name, args):
        base = name.split(".")[1]
        rt = i.type
        if base in ("lifetime", "assume", "dbg", "experimental", "prefetch") or name.startswith("llvm.anx.pause"):
            return
        if base in ("sadd", "ssub", "smul", "uadd", "usub", "umul") and "with" in name:
            return self.overflow(i, base, args)
        k = 0 if wtype(rt) == F32 else 1
        if base in FUN:
            self.get(args[0]); self.e(FUN[base][k])
            return self.lset(self.local_of(i))
        if base == "copysign":
            self.get(args[0]); self.get(args[1]); self.e(0x98 if k == 0 else 0xA6)
            return self.lset(self.local_of(i))
        if base in ("minimum", "maximum"):
            self.get(args[0]); self.get(args[1])
            self.e({("minimum", 0): 0x96, ("maximum", 0): 0x97, ("minimum", 1): 0xA4, ("maximum", 1): 0xA5}[(base, k)])
            return self.lset(self.local_of(i))
        if base in ("minnum", "maxnum"):                  # NaN loses: the other operand
            a, b = args
            r = self.local_of(i)
            self.get(a); self.get(b)
            self.e({("minnum", 0): 0x96, ("maxnum", 0): 0x97, ("minnum", 1): 0xA4, ("maxnum", 1): 0xA5}[(base, k)])
            self.lset(r)
            self.get(b); self.lget(r); self.get(a); self.get(a); self.e(FCMP["ne"][k]); self.op("select")   # a NaN: b
            self.lset(r)
            self.get(a); self.lget(r); self.get(b); self.get(b); self.e(FCMP["ne"][k]); self.op("select")   # b NaN: a
            return self.lset(r)
        if base in ("memcpy", "memmove"):
            d, s_, n = args[:3]
            self.addr(d); self.addr(s_); self.get(n)
            if wtype(n.type) == I64:
                self.e(0xA7)
            self.e(0xFC); self.code += uleb(10) + b"\x00\x00"      # memory.copy
            return
        if base == "memset":
            d, v, n = args[:3]
            self.addr(d); self.get(v); self.get(n)
            if wtype(n.type) == I64:
                self.e(0xA7)
            self.e(0xFC); self.code += uleb(11) + b"\x00"          # memory.fill
            return
        if base in ("ctpop", "ctlz", "cttz"):
            self.get(args[0])
            wt = wtype(rt)
            self.e({("ctpop", I32): 0x69, ("ctlz", I32): 0x67, ("cttz", I32): 0x68, ("ctpop", I64): 0x7B,
                    ("ctlz", I64): 0x79, ("cttz", I64): 0x7A}[(base, wt)])
            return self.lset(self.local_of(i))
        cfun = _CFUN
        if base in cfun and k == 1:
            for a in args:
                self.get(a)
            self.call_named(cfun[base])
            return self.lset(self.local_of(i))
        raise Unsupported(f"intrinsic {name} in WebAssembly")

    def overflow(self, i, base, args):
        a, b = args
        t = a.type
        wt = wtype(t)
        k = 0 if wt == I32 else 1
        vl, fl = self.local_of(i)
        w = _width(t)
        if wt == I32 and w < 32:
            raise Unsupported(f"{base} with overflow on i{w}")
        self.get(a); self.get(b); self.e(IBIN[base[1:]][k]); self.lset(vl)
        if base == "sadd":                                # ((a ^ r) & (b ^ r)) < 0
            self.get(a); self.lget(vl); self.e(IBIN["xor"][k]); self.get(b); self.lget(vl); self.e(IBIN["xor"][k])
            self.e(IBIN["and"][k]); self.const0(wt); self.e(ICMP["slt"][k])
        elif base == "ssub":                              # ((a ^ b) & (a ^ r)) < 0
            self.get(a); self.get(b); self.e(IBIN["xor"][k]); self.get(a); self.lget(vl); self.e(IBIN["xor"][k])
            self.e(IBIN["and"][k]); self.const0(wt); self.e(ICMP["slt"][k])
        elif base == "uadd":                              # r < a
            self.lget(vl); self.get(a); self.e(ICMP["ult"][k])
        elif base == "usub":                              # a < b
            self.get(a); self.get(b); self.e(ICMP["ult"][k])
        elif base in ("smul", "umul"):                    # a != 0 and r / a != b (signed: -1 * MIN apart)
            div = "sdiv" if base == "smul" else "udiv"
            self.get(a); self.const0(wt); self.e(ICMP["eq"][k])
            self.e(OP["if_"], I32)
            self.const_i32(0)
            self.op("else_")
            if base == "smul":
                self.get(a); self.constm1(wt); self.e(ICMP["eq"][k])
                self.e(OP["if_"], I32)
                self.get(b); self.constmin(wt); self.e(ICMP["eq"][k])
                self.op("else_")
            self.lget(vl); self.get(a); self.e(IBIN[div][k]); self.get(b); self.e(ICMP["ne"][k])
            if base == "smul":
                self.op("end")
            self.op("end")
        self.lset(fl)

    def const0(self, wt):
        self.e(OP["i32_const"] if wt == I32 else OP["i64_const"], 0)

    def constm1(self, wt):
        self.e(OP["i32_const"] if wt == I32 else OP["i64_const"]); self.code += sleb(-1)

    def constmin(self, wt):
        self.e(OP["i32_const"] if wt == I32 else OP["i64_const"]); self.code += sleb(-(1 << 31) if wt == I32 else -(1 << 63))

    # -- the whole function
    def build(self):
        g = self.g
        k = 0
        for a in g.args:
            n = len(flat(a.type))
            self.idx[id(a)] = list(range(k, k + n)) if _tn(a.type) in _AGG else k
            k += n
        self.nparams = k
        for b in g.blocks:
            for i in b.instructions:
                if _tn(i.type) == "VoidType" or i.opname in ("store", "store atomic", "br", "ret", "fence"):
                    continue
                try:
                    ws = flat(i.type)
                except Unsupported as e:
                    raise Unsupported(f"{e} ({i.opname} in {self.f.name})")
                if _tn(i.type) in _AGG:
                    self.idx[id(i)] = [self.new_local(w) for w in ws]
                elif ws:
                    self.idx[id(i)] = self.new_local(ws[0])
        self.prologue()
        entry = self.structure()
        self.do_tree(entry, [])
        self.op("unreachable")                            # (every path returned)
        self.op("end")
        groups = []
        for wt in self.locals:
            if groups and groups[-1][1] == wt:
                groups[-1][0] += 1
            else:
                groups.append([1, wt])
        body = vec([uleb(n) + bytes([wt]) for n, wt in groups]) + bytes(self.code)
        return uleb(len(body)) + body


# ------------------------------------------------------------------------------------------------- the module
def _defined(g):
    return g.initializer is not None or getattr(g, "_anx_data", None) is not None


def _local(g):
    return getattr(g, "linkage", "") in ("internal", "private")


class _Module:
    """the functions and data of several IR modules as one: a name with internal linkage stays its module's own"""

    def __init__(self, modules, renames):
        self.keyof = {}                                   # id(IR object) -> its key: a name, or (module, name)
        self.fns = {}                                     # key -> IR function with a body
        self.globals = {}                                 # key -> GlobalVariable (the defined one, if any)
        for k, m in enumerate(modules):
            ren = renames[k] if renames else {}
            for g in m.globals.values():
                nm = ren.get(g.name, g.name)
                key = (k, nm) if _local(g) else nm
                self.keyof[id(g)] = key
                if _tn(g) == "Function":
                    if g.blocks:
                        if key in self.fns:
                            raise Unsupported(f"{nm} is defined twice")
                        self.fns[key] = g
                elif _tn(g) == "GlobalVariable":
                    old = self.globals.get(key)
                    if old is None or (not _defined(old) and _defined(g)):
                        self.globals[key] = g
        self.order, self.index, self.table = [], {}, []
        self.types, self.type_idx = [], {}

    def key(self, obj):
        return self.keyof.get(id(obj), obj.name)

    def reach(self, roots):
        work, seen = list(roots), set()
        self.why, self.opt = {}, {}
        while work:
            n = work.pop()
            if n in seen:
                continue
            seen.add(n)
            f = self.fns.get(n)
            if f is None:
                chain, x = [], n
                while x in self.why and len(chain) < 8:
                    x = self.why[x]
                    chain.append(x if isinstance(x, str) else x[1])
                raise Unsupported(f"{n if isinstance(n, str) else n[1]}() is not defined in what is compiled "
                                  "to WebAssembly" + (f" (needed by {' <- '.join(chain)})" if chain else ""))
            self.order.append(n)
            from .x64opt import convert, optimize
            g = optimize(convert(f), None, quick=True)
            g.function_type = f.function_type
            self.opt[n] = g
            for b in g.blocks:
                for i in b.instructions:
                    ops = [v for v, _ in i.incomings] if i.opname == "phi" else list(i.operands)
                    callee = getattr(i, "callee", None) if i.opname == "call" else None
                    if callee is not None and callee not in ops:
                        ops.append(callee)
                    for o in ops:
                        if _tn(o) == "Function" and not o.name.startswith(("llvm.", "__wasm_")):
                            work.append(self.key(o))
                            self.why.setdefault(self.key(o), n)
                            if o is not callee:
                                self.table_index(self.key(o))
                    if callee is not None and _tn(callee) == "Function" and callee.name.startswith("llvm."):
                        base = callee.name.split(".")[1]
                        if base in _CFUN:
                            work.append(_CFUN[base])
                    if i.opname == "frem":
                        work.append("fmod" if _tn(i.type) == "DoubleType" else "fmodf")
            for gv in self._globals_used(g):
                for _off, tgt, _add in getattr(gv, "_anx_relocs", []):
                    if _tn(tgt) == "Function":
                        work.append(self.key(tgt))
        self.index = {n: k for k, n in enumerate(self.order)}

    def _globals_used(self, f):
        out = []
        for b in f.blocks:
            for i in b.instructions:
                ops = [v for v, _ in i.incomings] if i.opname == "phi" else i.operands
                for o in ops:
                    if _tn(o) == "GlobalVariable":
                        out.append(self.globals.get(self.key(o), o))
        return out

    def func_index(self, key):
        if key not in self.index:
            raise Unsupported(f"{key}() is not compiled into the module")
        return self.index[key]

    def table_index(self, key):
        if key not in self.table:
            self.table.append(key)
        return self.table.index(key)

    def functype(self, params, result):
        k = (tuple(params), result)
        if k not in self.type_idx:
            self.type_idx[k] = len(self.types)
            self.types.append(k)
        return self.type_idx[k]

    def sig(self, f):
        ft = f.function_type
        return self.functype([w for t in ft.args for w in flat(t)], tuple(flat(ft.return_type)))

    def type_index_of(self, call):
        return self.functype([w for a in call.operands[:-1] for w in flat(a.type)], tuple(flat(call.type)))

    def layout(self):
        """every global in the linear memory (all of them: what is not reached costs only its bytes)"""
        self.addr, self.data = {}, []
        pos = DATA_BASE
        for key, g in self.globals.items():
            (_nm, data, align, _w, _l, defined, _rel, _tls), = _data_of([g])
            if not defined:
                data = bytes(size_align(g.value_type)[0])
            al = max(align, 8)
            pos = (pos + al - 1) // al * al
            self.addr[key] = pos
            self.data.append([pos, bytearray(data), getattr(g, "_anx_relocs", [])])
            pos += max(len(data), 1)
        self.stack_top = (pos + 15) // 16 * 16 + STACK_SIZE          # the shadow stack, then the heap
        self.end = self.stack_top

    def fix_data(self):
        for seg in self.data:
            for off, tgt, add in seg[2]:
                k = self.key(tgt)
                if _tn(tgt) == "Function":
                    v = self.table_index(k) if k in self.index else 0
                else:
                    if k not in self.addr:
                        raise Unsupported(f"data points at {tgt.name}, which is not defined")
                    v = self.addr[k] + add
                struct.pack_into("<q", seg[1], off, v)

    def addr_of(self, obj):
        k = self.key(obj)
        if k not in self.addr:
            raise Unsupported(f"{obj.name} is not defined")
        return self.addr[k]


_CFUN = {b: b for b in ("pow", "exp", "log", "log10", "log2", "sin", "cos", "fma", "exp2", "round", "tan", "atan",
                        "atan2", "tanh", "sinh", "cosh", "asin", "acos", "expm1", "log1p", "cbrt", "hypot", "fmod",
                        "erf", "erfc")}


def compile_modules(modules, exports, renames=None):
    """the WebAssembly module (bytes) of the functions reachable from `exports` ({wasm name: IR function name});
    renames: per module, {IR name: name}"""
    mod = _Module(modules, renames)
    mod.reach(list(exports.values()))
    mod.layout()
    bodies, sigs = [], []
    for n in mod.order:
        f = mod.fns[n]
        fn = _Fn(mod, f, mod.opt[n])
        bodies.append(fn.build())
        sigs.append(mod.sig(f))
    mod.fix_data()
    out = bytearray(b"\0asm\x01\0\0\0")

    def section(k, payload):
        out.append(k)
        out.extend(uleb(len(payload)) + payload)
    section(1, vec([b"\x60" + vec([bytes([p]) for p in ps]) + vec([bytes([r]) for r in rs])
                    for ps, rs in mod.types]))
    section(3, vec([uleb(s) for s in sigs]))
    section(4, vec([b"\x70\x00" + uleb(max(len(mod.table), 1))]))                  # funcref table
    pages = max(32, (mod.end + 0xFFFF) // 0x10000 + 16)
    section(5, vec([b"\x00" + uleb(pages)]))
    section(6, vec([bytes([I32, 1]) + bytes([OP["i32_const"]]) + sleb(mod.stack_top) + bytes([OP["end"]])]))
    exps = [name_(w) + b"\x00" + uleb(mod.func_index(n)) for w, n in exports.items()]
    exps.append(name_("memory") + b"\x02" + uleb(0))
    section(7, vec(exps))
    if mod.table:
        section(9, vec([b"\x00" + bytes([OP["i32_const"]]) + sleb(0) + bytes([OP["end"]]) +
                        vec([uleb(mod.func_index(n)) for n in mod.table])]))
    segs = []
    for pos, d, _ in mod.data:                                                    # (the memory starts zeroed)
        d = bytes(d)
        lo, hi = 0, len(d)
        while lo < hi and not d[lo]:
            lo += 1
        while hi > lo and not d[hi - 1]:
            hi -= 1
        if hi > lo:
            segs.append(b"\x00" + bytes([OP["i32_const"]]) + sleb(pos + lo) + bytes([OP["end"]]) + uleb(hi - lo)
                        + d[lo:hi])
    section(12, uleb(len(segs)))                                                  # data count (bulk memory)
    section(10, vec(bodies))
    section(11, vec(segs))
    return bytes(out)
