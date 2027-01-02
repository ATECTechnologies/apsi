"""The optimizer of Apsi's own x86-64 back end (apsi/native/x64.py).

The native compiler writes plain LLVM IR: every variable in a stack slot (alloca, load, store), every check as its
own block, constants left for LLVM to fold. LLVM -O3 cleans that up before it makes machine code; without LLVM,
this file does the same work on a copy of each function:

* mem2reg: variables whose address never escapes become SSA values with phi nodes (dominance frontiers);
* simplification to a fixed point: constant folding, algebraic identities, branches on constants, phis with one
  value, extractvalue of insertvalue, dead instructions, unreachable blocks, blocks merged into their only
  predecessor, empty blocks bypassed;
* global value numbering over the dominator tree (the same pure computation once);
* loop-invariant code motion (pure computations that cannot trap, out of loops into their preheader).

The copy uses the attribute names of llvmlite.ir (opname, operands, type, incomings, ...), so the code generator
reads it the same way. Every pass keeps the program's meaning exactly: nothing here relies on undefined behaviour
or reorders floating-point arithmetic.
"""

import os
import struct

PURE = {"add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "icmp", "fcmp", "fadd", "fsub", "fmul",
        "fdiv", "select", "zext", "sext", "trunc", "bitcast", "ptrtoint", "inttoptr", "sitofp", "fptosi", "uitofp",
        "fptoui", "extractvalue", "insertvalue", "getelementptr", "phi", "freeze", "fneg", "sdiv", "srem", "udiv",
        "urem", "rotl"}
TRAPS = {"sdiv", "srem", "udiv", "urem"}
_MAYBE_DEAD = PURE | {"load", "alloca", "call"}              # (a call only when it is a pure intrinsic)
PURE_CALLS = {"sadd", "ssub", "smul", "uadd", "usub", "umul", "sqrt", "fabs", "floor", "ceil", "trunc", "round",
              "rint", "nearbyint", "minnum", "maxnum", "copysign", "fma", "exp", "log", "sin", "cos", "pow",
              "exp2", "log2", "log10"}



def _fround(t, r):
    """r as a value of t: a float's single precision (overflow: inf), a double's unchanged"""
    if _tn(t) != "FloatType" or r != r:
        return r
    import struct as _st
    try:
        return _st.unpack("<f", _st.pack("<f", r))[0]
    except OverflowError:
        return float("inf") if r > 0 else float("-inf")


def _tn(x):
    n = type(x).__name__
    return "PointerType" if n == "_TypedPointerType" else n


class Undefined:
    def __str__(self):
        return "undef"


UNDEF = Undefined()
Undefined.__name__ = "_Undefined"


class Constant:
    def __init__(self, type, constant):
        self.type = type
        self.constant = constant


class Argument:
    def __init__(self, type, name=""):
        self.type = type
        self.name = name


class Block:
    def __init__(self, name):
        self.name = name
        self.instructions = []


class Instr:
    """an instruction (llvmlite.ir attribute names: opname, operands, type, op, incomings, callee, ...)"""

    def __init__(self, opname, operands, type, **kw):
        self.opname = opname
        self.operands = list(operands)
        self.type = type
        self.parent = None
        self.__dict__.update(kw)

    # the named views of the operands, as llvmlite.ir has them
    @property
    def args(self):
        if getattr(self, "indirect", False):                  # (the called pointer is the last operand)
            return self.operands[:-1]
        return self.operands

    @property
    def target(self):
        return self.operands[-1] if getattr(self, "indirect", False) else self.callee

    @property
    def aggregate(self):
        return self.operands[0]

    @property
    def value(self):
        return self.operands[1]

    @property
    def pointer(self):
        return self.operands[0]

    @property
    def indices(self):
        if self.opname == "getelementptr":
            return self.operands[1:]
        return self.__dict__["idx"]

    @property
    def return_value(self):
        return self.operands[0] if self.operands else None


class Func:
    def __init__(self, name, linkage, args, blocks):
        self.name = name
        self.linkage = linkage
        self.args = args
        self.blocks = blocks


# ------------------------------------------------------------------------------------------------ from llvmlite
def convert(fn):
    """our copy of an llvmlite.ir function"""
    vals = {}
    blocks = []
    for bb in fn.blocks:
        b = Block(bb.name)
        vals[id(bb)] = b
        blocks.append(b)
    args = []
    for a in fn.args:
        na = Argument(a.type, getattr(a, "name", ""))
        vals[id(a)] = na
        args.append(na)

    def val(v):
        if id(v) in vals:
            return vals[id(v)]
        n = _tn(v)
        if n == "Constant":
            c = v.constant
            if _tn(c) == "_Undefined":
                c = UNDEF
            elif isinstance(c, (list, tuple)):
                c = [val(e) if hasattr(e, "type") else e for e in c]
            elif isinstance(c, (int, float)) and not isinstance(c, bool) and _tn(v.type) == "FloatType":
                c = _fround(v.type, float(c))         # (a float constant: its float value, as the IR's text has it)
            k = Constant(v.type, c)
            return k
        if n in ("GlobalVariable", "Function"):
            return v                                   # kept as llvmlite objects
        raise KeyError(f"value {n}")
    pend = []
    for bb in fn.blocks:
        b = vals[id(bb)]
        for ins in bb.instructions:
            op = ins.opname
            if op == "ret void":
                op = "ret"
            kw = {}
            if op in ("icmp", "fcmp"):
                kw["op"] = ins.op
            if op == "getelementptr":
                kw["source_etype"] = ins.source_etype if hasattr(ins, "source_etype") else ins.pointer.type.pointee
            if op == "alloca":
                kw["allocated_type"] = ins.allocated_type
                if getattr(ins, "_anx_frame", False):
                    kw["_anx_frame"] = True
                kw["align"] = getattr(ins, "align", None) or 0       # (C's aligned(16): Windows' jmp_buf)
            if op in ("extractvalue", "insertvalue"):
                kw["idx"] = list(ins.indices)
            if op == "call":
                kw["callee"] = ins.callee
                if getattr(ins, "_anx_sret", False):
                    kw["_anx_sret"] = True                     # (AArch64: the result's address goes in x8)
            if op in ("store atomic", "load atomic", "atomicrmw", "cmpxchg"):
                kw["ordering"] = getattr(ins, "ordering", "seq_cst")
            if op == "atomicrmw":
                kw["operation"] = ins.operation
            if op in ("add", "sub", "mul", "shl") and "nsw" in getattr(ins, "flags", ()):
                kw["nsw"] = True
            ni = Instr(op, [], ins.type, **kw)
            ni.parent = b
            vals[id(ins)] = ni
            b.instructions.append(ni)
            pend.append((ins, ni))
    for ins, ni in pend:
        if ins.opname == "phi":
            ni.incomings = [(val(v), vals[id(blk)]) for v, blk in ins.incomings]
            ni.operands = []
        elif ins.opname == "call":
            ni.operands = [val(a) for a in ins.args]
            if _tn(ins.callee) not in ("Function", "InlineAsm"):   # a call through a pointer: the pointer is a use
                ni.operands.append(val(ins.callee))
                ni.indirect = True
                ni.callee = ni.operands[-1]
        elif ins.opname in ("ret", "ret void"):
            rv = ins.return_value if hasattr(ins, "return_value") else (ins.operands[0] if ins.operands else None)
            ni.operands = [val(rv)] if rv is not None else []
        else:
            ni.operands = [vals[id(o)] if _tn(o) == "Block" else val(o) for o in ins.operands]
    return Func(fn.name, fn.linkage, args, blocks)


# ------------------------------------------------------------------------------------------------- utilities
def succs(b):
    ins = b.instructions
    if not ins:
        return []
    t = ins[-1]
    if t.opname != "br":
        return []
    ops = t.operands
    if len(ops) == 1:
        return [ops[0]]
    if len(ops) == 3:                                         # (cond, then, else)
        return [ops[1], ops[2]]
    return [o for o in ops if isinstance(o, Block)]


def preds_map(f):
    p = {id(b): [] for b in f.blocks}
    for b in f.blocks:
        ins = b.instructions
        if not ins or ins[-1].opname != "br":
            continue
        ops = ins[-1].operands
        if len(ops) == 1:
            p[id(ops[0])].append(b)
        elif len(ops) == 3:
            p[id(ops[1])].append(b)
            if ops[2] is not ops[1]:
                p[id(ops[2])].append(b)
        else:
            for s in succs(b):
                if b not in p[id(s)]:
                    p[id(s)].append(b)
    return p


def operands_of(i):
    return [v for v, _ in i.incomings] if i.opname == "phi" else i.operands


def users_map(f):
    u = {}
    get = u.get
    for b in f.blocks:
        for i in b.instructions:
            ops = [v for v, _ in i.incomings] if i.opname == "phi" else i.operands
            for v in ops:
                k = id(v)
                lst = get(k)
                if lst is None:
                    u[k] = [i]
                else:
                    lst.append(i)
    return u


def replace_all(f, old, new, users=None):
    us = users.get(id(old), []) if users is not None else [i for b in f.blocks for i in b.instructions]
    for i in us:
        if i.opname == "phi":
            i.incomings = [(new if v is old else v, blk) for v, blk in i.incomings]
        else:
            i.operands = [new if v is old else v for v in i.operands]
        if users is not None:
            users.setdefault(id(new), []).append(i)


def is_pure(i):
    if i.opname in PURE:
        return True
    if i.opname == "call":
        n = getattr(i.callee, "name", "")
        p = n.split(".")
        return len(p) > 1 and p[0] == "llvm" and p[1] in PURE_CALLS
    return False


def const_int(v):
    if isinstance(v, Constant) and _tn(v.type) in ("IntType", "PointerType"):
        c = v.constant
        if c is None:
            return 0
        if isinstance(c, bool):
            return int(c)
        if isinstance(c, int):
            w = v.type.width if _tn(v.type) == "IntType" else 64
            return c & ((1 << w) - 1)
    return None


def mk_int(t, c):
    w = t.width
    return Constant(t, c & ((1 << w) - 1))


def sx(c, w):
    return c - (1 << w) if c >> (w - 1) & 1 else c


# ---------------------------------------------------------------------------------------------- dominators
def dominators(f):
    """(idom: {id(block): block or None}, order: reverse postorder blocks) of the blocks reachable from entry;
    kept on f while its blocks and edges stay the same (several passes in a row ask for them)"""
    sig = tuple((b, tuple(succs(b))) for b in f.blocks)
    memo = getattr(f, "_dom_memo", None)
    if memo is not None and memo[0] == sig:
        return dict(memo[1]), list(memo[2])
    idom, rpo = _dominators(f)
    try:
        f._dom_memo = (sig, dict(idom), list(rpo))
    except AttributeError:
        pass
    return idom, rpo


def _dominators(f):
    entry = f.blocks[0]
    seen, post = set(), []
    stack = [(entry, iter(succs(entry)))]
    seen.add(id(entry))
    while stack:
        b, it = stack[-1]
        nxt = next(it, None)
        if nxt is None:
            stack.pop()
            post.append(b)
        elif id(nxt) not in seen:
            seen.add(id(nxt))
            stack.append((nxt, iter(succs(nxt))))
    rpo = list(reversed(post))
    index = {id(b): k for k, b in enumerate(rpo)}
    preds = preds_map(f)
    idom = {id(entry): entry}
    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            ps = [p for p in preds[id(b)] if id(p) in idom]
            if not ps:
                continue
            new = ps[0]
            for p in ps[1:]:
                a, c = p, new
                while a is not c:
                    while index[id(a)] > index[id(c)]:
                        a = idom[id(a)]
                    while index[id(c)] > index[id(a)]:
                        c = idom[id(c)]
                new = a
            if idom.get(id(b)) is not new:
                idom[id(b)] = new
                changed = True
    idom[id(entry)] = None
    return idom, rpo


def dom_frontiers(f, idom, rpo):
    preds = preds_map(f)
    df = {id(b): set() for b in rpo}
    blk = {id(b): b for b in rpo}
    for b in rpo:
        ps = [p for p in preds[id(b)] if id(p) in df]
        if len(ps) >= 2:
            for p in ps:
                r = p
                while r is not idom[id(b)] and r is not None:
                    df[id(r)].add(id(b))
                    r = idom[id(r)]
    return df, blk


# --------------------------------------------------------------------------------------------------- mem2reg
# ------------------------------------------------------------------------------- LLVM vectors as ANX's own
_VSCRATCH = {}


def _vfn(name, nargs):
    """a declaration of one of ANX's vector operations (llvm.anx.*: memory to memory, see x64.vector_mem)"""
    from .. import ir
    f = _VSCRATCH.get(name)
    if f is None:
        m = _VSCRATCH.get("") or ir.Module("anx-vectors")
        _VSCRATCH[""] = m
        ptr = ir.IntType(8).as_pointer()
        args = [ptr] * nargs if not name.startswith("llvm.anx.vsplat.") else [ptr, ir.DoubleType()]
        f = ir.Function(m, ir.FunctionType(ir.VoidType(), args), name=name)
        _VSCRATCH[name] = f
    return f


def vectors_to_memory(f):
    """LLVM vectors of doubles (<N x double>: what the compiler makes of jammed loops) as ANX's vector operations:
    every vector value gets 8N bytes of the frame, and + - * / sqrt, loads, stores, broadcasts and lanes become
    llvm.anx.* operations on that memory (vaddpd ... on ymm registers), lane by lane the same IEEE operations as
    the scalar code. Anything else of a vector type: Unsupported, and the function is made without vectors."""
    from ..ir import types as T

    def vec(t):
        return _tn(t) == "VectorType"
    if not any(vec(i.type) or any(vec(getattr(o, "type", None)) for o in i.operands)
               or (i.opname == "getelementptr" and vec(getattr(i, "source_etype", None)))
               or (i.opname == "alloca" and vec(getattr(i, "allocated_type", None)))
               for b in f.blocks for i in b.instructions):
        return False
    from .x64 import Unsupported
    if os.environ.get("APSI_X64_VECMEM") != "1":
        # (each vector in memory: lanes written one by one and read whole stall the store forwarding, so this
        # is slower than the scalar lanes; kept for the day ANX keeps vectors in ymm registers)
        raise Unsupported("vectors (APSI_X64_VECMEM=1 lowers them to memory)")
    i8p = T.IntType(8).as_pointer()
    dbl = T.DoubleType()
    i64 = T.IntType(64)
    entry = f.blocks[0]
    slots, new_allocas = {}, []

    def size_of(t):
        if not (vec(t) and _tn(t.element) == "DoubleType"):
            raise Unsupported(f"vector {t}")
        return 8 * t.count

    def frame(nbytes):
        at = T.ArrayType(T.IntType(8), nbytes)
        a = Instr("alloca", [], T.PointerType(at), allocated_type=at, align=32)
        a.parent = entry
        new_allocas.append(a)
        return a

    def undef(v):
        return isinstance(v, Constant) and (v.constant is UNDEF or "undef" in str(v.constant) or
                                            "poison" in str(v.constant))

    out = {}                                      # id(block) -> new instruction list
    replaced = {}                                 # id(scalar value) -> value (extractelement)
    for b in f.blocks:
        lst = []

        def emit(i):
            i.parent = b
            lst.append(i)
            return i

        def call(name, args):
            return emit(Instr("call", args, T.VoidType(), callee=_vfn(name, len(args))))

        def loc(v, nbytes):                       # the memory holding vector v
            if id(v) in slots:
                return slots[id(v)]
            if isinstance(v, Constant):
                c = v.constant
                m = frame(nbytes)
                if c is None or undef(v) or str(c) in ("zeroinitializer", "0"):
                    call(f"llvm.anx.vzero.{nbytes}", [m])
                    return m
                vals = c if isinstance(c, (list, tuple)) else None
                if vals is None:
                    raise Unsupported(f"vector constant {c}")
                for k, e in enumerate(vals):
                    g = emit(Instr("getelementptr", [m, Constant(i64, 8 * k)], i8p, source_etype=T.IntType(8)))
                    q = emit(Instr("bitcast", [g], dbl.as_pointer()))
                    x = e if hasattr(e, "type") else Constant(dbl, e)
                    emit(Instr("store", [x, q], T.VoidType()))
                return m
            raise Unsupported("vector value from elsewhere")

        for i in b.instructions:
            op = i.opname
            i.operands = [replaced.get(id(o), o) for o in i.operands]
            if op == "alloca" and vec(getattr(i, "allocated_type", None)):
                n = size_of(i.allocated_type)
                at = T.ArrayType(T.IntType(8), n)
                i.allocated_type, i.type, i.align = at, T.PointerType(at), max(getattr(i, "align", 0) or 0, 32)
                lst.append(i)
                continue
            if op == "getelementptr" and vec(getattr(i, "source_etype", None)):
                i.source_etype = T.ArrayType(dbl, i.source_etype.count)      # (the same size: 8N bytes)
                lst.append(i)
                continue
            if op == "load" and vec(i.type):
                n = size_of(i.type)
                m = slots[id(i)] = frame(n)
                call(f"llvm.anx.vcopy.{n}", [m, i.operands[0]])
                continue
            if op == "store" and vec(i.operands[0].type):
                n = size_of(i.operands[0].type)
                call(f"llvm.anx.vcopy.{n}", [i.operands[1], loc(i.operands[0], n)])
                continue
            if op in ("fadd", "fsub", "fmul", "fdiv") and vec(i.type):
                n = size_of(i.type)
                m = slots[id(i)] = frame(n)
                call(f"llvm.anx.vop.{op[1:]}.f64.{n}", [m, loc(i.operands[0], n), loc(i.operands[1], n)])
                continue
            if op == "fneg" and vec(i.type):
                n = size_of(i.type)
                m = slots[id(i)] = frame(n)
                neg = frame(n)
                call(f"llvm.anx.vsplat.f64.{n}", [neg, Constant(dbl, -1.0)])
                call(f"llvm.anx.vop.mul.f64.{n}", [m, loc(i.operands[0], n), neg])
                continue
            if op == "call" and vec(i.type) and getattr(i.callee, "name", "").startswith("llvm.sqrt.v"):
                n = size_of(i.type)
                m = slots[id(i)] = frame(n)
                call(f"llvm.anx.vsqrt.f64.{n}", [m, loc(i.operands[0], n)])
                continue
            if op == "insertelement":
                n = size_of(i.type)
                v0, x, k = i.operands
                kk = const_int(k)
                if kk is None:
                    raise Unsupported("insertelement at a run-time lane")
                m = slots[id(i)] = frame(n)
                if not undef(v0):
                    call(f"llvm.anx.vcopy.{n}", [m, loc(v0, n)])
                g = emit(Instr("getelementptr", [m, Constant(i64, 8 * kk)], i8p, source_etype=T.IntType(8)))
                q = emit(Instr("bitcast", [g], dbl.as_pointer()))
                emit(Instr("store", [x, q], T.VoidType()))
                continue
            if op == "extractelement":
                v0, k = i.operands
                kk = const_int(k)
                if kk is None:
                    raise Unsupported("extractelement at a run-time lane")
                n = size_of(v0.type)
                g = emit(Instr("getelementptr", [loc(v0, n), Constant(i64, 8 * kk)], i8p, source_etype=T.IntType(8)))
                q = emit(Instr("bitcast", [g], dbl.as_pointer()))
                ld = emit(Instr("load", [q], dbl))
                replaced[id(i)] = ld
                continue
            if op == "shufflevector":
                v1, _v2, mask = i.operands
                ms = mask.constant if isinstance(mask, Constant) else None
                lanes = [const_int(e) if hasattr(e, "type") else e for e in ms] if isinstance(ms, (list, tuple)) \
                    else ([0] * i.type.count if str(ms) in ("zeroinitializer", "0", "None") else None)
                if lanes is None or any(x != 0 for x in lanes):
                    raise Unsupported("shufflevector other than a broadcast")
                n = size_of(i.type)
                m = slots[id(i)] = frame(n)
                n1 = size_of(v1.type)
                g = emit(Instr("bitcast", [loc(v1, n1)], dbl.as_pointer()))
                x = emit(Instr("load", [g], dbl))
                call(f"llvm.anx.vsplat.f64.{n}", [m, x])
                continue
            if op == "phi" and vec(i.type):
                raise Unsupported("a vector phi")
            if vec(i.type) or any(vec(getattr(o, "type", None)) for o in i.operands):
                raise Unsupported(f"vector {op}")
            lst.append(i)
        out[id(b)] = lst
    for b in f.blocks:
        b.instructions = out[id(b)]
        for i in b.instructions:                     # (phis and later blocks: the extracted lanes)
            if i.opname == "phi":
                i.incomings = [(replaced.get(id(v), v), blk) for v, blk in i.incomings]
            else:
                i.operands = [replaced.get(id(o), o) for o in i.operands]
    entry.instructions[:0] = new_allocas
    return True


def _scalar_size(t):
    n = _tn(t)
    if n == "IntType":
        return t.width // 8 if t.width in (8, 16, 32, 64) else None
    if n == "PointerType" or n == "DoubleType":
        return 8
    if n == "FloatType":
        return 4
    return None


def split_slots(f):
    """A local of a few bytes that is only written in whole 8-byte words and read from the start of a word (C's
    small structs passed by value: written from two registers, read as a tag byte, a pointer, a number) becomes
    one 8-byte local per word; a narrower read is the word truncated (little-endian: the low bytes come first).
    mem2reg then keeps the words in registers instead of in the stack frame."""
    from ..ir import types as T
    only = os.environ.get("APSI_X64_SPLIT_ONLY")
    if only is not None and not (f.name.startswith(only) if only else False):
        return False
    users = users_map(f)
    i64 = T.IntType(64)
    changed = False
    entry = f.blocks[0] if f.blocks else None
    before, gone, touched, new_allocas = {}, set(), {}, []
    for b in f.blocks:
        for a in list(b.instructions):
            if a.opname != "alloca" or a.operands:
                continue
            # every pointer made from the alloca, with its byte offset
            offs, work, acc, ok = {id(a): 0}, [a], [], True
            while work and ok:
                p_ = work.pop()
                for u in users.get(id(p_), []):
                    if u.opname == "bitcast" and u.operands[0] is p_:
                        offs[id(u)] = offs[id(p_)]
                        work.append(u)
                    elif u.opname == "getelementptr" and u.operands[0] is p_ and len(u.operands) == 2 and \
                            _tn(getattr(u, "source_etype", None)) == "IntType" and u.source_etype.width == 8 and \
                            const_int(u.operands[1]) is not None:
                        offs[id(u)] = offs[id(p_)] + sx(const_int(u.operands[1]), 64)
                        work.append(u)
                    elif u.opname == "load" and u.operands[0] is p_:
                        acc.append(("load", u, offs[id(p_)], _scalar_size(u.type)))
                    elif u.opname == "store" and u.operands[1] is p_ and u.operands[0] is not p_:
                        acc.append(("store", u, offs[id(p_)], _scalar_size(u.operands[0].type)))
                    else:
                        ok = False
                        break
            if not ok or not acc or not any(k == "store" for k, *_ in acc):
                continue
            if any(sz is None or off % 8 or off < 0 or (k == "store" and sz != 8) or (k == "load" and sz > 8)
                   for k, _, off, sz in acc):
                continue
            def ty(k, i):
                return i.type if k == "load" else i.operands[0].type
            lane_t = {}                                   # a word read and written as one type keeps it
            for k, i, off, _ in acc:
                t = ty(k, i)
                if off not in lane_t:
                    lane_t[off] = t
                elif lane_t[off] is not None and str(lane_t[off]) != str(t):
                    lane_t[off] = None
            if len(lane_t) == 1 and 0 in lane_t and lane_t[0] is not None and \
                    str(lane_t[0]) == str(getattr(a, "allocated_type", None)):
                continue                                  # (one word of the alloca's own type: mem2reg's)
            if os.environ.get("APSI_X64_SPLIT_DEBUG"):
                print("split", f.name, str(getattr(a, "allocated_type", "?")), sorted((k, off, sz, str(ty(k, i))) for k, i, off, sz in acc))
            lanes = {}
            for off in sorted(lane_t):
                lt = lane_t[off] if lane_t[off] is not None else i64
                na = Instr("alloca", [], T.PointerType(lt), allocated_type=lt, align=8)
                na.parent = entry
                new_allocas.append(na)
                lanes[off] = na
            for k, i, off, sz in acc:
                blk = i.parent
                lane = lanes[off]
                if lane_t[off] is not None:               # (the same type throughout: no conversion)
                    i.operands = [i.operands[0], lane] if k == "store" else [lane]
                    continue
                pre = before.setdefault(id(i), [])        # (put in place below, a block at a time)
                touched[id(blk)] = blk
                if k == "store":
                    v = i.operands[0]
                    tn = _tn(v.type)
                    c = Instr("ptrtoint", [v], i64) if tn == "PointerType" else \
                        (Instr("bitcast", [v], i64) if tn == "DoubleType" else None)
                    if c is not None:
                        c.parent = blk
                        pre.append(c)
                        users.setdefault(id(v), []).append(c)   # (v may be a load split later: replaced here too)
                        v = c
                    i.operands = [v, lane]
                else:
                    ld = Instr("load", [lane], i64)
                    ld.parent = blk
                    pre.append(ld)
                    tn = _tn(i.type)
                    if tn == "IntType" and i.type.width == 64:
                        res = ld
                    elif tn == "IntType":
                        res = Instr("trunc", [ld], i.type)
                    elif tn == "PointerType":
                        res = Instr("inttoptr", [ld], i.type)
                    elif tn == "DoubleType":
                        res = Instr("bitcast", [ld], i.type)
                    else:                                  # float: the low four bytes
                        t32 = Instr("trunc", [ld], T.IntType(32))
                        t32.parent = blk
                        pre.append(t32)
                        res = Instr("bitcast", [t32], i.type)
                    if res is not ld:
                        res.parent = blk
                        pre.append(res)
                    replace_all(f, i, res, users)
                    gone.add(id(i))
            changed = True        # (the use map stays valid for the other locals: only this one's loads
                                  # and stores changed, and no pointer into another local passes through them)
    for blk in touched.values():
        out = []
        for i in blk.instructions:
            out.extend(before.get(id(i), ()))
            if id(i) not in gone:
                out.append(i)
        blk.instructions = out
    if new_allocas:
        entry.instructions[:0] = new_allocas
    return changed


def mem2reg(f):
    idom, rpo = dominators(f)
    reach = {id(b) for b in rpo}
    users = users_map(f)
    allocas = []
    for b in f.blocks:
        for i in b.instructions:
            if i.opname != "alloca" or i.operands:
                continue
            ok = True
            at = str(i.allocated_type)                # (a load or store of another type reads or writes its
            for u in users.get(id(i), []):            # bytes: the memory stays)
                if u.opname == "load" and u.operands[0] is i and u.type is not None and str(u.type) == at:
                    continue
                if u.opname == "store" and u.operands[1] is i and u.operands[0] is not i and \
                        str(u.operands[0].type) == at:
                    continue
                ok = False
                break
            if ok:
                allocas.append(i)
    if not allocas:
        return False
    aset = {id(a): a for a in allocas}
    df, blk = dom_frontiers(f, idom, rpo)
    phis = {}                                         # id(phi) -> alloca
    for a in allocas:
        defs = {id(u.parent) for u in users.get(id(a), []) if u.opname == "store" and id(u.parent) in reach}
        work = list(defs)
        has = set()
        while work:
            x = work.pop()
            for y in df.get(x, ()):
                if y not in has:
                    has.add(y)
                    p = Instr("phi", [], a.allocated_type)
                    p.incomings = []
                    p.parent = blk[y]
                    blk[y].instructions.insert(0, p)
                    phis[id(p)] = a
                    if y not in defs:
                        defs.add(y)
                        work.append(y)
    children = {id(b): [] for b in rpo}
    for b in rpo[1:]:
        children[id(idom[id(b)])].append(b)
    cur = {id(a): [Constant(a.allocated_type, UNDEF)] for a in allocas}
    repl = {}

    def resolve(v):
        while id(v) in repl:
            v = repl[id(v)]
        return v
    stack = [(f.blocks[0], False)]
    pushed = {}
    while stack:
        b, done = stack.pop()
        if done:
            for k, n in pushed.pop(id(b)).items():
                del cur[k][len(cur[k]) - n:]
            continue
        counts = {}
        keep = []
        for i in b.instructions:
            if i.opname == "phi" and id(i) in phis:
                a = phis[id(i)]
                cur[id(a)].append(i)
                counts[id(a)] = counts.get(id(a), 0) + 1
                keep.append(i)
            elif i.opname == "load" and id(i.operands[0]) in aset:
                repl[id(i)] = cur[id(i.operands[0])][-1]
            elif i.opname == "store" and id(i.operands[1]) in aset:
                a = i.operands[1]
                cur[id(a)].append(resolve(i.operands[0]))
                counts[id(a)] = counts.get(id(a), 0) + 1
            elif i.opname == "alloca" and id(i) in aset:
                pass
            else:
                keep.append(i)
        b.instructions = keep
        for s in succs(b):
            for p in s.instructions:
                if p.opname == "phi" and id(p) in phis:
                    p.incomings.append((cur[id(phis[id(p)])][-1], b))
        pushed[id(b)] = counts
        stack.append((b, True))
        for c in reversed(children[id(b)]):
            stack.append((c, False))
    # unreachable blocks: drop the promoted instructions there too (they are removed later anyway)
    for b in f.blocks:
        if id(b) not in reach:
            b.instructions = [i for i in b.instructions if not (
                (i.opname == "load" and id(i.operands[0]) in aset) or (i.opname == "store" and id(i.operands[1])
                                                                        in aset) or id(i) in aset)]
    # replace the loads' uses
    for b in f.blocks:
        for i in b.instructions:
            if i.opname == "phi":
                i.incomings = [(resolve(v), blk_) for v, blk_ in i.incomings]
            else:
                i.operands = [resolve(v) for v in i.operands]
    return True


# ---------------------------------------------------------------------------------------------- simplification
def _nonneg(v, depth=0):
    """v is +0.0, a positive double or NaN (never negative, never -0.0): a * a, sums of such, sqrt of such,
    positive constants"""
    if isinstance(v, Constant):
        return isinstance(v.constant, float) and (v.constant > 0 or (v.constant == 0 and str(v.constant) == "0.0"))
    if not isinstance(v, Instr) or depth > 8:
        return False
    if v.opname == "fmul" and v.operands[0] is v.operands[1]:
        return True
    if v.opname == "sitofp" and _int_nonneg(v.operands[0]):
        return True
    if v.opname in ("fadd", "fmul", "fdiv"):
        return _nonneg(v.operands[0], depth + 1) and _nonneg(v.operands[1], depth + 1)
    if v.opname == "call" and getattr(v.callee, "name", "") in ("llvm.sqrt.f64", "llvm.fabs.f64"):
        return v.callee.name == "llvm.fabs.f64" or _nonneg(v.operands[0], depth + 1)
    return False


def _has_term(a, b, op, depth=0):
    """a is b, or an `op` (and / or) chain with b among its terms: a op b == a"""
    if a is b:
        return True
    if depth > 12 or not isinstance(a, Instr) or a.opname != op:
        return False
    return _has_term(a.operands[0], b, op, depth + 1) or _has_term(a.operands[1], b, op, depth + 1)


def _fold(i):
    """a constant or an existing value equal to instruction i, or None"""
    op = i.opname
    t = i.type
    if op == "fcmp" and i.op in ("oeq", "une") and isinstance(i.operands[1], Constant) and \
            i.operands[1].constant == 0.0 and _fpos(i.operands[0]):
        return mk_int(t, 0 if i.op == "oeq" else 1)   # (a sum with a positive term is never 0.0)
    if op == "icmp" and i.op in ("sge", "slt") and const_int(i.operands[1]) == 0 and \
            _tn(i.operands[0].type) == "IntType" and _int_nonneg(i.operands[0]):
        return mk_int(t, 1 if i.op == "sge" else 0)   # a counter going up from >= 0 (2^63 steps: never wraps)
    if op in ("and", "or"):                           # x & x == x, (x & y) & y == x & y (or the same)
        x, y = i.operands
        if _has_term(x, y, op):
            return x
        if _has_term(y, x, op):
            return y
    if op == "fcmp" and i.op == "oeq" and isinstance(i.operands[1], Constant) and \
            i.operands[1].constant == float("-inf") and _nonneg(i.operands[0]):
        return mk_int(t, 0)                           # (a sum of squares is never -inf)
    if op == "fadd" and isinstance(i.operands[1], Constant) and i.operands[1].constant == 0.0 and \
            _nonneg(i.operands[0]):
        return i.operands[0]                          # (+ 0.0 only turns -0.0 into 0.0; there is none)
    if op == "sitofp" and _tn(t) == "DoubleType":
        c = const_int(i.operands[0])
        if c is not None:
            w = i.operands[0].type.width
            if c >= 1 << (w - 1):
                c -= 1 << w                           # (signed)
            return Constant(t, float(c))              # (exact below 2^53; above, Python rounds as the cpu does)
    if op in ("fmul", "fadd", "fsub", "fdiv"):        # identities exact for every double (-0.0, inf, NaN too)
        a_, b_ = i.operands
        cb = b_.constant if isinstance(b_, Constant) and isinstance(b_.constant, float) else None
        ca = a_.constant if isinstance(a_, Constant) and isinstance(a_.constant, float) else None
        import math as _m
        if ca is not None and cb is not None and not (op == "fdiv" and cb == 0.0):
            ca, cb = _fround(t, ca), _fround(t, cb)
            r = ca + cb if op == "fadd" else ca - cb if op == "fsub" else ca * cb if op == "fmul" else ca / cb
            return Constant(t, _fround(t, r))         # (Python's floats are IEEE doubles: the same result; a
                                                      # float's: the double's exact result rounded once)
        if op == "fmul" and cb == 1.0 or op == "fdiv" and cb == 1.0:
            return a_
        if op == "fmul" and ca == 1.0:
            return b_
        if op == "fdiv" and cb is not None and cb != 0.0 and _m.isfinite(cb) and abs(_m.frexp(cb)[0]) == 0.5:
            r = 1.0 / cb                              # x / 2^k == x * 2^-k exactly (one rounding of the same
            if r != 0.0 and _m.isfinite(r) and r * cb == 1.0 and _fround(t, r) == r:   # real number), and a
                # multiply is ~4x faster (a float's 2^-k: a normal float too)
                i.opname = "fmul"
                i.operands = [a_, Constant(b_.type, r)]
                return None
        if op == "fadd" and cb == 0.0 and cb is not None and _m.copysign(1.0, cb) < 0:
            return a_
        if op == "fadd" and ca == 0.0 and ca is not None and _m.copysign(1.0, ca) < 0:
            return b_
        if op == "fsub" and cb == 0.0 and cb is not None and _m.copysign(1.0, cb) > 0:
            return a_
    if op == "fmul":                                  # x * 2.0 -> x + x (the same bits, NaN and inf too)
        a_, b_ = i.operands
        if isinstance(a_, Constant) and a_.constant == 2.0 and not isinstance(a_.constant, bool):
            a_, b_ = b_, a_
        if isinstance(b_, Constant) and b_.constant == 2.0 and not isinstance(b_.constant, bool):
            i.opname = "fadd"
            i.operands = [a_, a_]
        return None
    if op == "phi":
        vals = [v for v, _ in i.incomings if v is not i]
        if vals and all(v is vals[0] for v in vals):
            return vals[0]
        ks = [const_int(v) for v in vals]
        if vals and ks[0] is not None and all(k == ks[0] for k in ks) and _tn(t) == "IntType":
            return mk_int(t, ks[0])
        return None
    if op == "select":
        c = const_int(i.operands[0])
        if c is not None:
            return i.operands[1] if c else i.operands[2]
        if i.operands[1] is i.operands[2]:
            return i.operands[1]
        return _floor_pow2(i)
    if op == "extractvalue":
        agg = i.operands[0]
        idx = list(i.idx)
        while isinstance(agg, Instr) and agg.opname == "insertvalue":
            ins_idx = list(agg.idx)
            if ins_idx == idx[:len(ins_idx)]:
                if len(ins_idx) == len(idx):
                    return agg.operands[1]
                return None
            if ins_idx[:len(idx)] == idx or idx[:len(ins_idx)] == ins_idx:
                return None
            agg = agg.operands[0]                     # a different field: look further back
        if isinstance(agg, Constant) and isinstance(agg.constant, list) and len(idx) == 1 and \
                idx[0] < len(agg.constant):
            e = agg.constant[idx[0]]
            return e if hasattr(e, "type") else None
        return None
    if _tn(t) != "IntType":
        return None
    w = t.width
    ks = [const_int(v) for v in i.operands]
    if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr"):
        x, y = i.operands
        a, b = ks
        if a is not None and b is not None:
            if op in ("shl", "lshr", "ashr") and b >= w:
                return None
            r = {"add": lambda: a + b, "sub": lambda: a - b, "mul": lambda: a * b, "and": lambda: a & b,
                 "or": lambda: a | b, "xor": lambda: a ^ b, "shl": lambda: a << b, "lshr": lambda: a >> b,
                 "ashr": lambda: sx(a, w) >> b}[op]()
            return mk_int(t, r)
        full = (1 << w) - 1
        if b == 0 and op in ("add", "sub", "or", "xor", "shl", "lshr", "ashr"):
            return x
        if a == 0 and op in ("add", "or", "xor"):
            return y
        if (b == 1 and op == "mul") or (b == full and op == "and"):
            return x
        if (a == 1 and op == "mul") or (a == full and op == "and"):
            return y
        if (a == 0 or b == 0) and op in ("mul", "and"):
            return mk_int(t, 0)
        if op == "xor" and b == full and isinstance(x, Instr) and x.opname == "xor" and \
                const_int(x.operands[1]) == full:
            return x.operands[0]                       # not (not c) = c
        if op in ("sub", "xor") and x is y:
            return mk_int(t, 0)
        if op in ("and", "or") and x is y:
            return x
        return None
    if op == "icmp":
        a, b = ks
        x, y = i.operands
        ow = x.type.width if _tn(x.type) == "IntType" else 64
        if a is not None and b is not None:
            if i.op[0] == "s":
                a, b = sx(a, ow), sx(b, ow)
            r = {"eq": a == b, "ne": a != b, "slt": a < b, "sle": a <= b, "sgt": a > b, "sge": a >= b,
                 "ult": a < b, "ule": a <= b, "ugt": a > b, "uge": a >= b}[i.op]
            return mk_int(t, int(r))
        if x is y:
            return mk_int(t, int(i.op in ("eq", "sle", "sge", "ule", "uge")))
        # icmp ne (zext i1 c), 0 -> c ; icmp eq (zext i1 c), 0 -> not c is left alone
        if i.op == "ne" and b == 0 and isinstance(x, Instr) and x.opname == "zext" and \
                _tn(x.operands[0].type) == "IntType" and x.operands[0].type.width == 1:
            return x.operands[0]
        return None
    if op in ("zext", "trunc", "sext") and ks[0] is not None:
        sw = i.operands[0].type.width
        return mk_int(t, sx(ks[0], sw) if op == "sext" else ks[0])
    return None


def _floor_pow2(sel):
    """Python's x % 2^k and x // 2^k as the native compiler writes them (truncating sdiv / srem and a correction
    when the remainder is negative) are x & (2^k - 1) and x >> k (arithmetic): the same value for every x"""
    cond, a, b = sel.operands
    if _tn(sel.type) != "IntType" or sel.type.width != 64:
        return None
    if not (isinstance(cond, Instr) and cond.opname == "and"):
        return None
    c1, c2 = cond.operands
    if not (isinstance(c1, Instr) and isinstance(c2, Instr) and c1.opname == "icmp" and c2.opname == "icmp"):
        return None
    if c1.op == "slt" and c2.op == "ne":
        c1, c2 = c2, c1
    if not (c1.op == "ne" and c2.op == "slt" and const_int(c1.operands[1]) == 0 and const_int(c2.operands[1]) == 0
            and c1.operands[0] is c2.operands[0]):
        return None
    r = c1.operands[0]
    if not (isinstance(r, Instr) and r.opname == "srem"):
        return None
    x, d = r.operands
    k = const_int(d)
    if k is not None and 0 < k < (1 << 62) and _int_nonneg(x):
        # a dividend that is never negative (a square, a counter from 0): the truncating remainder and quotient
        # are already Python's, the correction is never taken
        if b is r and isinstance(a, Instr) and a.opname == "add" and a.operands[0] is r and const_int(a.operands[1]) == k:
            return r
        if isinstance(b, Instr) and b.opname == "sdiv" and b.operands[0] is x and const_int(b.operands[1]) == k and \
                isinstance(a, Instr) and a.opname == "sub" and a.operands[0] is b and const_int(a.operands[1]) == 1:
            return b
    if k is None or k <= 1 or k >= (1 << 62) or k & (k - 1):
        return None
    if b is r and isinstance(a, Instr) and a.opname == "add" and a.operands[0] is r and const_int(a.operands[1]) == k:
        n = Instr("and", [x, mk_int(sel.type, k - 1)], sel.type)
        return ("new", n)
    if isinstance(b, Instr) and b.opname == "sdiv" and b.operands[0] is x and const_int(b.operands[1]) == k and \
            isinstance(a, Instr) and a.opname == "sub" and a.operands[0] is b and const_int(a.operands[1]) == 1:
        n = Instr("ashr", [x, mk_int(sel.type, k.bit_length() - 1)], sel.type)
        return ("new", n)
    return None


def phi_sccs(f):
    """groups of phis that only pass one outside value around (a loop variable that never changes, an arena
    pointer that is always null): replaced by that value"""
    phis = [i for b in f.blocks for i in b.instructions if i.opname == "phi"]
    pid = {id(p): p for p in phis}
    index, low, onstack, stack, comps = {}, {}, set(), [], []
    counter = [0]

    def strong(v):
        work = [(v, iter([x for x, _ in v.incomings if id(x) in pid]))]
        index[id(v)] = low[id(v)] = counter[0]
        counter[0] += 1
        stack.append(v)
        onstack.add(id(v))
        while work:
            node, it = work[-1]
            w = next(it, None)
            if w is not None:
                if id(w) not in index:
                    index[id(w)] = low[id(w)] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    onstack.add(id(w))
                    work.append((w, iter([x for x, _ in w.incomings if id(x) in pid])))
                elif id(w) in onstack:
                    low[id(node)] = min(low[id(node)], index[id(w)])
                continue
            work.pop()
            if work:
                low[id(work[-1][0])] = min(low[id(work[-1][0])], low[id(node)])
            if low[id(node)] == index[id(node)]:
                comp = []
                while True:
                    x = stack.pop()
                    onstack.discard(id(x))
                    comp.append(x)
                    if x is node:
                        break
                comps.append(comp)
    for p in phis:
        if id(p) not in index:
            strong(p)
    changed = False
    users = None                                          # (only when a group can go)
    for comp in comps:
        ids = {id(p) for p in comp}
        outer = [v for p in comp for v, _ in p.incomings if id(v) not in ids]
        if not outer:
            continue
        first = outer[0]

        def same(a, b):
            if a is b:
                return True
            ka, kb = const_int(a), const_int(b)
            if ka is not None and kb is not None and str(a.type) == str(b.type):
                return ka == kb
            return isinstance(a, Constant) and isinstance(b, Constant) and a.constant is None and \
                b.constant is None and str(a.type) == str(b.type)
        if all(same(v, first) for v in outer):
            if users is None:
                users = users_map(f)
            for p in comp:
                replace_all(f, p, first, users)
                p.parent.instructions.remove(p)
            changed = True
    return changed


def known_conditions(f):
    """a branch on a condition that a dominating branch already tested: on the path through that branch's true
    (false) edge the condition is known, so the second branch becomes a jump (the native compiler tests an index
    once per use: x[i] read and then set)"""
    idom, rpo = dominators(f)
    preds = preds_map(f)
    changed = False
    for b in rpo:
        t = b.instructions[-1] if b.instructions else None
        if t is None or t.opname != "br" or len(t.operands) != 3:
            continue
        c = t.operands[0]
        if not isinstance(c, Instr):
            continue
        d, child = idom[id(b)], b
        val = None
        while d is not None and val is None:
            dt = d.instructions[-1] if d.instructions else None
            if dt is not None and dt.opname == "br" and len(dt.operands) == 3 and \
                    (dt.operands[0] is c or _implies(dt.operands[0], c)) and \
                    dt.operands[1] is not dt.operands[2]:
                # which edge of d leads to b: the successor on the dominator path, entered only from d
                same = dt.operands[0] is c
                for k, tgt in ((1, dt.operands[1]), (0, dt.operands[2])):
                    if _dominates_via(idom, tgt, b) and len(preds[id(tgt)]) == 1:
                        if same or k == 1:            # (an implication: only from its true edge)
                            val = k
                        break
                if val is not None or same:
                    break
            child, d = d, idom[id(d)]
        if val is None:
            continue
        keep, drop = (t.operands[1], t.operands[2]) if val else (t.operands[2], t.operands[1])
        t.operands = [keep]
        if drop is not keep:
            for p in drop.instructions:
                if p.opname == "phi":
                    p.incomings = [(v, blk) for v, blk in p.incomings if blk is not b]
        changed = True
    return changed


def _implies(a, c):
    """a true makes c true: x <s y with x >= 0 gives x <u y (an index test after the loop's own test)"""
    if not (isinstance(a, Instr) and isinstance(c, Instr) and a.opname == "icmp" and c.opname == "icmp"):
        return False
    if a.operands[0] is c.operands[0] and a.operands[1] is not c.operands[1] and c.op == "ult" and \
            a.op in ("slt", "sle"):
        # x <s y (or x <=s y) with x >= 0 gives x <u y + k for an exact y + k, k >= 0 (>= 1 for <=): the loop
        # `while j <= n` and the index test of a list of n + 1 items
        k = _plus_const(c.operands[1], a.operands[1])
        return k is not None and k >= (1 if a.op == "sle" else 0) and _int_nonneg(a.operands[0])
    if a.operands[0] is not c.operands[0] or a.operands[1] is not c.operands[1]:
        return False
    if a.op == "slt" and c.op == "ult":
        return _int_nonneg(a.operands[0])
    if a.op == "slt" and c.op == "sle" or a.op == "ult" and c.op == "ule":
        return True
    return False


def _plus_const(z, y):
    """k when z is exactly y + k (an overflow-tested sum, or the same value): else None"""
    if z is y:
        return 0
    if isinstance(z, Instr) and z.opname == "extractvalue" and list(z.__dict__.get("idx") or []) == [0]:
        c = z.operands[0]
        if isinstance(c, Instr) and getattr(getattr(c, "callee", None), "name", "") == "llvm.sadd.with.overflow.i64":
            a, b = c.operands[0], c.operands[1]
            for u, v in ((a, b), (b, a)):
                k = const_int(v)
                if u is y and k is not None:
                    return sx(k, v.type.width)
    return None


def _dominates_via(idom, a, b):
    while b is not None:
        if b is a:
            return True
        b = idom[id(b)]
    return False


def simplify(f):
    """fold, remove dead code and unreachable blocks, straighten branches; to a fixed point"""
    changed_any = False
    rounds = 0
    dirty = None                                          # what to fold again (None: everything)
    while True:
        changed = False
        structural = False                                # (blocks or edges changed: everything is folded again)
        rounds += 1
        if rounds > 64:                                   # (two rewrites undoing each other: every round is a
            return changed_any                            # correct program, so stopping is safe)
        users = None
        touched = set()
        for b in f.blocks:
            out = None                                    # (the block's new list, made only when something changes:
            for k, i in enumerate(b.instructions):        # no O(n) insert / remove per fold in a long block)
                if dirty is not None and id(i) not in dirty:
                    if out is not None:
                        out.append(i)
                    continue
                r = _fold(i)
                if isinstance(r, tuple):                  # a new instruction in its place
                    n = r[1]
                    n.parent = b
                    if out is None:
                        out = b.instructions[:k]
                    out.append(n)
                    r = n
                    touched.add(id(n))
                if r is not None and r is not i:
                    if users is None:
                        users = users_map(f)
                    for u in users.get(id(i), ()):
                        touched.add(id(u))
                    replace_all(f, i, r, users)
                    if out is None:
                        out = b.instructions[:k]
                    changed = True
                elif out is not None:
                    out.append(i)
            if out is not None:
                b.instructions = out
        # branches on constants
        for b in f.blocks:
            t = b.instructions[-1] if b.instructions else None
            if t is not None and t.opname == "br" and len(t.operands) == 3:
                c = const_int(t.operands[0])
                if c is None and t.operands[1] is t.operands[2]:
                    c = 1
                if c is not None:
                    structural = True
                    keep, drop = (t.operands[1], t.operands[2]) if c else (t.operands[2], t.operands[1])
                    t.operands = [keep]
                    if drop is not keep:
                        for p in drop.instructions:
                            if p.opname == "phi":
                                p.incomings = [(v, blk) for v, blk in p.incomings if blk is not b]
                    changed = True
        # unreachable blocks (a walk from the entry)
        reach = set()
        work = [f.blocks[0]] if f.blocks else []
        while work:
            x = work.pop()
            if id(x) in reach:
                continue
            reach.add(id(x))
            work.extend(succs(x))
        if len(reach) != len(f.blocks):
            for x in f.blocks:
                for p in x.instructions:
                    if p.opname == "phi":
                        p.incomings = [(v, blk) for v, blk in p.incomings if id(blk) in reach]
            f.blocks = [x for x in f.blocks if id(x) in reach]
            changed = True
            structural = True
        # dead code, mark and sweep: what a side effect, a branch or a return needs is live, the rest goes
        # (including cycles of phis that only feed each other, such as a variable reassigned in every iteration)
        live = set()
        work = []
        for b in f.blocks:
            for i in b.instructions:
                op = i.opname
                if op in _MAYBE_DEAD and (op != "call" or is_pure(i)) and _tn(i.type) != "VoidType":
                    continue                              # (pure, a load or an alloca: live only if used)
                live.add(id(i))
                work.append(i)
        while work:
            i = work.pop()
            for v in operands_of(i):
                if isinstance(v, Instr) and id(v) not in live:
                    live.add(id(v))
                    work.append(v)
        for b in f.blocks:
            n0 = len(b.instructions)
            b.instructions = [i for i in b.instructions if id(i) in live]
            if len(b.instructions) != n0:
                changed = True
        # merge a block into its only predecessor; bypass empty blocks
        if merge_blocks(f):
            changed = True
            structural = True
        if structural or rounds == 1:                     # (instructions moved to other blocks only then)
            for b in f.blocks:
                for i in b.instructions:
                    i.parent = b
        if phi_sccs(f):
            changed = True
            structural = True
        if jump_thread(f):
            changed = True
            structural = True
        if not changed:
            return changed_any
        changed_any = True
        dirty = None if structural else touched


def jump_thread(f):
    """a block that only decides where to go from its phis (`phi; icmp phi, constant; br`): a predecessor whose
    phi value makes the decision known jumps straight to that target (the arena free loops that start empty)"""
    changed = False
    preds = None                                          # (made only when a block has the shape: most have not)
    users = None
    stale = False
    bidx = {id(q): k for k, q in enumerate(f.blocks)}
    for b in list(f.blocks):
        ins = b.instructions
        if len(ins) < 3 or ins[-1].opname != "br" or len(ins[-1].operands) != 3:
            continue
        br, cmp = ins[-1], ins[-2]
        phis = ins[:-2]
        if cmp.opname != "icmp" or br.operands[0] is not cmp or any(p.opname != "phi" for p in phis):
            continue
        x, y = cmp.operands
        if not any(x is p for p in phis) or const_int(y) is None:
            continue
        if not any(const_int(v) is not None for v, _ in x.incomings):
            continue                                      # (no predecessor gives a known value: nothing to thread)
        if preds is None:
            preds = preds_map(f)
        phi_users = None                                  # (the users map: only once a thread is possible)
        for pr in list(preds[id(b)]):
            if pr is b:
                continue
            vals = {}
            for p in phis:
                v = [val for val, blk in p.incomings if blk is pr]
                if len(v) != 1:
                    vals = None
                    break
                vals[id(p)] = v[0]
            if vals is None or const_int(vals[id(x)]) is None:
                continue
            a, c = vals[id(x)], const_int(y)
            k = const_int(a)
            w = x.type.width if _tn(x.type) == "IntType" else 64
            if cmp.op[0] == "s":
                k, c = sx(k, w), sx(c, w)
            res = {"eq": k == c, "ne": k != c, "slt": k < c, "sle": k <= c, "sgt": k > c, "sge": k >= c,
                   "ult": k < c, "ule": k <= c, "ugt": k > c, "uge": k >= c}[cmp.op]
            tgt = br.operands[1] if res else br.operands[2]
            if tgt is b or pr in preds[id(tgt)]:
                continue                              # (the target's phis would get two values from pr)
            if phi_users is None:
                if users is None or stale:
                    users, stale = users_map(f), False
                if len(users.get(id(cmp), [])) != 1:
                    break                             # (the comparison is used elsewhere too: it stays)
                phi_users = [u for p in phis for u in users.get(id(p), []) if u is not cmp]
            # the phis must not be needed anywhere the new edge leads without passing through b
            seen, work = {id(b)}, [tgt]
            while work:
                z = work.pop()
                if id(z) in seen:
                    continue
                seen.add(id(z))
                work.extend(succs(z))
            if any(id(u.parent) in seen and u.parent is not b for u in phi_users):
                continue                              # (a phi there reads b's phi too: on the new path it is not set)
            tp = pr.instructions[-1]
            if tp.opname != "br":
                continue
            tp.operands = [tgt if o is b else o for o in tp.operands]
            for q in tgt.instructions:
                if q.opname != "phi":
                    break
                v = [val for val, blk in q.incomings if blk is b]
                if v:
                    vv = v[0]
                    q.incomings.append((vals.get(id(vv), vv), pr))
            for p in phis:
                p.incomings = [(val, blk) for val, blk in p.incomings if blk is not pr]
            # the maps kept up to date by hand (made again for every thread they made this pass quadratic):
            # pr now leads to tgt instead of b; the users of b's cmp and phis are the same (tgt's phis took
            # values, not b's phis), so `users` stays right for this block and is made again for the next one
            preds[id(b)] = [q for q in preds[id(b)] if q is not pr]
            preds[id(tgt)] = sorted(preds[id(tgt)] + [pr], key=lambda q: bidx[id(q)])   # (block order: as made)
            stale = True
            changed = True
    return changed


def merge_blocks(f):
    changed = False
    preds = preds_map(f)
    entry = f.blocks[0]
    for b in list(f.blocks):
        if b not in f.blocks:
            continue
        ss = succs(b)
        t = b.instructions[-1] if b.instructions else None
        if t is None or t.opname != "br" or len(t.operands) != 1:
            continue
        s = ss[0]
        if s is b or s is entry or len(preds[id(s)]) != 1:
            continue
        # s has b as its only predecessor: its phis have one incoming
        for p in [x for x in s.instructions if x.opname == "phi"]:
            v = p.incomings[0][0] if p.incomings else Constant(p.type, UNDEF)
            replace_all(f, p, v)
            s.instructions.remove(p)
        b.instructions.pop()
        for i in s.instructions:
            i.parent = b
        b.instructions.extend(s.instructions)
        for x in succs(s):                            # their phis now come from b
            for p in x.instructions:
                if p.opname == "phi":
                    p.incomings = [(v, b if blk is s else blk) for v, blk in p.incomings]
            px = preds[id(x)]                             # (the predecessors, kept up to date)
            preds[id(x)] = [b if q is s else q for q in px]
            if preds[id(x)].count(b) > 1:
                preds[id(x)] = list(dict.fromkeys(preds[id(x)]))
        f.blocks.remove(s)
        del preds[id(s)]
        changed = True
    # empty blocks (just `br X`): their predecessors jump to X directly when X's phis allow it
    for b in list(f.blocks):
        if b is entry or len(b.instructions) != 1:
            continue
        t = b.instructions[0]
        if t.opname != "br" or len(t.operands) != 1:
            continue
        x = t.operands[0]
        if x is b:
            continue
        ps = preds[id(b)]
        xphis = [p for p in x.instructions if p.opname == "phi"]
        if xphis and any(x in succs(p) for p in ps):
            continue                                  # a predecessor already reaches X: phis would clash
        if not ps:
            continue
        for p in ps:
            tp = p.instructions[-1]
            tp.operands = [x if o is b else o for o in tp.operands]
        for ph in xphis:
            new = []
            for v, blk in ph.incomings:
                if blk is b:
                    new.extend((v, p) for p in ps)
                else:
                    new.append((v, blk))
            ph.incomings = new
        f.blocks.remove(b)
        preds = preds_map(f)
        changed = True
    return changed


# ---------------------------------------------------------------------------------------- value numbering
def _key(i):
    if not is_pure(i) or i.opname in ("phi",):
        return None
    extra = (getattr(i, "op", None), tuple(i.__dict__.get("idx") or ()), str(i.type),
             getattr(getattr(i, "callee", None), "name", None), str(i.__dict__.get("source_etype")))
    ops = []
    for v in i.operands:
        if isinstance(v, Constant):
            c = v.constant
            ops.append(("k", str(v.type), repr(c) if isinstance(c, float) else      # (-0.0 is not 0.0)
                        c if isinstance(c, (int, type(None))) else id(v)))
        else:
            ops.append(("v", id(v)))
    if i.opname in ("add", "mul", "and", "or", "xor", "fadd", "fmul") and len(ops) == 2:
        ops = sorted(ops, key=repr)                    # (fadd / fmul: commutative, exactly)
    return (i.opname, tuple(ops), extra)


def gvn(f):
    idom, rpo = dominators(f)
    children = {id(b): [] for b in rpo}
    for b in rpo[1:]:
        children[id(idom[id(b)])].append(b)
    users = users_map(f)
    changed = False
    table = {}
    stack = [(f.blocks[0], None)]
    while stack:
        b, undo = stack.pop()
        if undo is not None:
            for k in undo:
                table.pop(k, None)
            continue
        added = []
        gone = set()
        for i in b.instructions:
            k = _key(i)
            if k is None:
                continue
            if k in table:
                replace_all(f, i, table[k], users)
                gone.add(id(i))
                changed = True
            else:
                table[k] = i
                added.append(k)
        if gone:                                          # (removed at once: list.remove per value is quadratic)
            b.instructions[:] = [i for i in b.instructions if id(i) not in gone]
        stack.append((b, added))
        for c in children[id(b)]:
            stack.append((c, None))
    return changed


# ----------------------------------------------------------------------------------------------------- LICM
def licm(f):
    idom, rpo = dominators(f)
    index = {id(b): k for k, b in enumerate(rpo)}

    def dominates(a, b):
        while b is not None:
            if b is a:
                return True
            b = idom[id(b)]
        return False
    preds = preds_map(f)
    changed = False
    loops = []
    by_header = {}
    for b in rpo:
        for s in succs(b):
            if id(s) in index and dominates(s, b):    # back edge b -> s: s is a loop header
                if id(s) not in by_header:          # (every back edge of one header: one loop)
                    by_header[id(s)] = (s, {id(s)})
                    loops.append(by_header[id(s)])
                body = by_header[id(s)][1]
                body.add(id(b))
                work = [b]
                while work:
                    x = work.pop()
                    if x is s:
                        continue
                    for p in preds[id(x)]:
                        if id(p) not in body and id(p) in index:
                            body.add(id(p))
                            work.append(p)
    # innermost first (smaller bodies first)
    loops.sort(key=lambda lb: len(lb[1]))
    for header, body in loops:
        outside = [p for p in preds_map(f)[id(header)] if id(p) not in body]
        if not outside:
            continue
        if len(outside) != 1 or outside[0].instructions[-1].opname != "br" or \
                len(outside[0].instructions[-1].operands) != 1:
            pre = make_preheader(f, header, outside)  # a block of its own in front of the loop
            changed = True
            # the new block is inside every loop around this one: what moved into it is not invariant there
            # (an inner loop's i + 1 hoisted into its preheader must not leave the outer loop that changes i)
            for h2, body2 in loops:
                if h2 is not header and id(header) in body2:
                    body2.add(id(pre))
        else:
            pre = outside[0]
        defined_in = {}
        for x in f.blocks:
            if id(x) in body:
                for i in x.instructions:
                    defined_in[id(i)] = x
        moved = True
        while moved:
            moved = False
            for x in [x for x in f.blocks if id(x) in body]:
                for i in list(x.instructions):
                    if not is_pure(i) or i.opname == "phi":
                        continue
                    if i.opname in TRAPS:
                        d = const_int(i.operands[1])
                        if d is None or d == 0 or d == (1 << i.type.width) - 1:
                            continue
                    if any(id(v) in defined_in for v in i.operands):
                        continue
                    x.instructions.remove(i)
                    pre.instructions.insert(len(pre.instructions) - 1, i)
                    i.parent = pre
                    del defined_in[id(i)]
                    moved = changed = True
    return changed


# ------------------------------------------------------------------------------------------- memory: loads
# Which memory a pointer reaches: the object it is derived from (getelementptr / bitcast chains). Two pointers
# into two different fresh objects (calloc / malloc results, allocas, globals) never reach the same bytes; any
# other pair may. A call (other than the pure llvm intrinsics) may write any memory.
_FRESH_CALLS = {"calloc", "malloc", "apsi_alloc"}


def _root(p):
    for _ in range(64):
        if isinstance(p, Instr) and p.opname in ("getelementptr", "bitcast"):
            p = p.operands[0]
            continue
        break
    return p


def _fresh(r):
    if isinstance(r, Instr):
        if r.opname == "alloca":
            return True
        if r.opname == "call" and getattr(r.callee, "name", "") in _FRESH_CALLS:
            return True
        return False
    return _tn(r) == "GlobalVariable"


def _may_alias(p, q, sp=None, sq=None):
    """p and q may name the same bytes (sp / sq: their accesses' sizes; known constant offsets from one base that
    do not overlap: no)"""
    rp, rq = _root(p), _root(q)
    if rp is rq:
        if sp and sq and _DISJOINT:
            bp, bq = _byte_offset(p), _byte_offset(q)
            if bp is not None and bq is not None and bp[0] is bq[0] and not bp[2] and not bq[2] and \
                    (bp[1] + sp <= bq[1] or bq[1] + sq <= bp[1]):
                return False
        return True
    return not (_fresh(rp) and _fresh(rq))


_DISJOINT = __import__("os").environ.get("APSI_X64_DISJOINT", "1") == "1"


def _tsize(t):
    from .x64 import size_align
    try:
        return size_align(t)[0]
    except Exception:
        return None


def _clobbers_all(i):
    """an instruction that may write memory we cannot name"""
    if i.opname == "call":
        return not is_pure(i)
    return i.opname not in PURE and i.opname not in ("load", "load atomic", "store", "store atomic", "br", "ret",
                                                     "alloca", "unreachable", "switch")


def _byte_offset(p):
    """(root, constant byte offset, [(index value, scale)]) of a pointer, or None"""
    from .x64 import size_align
    const, terms = 0, []
    for _ in range(64):
        if isinstance(p, Instr) and p.opname == "bitcast":
            p = p.operands[0]
            continue
        if isinstance(p, Instr) and p.opname == "getelementptr":
            if len(p.operands) != 2:
                return None
            step = size_align(p.source_etype)[0]
            idx = p.operands[1]
            c = const_int(idx)
            if c is not None:
                const += sx(c, idx.type.width) * step
            else:
                terms.append((idx, step))
            p = p.operands[0]
            continue
        return p, const, terms
    return None


def _int_nonneg(v, depth=0, seen=None):
    """an integer value that is never negative: constants >= 0, and phis of such values and of themselves plus
    a constant >= 0 (a counter going up from a value >= 0)"""
    seen = seen if seen is not None else set()
    c = const_int(v)
    if c is not None:
        return sx(c, v.type.width) >= 0 if _tn(v.type) == "IntType" else False
    if not isinstance(v, Instr) or depth > 8:
        return False
    if v.opname == "phi":
        if id(v) in seen:
            return True
        seen.add(id(v))
        return all(_int_nonneg(x, depth + 1, seen) for x, _ in v.incomings)
    if v.opname == "add" and id(v) not in seen:
        a, b = v.operands
        cb = const_int(b)
        return cb is not None and sx(cb, b.type.width) >= 0 and _int_nonneg(a, depth + 1, seen)
    if v.opname == "extractvalue" and list(v.__dict__.get("idx") or []) == [0]:
        # the sum / product of an overflow-tested operation (the native code tests the flag right after it and
        # leaves on overflow, so where the value is used it is exact)
        c = v.operands[0]
        n = getattr(getattr(c, "callee", None), "name", "") if isinstance(c, Instr) else ""
        if n == "llvm.smul.with.overflow.i64" and c.operands[0] is c.operands[1]:
            return True                               # (a square)
        if n in ("llvm.sadd.with.overflow.i64", "llvm.smul.with.overflow.i64"):
            return _int_nonneg(c.operands[0], depth + 1, seen) and _int_nonneg(c.operands[1], depth + 1, seen)
    if v.opname in ("srem", "sdiv"):
        k = const_int(v.operands[1])
        return k is not None and 0 < sx(k, v.type.width) and _int_nonneg(v.operands[0], depth + 1, seen)
    if v.opname == "mul":
        return False                                  # (a plain mul may wrap)
    return False


def _fpos(v, depth=0):
    """a double that is > 0 or NaN (never 0.0, never negative)"""
    if isinstance(v, Constant):
        return isinstance(v.constant, float) and v.constant > 0
    if not isinstance(v, Instr) or depth > 8:
        return False
    if v.opname == "fadd":
        a, b = v.operands
        return (_fpos(a, depth + 1) and _nonneg(b)) or (_nonneg(a) and _fpos(b, depth + 1))
    return False


def _upper_bound(v, at, idom, preds):
    """the largest value v can have where block at runs, from a dominating 'v < C' branch taken; or None"""
    d, child = idom[id(at)], at
    while d is not None:
        t = d.instructions[-1] if d.instructions else None
        if t is not None and t.opname == "br" and len(t.operands) == 3:
            c = t.operands[0]
            if isinstance(c, Instr) and c.opname == "icmp" and c.operands[0] is v and c.op in ("slt", "sle") and \
                    const_int(c.operands[1]) is not None and t.operands[1] is not t.operands[2]:
                tgt = t.operands[1]
                if _dominates_via(idom, tgt, at) and len(preds[id(tgt)]) == 1:
                    k = sx(const_int(c.operands[1]), c.operands[1].type.width)
                    return k - 1 if c.op == "slt" else k
        child, d = d, idom[id(d)]
    return None


def _deref(p, nbytes, at, idom, preds):
    """reading nbytes at p, from block at, stays inside the object p points into (so the read can be done
    early, before the code that would have tested the index)"""
    bo = _byte_offset(p)
    if bo is None:
        return False
    root, const, terms = bo
    if not (isinstance(root, Instr) and root.opname == "call" and getattr(root.callee, "name", "") == "calloc"):
        return False
    n, size = (const_int(x) for x in root.operands[:2])
    if n is None or size is None:
        return False
    total = n * size
    lo = hi = const
    for v, scale in terms:
        if scale <= 0 or not _int_nonneg(v):
            return False
        ub = _upper_bound(v, at, idom, preds)
        if ub is None:
            return False
        hi += ub * scale
    return lo >= 0 and hi + nbytes <= total


def load_licm(f):
    """a load in a loop from an address set outside it, of memory no store in the loop can reach and no call is
    made in the loop, is read once in front of the loop (when the read cannot leave its object)"""
    from .x64 import size_align
    idom, rpo = dominators(f)
    index = {id(b): k for k, b in enumerate(rpo)}
    preds = preds_map(f)
    loops, by_header = [], {}
    for b in rpo:
        for s in succs(b):
            if id(s) in index and _dominates_via(idom, s, b):
                if id(s) not in by_header:
                    by_header[id(s)] = (s, {id(s)})
                    loops.append(by_header[id(s)])
                body = by_header[id(s)][1]
                body.add(id(b))
                work = [b]
                while work:
                    x = work.pop()
                    if x is s:
                        continue
                    for p in preds[id(x)]:
                        if id(p) not in body and id(p) in index:
                            body.add(id(p))
                            work.append(p)
    loops.sort(key=lambda lb: len(lb[1]))
    changed = False
    for header, body in loops:
        outside = [p for p in preds[id(header)] if id(p) not in body]
        if len(outside) != 1:
            continue
        pre = outside[0]
        t = pre.instructions[-1] if pre.instructions else None
        if t is None or t.opname != "br" or len(t.operands) != 1:
            continue
        blocks = [x for x in f.blocks if id(x) in body]
        if any(_clobbers_all(i) for x in blocks for i in x.instructions):
            continue
        writes = [i.operands[1] for x in blocks for i in x.instructions if i.opname in ("store", "store atomic")]
        defined_in = {id(i) for x in blocks for i in x.instructions}
        for x in blocks:
            for i in list(x.instructions):
                if i.opname != "load":
                    continue
                p = i.operands[0]
                if id(p) in defined_in or any(_may_alias(p, w) for w in writes):
                    continue
                if not _deref(p, size_align(i.type)[0], pre, idom, preds):
                    continue
                x.instructions.remove(i)
                pre.instructions.insert(len(pre.instructions) - 1, i)
                i.parent = pre
                defined_in.discard(id(i))
                changed = True
    return changed


def load_gvn(f):
    """a load of an address read or written before it on every path (the dominator tree, through blocks with one
    predecessor), with no store that may reach it and no call in between, takes that value"""
    idom, rpo = dominators(f)
    preds = preds_map(f)
    children = {id(b): [] for b in rpo}
    for b in rpo[1:]:
        children[id(idom[id(b)])].append(b)
    users = users_map(f)
    changed = False
    # an Apsi function's value slots (__builtin_anx_frame_slots): calls do not write them, except where a pointer
    # into them is given to the call or kept in memory (an argument array): from the lowest such byte on
    frames = {id(i): i for b in f.blocks for i in b.instructions if i.opname == "alloca" and getattr(i, "_anx_frame", False)}
    esc = {}
    if frames:
        for b in f.blocks:
            for i in b.instructions:
                ops = [v for v, _ in i.incomings] if i.opname == "phi" else i.operands
                for j, v in enumerate(ops):
                    if not isinstance(v, Instr) or i.opname in ("load", "getelementptr", "bitcast"):
                        continue
                    if i.opname == "store" and j == 1:
                        continue                                  # (a store into the slots)
                    bo = _byte_offset(v)
                    if bo is None or id(bo[0]) not in frames:
                        continue
                    if i.opname == "store" and j == 0 and bo[1] == 0 and not bo[2]:
                        continue                                  # (the slots made known to the GC: it reads them)
                    if i.opname == "call":
                        continue                                  # (a call given a pointer into the slots writes
                                                                  # them only while it runs: handled at the call)
                    lo = bo[1] if not bo[2] else 0
                    esc[id(bo[0])] = min(esc.get(id(bo[0]), 1 << 60), lo)

    def kept(k):                                                  # a remembered load that a call cannot change
        bo = _byte_offset(_ptr_of[k[0]])
        if bo is None or id(bo[0]) not in frames or bo[2]:
            return False
        return bo[1] + 16 <= esc.get(id(bo[0]), 1 << 60)
    stack = [(f.blocks[0], {})]
    while stack:
        b, avail = stack.pop()
        if len(preds[id(b)]) != 1 or idom[id(b)] is not preds[id(b)][0]:
            avail = {}
        avail = dict(avail)
        for i in list(b.instructions):
            op = i.opname
            if op == "load":
                k = (id(i.operands[0]), str(i.type))
                if k in avail:
                    replace_all(f, i, avail[k], users)
                    b.instructions.remove(i)
                    changed = True
                else:
                    avail[k] = i
            elif op in ("store", "store atomic"):
                v, p = i.operands
                sv = _tsize(v.type)
                avail = {k: x for k, x in avail.items() if not _may_alias(_ptr_of[k[0]], p, _tsize(x.type), sv)} \
                    if avail else {}
                if op == "store":
                    avail[(id(p), str(v.type))] = v
                _ptr_of[id(p)] = p
            elif _clobbers_all(i) or op == "load atomic":
                if frames and op == "call" and not getattr(f, "_anx_returns_twice", False):
                    hit = {}                                      # slots given to the call: from that byte on
                    for v in i.operands:
                        bo = _byte_offset(v) if isinstance(v, Instr) else None
                        if bo is not None and id(bo[0]) in frames:
                            o = bo[1] if not bo[2] else 0
                            hit[id(bo[0])] = min(hit.get(id(bo[0]), 1 << 60), o)

                    def survives(k):
                        if not kept(k):
                            return False
                        bo = _byte_offset(_ptr_of[k[0]])
                        return bo[1] + 16 <= hit.get(id(bo[0]), 1 << 60)
                    avail = {k: x for k, x in avail.items() if survives(k)}
                else:
                    avail = {}
            if op == "load":
                _ptr_of[id(i.operands[0])] = i.operands[0]
        for c in children[id(b)]:
            stack.append((c, avail))
    _ptr_of.clear()
    return changed


_ptr_of = {}
_NO_KEEP = {"memset", "memcpy", "memmove"}


def _bounds(v, at, idom, preds):
    """(lowest, highest) value v can have where block at runs, from the dominating branches on 'v <op> C'"""
    lo, hi = -(1 << 63), (1 << 63) - 1
    d = idom[id(at)]
    while d is not None:
        t = d.instructions[-1] if d.instructions else None
        if t is not None and t.opname == "br" and len(t.operands) == 3 and t.operands[1] is not t.operands[2]:
            c = t.operands[0]
            if isinstance(c, Instr) and c.opname == "icmp" and c.operands[0] is v and \
                    const_int(c.operands[1]) is not None and c.op in ("slt", "sle", "sgt", "sge", "eq"):
                k = sx(const_int(c.operands[1]), c.operands[1].type.width)
                for taken, tgt in ((True, t.operands[1]), (False, t.operands[2])):
                    if _dominates_via(idom, tgt, at) and len(preds[id(tgt)]) == 1:
                        op = c.op if taken else {"slt": "sge", "sle": "sgt", "sgt": "sle", "sge": "slt",
                                                 "eq": None}[c.op]
                        if op == "slt":
                            hi = min(hi, k - 1)
                        elif op == "sle":
                            hi = min(hi, k)
                        elif op == "sgt":
                            lo = max(lo, k + 1)
                        elif op == "sge":
                            lo = max(lo, k)
                        elif op == "eq":
                            lo, hi = max(lo, k), min(hi, k)
        d = idom[id(d)]
    return lo, hi


def _multiple_of(x):
    """m when x is the result of an overflow-checked x * m (m a constant > 1), else 1"""
    if isinstance(x, Instr) and x.opname == "extractvalue" and list(x.__dict__.get("idx") or []) == [0]:
        c = x.operands[0]
        if isinstance(c, Instr) and c.opname == "call" and \
                getattr(c.callee, "name", "") == "llvm.smul.with.overflow.i64":
            for v in c.operands[:2]:
                k = const_int(v)
                if k is not None and 1 < sx(k, 64):
                    return sx(k, 64)
    return 1


def no_overflow(f):
    """x + C / x - C with a range for x (from the branches above) that keeps the result in 64 bits: the overflow
    test is false"""
    idom, rpo = dominators(f)
    preds = preds_map(f)
    changed = False
    safe = set()
    for b in rpo:
        for i in b.instructions:
            if i.opname != "extractvalue" or list(i.__dict__.get("idx") or getattr(i, "indices", []) or []) != [1]:
                continue
            c = i.operands[0]
            if not (isinstance(c, Instr) and c.opname == "call"):
                continue
            n = getattr(c.callee, "name", "")
            if n not in ("llvm.sadd.with.overflow.i64", "llvm.ssub.with.overflow.i64"):
                continue
            x, y = c.operands[:2]
            k = const_int(y)
            if k is None:
                x, y = y, x
                k = const_int(y)
                if k is None or n.startswith("llvm.ssub"):
                    continue
            k = sx(k, 64)
            if n.startswith("llvm.ssub"):
                k = -k
            lo, hi = _bounds(x, c.parent if getattr(c, "parent", None) is not None else b, idom, preds)
            if _int_nonneg(x):
                lo = max(lo, 0)
            m = _multiple_of(x)
            if m > 1:                                 # a checked product x * m: a multiple of m (3x + 1 never
                top = ((1 << 63) - 1) // m * m        # overflows: 2^63 - 1 is not a multiple of 3)
                hi = min(hi, top)
                lo = max(lo, -((1 << 63) // m) * m)
            if -(1 << 63) <= lo + k and hi + k <= (1 << 63) - 1:
                replace_all(f, i, mk_int(i.type, 0))
                safe.add(id(c))
                changed = True
    if safe:                                          # the sum itself: a plain add / sub
        for b in f.blocks:
            for i in b.instructions:
                if i.opname == "extractvalue" and id(i.operands[0]) in safe and \
                        list(i.__dict__.get("idx") or []) == [0]:
                    c = i.operands[0]
                    i.opname = "add" if c.callee.name.startswith("llvm.sadd") else "sub"
                    i.operands = list(c.operands[:2])
                    i.__dict__.pop("idx", None)
    return changed

def _clone_into(f, callee, args, tag):
    """copies of callee's blocks (arguments replaced by `args`); returns (blocks, entry, rets)"""
    m = {id(a): v for a, v in zip(callee.args, args)}
    nb = []
    for b in callee.blocks:
        c = Block(f"{b.name}.{tag}")
        m[id(b)] = c
        nb.append(c)

    def mp(v):
        return m.get(id(v), v)
    pend = []
    for b in callee.blocks:
        c = m[id(b)]
        for i in b.instructions:
            d = dict(i.__dict__)
            d.pop("parent", None)
            n = Instr.__new__(Instr)
            n.__dict__.update(d)
            n.parent = c
            m[id(i)] = n
            c.instructions.append(n)
            pend.append((i, n))
    for i, n in pend:
        if i.opname == "phi":
            n.incomings = [(mp(v), mp(blk)) for v, blk in i.incomings]
        else:
            n.operands = [mp(v) for v in i.operands]
        if "idx" in i.__dict__:
            n.idx = list(i.idx)
    rets = [(m[id(b)], m[id(b)].instructions[-1]) for b in callee.blocks
            if b.instructions and b.instructions[-1].opname == "ret"]
    return nb, nb[0], rets


def iv_checks(f):
    """overflow checks a counting loop cannot fail: for a loop variable p = phi [start, p + 1] that enters the
    body only while p < limit (signed), p + 1 cannot overflow there (p <= limit - 1 <= max - 1), and p - c cannot
    when start - c does not (p only grows). Those checks become plain adds and subtractions."""
    idom, rpo = dominators(f)

    def dominates(a, b):
        while b is not None:
            if b is a:
                return True
            b = idom[id(b)]
        return False
    preds = preds_map(f)
    users = users_map(f)
    changed = False
    MIN = -(1 << 63)
    for h in rpo:
        t = h.instructions[-1] if h.instructions else None
        if t is None or t.opname != "br" or len(t.operands) != 3:
            continue
        cmp, body = t.operands[0], t.operands[1]
        if not (isinstance(cmp, Instr) and cmp.opname == "icmp" and cmp.op == "slt"):
            continue
        p = cmp.operands[0]
        if not (isinstance(p, Instr) and p.opname == "phi" and p.parent is h and len(p.incomings) == 2):
            continue
        if len(preds[id(body)]) != 1 or body is h:
            continue
        start = step = None
        for v, blk in p.incomings:
            if isinstance(v, Instr) and v.opname == "add" and v.operands[0] is p and const_int(v.operands[1]) == 1 \
                    and dominates(h, blk):
                step = v
            elif isinstance(v, Instr) and v.opname == "extractvalue" and list(v.idx) == [0] and \
                    isinstance(v.operands[0], Instr) and v.operands[0].opname == "call" and \
                    getattr(v.operands[0].callee, "name", "").startswith("llvm.sadd.with") and \
                    v.operands[0].operands[0] is p and const_int(v.operands[0].operands[1]) == 1 and dominates(h, blk):
                step = v                                  # (p + 1 still checked: `it += 1` in a while loop)
            else:
                start = v
        if step is None or start is None:
            continue
        k0 = const_int(start)
        k0 = sx(k0, 64) if k0 is not None else None
        for u in list(users.get(id(p), [])):
            if u.opname != "call" or not dominates(body, u.parent):
                continue
            nm = getattr(u.callee, "name", "").split(".")
            if len(nm) < 3 or nm[0] != "llvm" or nm[2] != "with" or u.operands[0] is not p:
                continue
            c = const_int(u.operands[1])
            if c is None:
                continue
            c = sx(c, 64)
            safe = (nm[1] == "sadd" and c in (0, 1)) or (nm[1] == "ssub" and 0 <= c and k0 is not None and
                                                         k0 - c >= MIN)
            if not safe:
                continue
            t64 = p.type
            plain = Instr("add" if nm[1] == "sadd" else "sub", [p, mk_int(t64, c)], t64)
            plain.parent = u.parent
            u.parent.instructions.insert(u.parent.instructions.index(u), plain)
            for e in list(users.get(id(u), [])):
                if e.opname != "extractvalue":
                    continue
                r = plain if list(e.idx) == [0] else Constant(e.type, 0)
                replace_all(f, e, r, users)
                if e in e.parent.instructions:
                    e.parent.instructions.remove(e)
            changed = True
    return changed


_INL = [0]


def _ret_undef(r):
    v = r.operands[0] if r.operands else None
    return v is not None and isinstance(v, Constant) and v.constant is UNDEF


def _err_check(cont):
    """(error block, ok block) when cont is only the test of apsi_err after a call:
    [gep apsi_err 0 0;] load; icmp ne 0; br"""
    ins = cont.instructions
    k = 0
    if k < len(ins) and ins[k].opname == "getelementptr":
        k += 1
    if len(ins) != k + 3:
        return None
    ld, cmp, br = ins[k], ins[k + 1], ins[k + 2]
    if ld.opname != "load" or cmp.opname != "icmp" or br.opname != "br" or len(br.operands) != 3:
        return None
    ptr = ld.operands[0]
    if isinstance(ptr, Instr) and ptr.opname == "getelementptr":
        if ptr.parent is cont and ptr is not ins[0]:
            return None
        base, rest = ptr.operands[0], ptr.operands[1:]
        if not all(const_int(x) == 0 for x in rest):
            return None
    else:
        base = ptr
    if getattr(base, "name", "") != "apsi_err":
        return None
    if cmp.operands[0] is not ld or const_int(cmp.operands[1]) != 0 or br.operands[0] is not cmp:
        return None
    if ins[0].opname == "getelementptr" and ins[0] is not ptr:
        return None
    if cmp.op == "ne":
        return br.operands[1], br.operands[2]
    if cmp.op == "eq":
        return br.operands[2], br.operands[1]
    return None


def inline(f, bodies, limit=400, rec_ok=None):
    """calls of the module's own functions (`bodies`: {id(llvmlite function): Func}) replaced by their body; a
    small recursive function's own calls (rec_ok: the calls f had at first) are opened once, so half the calls
    of a recursion are left (fib: 2 calls do the work of 6)"""
    changed = False
    for _ in range(3):
        done = False
        for b in list(f.blocks):
            for k, call in enumerate(b.instructions):
                if call.opname != "call" or id(call.callee) not in bodies:
                    continue
                callee = bodies[id(call.callee)]
                if callee is f or sum(len(x.instructions) for x in callee.blocks) > limit:
                    continue
                if any(i.opname == "call" and i.callee is call.callee for x in callee.blocks
                       for i in x.instructions):
                    if rec_ok is None or id(call) not in rec_ok or \
                            sum(len(x.instructions) for x in callee.blocks) > 160:
                        continue                      # (recursive)
                    rec_ok.discard(id(call))
                _INL[0] += 1
                n = _INL[0]
                blocks, entry, rets = _clone_into(f, callee, call.operands, f"in{n}")
                cont = Block(f"{b.name}.after{n}")
                cont.instructions = b.instructions[k + 1:]
                for i in cont.instructions:
                    i.parent = cont
                for sb in succs(cont):                # phis that came from b now come from cont
                    for p in sb.instructions:
                        if p.opname == "phi":
                            p.incomings = [(v, cont if blk is b else blk) for v, blk in p.incomings]
                jump = Instr("br", [entry], None)
                jump.parent = b
                b.instructions = b.instructions[:k] + [jump]
                chk = _err_check(cont)
                normal = [(rb, r) for rb, r in rets if not _ret_undef(r)]
                if chk is not None and len(normal) <= 1 and _tn(call.type) != "VoidType":
                    # (a void callee's error returns are `ret void` too: they cannot be told from its normal one
                    # here, so it takes the general way below and the caller's own test of apsi_err)
                    # the caller's "apsi_err set?" test after the call: the callee's error returns go straight to
                    # the caller's error path, its normal return straight on (apsi_err is 0 there)
                    err_b, ok_b = chk
                    for rb, r in rets:
                        dst = err_b if _ret_undef(r) else ok_b
                        j = Instr("br", [dst], None)
                        j.parent = rb
                        rb.instructions[-1] = j
                    for tgt, srcs in ((ok_b, [rb for rb, _ in normal]), (err_b, [rb for rb, r in rets if _ret_undef(r)])):
                        for p in tgt.instructions:
                            if p.opname != "phi":
                                break
                            vals = [v for v, blk in p.incomings if blk is cont]
                            p.incomings = [(v, blk) for v, blk in p.incomings if blk is not cont] + \
                                [(vals[0], sb) for sb in srcs if vals]
                    result = None
                    if _tn(call.type) != "VoidType":
                        result = normal[0][1].operands[0] if normal else Constant(call.type, UNDEF)
                    blocks = blocks                        # (cont is left out: nothing jumps to it)
                    at = f.blocks.index(b) + 1
                    f.blocks[at:at] = blocks
                    if result is not None:
                        replace_all(f, call, result)
                    changed = done = True
                    break
                result = None
                if _tn(call.type) != "VoidType" and rets:
                    if len(rets) == 1:
                        result = rets[0][1].operands[0]
                    else:
                        ph = Instr("phi", [], call.type)
                        ph.incomings = [(r.operands[0], rb) for rb, r in rets]
                        ph.parent = cont
                        cont.instructions.insert(0, ph)
                        result = ph
                for rb, r in rets:
                    j = Instr("br", [cont], None)
                    j.parent = rb
                    rb.instructions[-1] = j
                at = f.blocks.index(b) + 1
                f.blocks[at:at] = blocks + [cont]
                if result is not None:
                    replace_all(f, call, result)
                changed = done = True
                break
            if done:
                break
        if not done:
            break
    return changed


def make_preheader(f, header, outside):
    """a new block that the loop's outside predecessors jump to, and that jumps to the header (header phis take
    the outside values through a phi there)"""
    pre = Block(f"{header.name}.pre")
    for p in [x for x in header.instructions if x.opname == "phi"]:
        out_in = [(v, blk) for v, blk in p.incomings if blk in outside]
        rest = [(v, blk) for v, blk in p.incomings if blk not in outside]
        if len(out_in) == 1 or all(v is out_in[0][0] for v, _ in out_in):
            v = out_in[0][0]
        else:
            q = Instr("phi", [], p.type)
            q.incomings = out_in
            q.parent = pre
            pre.instructions.append(q)
            v = q
        p.incomings = rest + [(v, pre)]
    j = Instr("br", [header], None)
    j.parent = pre
    pre.instructions.append(j)
    for o in outside:
        t = o.instructions[-1]
        t.operands = [pre if x is header else x for x in t.operands]
    f.blocks.insert(f.blocks.index(header), pre)
    return pre


def split_gep(f):
    """getelementptr p, (a + b) over a flat array -> getelementptr (getelementptr p, a), b with b the loop
    variable (a phi): the first part does not change in the inner loop, so it moves out of it"""
    changed = False
    for b in f.blocks:
        for k in range(len(b.instructions) - 1, -1, -1):
            g = b.instructions[k]
            if g.opname != "getelementptr" or len(g.operands) != 2:
                continue
            ix = g.operands[1]
            if not (isinstance(ix, Instr) and ix.opname == "add" and const_int(ix.operands[1]) is None and
                    const_int(ix.operands[0]) is None):
                continue
            x, y = ix.operands

            def counter(v):                           # the loop variable, or it plus / minus a constant (j - 1)
                return isinstance(v, Instr) and (v.opname == "phi" or (
                    v.opname in ("add", "sub") and isinstance(v.operands[0], Instr) and
                    v.operands[0].opname == "phi" and const_int(v.operands[1]) is not None))
            if counter(x) and not counter(y):
                x, y = y, x
            if not counter(y) or counter(x):
                continue
            g1 = Instr("getelementptr", [g.operands[0], x], g.type, source_etype=g.source_etype)
            g1.parent = b
            b.instructions.insert(k, g1)
            g.operands = [g1, y]
            changed = True
    return changed



# ------------------------------------------------------------------------------------- induction variables
def widen_ivs(f):
    """sext(x) of a 32-bit value built by non-wrapping arithmetic (C's signed int: `add nsw`) is the same
    arithmetic on 64-bit values: sext(i * n + j) = sext(i) * sext(n) + sext(j), and a loop counter `i` gets a
    64-bit twin phi. An address computed from 32-bit indices then needs no sign extension in the loop, and the
    32-bit counter (its compare moves to the twin too) is left dead."""
    memo = {}
    users = None
    I64 = None
    for b in f.blocks:
        for i in b.instructions:
            if i.opname == "sext" and _tn(i.type) == "IntType" and i.type.width == 64 and \
                    _tn(i.operands[0].type) == "IntType" and i.operands[0].type.width == 32:
                I64 = i.type
                break
        if I64 is not None:
            break
    if I64 is None:
        return False
    entry = f.blocks[0]

    def place_after(x, n):
        if isinstance(x, Instr):
            blk = x.parent
            ins = blk.instructions
            k = ins.index(x) + 1
            if x.opname == "phi":
                while k < len(ins) and ins[k].opname == "phi":
                    k += 1
        else:                                                 # an argument
            blk, ins, k = entry, entry.instructions, 0
            while k < len(ins) and ins[k].opname in ("phi", "alloca"):
                k += 1
        n.parent = blk
        ins.insert(k, n)
        return n

    def wide(x, depth=0):
        k = id(x)
        if k in memo:
            return memo[k]
        c = const_int(x)
        if c is not None:
            return Constant(I64, sx(c, 32) & ((1 << 64) - 1))
        if isinstance(x, Instr) and depth < 24:
            if x.opname in ("add", "sub", "mul") and getattr(x, "nsw", False):
                a_, b_ = wide(x.operands[0], depth + 1), wide(x.operands[1], depth + 1)
                n = Instr(x.opname, [a_, b_], I64, nsw=True)
                memo[k] = place_after(x, n)
                return n
            if x.opname == "phi":
                n = Instr("phi", [], I64)
                n.incomings = []
                memo[k] = n
                n.parent = x.parent
                x.parent.instructions.insert(x.parent.instructions.index(x) + 1, n)
                n.incomings = [(wide(v, depth + 1), blk) for v, blk in x.incomings]
                return n
        n = Instr("sext", [x], I64)
        memo[k] = place_after(x, n)
        return n

    changed = False
    for b in list(f.blocks):
        for i in list(b.instructions):
            if not (i.opname == "sext" and i.type.width == 64 and _tn(i.operands[0].type) == "IntType"
                    and i.operands[0].type.width == 32):
                continue
            x = i.operands[0]
            if not (isinstance(x, Instr) and (x.opname == "phi" or
                                              x.opname in ("add", "sub", "mul") and getattr(x, "nsw", False))):
                continue
            w = wide(x)
            if w is i:
                continue
            if users is None:
                users = users_map(f)
            replace_all(f, i, w, users)
            b.instructions.remove(i)
            changed = True
    if not changed:
        return False
    for b in f.blocks:                                        # a compare of a widened value: on the twin
        for i in b.instructions:
            if i.opname == "icmp" and i.op in ("<", "<=", ">", ">=", "==", "!=", "slt", "sle", "sgt", "sge", "eq",
                                                "ne") and _tn(i.operands[0].type) == "IntType" and \
                    i.operands[0].type.width == 32:
                x, y = i.operands
                if id(x) in memo or id(y) in memo:
                    i.operands = [wide(x), wide(y)]
    return True


def strip_ptr_casts(f):
    """for the code generator, after the passes: a load or store through a pointer bitcast takes the pointer itself
    (its address mode then folds the getelementptr in); the casts left unused go. (Not done before the passes:
    their memory reasoning tells accesses apart by the pointer they go through.)"""
    def is_cast(v):
        return isinstance(v, Instr) and v.opname == "bitcast" and _tn(v.type) == "PointerType" and \
            _tn(v.operands[0].type) == "PointerType"
    for b in f.blocks:
        for i in b.instructions:
            if i.opname in ("load", "load atomic") and is_cast(i.operands[0]):
                i.operands = [i.operands[0].operands[0]] + i.operands[1:]
            elif i.opname in ("store", "store atomic") and is_cast(i.operands[1]):
                i.operands = [i.operands[0], i.operands[1].operands[0]] + i.operands[2:]
    users = users_map(f)
    for b in f.blocks:
        b.instructions = [i for i in b.instructions if not (is_cast(i) and not users.get(id(i)))]


def scale_gep(f):
    """getelementptr i8, p, x * 8 (C's pointer arithmetic in bytes) -> getelementptr i64, p, x: the scale goes
    into the addressing mode ([p + x*8]) and the multiply disappears"""
    from ..ir import IntType
    changed = False
    for b in f.blocks:
        for g in b.instructions:
            if g.opname != "getelementptr" or len(g.operands) != 2:
                continue
            et = g.source_etype
            if not (_tn(et) == "IntType" and et.width == 8):
                continue
            ix = g.operands[1]
            if not (isinstance(ix, Instr) and ix.type.width == 64):
                continue
            x, c = None, None
            if ix.opname == "mul":
                for p_, q in ((0, 1), (1, 0)):
                    k = const_int(ix.operands[q])
                    if k in (2, 4, 8, 16):
                        x, c = ix.operands[p_], k
                        break
            elif ix.opname == "shl":
                k = const_int(ix.operands[1])
                if k in (1, 2, 3, 4):
                    x, c = ix.operands[0], 1 << k
            if x is None:
                continue
            g.source_etype = IntType(8 * c)
            g.operands = [g.operands[0], x]
            changed = True
    return changed


def tail_dup(f, limit=10):
    """a small block B that several blocks jump to unconditionally (the join after an if / else in a loop), with
    the blocks only it leads to, up to one exit H: each predecessor gets its own copy, so B's phis disappear (each
    copy has its value) and the loop's own phi takes the values straight from each branch"""
    changed = False
    entry = f.blocks[0]
    preds = None
    for b in list(f.blocks):
        if b is entry or b not in f.blocks:
            continue
        if preds is None:                                 # (again only after a change)
            preds = preds_map(f)
        ps = preds[id(b)]
        if not 2 <= len(ps) <= 4 or any(len(p.instructions[-1].operands) != 1 or p.instructions[-1].opname != "br"
                                         for p in ps):
            continue
        region, work = [b], [b]
        inr = {id(b)}
        while work:
            x = work.pop()
            for sb in succs(x):
                if id(sb) in inr or sb is b:
                    continue
                cold = any(i.opname == "store atomic" for i in sb.instructions)   # (an error exit: not copied)
                if not cold and all(id(q) in inr for q in preds[id(sb)]):
                    inr.add(id(sb))
                    region.append(sb)
                    work.append(sb)
        if any(sb is b for x in region for sb in succs(x)):
            continue                                  # a loop inside the region
        exits = {id(sb): sb for x in region for sb in succs(x) if id(sb) not in inr}
        with_phi = [e for e in exits.values() if e.instructions and e.instructions[0].opname == "phi"]
        if len(with_phi) > 1:
            continue                                  # (exits without phis, such as the error exit, are fine)
        size = sum(1 for x in region for i in x.instructions if i.opname != "phi")
        if size > limit or any(i.opname in ("alloca", "phi") and x is not b for x in region for i in x.instructions):
            continue
        h = with_phi[0] if with_phi else None
        users = users_map(f)
        ok = True
        for x in region:
            for i in x.instructions:
                for u in users.get(id(i), []):
                    if id(u.parent) in inr:
                        continue
                    if u.opname == "phi" and u.parent is h and all(blk is not None and (v is not i or id(blk) in inr)
                                                                    for v, blk in u.incomings):
                        continue
                    ok = False
        bphis = [i for i in b.instructions if i.opname == "phi"]
        made = {id(i) for x in region for i in x.instructions}
        for q in bphis:
            if sorted(id(blk) for _, blk in q.incomings) != sorted(id(p) for p in ps):
                ok = False
            # a value made in the region that comes back to B (around a loop through an exit): each copy makes its
            # own, so which one comes back is no longer one value (zlib's adler32: n - k around the inner loop)
            if any(id(v) in made for v, _ in q.incomings):
                ok = False
        if not ok:
            continue
        hadd = []
        for n, p in enumerate(ps):
            m = {}
            for q in bphis:
                m[id(q)] = next(v for v, blk in q.incomings if blk is p)
            clones = []
            for x in region:
                c = Block(f"{x.name}.d{n}")
                m[id(x)] = c
                clones.append(c)
            mp = lambda v: m.get(id(v), v)                # noqa: E731
            pend = []
            for x, c in zip(region, clones):
                for i in x.instructions:
                    if i.opname == "phi" and x is b:
                        continue
                    d = dict(i.__dict__)
                    d.pop("parent", None)
                    ni = Instr.__new__(Instr)
                    ni.__dict__.update(d)
                    ni.parent = c
                    m[id(i)] = ni
                    c.instructions.append(ni)
                    pend.append((i, ni))
            for i, ni in pend:
                if i.opname == "phi":
                    ni.incomings = [(mp(v), mp(blk)) for v, blk in i.incomings]
                else:
                    ni.operands = [mp(v) for v in i.operands]
                if "idx" in i.__dict__:
                    ni.idx = list(i.idx)
            t = p.instructions[-1]
            t.operands = [clones[0]]
            if h is not None:
                for q in h.instructions:
                    if q.opname != "phi":
                        break
                    for v, blk in list(q.incomings):
                        if id(blk) in inr:
                            hadd.append((q, mp(v), mp(blk)))
            at = f.blocks.index(p) + 1
            f.blocks[at:at] = clones
        if h is not None:
            for q in h.instructions:
                if q.opname == "phi":
                    q.incomings = [(v, blk) for v, blk in q.incomings if id(blk) not in inr]
            for q, v, blk in hadd:
                q.incomings.append((v, blk))
        for x in region:
            f.blocks.remove(x)
        changed = True
        preds = None
    return changed


_SPLIT_N = [0]


def split_logic(f):
    """`br (select a, b, false), T, F` (a and b) -> `br a, B2, F; B2: br b, T, F`, and `select a, true, b` (a or b)
    the same way: two jumps the processor predicts on their own, each one fused with its comparison, and a loop's
    own bound (`it < n and ...`) visible to the loop-counter check removal"""
    changed = False
    users = None
    work = list(f.blocks)
    rounds = 0
    while work and rounds < 4 * len(f.blocks) + 64:
        rounds += 1
        b = work.pop(0)
        t = b.instructions[-1] if b.instructions else None
        if t is None or t.opname != "br" or len(t.operands) != 3:
            continue
        c, tb, fb = t.operands
        if not (isinstance(c, Instr) and c.opname == "select" and c.parent is b):
            continue
        a_, x, y = c.operands
        kx, ky = const_int(x), const_int(y)
        # (a or b) or c -> a or (b or c), and the same for `and`: the chain is then split from the left, each new
        # block taking the rest (a single-use inner select only: nothing else sees the regrouping)
        while isinstance(a_, Instr) and a_.opname == "select" and a_.parent is b and (kx == 1 or ky == 0):
            if users is None:
                users = users_map(f)
            p_, px, py = a_.operands
            if len(users.get(id(a_), [])) != 1:
                break
            if kx == 1 and const_int(px) == 1 and const_int(py) is None:        # (p or py) or y
                inner = Instr("select", [py, x, y], c.type)
            elif ky == 0 and const_int(py) == 0 and const_int(px) is None:      # (p and px) and x
                inner = Instr("select", [px, x, y], c.type)
            else:
                break
            inner.parent = b
            b.instructions.insert(b.instructions.index(c), inner)
            b.instructions.remove(a_)
            c.operands = [p_, x, inner] if kx == 1 else [p_, inner, y]
            a_, x, y = c.operands
            users = None
        if y is a_:
            ky = 0                                    # (select a, x, a: a and x)
        if x is a_:
            kx = 1                                    # (select a, a, y: a or y)
        if ky == 0 and kx is None:                    # a and x
            first_t, second, first_f, is_and = None, x, fb, True
        elif kx == 1 and ky is None:                  # a or y
            first_t, second, first_f, is_and = tb, y, None, False
        else:
            continue
        if users is None:
            users = users_map(f)
        if len(users.get(id(c), [])) != 1 or tb is fb:
            continue
        _SPLIT_N[0] += 1                              # (names are labels: each new block its own)
        b2 = Block(f"{b.name}.and{_SPLIT_N[0]}" if is_and else f"{b.name}.or{_SPLIT_N[0]}")
        t2 = Instr("br", [second, tb, fb], None)
        t2.parent = b2
        b2.instructions.append(t2)
        t.operands = [a_, b2, fb] if is_and else [a_, tb, b2]
        b.instructions.remove(c)
        # the second condition's own computation, used nowhere else, moves into b2 (next to its jump)
        if isinstance(second, Instr) and second.parent is b:
            us = users_map(f)
            sink, work = [], [second]
            while work:
                v = work.pop()
                if not (isinstance(v, Instr) and v.parent is b and v.opname not in ("phi", "call", "load", "store")
                        and v not in sink):
                    continue
                if any(u is not t2 and u not in sink for u in us.get(id(v), [])):
                    continue
                sink.append(v)
                work.extend(v.operands)
            for v in sorted(sink, key=b.instructions.index):
                b.instructions.remove(v)
                v.parent = b2
                b2.instructions.insert(len(b2.instructions) - 1, v)
        # the target b no longer reaches directly gets its edge from b2; the shared one gets b2 as well
        moved, shared = (tb, fb) if is_and else (fb, tb)
        for q in moved.instructions:
            if q.opname != "phi":
                break
            q.incomings = [(v, b2 if blk is b else blk) for v, blk in q.incomings]
        for q in shared.instructions:
            if q.opname != "phi":
                break
            q.incomings = q.incomings + [(v, b2) for v, blk in q.incomings if blk is b]
        f.blocks.insert(f.blocks.index(b) + 1, b2)
        users = None
        changed = True
        work[:0] = [b, b2]                           # (a or (b and c) ...: each part split in turn)
    return changed


_SPEC_CALLS = {"sadd", "ssub", "smul", "uadd", "usub", "umul", "fabs"}


def _cold(b):
    return any(i.opname == "store atomic" for i in b.instructions)


def _spec_ok(i):
    """an instruction that may run on a path that does not need it: no memory, no trap, cheap"""
    if i.opname in TRAPS or i.opname in ("phi", "load", "store", "alloca", "fdiv"):
        return False
    if i.opname == "call":
        n = getattr(i.callee, "name", "").split(".")
        return len(n) > 1 and n[0] == "llvm" and n[1] in _SPEC_CALLS
    return i.opname in PURE


def _side(f, h, start, preds):
    """the blocks of one side of h's branch up to the join: [(block, check)] where check is None for the last
    one (br J) or (fail block, NEXT is the true target); returns (chain, join) or None"""
    chain, x = [], start
    while True:
        if len(preds[id(x)]) != 1 or any(not _spec_ok(i) for i in x.instructions[:-1]):
            return None
        t = x.instructions[-1]
        if t.opname != "br":
            return None
        if len(t.operands) == 1:
            chain.append((x, None))
            return chain, t.operands[0]
        c, a, b = t.operands
        if _cold(b) and not _cold(a):
            chain.append((x, (b, True)))
            x = a
        elif _cold(a) and not _cold(b):
            chain.append((x, (a, False)))
            x = b
        else:
            return None
        if len(chain) > 4:
            return None


def if_convert(f, limit=6, checks_ok=False):
    """a short if / else whose sides only compute values (Int checks allowed) becomes straight code: both sides
    computed, the join's values chosen with select (cmov), each side's checks failing only when that side is the
    one taken; a branch the processor cannot predict (collatz: x odd or even) no longer costs"""
    changed = False
    for h in list(f.blocks):
        if h not in f.blocks or not h.instructions:
            continue
        t = h.instructions[-1]
        if t.opname != "br" or len(t.operands) != 3:
            continue
        c, tb, eb = t.operands
        if tb is eb or tb is h or eb is h:
            continue
        preds = preds_map(f)
        sides = []
        for st in (tb, eb):
            r = _side(f, h, st, preds)
            sides.append(r)
        # a triangle: one side goes straight to the join
        if sides[0] is None and sides[1] is not None and sides[1][1] is tb:
            sides[0] = ([], tb)
        if sides[1] is None and sides[0] is not None and sides[0][1] is eb:
            sides[1] = ([], eb)
        if sides[0] is None or sides[1] is None or sides[0][1] is not sides[1][1]:
            continue
        j = sides[0][1]
        if j is h or any(x is j for s in sides for x, _ in s[0]):
            continue
        n = sum(len(x.instructions) - 1 for s in sides for x, _ in s[0])
        if n > limit:
            continue
        if n == 0 and not any(i.opname == "phi" for i in j.instructions):
            continue                                  # (nothing chosen: `if (d < best) {best = d; at = c;}` is
                                                      # all phis, and becomes two selects)
        if not checks_ok and any(ck for s in sides for _, ck in s[0]):
            continue                                  # (combined checks cost more than the branch saves here)
        ends = [s[0][-1][0] if s[0] else h for s in sides]
        jphis = [i for i in j.instructions if i.opname == "phi"]
        if any(len([1 for v, blk in p.incomings if blk is e]) != 1 for p in jphis for e in ends):
            continue
        if any(_cold(fb) and any(i.opname == "phi" for i in fb.instructions)
               for s in sides for _, ck in s[0] if ck for fb in [ck[0]]):
            continue
        # move the sides' values into h, before its branch
        moved = []
        for s in sides:
            for x, _ in s[0]:
                for i in x.instructions[:-1]:
                    i.parent = h
                    moved.append(i)
        h.instructions[-1:-1] = moved
        i1 = c.type
        notc = Instr("xor", [c, mk_int(i1, 1)], i1)
        checks = []
        for k, s in enumerate(sides):
            taken = c if k == 0 else notc
            for x, ck in s[0]:
                if ck is None:
                    continue
                cond = x.instructions[-1].operands[0]
                fail, next_true = ck
                bad = Instr("xor", [cond, mk_int(i1, 1)], i1) if next_true else cond
                checks.append((taken, bad, fail, bad is not cond))
        h.instructions.pop()                          # the old branch
        h.instructions.append(notc)
        notc.parent = h
        cur = h
        for n_, (taken, bad, fail, new_bad) in enumerate(checks):
            if new_bad:
                bad.parent = cur
                cur.instructions.append(bad)
            both = Instr("and", [taken, bad], i1)
            both.parent = cur
            cur.instructions.append(both)
            nxt = Block(f"{h.name}.ck{n_}")
            br = Instr("br", [both, fail, nxt], None)
            br.parent = cur
            cur.instructions.append(br)
            f.blocks.insert(f.blocks.index(cur) + 1, nxt)
            cur = nxt
        for p in jphis:
            vt = next(v for v, blk in p.incomings if blk is ends[0])
            ve = next(v for v, blk in p.incomings if blk is ends[1])
            if vt is ve:
                v = vt
            else:
                v = Instr("select", [c, vt, ve], p.type)
                v.parent = cur
                cur.instructions.append(v)
            p.incomings = [(val, blk) for val, blk in p.incomings if blk is not ends[0] and blk is not ends[1]] + \
                [(v, cur)]
        br = Instr("br", [j], None)
        br.parent = cur
        cur.instructions.append(br)
        for s in sides:
            for x, _ in s[0]:
                f.blocks.remove(x)
        changed = True
    return changed


def hoist_consts(f):
    """float constants a loop compares with, or subtracts / divides from (`4.0 >= s`, `1.0 - x`): one value made
    in the entry block, so the register allocator can keep it in a register over the loop (instead of loading it
    every round)"""
    blocks = f.blocks
    succ = {id(b): succs(b) for b in blocks}
    inloop = set()
    for b in blocks:
        seen, work = set(), list(succ[id(b)])
        while work:
            x = work.pop()
            if id(x) in seen:
                continue
            seen.add(id(x))
            work.extend(succ[id(x)])
        if id(b) in seen:
            inloop.add(id(b))
    if not inloop:
        return False
    entry = blocks[0]
    made = {}
    for b in blocks:
        if id(b) not in inloop:
            continue
        for i in b.instructions:
            if i.opname == "fcmp":
                pos = (0, 1)
            elif i.opname in ("fsub", "fdiv"):
                pos = (0,)
            else:
                continue
            for k in pos:
                c = i.operands[k]
                if not (isinstance(c, Constant) and isinstance(c.constant, float)):
                    continue
                key = struct.pack("<d", c.constant)
                if key not in made:
                    v = Instr("freeze", [c], c.type)
                    v.parent = entry
                    entry.instructions.insert(len(entry.instructions) - 1, v)
                    made[key] = v
                i.operands[k] = made[key]
    return bool(made)


_INLINE_TOTAL = int(os.environ.get("APSI_X64_INLINE_TOTAL", "3000"))   # instructions: no more inlining above it
_INLINE_SMALL = int(os.environ.get("APSI_X64_INLINE_SMALL", "48"))      # ... except of functions this small


def phi_ptr_loads(f):
    """`p = phi [&a, ...], [&b, ...]` read only by loads at the start of its block (C's `c ? x : y` of structs, as
    a_gload's `v unset ? a_gundef(name) : v`): each load becomes a phi of the same load made at the end of each
    predecessor. The locals behind the pointers are then only loaded and stored, so they live in registers."""
    from ..ir import types as T
    users = users_map(f)
    changed = False
    for b in f.blocks:
        phis = [i for i in b.instructions if i.opname == "phi" and _tn(i.type) == "PointerType"]
        if not phis:
            continue
        # where the first store / call of the block is: loads before it see what the predecessors left
        first_effect = len(b.instructions)
        for k, i in enumerate(b.instructions):
            if i.opname in ("store", "store atomic", "call", "atomicrmw", "cmpxchg", "fence"):
                first_effect = k
                break
        at = {id(i): k for k, i in enumerate(b.instructions)}
        for p in phis:
            # the pointers made from p (bitcasts, constant byte offsets) and the loads through them
            offs, work, loads, ok = {id(p): 0}, [p], [], True
            while work and ok:
                q = work.pop()
                for u in users.get(id(q), []):
                    if u.parent is not b or at.get(id(u), 10 ** 9) >= first_effect:
                        ok = False
                    elif u.opname == "bitcast" and u.operands[0] is q and _tn(u.type) == "PointerType":
                        offs[id(u)] = offs[id(q)]
                        work.append(u)
                    elif u.opname == "getelementptr" and u.operands[0] is q and len(u.operands) == 2 and \
                            _tn(getattr(u, "source_etype", None)) == "IntType" and u.source_etype.width == 8 and \
                            const_int(u.operands[1]) is not None:
                        offs[id(u)] = offs[id(q)] + sx(const_int(u.operands[1]), 64)
                        work.append(u)
                    elif u.opname == "load" and u.operands[0] is q and _tn(u.type) in ("IntType", "PointerType",
                                                                                       "DoubleType", "FloatType"):
                        loads.append((u, offs[id(q)]))
                    else:
                        ok = False
                    if not ok:
                        break
            if not ok or not loads or len({id(blk) for _, blk in p.incomings}) != len(p.incomings):
                continue
            preds = [blk for _, blk in p.incomings]
            if any(not blk.instructions or blk.instructions[-1].opname != "br" for blk in preds):
                continue
            i8p = T.PointerType(T.IntType(8))
            new_phis = []
            for ld, off in loads:
                np_ = Instr("phi", [], ld.type, incomings=[])
                np_.parent = b
                for v, blk in p.incomings:
                    term = blk.instructions.pop()
                    base = v
                    if off:
                        c8 = base
                        if str(base.type) != str(i8p):
                            c8 = Instr("bitcast", [base], i8p)
                            c8.parent = blk
                            blk.instructions.append(c8)
                        g = Instr("getelementptr", [c8, Constant(T.IntType(64), off)], i8p,
                                  source_etype=T.IntType(8))
                        g.parent = blk
                        blk.instructions.append(g)
                        base = g
                    pt = T.PointerType(ld.type)
                    if str(base.type) != str(pt):
                        bc = Instr("bitcast", [base], pt)
                        bc.parent = blk
                        blk.instructions.append(bc)
                        base = bc
                    nl = Instr("load", [base], ld.type)
                    nl.parent = blk
                    blk.instructions.append(nl)
                    blk.instructions.append(term)
                    np_.incomings.append((nl, blk))
                new_phis.append(np_)
                replace_all(f, ld, np_, users)
            dead = {id(ld) for ld, _ in loads}
            b.instructions = [i for i in b.instructions if i.opname == "phi"] + new_phis + \
                [i for i in b.instructions if i.opname != "phi" and id(i) not in dead]
            at = {id(i): k for k, i in enumerate(b.instructions)}
            first_effect += len(new_phis) - len(dead)
            users = users_map(f)
            changed = True
    return changed


def _small_struct(t):
    """a literal struct of up to 4 numbers or pointers (C's small structs by value: Apsi's values are two words)"""
    if _tn(t) != "LiteralStructType":
        return None
    el = list(getattr(t, "elements", ()))
    if not 1 <= len(el) <= 4 or not all(_tn(e) in ("IntType", "PointerType", "DoubleType", "FloatType") for e in el):
        return None
    return el


def scalarize_phis(f):
    """phis and selects of small structs whose fields are read (extractvalue) become one phi / select per field: the
    fields live in registers instead of the struct being copied through the frame at every join. The struct itself
    stays where it is still needed whole (a return, a call): what is no longer used goes in simplify"""
    users = users_map(f)
    cand = {}
    for b in f.blocks:
        for i in b.instructions:
            if i.opname in ("phi", "select") and _small_struct(i.type) and \
                    any(u.opname == "extractvalue" and len(u.idx) == 1 for u in users.get(id(i), [])):
                cand[id(i)] = i
    if not cand:
        return False
    parts = {}
    after = {}                                            # id(instr) -> instructions to put right after it
    at_top = {}                                           # id(block) -> phis to put at its start
    entry_first = []
    fill = []

    def zero(t):
        n = _tn(t)
        return Constant(t, 0.0) if n in ("DoubleType", "FloatType") else Constant(t, None if n == "PointerType" else 0)

    def P(v):
        k = id(v)
        if k in parts:
            return parts[k]
        el = _small_struct(v.type)
        if isinstance(v, Constant):
            c = v.constant
            if isinstance(c, (list, tuple)) and len(c) == len(el):
                r = [e if hasattr(e, "type") else Constant(el[j], e) for j, e in enumerate(c)]
            elif c is None:
                r = [zero(t) for t in el]
            else:
                r = [Constant(t, UNDEF) for t in el]
            parts[k] = r
            return r
        if isinstance(v, Instr) and v.opname == "insertvalue" and len(v.idx) == 1 and _small_struct(v.type):
            r = list(P(v.operands[0]))
            r[v.idx[0]] = v.operands[1]
            parts[k] = r
            return r
        if k in cand and v.opname == "phi":
            r = [Instr("phi", [], t, incomings=[]) for t in el]
            for x in r:
                x.parent = v.parent
            at_top.setdefault(id(v.parent), []).extend(r)
            parts[k] = r
            fill.append((v, r))
            return r
        if k in cand and v.opname == "select":
            a, b2 = P(v.operands[1]), P(v.operands[2])
            r = [Instr("select", [v.operands[0], a[j], b2[j]], t) for j, t in enumerate(el)]
            for x in r:
                x.parent = v.parent
            after.setdefault(id(v), []).extend(r)
            parts[k] = r
            return r
        r = [Instr("extractvalue", [v], t, idx=[j]) for j, t in enumerate(el)]   # (the fields of anything else)
        if isinstance(v, Instr):
            for x in r:
                x.parent = v.parent
            if v.opname == "phi":
                at_top.setdefault(id(v.parent), []).extend(r)   # (after every phi of the block: see below)
            else:
                after.setdefault(id(v), []).extend(r)
        else:                                                 # an argument
            for x in r:
                x.parent = f.blocks[0]
            entry_first.extend(r)
        parts[k] = r
        return r
    for v in list(cand.values()):
        P(v)
    while fill:                                               # (incomings: they may name other candidates)
        v, r = fill.pop()
        for val, blk in v.incomings:
            pv = P(val)
            for j, x in enumerate(r):
                x.incomings.append((pv[j], blk))
    for v in cand.values():                                   # the fields read: the new values
        for u in users.get(id(v), []):
            if u.opname == "extractvalue" and len(u.idx) == 1 and u.operands[0] is v:
                replace_all(f, u, parts[id(v)][u.idx[0]], users)
    for b in f.blocks:
        out, top = [], at_top.get(id(b), [])
        phis = [x for x in top if x.opname == "phi"]
        exts = [x for x in top if x.opname != "phi"]
        ins = b.instructions
        k = 0
        while k < len(ins) and ins[k].opname == "phi":
            out.append(ins[k])
            k += 1
        out.extend(phis)
        out.extend(exts)
        if b is f.blocks[0]:
            out.extend(entry_first)
        for i in ins[k:]:
            out.append(i)
            out.extend(after.get(id(i), ()))
        b.instructions = out
    return True


_ROTL = os.environ.get("APSI_X64_ROTL", "1") == "1"


_NARROW = os.environ.get("APSI_X64_NARROW_CMP", "1") == "1"


def narrow_cmps(f):
    """x == c / x != c on a value widened from 8 or 16 bits (a char read and compared, as C does): the compare on
    the narrow value (one cmp of a byte; the widening goes when nothing else uses it)"""
    if not _NARROW:
        return False
    done = False
    for b in f.blocks:
        for i in b.instructions:
            if i.opname != "icmp" or getattr(i, "op", None) not in ("==", "!=", "eq", "ne"):
                continue
            x, y = i.operands
            if const_int(x) is not None and getattr(y, "opname", None) in ("sext", "zext"):
                x, y = y, x
            if getattr(x, "opname", None) not in ("sext", "zext"):
                continue
            c = const_int(y)
            src = x.operands[0]
            if c is None or _tn(src.type) != "IntType" or src.type.width not in (8, 16) or \
                    _tn(x.type) != "IntType":
                continue
            w, W = src.type.width, x.type.width
            v = sx(c, W) if x.opname == "sext" else c
            lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if x.opname == "sext" else (0, (1 << w) - 1)
            if not (lo <= v <= hi):
                continue
            i.operands = [src, mk_int(src.type, v)]
            done = True
    return done


def rotates(f):
    """(x << c) | (x >> (w - c)) (and with the two sides the other way round, or ^ / + for |): one rotate,
    "rotl" x, c; the shifts are left to dead-code removal"""
    if not _ROTL:
        return False
    done = False
    for b in f.blocks:
        for i in b.instructions:
            if i.opname not in ("or", "xor", "add") or _tn(i.type) != "IntType" or i.type.width not in (32, 64):
                continue
            w = i.type.width
            x, y = i.operands
            if getattr(x, "opname", None) == "lshr":
                x, y = y, x
            if getattr(x, "opname", None) != "shl" or getattr(y, "opname", None) != "lshr" or \
                    x.operands[0] is not y.operands[0]:
                continue
            c, d = const_int(x.operands[1]), const_int(y.operands[1])
            if c is None or d is None or not (0 < c < w) or c + d != w:
                continue
            i.opname = "rotl"
            i.operands = [x.operands[0], mk_int(i.type, c)]
            done = True
    return done


def optimize(f, bodies=None, skip_extra=None, quick=False):
    """the passes, in order; returns f (changed in place). quick: a large function (C code): the passes that pay
    on every function (mem2reg, folding, one value numbering) and no inlining into it"""
    if quick:
        f.optional_done = set()
        vectors_to_memory(f)
        simplify(f)
        if "split_slots" not in set(os.environ.get("APSI_X64_SKIP", "").split(",")):
            split_slots(f)
        mem2reg(f)
        simplify(f)
        scale_gep(f)
        gvn(f)
        rotates(f)
        narrow_cmps(f)
        simplify(f)
        for b in f.blocks:
            for i in b.instructions:
                i.parent = b
        return f
    if bodies is not None:
        rec_ok = {id(i) for b in f.blocks for i in b.instructions if i.opname == "call"} \
            if os.environ.get("APSI_X64_RECINL", "1") != "0" else None
        rounds = 0
        while sum(len(b.instructions) for b in f.blocks) < _INLINE_TOTAL and rounds < 16 and \
                inline(f, bodies, rec_ok=rec_ok):            # (bounded: chains of calls must not grow without end)
            rounds += 1
        # a large function still takes the bodies of tiny ones (a random-number step, a clamp): a call costs more
        # than them, and saving the caller's registers around it more again
        while sum(len(b.instructions) for b in f.blocks) < 8 * _INLINE_TOTAL and rounds < 20 and \
                inline(f, bodies, limit=_INLINE_SMALL):
            rounds += 1
    skip = set(os.environ.get("APSI_X64_SKIP", "").split(",")) | set(skip_extra or ())   # (passes left out)
    f.optional_done = set()                           # the optional passes that changed something
    vectors_to_memory(f)
    simplify(f)
    if "phi_ptr_loads" not in skip and phi_ptr_loads(f):
        simplify(f)
    if "split_slots" not in skip:
        split_slots(f)
    mem2reg(f)
    simplify(f)
    if "scalarize_phis" not in skip and scalarize_phis(f):
        simplify(f)
    if "split_logic" not in skip and split_logic(f):
        simplify(f)
    if "known_conditions" not in skip and known_conditions(f):
        simplify(f)
    if "widen_ivs" not in skip and widen_ivs(f):
        simplify(f)
    if "scale_gep" not in skip:
        scale_gep(f)
    if "split_gep" not in skip:
        split_gep(f)
    for _ in range(4):
        a = simplify(f)
        b = gvn(f) if "gvn" not in skip else False
        c = licm(f) if "licm" not in skip else False
        d = iv_checks(f) if "iv_checks" not in skip else False
        if "no_overflow" not in skip and no_overflow(f):
            d = True
        if "load_gvn" not in skip and load_gvn(f):
            d = True
        if "load_licm" not in skip and load_licm(f):
            f.optional_done.add("load_licm")
            d = True
        if "known_conditions" not in skip and known_conditions(f):
            d = True
        if not (a or b or c or d):
            break
    if os.environ.get("APSI_X64_IFCONV", "1") != "0" and "if_convert" not in skip and \
            if_convert(f, limit=12 if os.environ.get("APSI_X64_IFCK", "0") == "1" else 6,
                       checks_ok=os.environ.get("APSI_X64_IFCK", "0") == "1"):
        f.optional_done.add("if_convert")
        simplify(f)
        gvn(f)
    if os.environ.get("APSI_X64_TAILDUP", "1") != "0" and "tail_dup" not in skip and tail_dup(f):
        f.optional_done.add("tail_dup")
        simplify(f)
    rotates(f)
    narrow_cmps(f)
    simplify(f)
    if os.environ.get("APSI_X64_HOISTC", "1") != "0" and "hoist_consts" not in skip and hoist_consts(f):
        f.optional_done.add("hoist_consts")
    for b in f.blocks:
        for i in b.instructions:
            i.parent = b
    return f


def loop_depths(f):
    """{id(block): how many loops it is in}"""
    idom, rpo = dominators(f)
    preds = preds_map(f)
    depth = {id(b): 0 for b in f.blocks}
    index = {id(b) for b in rpo}
    heads = {}
    for b in rpo:
        for s_ in succs(b):
            if id(s_) in index and _dominates_via(idom, s_, b):
                body = heads.setdefault(id(s_), {id(s_)})
                work = [b]
                while work:
                    x = work.pop()
                    if id(x) in body:
                        continue
                    body.add(id(x))
                    work.extend(p for p in preds[id(x)] if id(p) in index)
    for body in heads.values():
        for k in body:
            depth[k] = depth.get(k, 0) + 1
    return depth
