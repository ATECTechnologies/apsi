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

PURE = {"add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "icmp", "fcmp", "fadd", "fsub", "fmul",
        "fdiv", "select", "zext", "sext", "trunc", "bitcast", "ptrtoint", "inttoptr", "sitofp", "fptosi", "uitofp",
        "fptoui", "extractvalue", "insertvalue", "getelementptr", "phi", "freeze", "fneg", "sdiv", "srem", "udiv",
        "urem"}
TRAPS = {"sdiv", "srem", "udiv", "urem"}
PURE_CALLS = {"sadd", "ssub", "smul", "uadd", "usub", "umul", "sqrt", "fabs", "floor", "ceil", "trunc", "round",
              "rint", "nearbyint", "minnum", "maxnum", "copysign", "fma", "exp", "log", "sin", "cos", "pow",
              "exp2", "log2", "log10"}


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
        return self.operands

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
            if op in ("extractvalue", "insertvalue"):
                kw["idx"] = list(ins.indices)
            if op == "call":
                kw["callee"] = ins.callee
            if op in ("store atomic", "load atomic"):
                kw["ordering"] = getattr(ins, "ordering", "seq_cst")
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
        elif ins.opname in ("ret", "ret void"):
            rv = ins.return_value if hasattr(ins, "return_value") else (ins.operands[0] if ins.operands else None)
            ni.operands = [val(rv)] if rv is not None else []
        else:
            ni.operands = [vals[id(o)] if _tn(o) == "Block" else val(o) for o in ins.operands]
    return Func(fn.name, fn.linkage, args, blocks)


# ------------------------------------------------------------------------------------------------- utilities
def succs(b):
    t = b.instructions[-1] if b.instructions else None
    if t is None or t.opname != "br":
        return []
    return [o for o in t.operands if isinstance(o, Block)]


def preds_map(f):
    p = {id(b): [] for b in f.blocks}
    for b in f.blocks:
        for s in succs(b):
            if b not in p[id(s)]:
                p[id(s)].append(b)
    return p


def operands_of(i):
    return [v for v, _ in i.incomings] if i.opname == "phi" else i.operands


def users_map(f):
    u = {}
    for b in f.blocks:
        for i in b.instructions:
            for v in operands_of(i):
                u.setdefault(id(v), []).append(i)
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
    """(idom: {id(block): block or None}, order: reverse postorder blocks) of the blocks reachable from entry"""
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
            for u in users.get(id(i), []):
                if u.opname == "load" and u.operands[0] is i and u.type is not None:
                    continue
                if u.opname == "store" and u.operands[1] is i and u.operands[0] is not i:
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
def _fold(i):
    """a constant or an existing value equal to instruction i, or None"""
    op = i.opname
    t = i.type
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
    if op in ("zext", "sext", "trunc", "bitcast", "freeze") and isinstance(i.operands[0], Instr) and \
            i.operands[0].type is t:
        return None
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
    users = users_map(f)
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
            for p in comp:
                replace_all(f, p, first, users)
                p.parent.instructions.remove(p)
            changed = True
    return changed


def simplify(f):
    """fold, remove dead code and unreachable blocks, straighten branches; to a fixed point"""
    changed_any = False
    while True:
        changed = False
        users = users_map(f)
        for b in f.blocks:
            for i in list(b.instructions):
                r = _fold(i)
                if isinstance(r, tuple):                  # a new instruction in its place
                    n = r[1]
                    n.parent = b
                    b.instructions.insert(b.instructions.index(i), n)
                    r = n
                if r is not None and r is not i:
                    replace_all(f, i, r, users)
                    b.instructions.remove(i)
                    changed = True
        # branches on constants
        for b in f.blocks:
            t = b.instructions[-1] if b.instructions else None
            if t is not None and t.opname == "br" and len(t.operands) == 3:
                c = const_int(t.operands[0])
                if c is None and t.operands[1] is t.operands[2]:
                    c = 1
                if c is not None:
                    keep, drop = (t.operands[1], t.operands[2]) if c else (t.operands[2], t.operands[1])
                    t.operands = [keep]
                    if drop is not keep:
                        for p in drop.instructions:
                            if p.opname == "phi":
                                p.incomings = [(v, blk) for v, blk in p.incomings if blk is not b]
                    changed = True
        # unreachable blocks
        _, rpo = dominators(f)
        reach = {id(x) for x in rpo}
        if len(reach) != len(f.blocks):
            dead = [x for x in f.blocks if id(x) not in reach]
            for x in f.blocks:
                for p in x.instructions:
                    if p.opname == "phi":
                        p.incomings = [(v, blk) for v, blk in p.incomings if id(blk) in reach]
            f.blocks = [x for x in f.blocks if id(x) in reach]
            changed = True
            del dead
        # dead code, mark and sweep: what a side effect, a branch or a return needs is live, the rest goes
        # (including cycles of phis that only feed each other, such as a variable reassigned in every iteration)
        live = set()
        work = []
        for b in f.blocks:
            for i in b.instructions:
                if not (is_pure(i) or i.opname in ("load", "alloca")) or _tn(i.type) == "VoidType":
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
        for b in f.blocks:
            for i in b.instructions:
                i.parent = b
        if phi_sccs(f):
            changed = True
        if jump_thread(f):
            changed = True
        if not changed:
            return changed_any
        changed_any = True


def jump_thread(f):
    """a block that only decides where to go from its phis (`phi; icmp phi, constant; br`): a predecessor whose
    phi value makes the decision known jumps straight to that target (the arena free loops that start empty)"""
    changed = False
    preds = preds_map(f)
    users = None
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
        if users is None:
            users = users_map(f)
        if len(users.get(id(cmp), [])) != 1:
            continue
        phi_users = [u for p in phis for u in users.get(id(p), []) if u is not cmp]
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
            # the phis must not be needed anywhere the new edge leads without passing through b
            seen, work = {id(b)}, [tgt]
            while work:
                z = work.pop()
                if id(z) in seen:
                    continue
                seen.add(id(z))
                work.extend(succs(z))
            if any(id(u.parent) in seen and u.parent is not b for u in phi_users if u.opname != "phi") or \
                    any(u.opname == "phi" and u.parent is tgt for u in phi_users):
                continue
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
            preds = preds_map(f)
            users = None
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
        f.blocks.remove(s)
        preds = preds_map(f)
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
            ops.append(("k", str(v.type), c if isinstance(c, (int, float, type(None))) else id(v)))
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
        for i in list(b.instructions):
            k = _key(i)
            if k is None:
                continue
            if k in table:
                replace_all(f, i, table[k], users)
                b.instructions.remove(i)
                changed = True
            else:
                table[k] = i
                added.append(k)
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
    for b in rpo:
        for s in succs(b):
            if id(s) in index and dominates(s, b):    # back edge b -> s: s is a loop header
                body = {id(s), id(b)}
                work = [b]
                while work:
                    x = work.pop()
                    if x is s:
                        continue
                    for p in preds[id(x)]:
                        if id(p) not in body and id(p) in index:
                            body.add(id(p))
                            work.append(p)
                loops.append((s, body))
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


def inline(f, bodies, limit=400):
    """calls of the module's own functions (`bodies`: {id(llvmlite function): Func}) replaced by their body"""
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
                    continue                          # (recursive)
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
            if isinstance(x, Instr) and x.opname == "phi" and not (isinstance(y, Instr) and y.opname == "phi"):
                x, y = y, x
            if not (isinstance(y, Instr) and y.opname == "phi"):
                continue
            g1 = Instr("getelementptr", [g.operands[0], x], g.type, source_etype=g.source_etype)
            g1.parent = b
            b.instructions.insert(k, g1)
            g.operands = [g1, y]
            changed = True
    return changed


def tail_dup(f, limit=10):
    """a small block B that several blocks jump to unconditionally (the join after an if / else in a loop), with
    the blocks only it leads to, up to one exit H: each predecessor gets its own copy, so B's phis disappear (each
    copy has its value) and the loop's own phi takes the values straight from each branch"""
    changed = False
    entry = f.blocks[0]
    for b in list(f.blocks):
        if b is entry or b not in f.blocks:
            continue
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
        for q in bphis:
            if sorted(id(blk) for _, blk in q.incomings) != sorted(id(p) for p in ps):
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
    return changed


def optimize(f, bodies=None):
    """the passes, in order; returns f (changed in place)"""
    if bodies is not None:
        while inline(f, bodies):
            pass
    simplify(f)
    mem2reg(f)
    simplify(f)
    split_gep(f)
    for _ in range(4):
        a = simplify(f)
        b = gvn(f)
        c = licm(f)
        d = iv_checks(f) if not os.environ.get("NOIV") else False
        if not (a or b or c or d):
            break
    if os.environ.get("APSI_X64_TAILDUP", "1") != "0" and tail_dup(f):
        simplify(f)
    simplify(f)
    for b in f.blocks:
        for i in b.instructions:
            i.parent = b
    return f
