"""ANX for AArch64 (ARM 64-bit): LLVM IR (Apsi's own IR builder) to an ELF object file, in Python, with no LLVM.

The same optimizer as the x86-64 back end (x64opt: inlining, mem2reg, folding, value numbering, loop-invariant code,
load motion, range-based check removal) runs first; this module only selects AArch64 instructions, allocates
registers and writes the object.

Conventions (AAPCS64): x0-x7 / d0-d7 arguments and results, x19-x28 and d8-d15 kept by callees, x18 never used
(the platform register on Apple and Windows), x29 frame pointer, x30 link register.

Registers here:
  values (linear scan):   x9-x14, x19-x28        d20-d31, d8-d15
  scratch:                x15 x16 x17            d16 d17 d18
Values live across a call only take x19-x28 / d8-d15. Aggregates ({i64, i1}, list views ...) live in the frame.
"""
import struct

from .x64 import Unsupported, size_align, field_offset, _slot, _tn, _is_int, _is_dbl, _is_ptr, _scalar_int

S0, S1, S2 = 16, 17, 15                  # integer scratch
XI = 8                                   # scratch for big immediates and far frame offsets
F0, F1, F2 = 16, 17, 18                  # float scratch
FP, LR, SP, ZR = 29, 30, 31, 31
POOL_I = [9, 10, 11, 12, 13, 14]
POOL_IC = [19, 20, 21, 22, 23, 24, 25, 26, 27, 28]
POOL_F = list(range(20, 32))
POOL_FC = [8, 9, 10, 11, 12, 13, 14, 15]

COND = {"eq": 0, "ne": 1, "hs": 2, "lo": 3, "mi": 4, "pl": 5, "vs": 6, "vc": 7, "hi": 8, "ls": 9, "ge": 10,
        "lt": 11, "gt": 12, "le": 13, "al": 14}
ICMP = {"eq": "eq", "ne": "ne", "slt": "lt", "sle": "le", "sgt": "gt", "sge": "ge", "ult": "lo", "ule": "ls",
        "ugt": "hi", "uge": "hs"}
# fcmp after FCMP: one condition, or two that are or-ed
FCMP = {"oeq": ("eq",), "ogt": ("gt",), "oge": ("ge",), "olt": ("mi",), "ole": ("ls",), "ord": ("vc",),
        "uno": ("vs",), "une": ("ne",), "ugt": ("hi",), "uge": ("pl",), "ult": ("lt",), "ule": ("le",),
        "one": ("mi", "gt"), "ueq": ("eq", "vs"), "true": ("al",), "false": None}
INV = {"eq": "ne", "ne": "eq", "hs": "lo", "lo": "hs", "mi": "pl", "pl": "mi", "vs": "vc", "vc": "vs",
       "hi": "ls", "ls": "hi", "ge": "lt", "lt": "ge", "gt": "le", "le": "gt"}
_CFUN = {"exp": "exp", "log": "log", "sin": "sin", "cos": "cos", "pow": "pow", "exp2": "exp2", "log2": "log2",
         "log10": "log10"}
_FRINT = {"floor": 0x1E654000, "ceil": 0x1E64C000, "trunc": 0x1E65C000, "round": 0x1E664000,
          "rint": 0x1E674000, "nearbyint": 0x1E67C000, "roundeven": 0x1E644000}


def _is_flt(t):
    return _tn(t) == "FloatType"


def _is_fp(t):
    return _is_dbl(t) or _is_flt(t)


def _scalar(t):
    return _scalar_int(t) or _is_fp(t)


def _bitmask_imm(v):
    """(N, immr, imms) of a 64-bit logical immediate, or None"""
    v &= (1 << 64) - 1
    if v in (0, (1 << 64) - 1):
        return None
    for size in (2, 4, 8, 16, 32, 64):
        mask = (1 << size) - 1
        e = v & mask
        if any(((v >> k) & mask) != e for k in range(size, 64, size)):
            continue
        # e must be a rotated run of ones
        for r in range(size):
            rot = ((e >> r) | (e << (size - r))) & mask      # rotate right by r
            ones = 0
            while ones < size and (rot >> ones) & 1:
                ones += 1
            if ones and rot == (1 << ones) - 1 and ones < size:
                immr = (size - r) % size
                imms = ((~(size - 1) << 1) & 0x3F) | (ones - 1)
                n = 1 if size == 64 else 0
                return n, immr, imms & 0x3F
        return None
    return None


class Asm:
    def __init__(self):
        self.w = []                     # 32-bit words
        self.labels = {}
        self.fix = []                   # (word index, label, kind)
        self.relocs = []                # (byte offset, symbol, type, addend)

    def e(self, x):
        self.w.append(x & 0xFFFFFFFF)

    def pos(self):
        return len(self.w)

    def label(self, name):
        self.labels[name] = len(self.w)

    # ---- moves and arithmetic
    def mov(self, d, s):
        if d != s:
            if d == SP or s == SP:
                self.e(0x91000000 | (s << 5) | d)            # add d, s, #0
            else:
                self.e(0xAA0003E0 | (s << 16) | d)           # orr d, xzr, s

    def movi(self, d, v):
        v &= (1 << 64) - 1
        if v == 0:
            self.e(0xAA1F03E0 | d)                           # mov d, xzr
            return
        nv = (~v) & ((1 << 64) - 1)
        halves = [(v >> (16 * k)) & 0xFFFF for k in range(4)]
        nhalves = [(nv >> (16 * k)) & 0xFFFF for k in range(4)]
        bm = _bitmask_imm(v)
        if sum(h != 0 for h in halves) > 1 and bm is not None and sum(h != 0 for h in nhalves) > 1:
            n, r, s = bm
            self.e(0xB2000000 | (n << 22) | (r << 16) | (s << 10) | (ZR << 5) | d)   # orr d, xzr, #imm
            return
        if sum(h != 0xFFFF for h in halves) < sum(h != 0 for h in halves):
            first = True
            for k in range(4):
                if nhalves[k] != 0 or (first and k == 3):
                    pass
            # movn then movk
            k0 = next((k for k in range(4) if halves[k] != 0xFFFF), 0)
            self.e(0x92800000 | (k0 << 21) | (nhalves[k0] << 5) | d)
            for k in range(4):
                if k != k0 and halves[k] != 0xFFFF:
                    self.e(0xF2800000 | (k << 21) | (halves[k] << 5) | d)
            return
        k0 = next(k for k in range(4) if halves[k] != 0)
        self.e(0xD2800000 | (k0 << 21) | (halves[k0] << 5) | d)
        for k in range(k0 + 1, 4):
            if halves[k]:
                self.e(0xF2800000 | (k << 21) | (halves[k] << 5) | d)

    def rrr(self, base, d, n, m, shift=0, stype=0):
        self.e(base | (stype << 22) | (m << 16) | (shift << 10) | (n << 5) | d)

    def add(self, d, n, m, lsl=0):
        self.rrr(0x8B000000, d, n, m, lsl)

    def sub(self, d, n, m):
        self.rrr(0xCB000000, d, n, m)

    def addi(self, d, n, v):
        """d = n + v (n, d may be sp); any v"""
        if v == 0:
            self.mov(d, n)
            return
        if v < 0:
            return self.subi(d, n, -v)
        if v < 4096:
            self.e(0x91000000 | (v << 10) | (n << 5) | d)
        elif v < (1 << 24) and v & 0xFFF == 0:
            self.e(0x91400000 | ((v >> 12) << 10) | (n << 5) | d)
        elif v < (1 << 24):
            self.e(0x91400000 | ((v >> 12) << 10) | (n << 5) | d)
            self.e(0x91000000 | ((v & 0xFFF) << 10) | (d << 5) | d)
        else:
            self.movi(XI, v)
            self.e(0x8B206000 | (XI << 16) | (n << 5) | d)   # add d, n, x8, uxtx (sp-safe)

    def subi(self, d, n, v):
        if v == 0:
            self.mov(d, n)
            return
        if v < 0:
            return self.addi(d, n, -v)
        if v < 4096:
            self.e(0xD1000000 | (v << 10) | (n << 5) | d)
        elif v < (1 << 24):
            self.e(0xD1400000 | ((v >> 12) << 10) | (n << 5) | d)
            if v & 0xFFF:
                self.e(0xD1000000 | ((v & 0xFFF) << 10) | (d << 5) | d)
        else:
            self.movi(XI, v)
            self.e(0xCB206000 | (XI << 16) | (n << 5) | d)   # sub d, n, x8, uxtx

    def cmp(self, n, m):
        self.rrr(0xEB000000, ZR, n, m)

    def cmpi(self, n, v):
        if 0 <= v < 4096:
            self.e(0xF1000000 | (v << 10) | (n << 5) | ZR)
        elif -4096 < v < 0:
            self.e(0xB1000000 | ((-v) << 10) | (n << 5) | ZR)  # cmn
        else:
            self.movi(XI, v)
            self.cmp(n, XI)

    def logic(self, op, d, n, m):
        self.rrr({"and": 0x8A000000, "or": 0xAA000000, "xor": 0xCA000000}[op], d, n, m)

    def logici(self, op, d, n, v):
        bm = _bitmask_imm(v)
        if bm is None:
            self.movi(XI, v)
            return self.logic(op, d, n, XI)
        nn, r, s = bm
        base = {"and": 0x92000000, "or": 0xB2000000, "xor": 0xD2000000}[op]
        self.e(base | (nn << 22) | (r << 16) | (s << 10) | (n << 5) | d)

    def tsti(self, n, v):
        bm = _bitmask_imm(v)
        if bm is None:
            self.movi(XI, v)
            self.rrr(0xEA000000, ZR, n, XI)
            return
        nn, r, s = bm
        self.e(0xF2000000 | (nn << 22) | (r << 16) | (s << 10) | (n << 5) | ZR)   # ands xzr, n, #imm

    def mul(self, d, n, m):
        self.e(0x9B007C00 | (m << 16) | (n << 5) | d)

    def msub(self, d, n, m, a):
        self.e(0x9B008000 | (m << 16) | (a << 10) | (n << 5) | d)

    def smulh(self, d, n, m):
        self.e(0x9B407C00 | (m << 16) | (n << 5) | d)

    def umulh(self, d, n, m):
        self.e(0x9BC07C00 | (m << 16) | (n << 5) | d)

    def sdiv(self, d, n, m):
        self.e(0x9AC00C00 | (m << 16) | (n << 5) | d)

    def udiv(self, d, n, m):
        self.e(0x9AC00800 | (m << 16) | (n << 5) | d)

    def shiftv(self, op, d, n, m):
        self.e({"shl": 0x9AC02000, "lshr": 0x9AC02400, "ashr": 0x9AC02800}[op] | (m << 16) | (n << 5) | d)

    def shifti(self, op, d, n, s):
        s &= 63
        if op == "shl":
            self.e(0xD3400000 | (((-s) & 63) << 16) | ((63 - s) << 10) | (n << 5) | d)
        elif op == "lshr":
            self.e(0xD3400000 | (s << 16) | (63 << 10) | (n << 5) | d)
        else:
            self.e(0x93400000 | (s << 16) | (63 << 10) | (n << 5) | d)

    def sext(self, d, n, bits):
        self.e(0x93400000 | (0 << 16) | ((bits - 1) << 10) | (n << 5) | d)   # sbfm d, n, #0, #bits-1

    def zext(self, d, n, bits):
        self.e(0xD3400000 | (0 << 16) | ((bits - 1) << 10) | (n << 5) | d)   # ubfm d, n, #0, #bits-1

    def csel(self, d, n, m, cond):
        self.e(0x9A800000 | (m << 16) | (COND[cond] << 12) | (n << 5) | d)

    def cset(self, d, cond):
        self.e(0x9A9F07E0 | ((COND[cond] ^ 1) << 12) | d)

    # ---- memory
    _LD = {8: (0xF9400000, 0xF8400000, 3), 4: (0xB9400000, 0xB8400000, 2), 2: (0x79400000, 0x78400000, 1),
           1: (0x39400000, 0x38400000, 0)}
    _ST = {8: (0xF9000000, 0xF8000000, 3), 4: (0xB9000000, 0xB8000000, 2), 2: (0x79000000, 0x78000000, 1),
           1: (0x39000000, 0x38000000, 0)}
    _FLD = {8: (0xFD400000, 0xFC400000, 3), 4: (0xBD400000, 0xBC400000, 2)}
    _FST = {8: (0xFD000000, 0xFC000000, 3), 4: (0xBD000000, 0xBC000000, 2)}

    def _mem(self, table, size, t, base, off):
        uo, un, sh = table[size]
        if off >= 0 and off % (1 << sh) == 0 and (off >> sh) < 4096:
            self.e(uo | ((off >> sh) << 10) | (base << 5) | t)
        elif -256 <= off < 256:
            self.e(un | ((off & 0x1FF) << 12) | (base << 5) | t)
        else:
            self.addi(XI, base, off)
            self.e(uo | (XI << 5) | t)

    def ldr(self, t, base, off, size=8):
        self._mem(self._LD, size, t, base, off)

    def str_(self, t, base, off, size=8):
        self._mem(self._ST, size, t, base, off)

    def fldr(self, t, base, off, size=8):
        self._mem(self._FLD, size, t, base, off)

    def fstr(self, t, base, off, size=8):
        self._mem(self._FST, size, t, base, off)

    def ldr_idx(self, t, base, idx, size, fp=False):
        """t = [base + idx << log2(size)]"""
        sh = {8: 3, 4: 2, 2: 1, 1: 0}[size]
        if fp:
            op = {8: 0xFC607800, 4: 0xBC607800}[size]
        else:
            op = {8: 0xF8607800, 4: 0xB8607800, 2: 0x78607800, 1: 0x38607800}[size]
            if size == 1:
                op = 0x38607800 & ~(1 << 12)       # (no shift for bytes: S=0)
        self.e(op | (idx << 16) | (base << 5) | t)

    def str_idx(self, t, base, idx, size, fp=False):
        if fp:
            op = {8: 0xFC207800, 4: 0xBC207800}[size]
        else:
            op = {8: 0xF8207800, 4: 0xB8207800, 2: 0x78207800, 1: 0x38207800}[size]
            if size == 1:
                op = 0x38207800 & ~(1 << 12)
        self.e(op | (idx << 16) | (base << 5) | t)

    def stlr(self, t, base):
        self.e(0xC89FFC00 | (base << 5) | t)

    # ---- floating point (d: 64-bit, s: 32-bit)
    def fop(self, op, d, n, m, single=False):
        base = {"fadd": 0x1E602800, "fsub": 0x1E603800, "fmul": 0x1E600800, "fdiv": 0x1E601800,
                "fmaxnm": 0x1E606800, "fminnm": 0x1E607800}[op]
        if single:
            base &= ~(1 << 22)
        self.e(base | (m << 16) | (n << 5) | d)

    def f1(self, base, d, n, single=False):
        if single:
            base &= ~(1 << 22)
        self.e(base | (n << 5) | d)

    def fmov(self, d, n, single=False):
        self.f1(0x1E604000, d, n, single)

    def fcmp(self, n, m, single=False):
        self.e((0x1E602000 & ~((1 << 22) if single else 0)) | (m << 16) | (n << 5))

    def fmov_from_x(self, d, n):
        self.e(0x9E670000 | (n << 5) | d)

    def fmov_to_x(self, d, n):
        self.e(0x9E660000 | (n << 5) | d)

    def fcsel(self, d, n, m, cond, single=False):
        self.e((0x1E600C00 & ~((1 << 22) if single else 0)) | (m << 16) | (COND[cond] << 12) | (n << 5) | d)

    # ---- control
    def b(self, lab):
        self.fix.append((self.pos(), lab, "b"))
        self.e(0x14000000)

    def bcond(self, cond, lab):
        self.fix.append((self.pos(), lab, "bc"))
        self.e(0x54000000 | COND[cond])

    def cbz(self, r, lab, nz=False):
        self.fix.append((self.pos(), lab, "bc"))
        self.e((0xB5000000 if nz else 0xB4000000) | r)

    def bl_label(self, lab):
        self.fix.append((self.pos(), lab, "b"))
        self.e(0x94000000)

    def bl_sym(self, sym):
        self.relocs.append((4 * self.pos(), sym, 283, 0))     # R_AARCH64_CALL26
        self.e(0x94000000)

    def adr_label(self, d, lab):
        self.fix.append((self.pos(), lab, "adr"))
        self.e(0x10000000 | d)

    def got_addr(self, d, sym):
        self.relocs.append((4 * self.pos(), sym, 311, 0))     # R_AARCH64_ADR_GOT_PAGE
        self.e(0x90000000 | d)
        self.relocs.append((4 * self.pos(), sym, 312, 0))     # R_AARCH64_LD64_GOT_LO12_NC
        self.e(0xF9400000 | (d << 5) | d)

    def ret(self):
        self.e(0xD65F03C0)

    def finish(self):
        for at, lab, kind in self.fix:
            if lab not in self.labels:
                raise Unsupported(f"label {lab}")
            d = self.labels[lab] - at
            if kind == "b":
                self.w[at] |= d & 0x3FFFFFF
            elif kind == "bc":
                if not -(1 << 18) <= d < (1 << 18):
                    raise Unsupported("branch too far")
                self.w[at] |= (d & 0x7FFFF) << 5
            else:                                            # adr: byte offset
                d *= 4
                if not -(1 << 20) <= d < (1 << 20):
                    raise Unsupported("an address out of ADR's reach")
                self.w[at] |= ((d & 3) << 29) | (((d >> 2) & 0x7FFFF) << 5)
        return b"".join(struct.pack("<I", x) for x in self.w)


# --------------------------------------------------------------------------------------------- functions
def regs_only(f):
    """the C convention fits: at most 8 integer and 8 float arguments, a number (or nothing) back"""
    t = f.function_type if hasattr(f, "function_type") else f.type.pointee
    rt = t.return_type
    if not (_tn(rt) == "VoidType" or _scalar(rt)):
        return False
    ni = nf = 0
    for a in f.args:
        if _is_fp(a.type):
            nf += 1
        elif _scalar_int(a.type):
            ni += 1
        else:
            return False
    return ni <= 8 and nf <= 8


def _pure_intrinsic(ins):
    f = ins.callee
    n = f.name if _tn(f) == "Function" else ""
    if not n.startswith("llvm."):
        return False
    b = n.split(".")[1]
    return b in ("sqrt", "fabs", "floor", "ceil", "trunc", "round", "rint", "nearbyint", "roundeven", "minnum",
                 "maxnum", "fma", "copysign", "sadd", "ssub", "smul", "uadd", "usub", "umul", "lifetime",
                 "assume", "dbg")


def _is_i128(t):
    return _is_int(t) and t.width == 128


class _Regrow(Exception):
    pass


_BIG = int(__import__("os").environ.get("APSI_X64_BIG", "600"))


def _calls_returns_twice(f):
    for b in f.blocks:
        for i in b.instructions:
            if i.opname == "call" and "returns_twice" in getattr(getattr(i, "callee", None), "attributes", ()):
                return True
    return False


def _calls_helper(i):
    """an instruction made as a call (128-bit division and conversions: anx_support.c; alloca of a run-time size)"""
    op = i.opname
    if op == "alloca" and i.operands and _tn(i.operands[0]) != "Constant":
        return True
    if op in ("udiv", "urem", "sdiv", "srem") and _is_i128(i.type):
        return True
    if op in ("sitofp", "uitofp") and _is_i128(i.operands[0].type):
        return True
    return op in ("fptosi", "fptoui") and _is_i128(i.type)


APPLE = [False]                                             # (compile_module(apple=True): Apple's arm64 ABI)


def _aapcs(types, nfixed=None):
    """where each argument goes (AAPCS64): [("x", n) | ("d", n) | ("x2", n) | ("s", stack offset, size)], the
    stack bytes, the x and d registers taken. Apple (APPLE[0]): the variadic ones (from nfixed on) all on the
    stack in 8-byte slots, the named ones on the stack at their own size"""
    apple = APPLE[0]
    ngr = nfr = 0
    st = 0
    out = []
    for i, t in enumerate(types):
        if apple and nfixed is not None and i >= nfixed:     # Apple: variadic arguments on the stack
            if _is_i128(t):
                st = (st + 15) // 16 * 16
                out.append(("s", st, 16))
                st += 16
            else:
                out.append(("s", st, 8))
                st += 8
            continue
        if _is_fp(t):
            if nfr < 8:
                out.append(("d", nfr))
                nfr += 1
                continue
            sz = size_align(t)[0] if apple else 8
        elif _scalar_int(t):
            if ngr < 8:
                out.append(("x", ngr))
                ngr += 1
                continue
            sz = size_align(t)[0] if apple else 8
        elif _is_i128(t):
            ngr += ngr & 1
            if ngr < 7:
                out.append(("x2", ngr))
                ngr += 2
                continue
            ngr = 8
            st = (st + 15) // 16 * 16
            out.append(("s", st, 16))
            st += 16
            continue
        else:
            raise Unsupported(f"an argument of type {t} in the C convention")
        st = (st + sz - 1) // sz * sz
        out.append(("s", st, sz))
        st += 8 if not apple else sz
    return out, (st + 15) // 16 * 16, ngr, nfr


def _nfixed(ins):
    """the named parameters of the called function when it is variadic, else None"""
    f = getattr(ins, "callee", None)
    ft = getattr(f, "function_type", None)
    if ft is None:
        t = getattr(f, "type", None)
        ft = getattr(t, "pointee", None)
    if ft is not None and getattr(ft, "var_arg", False):
        return len(ft.args)
    return None


class FnGen:
    def __init__(self, fn, asm, labels, cconv, lab, c):
        self.fn, self.a, self.labels, self.cconv, self.lab = fn, asm, labels, cconv, lab
        self.c = c                                          # the C convention (else: argument block, result pointer)
        self.slots = {}
        self.frame = 0
        self.loc = {}                                       # id(value) -> ("r", reg) | ("f", dreg)

    # ---------------------------------------------------------------- frame
    def alloc(self, size, align=8):
        self.frame = (self.frame + align - 1) // align * align
        off = self.frame
        self.frame += size
        return off                                          # (offset above the outgoing area: fixed up later)

    def slot(self, v):
        k = id(v)
        if k not in self.slots:
            s, al = size_align(v.type)
            self.slots[k] = self.alloc(max(s, 8), max(al, 8))
        return self.out + self.slots[k]

    # ---------------------------------------------------------------- values into registers
    def const_of(self, v):
        n = _tn(v)
        if n == "Constant":
            c = v.constant
            if c is None or _tn(c) == "_Undefined" or str(c) in ("undef", "poison"):
                return 0
            if isinstance(c, bool):
                return int(c)
            if isinstance(c, (int, float)):
                return c
            raise Unsupported(f"constant {c!r} of {v.type}")
        return None

    def ival(self, v, scratch):
        """a register holding integer / pointer v (its own register, or scratch loaded)"""
        a = self.a
        n = _tn(v)
        if n == "Constant":
            c = self.const_of(v)
            if isinstance(c, float):
                raise Unsupported("float constant as int")
            a.movi(scratch, c)
            return scratch
        if n == "GlobalVariable":
            a.got_addr(scratch, v.name)
            return scratch
        if n == "Function":
            if id(v) not in self.labels:                    # another object's (the C library's): through the GOT
                a.got_addr(scratch, v.name)
                return scratch
            if getattr(self, "far", False):                 # (C: the text can pass 1 MB; ADRP + ADD by symbol)
                a.relocs.append((4 * a.pos(), v.name, 275, 0))
                a.e(0x90000000 | scratch)
                a.relocs.append((4 * a.pos(), v.name, 277, 0))
                a.e(0x91000000 | (scratch << 5) | scratch)
                return scratch
            a.adr_label(scratch, self.labels[id(v)])
            return scratch
        if id(v) in self.amem:                              # an alloca: its address
            a.addi(scratch, SP, self.out + self.amem[id(v)])
            return scratch
        l = self.loc.get(id(v))
        if l is not None:
            return l[1]
        a.ldr(scratch, SP, self.slot(v))
        return scratch

    def ival_to(self, r, v):
        x = self.ival(v, r)
        if x != r:
            self.a.mov(r, x)

    def fval(self, v, scratch):
        a = self.a
        single = _is_flt(v.type)
        if _tn(v) == "Constant":
            c = self.const_of(v)
            c = float(c)
            if single:
                bits = struct.unpack("<I", struct.pack("<f", c))[0]
                a.movi(S2, bits)
                a.e(0x1E270000 | (S2 << 5) | scratch)       # fmov s, w
                return scratch
            bits = struct.unpack("<Q", struct.pack("<d", c))[0]
            if bits == 0:
                a.fmov_from_x(scratch, ZR)
                return scratch
            a.movi(S2, bits)
            a.fmov_from_x(scratch, S2)
            return scratch
        l = self.loc.get(id(v))
        if l is not None:
            return l[1]
        a.fldr(scratch, SP, self.slot(v), 4 if single else 8)
        return scratch

    def idst(self, ins):
        l = self.loc.get(id(ins))
        return l[1] if l is not None else S0

    def fdst(self, ins):
        l = self.loc.get(id(ins))
        return l[1] if l is not None else F0

    def canon(self, r, t):
        """r cut to t's width (narrow integers are kept zero-extended)"""
        if _is_int(t) and t.width < 64:
            if t.width in (8, 16, 32):
                self.a.zext(r, r, t.width)
            else:
                self.a.logici("and", r, r, (1 << t.width) - 1)

    def iput(self, ins, r):
        """ins's value is in r (canonical: narrow ints zero-extended)"""
        l = self.loc.get(id(ins))
        if l is not None:
            if l[1] != r:
                self.a.mov(l[1], r)
            return
        self.a.str_(r, SP, self.slot(ins))

    def fput(self, ins, r):
        l = self.loc.get(id(ins))
        if l is not None:
            if l[1] != r:
                self.a.fmov(l[1], r, _is_flt(ins.type))
            return
        self.a.fstr(r, SP, self.slot(ins), 4 if _is_flt(ins.type) else 8)

    def signed(self, v, scratch):
        """v sign-extended to 64 bits"""
        r = self.ival(v, scratch)
        t = v.type
        if _is_int(t) and t.width < 64:
            if t.width in (8, 16, 32):
                self.a.sext(scratch, r, t.width)
            else:
                self.a.shifti("shl", scratch, r, 64 - t.width)
                self.a.shifti("ashr", scratch, scratch, 64 - t.width)
            return scratch
        return r

    # ---------------------------------------------------------------- memory copies (aggregates)
    def addr_of(self, p, scratch):
        """(base register, offset) of the memory p points to"""
        if id(p) in self.amem:
            return SP, self.out + self.amem[id(p)]
        return self.ival(p, scratch), 0

    def copy(self, db, doff, sb, soff, size):
        a = self.a
        o = 0
        while o < size:
            n = 8 if size - o >= 8 else 4 if size - o >= 4 else 2 if size - o >= 2 else 1
            a.ldr(S2 if S2 not in (db, sb) else S1, sb, soff + o, n)
            a.str_(S2 if S2 not in (db, sb) else S1, db, doff + o, n)
            o += n

    def value_to_mem(self, v, base, off):
        """v (any type) stored at [base + off]"""
        a = self.a
        t = v.type
        if _scalar_int(t):
            r = self.ival(v, S1 if base != S1 else S0)
            a.str_(r, base, off, size_align(t)[0])
        elif _is_fp(t):
            r = self.fval(v, F1)
            a.fstr(r, base, off, 4 if _is_flt(t) else 8)
        else:
            s = size_align(t)[0]
            if _tn(v) == "Constant":
                c = v.constant
                if isinstance(c, (list, tuple)):
                    for i, e in enumerate(c):
                        fo, _ = field_offset(t, i)
                        self.value_to_mem(e, base, off + fo)
                    return
                if c is None:
                    o = 0
                    while o < s:
                        n = 8 if s - o >= 8 else 4 if s - o >= 4 else 2 if s - o >= 2 else 1
                        a.str_(ZR, base, off + o, n)
                        o += n
                    return
                if _tn(c) == "_Undefined" or str(c) in ("undef", "poison"):
                    return
                if isinstance(c, bool):
                    c = int(c)
                if isinstance(c, int):
                    raw = (c & ((1 << (8 * s)) - 1)).to_bytes(s, "little")
                elif isinstance(c, float):
                    raw = struct.pack("<d" if s == 8 else "<f", c)
                elif isinstance(c, (bytes, bytearray)):
                    raw = bytes(c)[:s].ljust(s, b"\0")
                else:
                    raise Unsupported(f"constant {c!r} of {t}")
                o = 0
                while o < s:                                  # (8, 4, 2, 1 bytes at a time through S0)
                    n = 8 if s - o >= 8 else 4 if s - o >= 4 else 2 if s - o >= 2 else 1
                    a.movi(S0, int.from_bytes(raw[o:o + n], "little"))
                    a.str_(S0, base, off + o, n)
                    o += n
                return
            self.copy(base, off, SP, self.slot(v), s)

    # ---------------------------------------------------------------- analysis
    def plan(self):
        fn = self.fn
        blocks = fn.blocks
        self.amem = {}
        self.dyn = None                                     # (alloca of a run-time size: the heap, freed at exit)
        for bb in blocks:
            for ins in bb.instructions:
                if ins.opname == "alloca":
                    s, al = size_align(ins.allocated_type)
                    if ins.operands:
                        c = self.const_of(ins.operands[0]) if _tn(ins.operands[0]) == "Constant" else None
                        if not isinstance(c, int):
                            if self.dyn is None:
                                self.dyn = self.alloc(8)
                            continue
                        s *= max(c, 1)
                    self.amem[id(ins)] = self.alloc(max(s, 8), max(al, 16 if s >= 16 else 8))
        # uses
        self.uses = {}
        for bb in blocks:
            for ins in bb.instructions:
                ops = [v for v, _ in ins.incomings] if ins.opname == "phi" else ins.operands
                for v in ops:
                    self.uses[id(v)] = self.uses.get(id(v), 0) + 1
        # overflow pairs: extractvalue of a with.overflow call written where the call is
        self.ovf = {}                                       # id(call) -> [ev0, ev1]
        self.early = {}                                     # id(ev) -> call
        for bb in blocks:
            for ins in bb.instructions:
                if ins.opname == "extractvalue" and _tn(ins.operands[0]) == "Instr" and \
                        ins.operands[0].opname == "call" and "with.overflow" in getattr(ins.operands[0].callee,
                                                                                         "name", ""):
                    c = ins.operands[0]
                    k = list(ins.indices)[0]
                    pair = self.ovf.setdefault(id(c), [[], []])
                    pair[k].append(ins)
                    self.early[id(ins)] = c
        self.plan_flags()
        if getattr(self, "noregs", False):                  # setjmp in here: every value in memory (a second
            self.loc, self.used_c, self.used_fc = {}, [], []    # return finds the values the longjmp left)
            return
        self.regalloc()

    def regalloc(self):
        """linear scan over whole-function live ranges (as the x86-64 back end); values live over a call take
        callee-saved registers"""
        blocks = self.fn.blocks
        pos, start, end = {}, {}, {}
        n = 1
        for bb in blocks:
            start[id(bb)] = n
            for ins in bb.instructions:
                pos[id(ins)] = n
                n += 1
            end[id(bb)] = n - 1
        cand = {}
        for bb in blocks:
            for ins in bb.instructions:
                t = ins.type
                if not _scalar(t) or ins.opname == "alloca":
                    continue
                if ins.opname in ("icmp", "fcmp") and self.fused_cmp(ins, bb):
                    continue
                if id(ins) in self.skip or id(ins) in self.noflag:
                    continue
                if ins.opname == "call" and not (_tn(ins.callee) == "Function" and
                                                 (not ins.callee.name.startswith("llvm.") or _pure_intrinsic(ins))):
                    continue
                cand[id(ins)] = ins
        for arg in self.fn.args:
            if _scalar(arg.type):
                cand[id(arg)] = arg
                pos[id(arg)] = 0
        livev = dict(cand)                                  # (live ranges of every value: shared frame slots)
        for bb in blocks:
            for ins in bb.instructions:
                if id(ins) not in livev and _tn(ins.type) != "VoidType" and ins.opname != "alloca" and \
                        id(ins) not in self.skip:
                    livev[id(ins)] = ins
        for arg in self.fn.args:
            if id(arg) not in livev:
                livev[id(arg)] = arg
                pos[id(arg)] = 0
        for k, c in self.early.items():
            if k in cand:
                pos[k] = pos[id(c)]                         # (written at the call)
        calls = [pos[id(i)] for bb in blocks for i in bb.instructions
                 if (i.opname == "call" and not _pure_intrinsic(i)) or _calls_helper(i)]
        succ = {}
        for bb in blocks:
            t = bb.instructions[-1] if bb.instructions else None
            succ[id(bb)] = [x for x in (t.operands if t is not None and t.opname == "br" else []) if _tn(x) == "Block"]
        use_at, gen = {}, {id(bb): set() for bb in blocks}
        phi_out = {id(bb): set() for bb in blocks}
        for bb in blocks:
            defined = set()
            for ins in bb.instructions:
                if ins.opname == "phi":
                    for v, blk in ins.incomings:
                        if id(v) in livev:
                            phi_out[id(blk)].add(id(v))
                            use_at.setdefault(id(v), []).append(end[id(blk)])
                    defined.add(id(ins))
                    continue
                if id(ins) in self.early:
                    continue                                # (its operand is the call: nothing read here)
                for v in ins.operands:
                    if id(v) in livev:
                        use_at.setdefault(id(v), []).append(pos[id(ins)])
                        if id(v) not in defined:
                            gen[id(bb)].add(id(v))
                defined.add(id(ins))
                if id(ins) in self.ovf:
                    for lst in self.ovf[id(ins)]:
                        for e in lst:
                            defined.add(id(e))
        defs = {id(bb): {id(i) for i in bb.instructions if id(i) not in self.early} for bb in blocks}
        for bb in blocks:
            for i in bb.instructions:
                if id(i) in self.ovf:
                    for lst in self.ovf[id(i)]:
                        for e in lst:
                            defs[id(bb)].add(id(e))
        live_in = {id(bb): set() for bb in blocks}
        live_out = {id(bb): set() for bb in blocks}
        changed = True
        while changed:
            changed = False
            for bb in reversed(blocks):
                k = id(bb)
                out = set(phi_out[k])
                for sb in succ[k]:
                    out |= live_in[id(sb)]
                inn = gen[k] | (out - defs[k])
                if out != live_out[k] or inn != live_in[k]:
                    live_out[k], live_in[k] = out, inn
                    changed = True
        lo = {k: pos[k] for k in livev}
        hi = {k: max(use_at.get(k, [pos[k]])) for k in livev}
        for bb in blocks:
            for k in live_in[id(bb)]:
                if k in lo:                                 # (live before the block's first instruction: a call
                    lo[k] = min(lo[k], start[id(bb)] - 1)   # there is one it lives across)
            for k in live_out[id(bb)]:
                if k in hi:
                    hi[k] = max(hi[k], end[id(bb)])
        for bb in blocks:
            for ins in bb.instructions:
                if ins.opname == "phi" and id(ins) in livev:
                    for _, pb in ins.incomings:
                        if id(pb) in end:
                            lo[id(ins)] = min(lo[id(ins)], end[id(pb)])
                            hi[id(ins)] = max(hi[id(ins)], end[id(pb)])
        self.live_lo, self.live_hi = lo, hi
        across = {k for k in cand if any(lo[k] < c < hi[k] or (lo[k] < c and c == hi[k] and False) for c in calls)}
        # (a value read by the call itself is read before it: not across)
        depth = self.depths()
        blk_at = {}
        for bb in blocks:
            for q in range(start[id(bb)], end[id(bb)] + 1):
                blk_at[q] = id(bb)
        weight = {}
        for k in cand:
            w = sum(8.0 ** min(depth.get(blk_at.get(q), 0), 6) for q in use_at.get(k, []))
            weight[k] = (w + 1) / (hi[k] - lo[k] + 1)
        free = {"i": list(reversed(POOL_I)), "ic": list(reversed(POOL_IC)),
                "f": list(reversed(POOL_F)), "fc": list(reversed(POOL_FC))}
        active = []
        cls = {}
        for k in sorted((k for k in cand if k in use_at or k in self.early), key=lambda k: (lo[k], k)):
            for e in list(active):
                if hi[e] < lo[k]:
                    active.remove(e)
                    free[cls[e]].append(self.loc[e][1])
            fp = _is_fp(cand[k].type)
            if k in across:
                kinds = ["fc"] if fp else ["ic"]
            else:
                kinds = ["f", "fc"] if fp else ["i", "ic"]
            got = None
            for kd in kinds:
                if free[kd]:
                    got = kd
                    break
            if got is not None:
                r = free[got].pop()
                cls[k] = got
                self.loc[k] = ("f" if fp else "r", r)
                active.append(k)
                continue
            same = [e for e in active if cls[e] in kinds]
            low = min(same, key=lambda e: weight[e]) if same else None
            if low is not None and weight[low] < weight[k]:
                cls[k] = cls[low]
                self.loc[k] = self.loc.pop(low)
                active.remove(low)
                active.append(k)
        self.used_c = sorted({l[1] for k, l in self.loc.items() if cls.get(k) == "ic"})
        self.used_fc = sorted({l[1] for k, l in self.loc.items() if cls.get(k) == "fc"})
        import os as _os
        if _os.environ.get("APSI_A64_DEBUG") == getattr(self, "name", ""):
            import sys as _sys
            names = {}
            for bb in blocks:
                for ins in bb.instructions:
                    names[id(ins)] = ins
            for c in calls:
                _sys.stderr.write(f"call at {c}\n")
            for k in cand:
                if k in self.loc:
                    ins = cand[k]
                    _sys.stderr.write(f"{self.loc[k]} {getattr(ins, 'opname', 'arg')} [{lo[k]},{hi[k]}] across={k in across}\n")
            for bb in blocks:
                _sys.stderr.write(f"block {bb.name} {start[id(bb)]}-{end[id(bb)]} live_in={len(live_in[id(bb)])}\n")
                for ins in bb.instructions:
                    cal = getattr(ins, "callee", None)
                    ops = [pos.get(id(o), _tn(o)) for o in (ins.operands if ins.opname != "phi" else [v for v, _ in ins.incomings])]
                    _sys.stderr.write(f"  {pos[id(ins)]} {ins.opname} {getattr(ins, 'op', '')} {getattr(cal, 'name', '')} {self.loc.get(id(ins))} {ops}\n")

    def plan_flags(self):
        """branches on an overflow flag or on `not (compare)`: taken on the flags themselves (no cset, no test)"""
        self.flagbr = {}                                    # id(br) -> ("ovf", call, invert) | ("cmp", cmp, invert)
        self.skip = set()                                   # instructions with no code (folded into a branch)
        self.noflag = set()                                 # overflow flags never made as values
        self.ovf_fl = {}
        for bb in self.fn.blocks:
            insts = bb.instructions
            if not insts or insts[-1].opname != "br" or len(insts[-1].operands) != 3:
                continue
            br = insts[-1]
            c = br.operands[0]
            inv, y = False, c
            if _tn(c) == "Instr" and c.opname == "xor" and self.uses.get(id(c), 0) == 1 and c.parent is bb and \
                    _tn(c.operands[1]) == "Constant" and _is_int(c.type) and c.type.width == 1 and \
                    (self.const_of(c.operands[1]) or 0) & 1:
                inv, y = True, c.operands[0]
            if _tn(y) != "Instr" or y.parent is not bb:
                continue
            k = insts.index(y)
            between = insts[k + 1:-1]
            if id(y) in self.early and list(y.indices)[0] == 1:
                call = self.early[id(y)]
                if call.parent is not bb:
                    continue
                kc = insts.index(call)
                if any(not (id(i) in self.early or (inv and i is c)) for i in insts[kc + 1:-1]):
                    continue
                self.flagbr[id(br)] = ("ovf", call, inv)
                if inv:
                    self.skip.add(id(c))
                if self.uses.get(id(y), 0) == 1:
                    self.noflag.add(id(y))
            elif inv and y.opname in ("icmp", "fcmp") and self.uses.get(id(y), 0) == 1 and between == [c]:
                if y.opname == "fcmp" and not (FCMP.get(y.op) and len(FCMP[y.op]) == 1 and FCMP[y.op] != ("al",)):
                    continue
                self.flagbr[id(br)] = ("cmp", y, True)
                self.skip.add(id(c))
                self.skip.add(id(y))

    def fused_cmp(self, ins, bb):
        """a compare made together with the branch / select right after it (flags, no value)"""
        insts = bb.instructions
        k = insts.index(ins)
        nxt = insts[k + 1] if k + 1 < len(insts) else None
        if nxt is None or nxt.opname not in ("br", "select") or not nxt.operands or nxt.operands[0] is not ins:
            return False
        if self.uses.get(id(ins), 0) != 1:
            return False
        if ins.opname == "fcmp" and not (FCMP.get(ins.op) and len(FCMP[ins.op]) == 1 and FCMP[ins.op] != ("al",)):
            return False
        return True

    def depths(self):
        from .x64opt import loop_depths
        try:
            return loop_depths(self.fn)
        except Exception:                                   # noqa: BLE001
            return {}

    # ---------------------------------------------------------------- function
    def gen(self):
        a, fn = self.a, self.fn
        self.out = 0
        nout = 0
        for bb in fn.blocks:                                # outgoing area: the memory convention's argument block
            for ins in bb.instructions:
                if ins.opname == "call" and _tn(ins.callee) == "Function" and id(ins.callee) in self.labels and \
                        id(ins.callee) not in self.cconv:
                    nout = max(nout, sum(_slot(x.type) for x in ins.args) + 16)
                elif ins.opname == "call" and not (_tn(ins.callee) == "Function" and
                                                   ins.callee.name.startswith("llvm.")):
                    try:
                        nout = max(nout, _aapcs([x.type for x in ins.args], _nfixed(ins))[1])   # (stack arguments)
                    except Unsupported:
                        pass
        self.plan()
        self.out = (nout + 15) // 16 * 16
        for arg in fn.args:
            if id(arg) not in self.loc:
                self.slot(arg)
        self.retp = self.out + self.alloc(8) if not self.c else None
        nsave = len(self.used_c) + len(self.used_fc)
        self.save_at = self.out + self.alloc(8 * nsave) if nsave else 0
        self.va_save = self.out + self.alloc(192, 16) if getattr(self, "variadic", False) and not APPLE[0] \
            else None                                       # x0-x7, q0-q7 (Linux; Apple's are on the stack)
        self.rtmp = self.out + self.alloc(64, 16)           # (a constant struct returned: built here)
        # every value without a register gets its slot now (frame size known before the prologue); values whose
        # live ranges do not meet share one (smaller frames: deeper recursion, fewer cache lines)
        lo, hi = getattr(self, "live_lo", None), getattr(self, "live_hi", None)
        import os as _os
        if _os.environ.get("APSI_A64_NOSHARE"):
            lo = hi = None
        want = []
        for bb in fn.blocks:
            for ins in bb.instructions:
                if _tn(ins.type) != "VoidType" and ins.opname not in ("store", "br", "ret", "alloca") and \
                        id(ins) not in self.loc and id(ins) not in self.slots:
                    want.append(ins)
        if lo is None:
            for ins in want:
                self.slot(ins)
        else:
            shared = [v for v in want if id(v) in lo]
            for v in want:
                if id(v) not in lo:
                    self.slot(v)
            shared.sort(key=lambda v: (lo[id(v)], id(v)))
            free, active = {}, []
            import heapq
            for v in shared:
                k = id(v)
                while active and active[0][0] < lo[k]:
                    _, _, kk, off = heapq.heappop(active)
                    free.setdefault(kk, []).append(off)
                sz, al = size_align(v.type)
                key = (max(sz, 8) + 7) // 8 * 8, max(al, 8)
                if free.get(key):
                    off = free[key].pop()
                else:
                    off = self.alloc(key[0], key[1])
                self.slots[k] = off
                heapq.heappush(active, (hi[k], id(v), key, off))
        nphi = max([sum(_slot(p.type) for p in bb.instructions if p.opname == "phi") for bb in fn.blocks] or [0])
        self.ptmp_size = nphi
        self.ptmp = self.out + self.alloc(nphi) if nphi else 0   # parallel copies (phis) through memory
        frame = (self.out + self.frame + getattr(self, "extra_frame", 0) + 15) // 16 * 16
        self.frame_size = frame
        a.label(self.lab + "@start")
        a.e(0xA9BF7BFD)                                     # stp x29, x30, [sp, #-16]!
        a.mov(FP, SP)
        if getattr(self, "sret", False):
            a.mov(S2, 8)                                    # (x8: where the result goes; kept from sub sp's x8)
        a.subi(SP, SP, frame)
        if self.va_save is not None:                        # a variadic function: every argument register kept
            a.addi(S0, SP, self.va_save)
            for k in range(0, 8, 2):
                a.e(0xA9000000 | ((k & 0x7F) << 15) | ((k + 1) << 10) | (S0 << 5) | k)   # stp xk, xk+1, [x16, #8k]
            a.addi(S0, S0, 64)
            for k in range(8):
                a.e(0x3D800000 | (k << 10) | (S0 << 5) | k)   # str qk, [x16, #16k]
        k = 0
        for r in self.used_c:
            a.str_(r, SP, self.save_at + 8 * k)
            k += 1
        for r in self.used_fc:
            a.fstr(r, SP, self.save_at + 8 * k)
            k += 1
        if self.dyn is not None:
            a.str_(ZR, SP, self.out + self.dyn)
        self.take_args()
        blocks = fn.blocks
        for n, bb in enumerate(blocks):
            self.next_block = blocks[n + 1] if n + 1 < len(blocks) else None
            a.label(self.blab(bb))
            insts = bb.instructions
            for i, ins in enumerate(insts):
                self.cur_next = insts[i + 1] if i + 1 < len(insts) else None
                self.ins(ins, bb)
        a.label(self.lab + "@exit")
        if self.dyn is not None:                            # free what alloca took (the result kept meanwhile)
            a.str_(0, SP, self.rtmp)
            a.str_(1, SP, self.rtmp + 8)
            for k in range(4):
                a.fstr(k, SP, self.rtmp + 16 + 8 * k)
            top, out = self.lab + "@dy", self.lab + "@dz"
            a.label(top)
            a.ldr(0, SP, self.out + self.dyn)
            a.cbz(0, out)
            a.ldr(S0, 0, 0)
            a.str_(S0, SP, self.out + self.dyn)
            a.bl_sym("free")
            a.b(top)
            a.label(out)
            a.ldr(0, SP, self.rtmp)
            a.ldr(1, SP, self.rtmp + 8)
            for k in range(4):
                a.fldr(k, SP, self.rtmp + 16 + 8 * k)
        k = 0
        for r in self.used_c:
            a.ldr(r, SP, self.save_at + 8 * k)
            k += 1
        for r in self.used_fc:
            a.fldr(r, SP, self.save_at + 8 * k)
            k += 1
        a.mov(SP, FP)
        a.e(0xA8C17BFD)                                     # ldp x29, x30, [sp], #16
        a.ret()
        if self.out + self.frame > self.frame_size:        # slots made while writing the code: again, larger
            raise _Regrow(self.out + self.frame - self.frame_size)

    def blab(self, bb):
        return self.lab + "B" + bb.name

    def take_args(self):
        a = self.a
        if not self.c:                                      # x0: the arguments' block, x1: where the result goes
            a.str_(1, SP, self.retp)
            off = 0
            for arg in self.fn.args:
                n = _slot(arg.type)
                l = self.loc.get(id(arg))
                if l is not None and l[0] == "r":
                    a.ldr(l[1], 0, off, size_align(arg.type)[0])
                elif l is not None:
                    a.fldr(l[1], 0, off, 4 if _is_flt(arg.type) else 8)
                else:
                    self.copy(SP, self.slot(arg), 0, off, n)
                off += n
            return
        args = list(self.fn.args)
        if getattr(self, "sret", False) and args:           # the result's address: x8 (kept in x15)
            arg = args.pop(0)
            l = self.loc.get(id(arg))
            if l is not None:
                a.mov(l[1], S2)
            else:
                a.str_(S2, SP, self.slot(arg))
        plan, _, ngr, nfr = _aapcs([x.type for x in args])
        st_end = max([w[1] + w[2] for w in plan if w[0] == "s"] or [0])
        self.named_gr, self.named_fr = ngr, nfr
        self.named_st = (st_end + 7) // 8 * 8 if APPLE[0] else _aapcs([x.type for x in args])[1]
        for arg, where in zip(args, plan):
            t = arg.type
            l = self.loc.get(id(arg))
            if where[0] == "d":
                if l is not None:
                    a.fmov(l[1], where[1], _is_flt(t))
                else:
                    a.fstr(where[1], SP, self.slot(arg), 4 if _is_flt(t) else 8)
            elif where[0] == "x":
                r = where[1]
                if _is_int(t) and t.width < 64:
                    if t.width in (8, 16, 32):
                        a.zext(r, r, t.width)
                    else:
                        a.logici("and", r, r, (1 << t.width) - 1)
                if l is not None:
                    a.mov(l[1], r)
                else:
                    a.str_(r, SP, self.slot(arg))
            elif where[0] == "x2":
                a.str_(where[1], SP, self.slot(arg))
                a.str_(where[1] + 1, SP, self.slot(arg) + 8)
            else:                                           # on the stack: above the saved fp, lr
                off = 16 + where[1]
                if _is_fp(t):
                    dr = l[1] if l is not None else F0
                    a.fldr(dr, FP, off, 4 if _is_flt(t) else 8)
                    if l is None:
                        a.fstr(dr, SP, self.slot(arg), 4 if _is_flt(t) else 8)
                elif _is_i128(t):
                    self.copy(SP, self.slot(arg), FP, off, 16)
                else:
                    dr = l[1] if l is not None else S0
                    a.ldr(dr, FP, off, size_align(t)[0])
                    if l is None:
                        a.str_(dr, SP, self.slot(arg))

    # ---------------------------------------------------------------- instructions
    def ins(self, ins, bb):
        op = ins.opname
        if id(ins) in self.early or id(ins) in self.skip:
            return                                          # (written at its overflow call / folded in a branch)
        m = getattr(self, "op_" + op.replace(" ", "_"), None)
        if m is not None:
            return m(ins, bb)
        if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "sdiv", "srem", "udiv", "urem"):
            return self.int_binop(ins)
        if op in ("fadd", "fsub", "fmul", "fdiv"):
            single = _is_flt(ins.type)
            if not _is_fp(ins.type):
                raise Unsupported(f"{op} on {ins.type}")
            x = self.fval(ins.operands[0], F0)
            y = self.fval(ins.operands[1], F1)
            d = self.fdst(ins)
            self.a.fop(op, d, x, y, single)
            return self.fput(ins, d)
        raise Unsupported(f"instruction {op}")

    # ---------------------------------------------------------------- 128-bit integers (in memory, 16 bytes)
    def ld128(self, v, lo, hi):
        a = self.a
        if _tn(v) == "Constant":
            c = self.const_of(v) or 0
            a.movi(lo, c & ((1 << 64) - 1))
            a.movi(hi, (c >> 64) & ((1 << 64) - 1))
        else:
            a.ldr(lo, SP, self.slot(v))
            a.ldr(hi, SP, self.slot(v) + 8)
        return lo, hi

    def icmp128(self, c):
        a = self.a
        x, y = c.operands
        op = c.op
        if op in ("eq", "ne"):
            self.ld128(x, S0, S1)
            self.ld128(y, S2, XI)
            a.logic("xor", S0, S0, S2)
            a.logic("xor", S1, S1, XI)
            a.logic("or", S0, S0, S1)
            a.cmpi(S0, 0)
            return op
        swap = op in ("sgt", "sle", "ugt", "ule")
        p, q = (y, x) if swap else (x, y)
        self.ld128(p, S0, S1)
        self.ld128(q, S2, XI)
        a.cmp(S0, S2)
        a.e(0xFA000000 | (XI << 16) | (S1 << 5) | ZR)       # sbcs xzr, hi, hi'
        return {"slt": "lt", "sge": "ge", "sgt": "lt", "sle": "ge",
                "ult": "lo", "uge": "hs", "ugt": "lo", "ule": "hs"}[op]

    def binop128(self, ins):
        a = self.a
        op = ins.opname
        x, y = ins.operands
        out = self.slot(ins)
        if op in ("udiv", "urem", "sdiv", "srem"):          # anx_support.c's (libgcc's) helpers
            self.ld128(x, 0, 1)
            self.ld128(y, 2, 3)
            a.bl_sym({"udiv": "__udivti3", "urem": "__umodti3", "sdiv": "__divti3", "srem": "__modti3"}[op])
            a.str_(0, SP, out)
            a.str_(1, SP, out + 8)
            return
        if op in ("shl", "lshr", "ashr"):
            self.ld128(x, S0, S1)
            if _tn(y) == "Constant":
                a.movi(S2, (self.const_of(y) or 0) & 127)
            else:
                a.ldr(S2, SP, self.slot(y))
                a.logici("and", S2, S2, 127)
            big, done = self.lab + f"@sh{a.pos()}", self.lab + f"@sd{a.pos()}"
            a.cmpi(S2, 64)
            a.bcond("hs", big)
            # 0 < s < 64 (s = 0 works too: the cross term is masked out)
            a.movi(XI, 64)
            a.sub(XI, XI, S2)                               # 64 - s
            if op == "shl":
                a.shiftv("lshr", LR, S0, XI)                # lo >> (64 - s)
                a.cmpi(S2, 0)
                a.csel(LR, ZR, LR, "eq")
                a.shiftv("shl", S1, S1, S2)
                a.logic("or", S1, S1, LR)
                a.shiftv("shl", S0, S0, S2)
            else:
                a.shiftv("shl", LR, S1, XI)                 # hi << (64 - s)
                a.cmpi(S2, 0)
                a.csel(LR, ZR, LR, "eq")
                a.shiftv("lshr", S0, S0, S2)
                a.logic("or", S0, S0, LR)
                a.shiftv(op, S1, S1, S2)
            a.b(done)
            a.label(big)
            a.subi(S2, S2, 64)
            if op == "shl":
                a.shiftv("shl", S1, S0, S2)
                a.movi(S0, 0)
            elif op == "lshr":
                a.shiftv("lshr", S0, S1, S2)
                a.movi(S1, 0)
            else:
                a.shiftv("ashr", S0, S1, S2)
                a.shifti("ashr", S1, S1, 63)
            a.label(done)
            a.str_(S0, SP, out)
            a.str_(S1, SP, out + 8)
            return
        self.ld128(x, S0, S1)
        self.ld128(y, S2, XI)
        if op == "add":
            a.rrr(0xAB000000, S0, S0, S2)                   # adds
            a.rrr(0x9A000000, S1, S1, XI)                   # adc
        elif op == "sub":
            a.rrr(0xEB000000, S0, S0, S2)                   # subs
            a.rrr(0xDA000000, S1, S1, XI)                   # sbc
        elif op in ("and", "or", "xor"):
            a.logic(op, S0, S0, S2)
            a.logic(op, S1, S1, XI)
        elif op == "mul":
            a.umulh(LR, S0, S2)
            a.mul(S1, S1, S2)
            a.add(LR, LR, S1)
            a.mul(S1, S0, XI)
            a.add(LR, LR, S1)
            a.mul(S0, S0, S2)
            a.mov(S1, LR)
        else:
            raise Unsupported(f"{op} on i128")
        a.str_(S0, SP, out)
        a.str_(S1, SP, out + 8)

    def int_binop(self, ins):
        if _is_i128(ins.type):
            return self.binop128(ins)
        a = self.a
        op = ins.opname
        x, y = ins.operands
        t = ins.type
        w = t.width if _is_int(t) else 64
        d = self.idst(ins)
        cy = self.const_of(y) if _tn(y) == "Constant" else None
        if op in ("sdiv", "srem", "ashr") and w < 64:
            rx = self.signed(x, S0)
            ry = self.signed(y, S1)
        elif op in ("udiv", "urem", "lshr") and w < 64:
            rx = self.ival(x, S0)                           # (canonical: zero-extended)
            ry = self.ival(y, S1)
        else:
            rx = self.ival(x, S0)
            ry = None
        if op in ("add", "sub") and isinstance(cy, int) and -4096 < cy < 4096 and w == 64:
            v = cy if op == "add" else -cy
            if v >= 0:
                a.e(0x91000000 | (v << 10) | (rx << 5) | d)
            else:
                a.e(0xD1000000 | ((-v) << 10) | (rx << 5) | d)
            return self.iput(ins, d)
        if op in ("and", "or", "xor") and isinstance(cy, int) and _bitmask_imm(cy & ((1 << 64) - 1) if w == 64
                                                                                 else cy & ((1 << w) - 1)):
            a.logici(op, d, rx, cy & ((1 << w) - 1) if w < 64 else cy)
            return self.iput(ins, d)
        if op in ("shl", "lshr", "ashr") and isinstance(cy, int):
            a.shifti(op, d, rx, cy)
            if w < 64 and op in ("shl", "ashr"):
                self.canon(d, t)
            return self.iput(ins, d)
        if ry is None:
            ry = self.ival(y, S1)
        if op == "add":
            a.add(d, rx, ry)
        elif op == "sub":
            a.sub(d, rx, ry)
        elif op == "mul":
            a.mul(d, rx, ry)
        elif op in ("and", "or", "xor"):
            a.logic(op, d, rx, ry)
        elif op in ("shl", "lshr", "ashr"):
            a.shiftv(op, d, rx, ry)
        elif op == "sdiv":
            a.sdiv(d, rx, ry)
        elif op == "udiv":
            a.udiv(d, rx, ry)
        elif op == "srem":
            a.sdiv(S2, rx, ry)
            a.msub(d, S2, ry, rx)
        elif op == "urem":
            a.udiv(S2, rx, ry)
            a.msub(d, S2, ry, rx)
        if w < 64 and op in ("add", "sub", "mul", "shl", "ashr", "sdiv", "srem", "xor", "or"):
            self.canon(d, t)
        return self.iput(ins, d)

    def cond_of(self, c, ins_after):
        """flags set for i1 value c; returns the condition that is true when c is"""
        a = self.a
        fb = self.flagbr.get(id(ins_after))
        if fb is not None:
            if fb[0] == "ovf":
                cond = self.ovf_fl[id(fb[1])]
            else:
                y = fb[1]
                cond = self.icmp_flags(y) if y.opname == "icmp" else (self.fcmp_flags(y) or FCMP[y.op][0])
            return INV[cond] if fb[2] else cond
        if _tn(c) == "Instr" and self.uses.get(id(c), 0) == 1 and id(c) not in self.loc and \
                c.parent is ins_after.parent and self.prev_is(c, ins_after):
            if c.opname == "icmp":
                return self.icmp_flags(c)
            if c.opname == "fcmp" and FCMP.get(c.op) is not None and len(FCMP[c.op]) == 1:
                self.fcmp_flags(c)
                return FCMP[c.op][0]
        r = self.ival(c, S0)
        a.cmpi(r, 0)
        return "ne"

    def prev_is(self, c, after):
        insts = after.parent.instructions
        k = insts.index(after)
        return k > 0 and insts[k - 1] is c

    def icmp_flags(self, c):
        a = self.a
        x, y = c.operands
        if _is_i128(x.type):
            return self.icmp128(c)
        signed = c.op in ("slt", "sle", "sgt", "sge")
        w = x.type.width if _is_int(x.type) else 64
        if signed and w < 64:
            rx = self.signed(x, S0)
            ry = self.signed(y, S1)
            a.cmp(rx, ry)
            return ICMP[c.op]
        rx = self.ival(x, S0)
        cy = self.const_of(y) if _tn(y) == "Constant" else None
        if isinstance(cy, int):
            a.cmpi(rx, cy if w == 64 else cy & ((1 << w) - 1))
            return ICMP[c.op]
        ry = self.ival(y, S1)
        a.cmp(rx, ry)
        return ICMP[c.op]

    def fcmp_flags(self, c):
        single = _is_flt(c.operands[0].type)
        x = self.fval(c.operands[0], F0)
        y = self.fval(c.operands[1], F1)
        self.a.fcmp(x, y, single)

    def op_icmp(self, ins, bb):
        if id(ins) not in self.loc and self.fused_cmp(ins, bb):
            return                                          # (made with its branch / select)
        cond = self.icmp_flags(ins)
        d = self.idst(ins)
        self.a.cset(d, cond)
        self.iput(ins, d)

    def op_fcmp(self, ins, bb):
        conds = FCMP.get(ins.op)
        if id(ins) not in self.loc and self.fused_cmp(ins, bb):
            return
        d = self.idst(ins)
        if conds is None:
            self.a.movi(d, 0)
            return self.iput(ins, d)
        if conds == ("al",):
            self.a.movi(d, 1)
            return self.iput(ins, d)
        self.fcmp_flags(ins)
        self.a.cset(d, conds[0])
        if len(conds) == 2:
            self.a.cset(S2, conds[1])
            self.a.logic("or", d, d, S2)
        self.iput(ins, d)

    def op_select(self, ins, bb):
        a = self.a
        c, x, y = ins.operands
        if not _scalar(ins.type):
            # aggregates: copy the chosen one
            cond = self.cond_of(c, ins)
            lab = self.lab + f"S{id(ins)}"
            done = lab + "d"
            a.bcond(cond, lab)
            self.value_to_mem(y, SP, self.slot(ins))
            a.b(done)
            a.label(lab)
            self.value_to_mem(x, SP, self.slot(ins))
            a.label(done)
            return
        cond = self.cond_of(c, ins)                         # the flags first: loads keep them
        if _is_fp(ins.type):
            single = _is_flt(ins.type)
            rx = self.fval(x, F0)
            ry = self.fval(y, F1)
            d = self.fdst(ins)
            a.fcsel(d, rx, ry, cond, single)
            return self.fput(ins, d)
        rx = self.ival(x, S0)
        ry = self.ival(y, S1)
        d = self.idst(ins)
        a.csel(d, rx, ry, cond)
        self.iput(ins, d)

    def op_alloca(self, ins, bb):
        if id(ins) in self.amem:
            return                                          # (its memory is in the frame; its value: the address)
        a = self.a                                          # run-time size: malloc'd, chained, freed at exit
        n = self.ival(ins.operands[0], S0)
        es = size_align(ins.allocated_type)[0]
        a.movi(S1, es)
        a.mul(0, n, S1)
        a.addi(0, 0, 16)
        a.bl_sym("malloc")
        a.ldr(S0, SP, self.out + self.dyn)
        a.str_(S0, 0, 0)
        a.str_(0, SP, self.out + self.dyn)
        d = self.idst(ins)
        a.addi(d, 0, 16)
        self.iput(ins, d)

    def op_freeze(self, ins, bb):
        v = ins.operands[0]
        if _is_fp(ins.type):
            r = self.fval(v, F0)
            return self.fput(ins, r)
        if _scalar_int(ins.type):
            r = self.ival(v, S0)
            return self.iput(ins, r)
        self.value_to_mem(v, SP, self.slot(ins))

    def op_bitcast(self, ins, bb):
        v = ins.operands[0]
        if _is_fp(ins.type) and _scalar_int(v.type):
            r = self.ival(v, S0)
            d = self.fdst(ins)
            self.a.fmov_from_x(d, r)
            return self.fput(ins, d)
        if _scalar_int(ins.type) and _is_fp(v.type):
            r = self.fval(v, F0)
            d = self.idst(ins)
            self.a.fmov_to_x(d, r)
            return self.iput(ins, d)
        return self.op_freeze(ins, bb)

    op_inttoptr = op_bitcast
    op_ptrtoint = op_bitcast

    def op_zext(self, ins, bb):
        if _is_i128(ins.type):
            r = self.ival(ins.operands[0], S0)
            self.a.str_(r, SP, self.slot(ins))
            self.a.str_(ZR, SP, self.slot(ins) + 8)
            return
        r = self.ival(ins.operands[0], S0)
        d = self.idst(ins)
        self.a.mov(d, r)
        self.iput(ins, d)

    def op_sext(self, ins, bb):
        if _is_i128(ins.type):
            r = self.signed(ins.operands[0], S0)
            self.a.str_(r, SP, self.slot(ins))
            self.a.shifti("ashr", S1, r, 63)
            self.a.str_(S1, SP, self.slot(ins) + 8)
            return
        r = self.signed(ins.operands[0], S0)
        d = self.idst(ins)
        self.a.mov(d, r)
        self.canon(d, ins.type)
        self.iput(ins, d)

    def op_trunc(self, ins, bb):
        if _is_i128(ins.operands[0].type):
            lo, _ = self.ld128(ins.operands[0], S0, S1)
            d = self.idst(ins)
            self.a.mov(d, lo)
            self.canon(d, ins.type)
            return self.iput(ins, d)
        r = self.ival(ins.operands[0], S0)
        d = self.idst(ins)
        self.a.mov(d, r)
        self.canon(d, ins.type)
        self.iput(ins, d)

    def op_sitofp(self, ins, bb):
        if _is_i128(ins.operands[0].type):
            lo, hi = self.ld128(ins.operands[0], 0, 1)
            self.a.bl_sym("__floatti" + ("sf" if _is_flt(ins.type) else "df"))
            return self.fput(ins, 0)
        r = self.signed(ins.operands[0], S0)
        d = self.fdst(ins)
        self.a.e((0x9E220000 if _is_flt(ins.type) else 0x9E620000) | (r << 5) | d)
        self.fput(ins, d)

    def op_uitofp(self, ins, bb):
        if _is_i128(ins.operands[0].type):
            lo, hi = self.ld128(ins.operands[0], 0, 1)
            self.a.bl_sym("__floatunti" + ("sf" if _is_flt(ins.type) else "df"))
            return self.fput(ins, 0)
        r = self.ival(ins.operands[0], S0)
        d = self.fdst(ins)
        self.a.e((0x9E230000 if _is_flt(ins.type) else 0x9E630000) | (r << 5) | d)
        self.fput(ins, d)

    def op_fptosi(self, ins, bb):
        if _is_i128(ins.type):
            v = ins.operands[0]
            r = self.fval(v, 0)
            if _is_flt(v.type):
                self.a.e(0x1E22C000 | (r << 5) | 0)         # fcvt d0, s
            elif r != 0:
                self.a.fmov(0, r)
            self.a.bl_sym("__fixdfti")
            self.a.str_(0, SP, self.slot(ins))
            self.a.str_(1, SP, self.slot(ins) + 8)
            return
        v = ins.operands[0]
        r = self.fval(v, F0)
        d = self.idst(ins)
        self.a.e((0x9E380000 if _is_flt(v.type) else 0x9E780000) | (r << 5) | d)
        self.canon(d, ins.type)
        self.iput(ins, d)

    def op_fptoui(self, ins, bb):
        if _is_i128(ins.type):
            v = ins.operands[0]
            r = self.fval(v, 0)
            if _is_flt(v.type):
                self.a.e(0x1E22C000 | (r << 5) | 0)         # fcvt d0, s
            elif r != 0:
                self.a.fmov(0, r)
            self.a.bl_sym("__fixunsdfti")
            self.a.str_(0, SP, self.slot(ins))
            self.a.str_(1, SP, self.slot(ins) + 8)
            return
        v = ins.operands[0]
        r = self.fval(v, F0)
        d = self.idst(ins)
        self.a.e((0x9E390000 if _is_flt(v.type) else 0x9E790000) | (r << 5) | d)
        self.iput(ins, d)

    def op_fptrunc(self, ins, bb):
        r = self.fval(ins.operands[0], F0)
        d = self.fdst(ins)
        self.a.e(0x1E624000 | (r << 5) | d)                 # fcvt s, d
        self.fput(ins, d)

    def op_fpext(self, ins, bb):
        r = self.fval(ins.operands[0], F0)
        d = self.fdst(ins)
        self.a.e(0x1E22C000 | (r << 5) | d)                 # fcvt d, s
        self.fput(ins, d)

    def op_fneg(self, ins, bb):
        r = self.fval(ins.operands[0], F0)
        d = self.fdst(ins)
        self.a.f1(0x1E614000, d, r, _is_flt(ins.type))
        self.fput(ins, d)

    # ---- memory
    def op_load(self, ins, bb):
        a = self.a
        p = ins.operands[0]
        t = ins.type
        base, off = self.addr_of(p, S1)
        if _scalar_int(t):
            d = self.idst(ins)
            a.ldr(d, base, off, size_align(t)[0])
            return self.iput(ins, d)
        if _is_fp(t):
            d = self.fdst(ins)
            a.fldr(d, base, off, 4 if _is_flt(t) else 8)
            return self.fput(ins, d)
        if base == S1:
            a.mov(S0, S1)
            base = S0
        self.copy(SP, self.slot(ins), base, off, size_align(t)[0])

    op_load_atomic = op_load

    def op_store(self, ins, bb, atomic=False):
        a = self.a
        v, p = ins.operands
        base, off = self.addr_of(p, S0)
        if atomic:
            if not (_scalar_int(v.type) and size_align(v.type)[0] == 8):
                raise Unsupported("atomic store size")
            r = self.ival(v, S1)
            if off:
                a.addi(S0, base, off)
                base = S0
            a.stlr(r if r != ZR else ZR, base)
            a.e(0xD5033BBF)                                 # dmb ish (sequentially consistent)
            return
        self.value_to_mem(v, base, off)

    def op_store_atomic(self, ins, bb):
        v, p = ins.operands
        if _scalar_int(v.type) and size_align(v.type)[0] != 8:
            base, off = self.addr_of(p, S0)
            if off:
                self.a.addi(S0, base, off)
                base = S0
            r = self.ival(v, S1)
            self.a.e(0xD5033BBF)                            # dmb ish
            self.a.str_(r, base, 0, size_align(v.type)[0])
            self.a.e(0xD5033BBF)
            return
        self.op_store(ins, bb, atomic=True)

    def op_fence(self, ins, bb):
        self.a.e(0xD5033BBF)                                # dmb ish

    _LDAXR = {8: 0xC85FFC00, 4: 0x885FFC00, 2: 0x485FFC00, 1: 0x085FFC00}
    _STLXR = {8: 0xC800FC00, 4: 0x8800FC00, 2: 0x4800FC00, 1: 0x0800FC00}

    def atomic_addr(self, p):
        base, off = self.addr_of(p, S0)
        if off or base != S0:
            self.a.addi(S0, base, off)
        return S0

    def op_atomicrmw(self, ins, bb):
        """old = *p; *p = old <op> v, atomically (load-acquire / store-release exclusive pair, retried)"""
        a = self.a
        p, v = ins.operands
        t = ins.type
        if _is_fp(t):
            raise Unsupported("atomicrmw on a float")
        n = size_align(t)[0]
        ad = self.atomic_addr(p)
        rv = self.ival(v, S2)
        if rv != S2:
            a.mov(S2, rv)
        op = ins.operation
        top = self.lab + f"@at{a.pos()}"
        a.label(top)
        a.e(self._LDAXR[n] | (ad << 5) | S1)                # ldaxr old, [x16]
        new = XI
        if op == "xchg":
            new = S2
        elif op == "add":
            a.add(XI, S1, S2)
        elif op == "sub":
            a.sub(XI, S1, S2)
        elif op in ("and", "or", "xor"):
            a.logic(op, XI, S1, S2)
        elif op == "nand":
            a.logic("and", XI, S1, S2)
            a.e(0xAA2003E0 | (XI << 16) | XI)               # mvn
        elif op in ("max", "min", "umax", "umin"):
            if op in ("max", "min") and n < 8:
                a.sext(XI, S1, 8 * n)
                a.sext(LR, S2, 8 * n)
                a.cmp(XI, LR)
            else:
                a.cmp(S1, S2)
            a.csel(XI, S1, S2, {"max": "gt", "min": "lt", "umax": "hi", "umin": "lo"}[op])
        else:
            raise Unsupported(f"atomicrmw {op}")
        a.e(self._STLXR[n] | (LR << 16) | (ad << 5) | new)  # stlxr w30, new, [x16]
        a.cbz(LR, top, nz=True)
        a.e(0xD5033BBF)                                     # dmb ish
        d = self.idst(ins)
        a.mov(d, S1)
        self.canon(d, t)
        self.iput(ins, d)

    def op_cmpxchg(self, ins, bb):
        """{old, old == expected}: *p = new when it holds expected"""
        a = self.a
        p, cmp_v, new_v = ins.operands[:3]
        t = cmp_v.type
        n = size_align(t)[0]
        ad = self.atomic_addr(p)
        r = self.ival(cmp_v, S2)
        if r != S2:
            a.mov(S2, r)
        r = self.ival(new_v, XI)
        if r != XI:
            a.mov(XI, r)
        top, out = self.lab + f"@cx{a.pos()}", self.lab + f"@cy{a.pos()}"
        a.label(top)
        a.e(self._LDAXR[n] | (ad << 5) | S1)
        a.cmp(S1, S2)
        a.bcond("ne", out)
        a.e(self._STLXR[n] | (LR << 16) | (ad << 5) | XI)
        a.cbz(LR, top, nz=True)
        a.label(out)
        a.e(0xD5033BBF)
        slot = self.slot(ins)                               # {value, i1} in memory
        a.cmp(S1, S2)
        a.cset(LR, "eq")
        a.str_(S1, SP, slot, n)
        a.str_(LR, SP, slot + field_offset(ins.type, 1)[0], 1)

    def op_getelementptr(self, ins, bb):
        a = self.a
        t = ins.source_etype if hasattr(ins, "source_etype") else ins.pointer.type.pointee
        base = self.ival(ins.operands[0], S0)
        d = self.idst(ins)
        cur_reg = base
        const = 0
        cur = None
        for k, idx in enumerate(ins.operands[1:]):
            if k == 0:
                step = size_align(t)[0]
                cur = t
            else:
                if _tn(cur) in ("LiteralStructType", "IdentifiedStructType"):
                    if _tn(idx) != "Constant":
                        raise Unsupported("variable struct index")
                    o, cur = field_offset(cur, int(self.const_of(idx)))
                    const += o
                    continue
                if _tn(cur) != "ArrayType":
                    raise Unsupported(f"gep into {cur}")
                cur = cur.element
                step = size_align(cur)[0]
            if _tn(idx) == "Constant":
                c = self.const_of(idx)
                w = idx.type.width
                c &= (1 << w) - 1
                if c >> (w - 1):
                    c -= 1 << w
                const += c * step
                continue
            r = self.signed(idx, S1)
            if step > 0 and step & (step - 1) == 0:
                a.add(S0, cur_reg, r, step.bit_length() - 1)
            else:
                a.movi(S2, step)
                a.mul(S2, r, S2)
                a.add(S0, cur_reg, S2)
            cur_reg = S0
        a.addi(d, cur_reg, const) if const else a.mov(d, cur_reg)
        self.iput(ins, d)

    def op_extractvalue(self, ins, bb):
        agg = ins.operands[0]
        if _tn(agg) == "Constant":
            raise Unsupported("extractvalue of a constant")
        off, t = 0, agg.type
        for i in ins.indices:
            o, t = field_offset(t, int(i))
            off += o
        src = self.slot(agg)
        if _scalar_int(t):
            d = self.idst(ins)
            self.a.ldr(d, SP, src + off, size_align(t)[0])
            return self.iput(ins, d)
        if _is_fp(t):
            d = self.fdst(ins)
            self.a.fldr(d, SP, src + off, 4 if _is_flt(t) else 8)
            return self.fput(ins, d)
        self.copy(SP, self.slot(ins), SP, src + off, size_align(t)[0])

    def op_insertvalue(self, ins, bb):
        agg, v = ins.operands[0], ins.operands[1]
        dst = self.slot(ins)
        self.value_to_mem(agg, SP, dst)
        off, t = 0, ins.type
        for i in ins.indices:
            o, t = field_offset(t, int(i))
            off += o
        self.value_to_mem(v, SP, dst + off)

    # ---- control
    def op_phi(self, ins, bb):
        pass                                                # (written at the end of each predecessor)

    def moves_to(self, src_bb, dst_bb):
        """the parallel copy into dst_bb's phis on the edge from src_bb"""
        a = self.a
        phis = [p for p in dst_bb.instructions if p.opname == "phi"]
        if not phis:
            return
        moves = []
        for p in phis:
            v = next((v for v, blk in p.incomings if blk is src_bb), None)
            if v is None or v is p:
                continue
            moves.append((p, v))
        if not moves:
            return
        # values read: first into temporaries when a move would overwrite another move's source
        dst_locs = {self.where_key(p) for p, _ in moves}
        pending = []
        tmp_off = self.ptmp
        for p, v in moves:
            if self.where_key(v) in dst_locs:
                t = v.type
                if _scalar_int(t):
                    r = self.ival(v, S0)
                    a.str_(r, SP, tmp_off)
                elif _is_fp(t):
                    r = self.fval(v, F0)
                    a.fstr(r, SP, tmp_off)
                else:
                    s = size_align(t)[0]
                    if tmp_off + s > self.ptmp + self.ptmp_size:
                        raise Unsupported("phi copies too large")
                    self.copy(SP, tmp_off, SP, self.slot(v), s)
                    pending.append((p, ("mem", tmp_off, s)))
                    tmp_off += (s + 7) // 8 * 8
                    continue
                pending.append((p, ("tmp", tmp_off)))
                tmp_off += 8
                if tmp_off > self.ptmp + self.ptmp_size:
                    raise Unsupported("too many phis")
            else:
                pending.append((p, ("val", v)))
        for p, src in pending:
            t = p.type
            if src[0] == "val":
                v = src[1]
                if _scalar_int(t):
                    l = self.loc.get(id(p))
                    if l is not None:
                        self.ival_to(l[1], v)
                    else:
                        r = self.ival(v, S0)
                        a.str_(r, SP, self.slot(p))
                elif _is_fp(t):
                    l = self.loc.get(id(p))
                    if l is not None:
                        r = self.fval(v, l[1])
                        if r != l[1]:
                            a.fmov(l[1], r, _is_flt(t))
                    else:
                        r = self.fval(v, F0)
                        a.fstr(r, SP, self.slot(p), 4 if _is_flt(t) else 8)
                else:
                    self.value_to_mem(v, SP, self.slot(p))
            elif src[0] == "tmp":
                if _scalar_int(t):
                    l = self.loc.get(id(p))
                    if l is not None:
                        a.ldr(l[1], SP, src[1])
                    else:
                        a.ldr(S0, SP, src[1])
                        a.str_(S0, SP, self.slot(p))
                else:
                    l = self.loc.get(id(p))
                    if l is not None:
                        a.fldr(l[1], SP, src[1])
                    else:
                        a.fldr(F0, SP, src[1])
                        a.fstr(F0, SP, self.slot(p), 4 if _is_flt(t) else 8)
            else:
                self.copy(SP, self.slot(p), SP, src[1], src[2])

    def where_key(self, v):
        l = self.loc.get(id(v))
        if l is not None:
            return l
        if _tn(v) in ("Instr", "Argument") and _tn(v.type) != "VoidType" and id(v) not in self.amem:
            return ("m", self.slot(v))
        return ("c", id(v))

    def has_moves(self, src_bb, dst_bb):
        return any(p.opname == "phi" and any(blk is src_bb and v is not p for v, blk in p.incomings)
                   for p in dst_bb.instructions)

    def op_br(self, ins, bb):
        a = self.a
        if len(ins.operands) == 1:
            dst = ins.operands[0]
            self.moves_to(bb, dst)
            if dst is not self.next_block:
                a.b(self.blab(dst))
            return
        c, tb, fb = ins.operands
        cond = self.cond_of(c, ins)
        inv = INV
        tm, fm = self.has_moves(bb, tb), self.has_moves(bb, fb)
        if not tm:
            a.bcond(cond, self.blab(tb))
            self.moves_to(bb, fb)
            if fb is not self.next_block:
                a.b(self.blab(fb))
            return
        if not fm:
            a.bcond(inv[cond], self.blab(fb))
            self.moves_to(bb, tb)
            if tb is not self.next_block:
                a.b(self.blab(tb))
            return
        edge = self.lab + f"E{id(ins)}"
        a.bcond(cond, edge)
        self.moves_to(bb, fb)
        a.b(self.blab(fb))
        a.label(edge)
        self.moves_to(bb, tb)
        if tb is not self.next_block:
            a.b(self.blab(tb))

    def op_ret(self, ins, bb):
        a = self.a
        v = ins.operands[0] if ins.operands else None
        if v is not None:
            t = v.type
            if self.c:
                if _is_fp(t):
                    r = self.fval(v, 0)
                    if r != 0:
                        a.fmov(0, r, _is_flt(t))
                elif _scalar_int(t):
                    self.ival_to(0, v)
                else:                                       # i128: x0, x1; a struct of parts: x0, x1 / d0-d3
                    tmp = self.slot(v) if _tn(v) != "Constant" else None
                    if tmp is None:
                        tmp = self.ptmp_ret()
                        self.value_to_mem(v, SP, tmp)
                    if _is_i128(t):
                        a.ldr(0, SP, tmp)
                        a.ldr(1, SP, tmp + 8)
                    else:
                        for o, kind, r in self.struct_parts(t):
                            if kind in ("s", "d"):
                                a.fldr(r, SP, tmp + o, 4 if kind == "s" else 8)
                            else:
                                a.ldr(r, SP, tmp + o, kind)
            else:
                a.ldr(S1, SP, self.retp)
                self.value_to_mem(v, S1, 0)
        if self.cur_next is None and bb is self.fn.blocks[-1]:
            return
        a.b(self.lab + "@exit")

    def op_ret_void(self, ins, bb):
        if bb is not self.fn.blocks[-1]:
            self.a.b(self.lab + "@exit")

    def op_unreachable(self, ins, bb):
        self.a.e(0xD4200000)                                # brk #0

    # ---- calls
    def op_call(self, ins, bb):
        a = self.a
        f = ins.callee
        args = list(ins.args)
        if getattr(ins, "indirect", False) or _tn(f) != "Function":
            return self.c_call(None, args, ins, target=ins.operands[-1] if getattr(ins, "indirect", False) else f)
        name = f.name
        if name.startswith("llvm."):
            return self.intrinsic(ins, name, args)
        if id(f) in self.labels and id(f) not in self.cconv:   # the module's own function: memory convention
            off = 0
            for x in args:
                self.value_to_mem(x, SP, off)
                off += _slot(x.type)
            a.mov(0, SP)
            if _tn(ins.type) != "VoidType":
                a.addi(1, SP, self.slot(ins))
            else:
                a.addi(1, SP, off)
            a.bl_label(self.labels[id(f)])
            return
        self.c_call(name, args, ins, label=self.labels.get(id(f)) if id(f) in self.cconv else None,
                    sret=getattr(ins, "_anx_sret", False) or getattr(f, "_anx_sret", False))

    def c_call(self, name, args, ins, label=None, target=None, sret=False):
        a = self.a
        args = list(args)
        sret_arg = args.pop(0) if sret and args else None
        plan, _, _, _ = _aapcs([x.type for x in args], _nfixed(ins) if ins is not None else None)
        for x, where in zip(args, plan):                    # the stack's first (scratch registers only)
            if where[0] != "s":
                continue
            off = where[1]
            if _is_fp(x.type):
                v = self.fval(x, F0)
                if where[2] == 8 and _is_flt(x.type):       # (Apple variadic: a float goes as a double)
                    a.e(0x1E22C000 | (v << 5) | F0)
                    v = F0
                a.fstr(v, SP, off, 4 if (_is_flt(x.type) and where[2] == 4) else 8)
            elif _is_i128(x.type):
                self.value_to_mem(x, SP, off)
            else:
                v = self.signed(x, S0) if _is_int(x.type) and 1 < x.type.width < 64 else self.ival(x, S0)
                a.str_(v, SP, off, where[2] if where[2] in (1, 2, 4) else 8)
        for x, where in zip(args, plan):
            if where[0] == "d":
                r = where[1]
                v = self.fval(x, r)
                if v != r:
                    a.fmov(r, v, _is_flt(x.type))
            elif where[0] == "x":
                r = where[1]
                if _is_int(x.type) and 1 < x.type.width < 64:
                    v = self.signed(x, r)
                    if v != r:
                        a.mov(r, v)
                else:
                    self.ival_to(r, x)
            elif where[0] == "x2":
                r = where[1]
                if _tn(x) == "Constant":
                    c = self.const_of(x) or 0
                    a.movi(r, c & ((1 << 64) - 1))
                    a.movi(r + 1, (c >> 64) & ((1 << 64) - 1))
                else:
                    a.ldr(r, SP, self.slot(x))
                    a.ldr(r + 1, SP, self.slot(x) + 8)
        if sret_arg is not None:
            self.ival_to(8, sret_arg)
        if target is not None:
            if _tn(target) == "Function" and id(target) in self.labels:
                a.bl_label(self.labels[id(target)])
            elif _tn(target) == "Function":
                a.bl_sym(target.name)
            else:
                r = self.ival(target, S2)
                a.e(0xD63F0000 | (r << 5))                  # blr
        elif label is not None:
            a.bl_label(label)
        else:
            a.bl_sym(name)
        t = ins.type
        if _is_fp(t):
            self.fput(ins, 0)
        elif _scalar_int(t):
            self.canon(0, t)
            self.iput(ins, 0)
        elif _is_i128(t):
            a.str_(0, SP, self.slot(ins))
            a.str_(1, SP, self.slot(ins) + 8)
        elif _tn(t) != "VoidType":                          # a struct of parts: x0, x1 or d0-d3
            self.store_parts(t, self.slot(ins))

    def ptmp_ret(self):
        return self.rtmp

    def struct_parts(self, t):
        """[(offset, "x" | "d" | "s", register)] of a returned struct of parts"""
        ni = nf = 0
        out = []
        off = 0
        for k in range(len(t.elements)):
            e = t.elements[k]
            o, _ = field_offset(t, k)
            if _is_fp(e):
                out.append((o, "s" if _is_flt(e) else "d", nf))
                nf += 1
            elif _scalar_int(e):
                out.append((o, size_align(e)[0], ni))
                ni += 1
            else:
                raise Unsupported(f"a struct part {e}")
        return out

    def store_parts(self, t, slot):
        for o, kind, r in self.struct_parts(t):
            if kind in ("s", "d"):
                self.a.fstr(r, SP, slot + o, 4 if kind == "s" else 8)
            else:
                self.a.str_(r, SP, slot + o, kind)

    def intrinsic(self, ins, name, args):
        a = self.a
        base = name.split(".")[1]
        if base in ("sadd", "ssub", "smul", "uadd", "usub", "umul") and "with" in name:
            w = args[0].type.width
            pair = self.ovf.get(id(ins), [[], []])
            d = S2
            if w < 64:                                      # narrow: in 64 bits, out of range = overflow
                sgn = base[0] == "s"
                rx = self.signed(args[0], S0) if sgn else self.ival(args[0], S0)
                ry = self.signed(args[1], S1) if sgn else self.ival(args[1], S1)
                op3 = base[1:]
                if op3 == "add":
                    a.add(d, rx, ry)
                elif op3 == "sub":
                    a.sub(d, rx, ry)
                else:
                    a.mul(d, rx, ry)
                if sgn:
                    a.sext(S0, d, w) if w in (8, 16, 32) else (a.shifti("shl", S0, d, 64 - w),
                                                               a.shifti("ashr", S0, S0, 64 - w))
                    a.cmp(S0, d)
                    fl = "ne"
                elif op3 == "sub":
                    a.cmp(rx, ry)
                    fl = "lo"
                else:
                    a.shifti("lshr", S0, d, w)
                    a.cmpi(S0, 0)
                    fl = "ne"
                self.canon(d, args[0].type)
            elif base in ("sadd", "uadd"):
                rx = self.ival(args[0], S0)
                ry = self.ival(args[1], S1)
                a.rrr(0xAB000000, d, rx, ry)                # adds
                fl = "vs" if base == "sadd" else "hs"
            elif base in ("ssub", "usub"):
                rx = self.ival(args[0], S0)
                ry = self.ival(args[1], S1)
                a.rrr(0xEB000000, d, rx, ry)                # subs
                fl = "vs" if base == "ssub" else "lo"
            elif base == "smul":
                rx = self.ival(args[0], S0)
                ry = self.ival(args[1], S1)
                a.mul(d, rx, ry)
                a.smulh(S1 if ry != S1 else S0, rx, ry)
                hi = S1 if ry != S1 else S0
                a.rrr(0xEB800000, ZR, hi, d, 63)            # cmp hi, d, asr #63
                fl = "ne"
            else:
                rx = self.ival(args[0], S0)
                ry = self.ival(args[1], S1)
                a.mul(d, rx, ry)
                hi = S1 if ry != S1 else S0
                a.umulh(hi, rx, ry)
                a.cmpi(hi, 0)
                fl = "ne"
            # the flag first (cset keeps the flags), then the values where they go
            self.ovf_fl[id(ins)] = fl
            for e in pair[1]:
                if id(e) in self.noflag:
                    continue
                l = self.loc.get(id(e))
                if l is not None:
                    a.cset(l[1], fl)
                else:
                    a.cset(S0, fl)
                    a.str_(S0, SP, self.slot(e))
            for e in pair[0]:
                l = self.loc.get(id(e))
                if l is not None:
                    if l[1] != d:
                        a.mov(l[1], d)
                else:
                    a.str_(d, SP, self.slot(e))
            if self.uses.get(id(ins), 0) > len(pair[0]) + len(pair[1]):   # used as a whole: memory too
                a.str_(d, SP, self.slot(ins))
                a.cset(S0, fl)
                a.str_(S0, SP, self.slot(ins) + 8, 1)
            return
        single = _is_flt(ins.type)
        if base == "sqrt" and _is_fp(ins.type):
            r = self.fval(args[0], F0)
            d = self.fdst(ins)
            a.f1(0x1E61C000, d, r, single)
            return self.fput(ins, d)
        if base == "fabs" and _is_fp(ins.type):
            r = self.fval(args[0], F0)
            d = self.fdst(ins)
            a.f1(0x1E60C000, d, r, single)
            return self.fput(ins, d)
        if base in _FRINT and _is_fp(ins.type):
            r = self.fval(args[0], F0)
            d = self.fdst(ins)
            a.f1(_FRINT[base], d, r, single)
            return self.fput(ins, d)
        if base in ("minnum", "maxnum") and _is_fp(ins.type):
            x = self.fval(args[0], F0)
            y = self.fval(args[1], F1)
            d = self.fdst(ins)
            a.fop("fminnm" if base == "minnum" else "fmaxnm", d, x, y, single)
            return self.fput(ins, d)
        if base == "fma" and _is_fp(ins.type):
            x = self.fval(args[0], F0)
            y = self.fval(args[1], F1)
            z = self.fval(args[2], F2)
            d = self.fdst(ins)
            a.e((0x1F400000 & ~((1 << 22) if single else 0)) | (y << 16) | (z << 10) | (x << 5) | d)
            return self.fput(ins, d)
        if base == "copysign" and _is_dbl(ins.type):
            x = self.fval(args[0], F0)
            y = self.fval(args[1], F1)
            a.fmov_to_x(S0, x)
            a.fmov_to_x(S1, y)
            a.logici("and", S0, S0, (1 << 63) - 1)
            a.logici("and", S1, S1, 1 << 63)
            a.logic("or", S0, S0, S1)
            d = self.fdst(ins)
            a.fmov_from_x(d, S0)
            return self.fput(ins, d)
        if base in ("lifetime", "assume", "dbg", "experimental", "prefetch", "invariant", "sideeffect", "donothing"):
            return
        if base in ("trap", "debugtrap", "ubsantrap"):
            a.e(0xD4200000)                                 # brk #0
            return
        if base == "expect":
            r = self.ival(args[0], S0)
            return self.iput(ins, r)
        if base in ("ctlz", "cttz", "ctpop", "bswap", "bitreverse", "abs", "smin", "smax", "umin", "umax") and \
                _is_int(ins.type):
            w = ins.type.width
            d = self.idst(ins)
            if base in ("smin", "smax", "umin", "umax"):
                sg = base[0] == "s"
                x = self.signed(args[0], S0) if sg else self.ival(args[0], S0)
                y = self.signed(args[1], S1) if sg else self.ival(args[1], S1)
                a.cmp(x, y)
                a.csel(d, x, y, {"smin": "lt", "smax": "gt", "umin": "lo", "umax": "hi"}[base])
                self.canon(d, ins.type)
                return self.iput(ins, d)
            if base == "abs":
                x = self.signed(args[0], S0)
                a.cmpi(x, 0)
                a.e(0xDA800400 | (x << 16) | (COND["pl"] << 12) | (x << 5) | d)   # csneg d, x, x, pl
                self.canon(d, ins.type)
                return self.iput(ins, d)
            x = self.ival(args[0], S0)
            if base == "ctlz":
                a.e(0xDAC01000 | (x << 5) | d)              # clz (64 bits: the value is zero-extended)
                if w < 64:
                    a.subi(d, d, 64 - w)
            elif base == "cttz":
                if w < 64:
                    a.logici("or", S1, x, 1 << w)           # (a zero gives w)
                    x = S1
                a.e(0xDAC00000 | (x << 5) | d)              # rbit
                a.e(0xDAC01000 | (d << 5) | d)              # clz
            elif base == "ctpop":
                a.fmov_from_x(F0, x)
                a.e(0x0E205800 | (F0 << 5) | F0)            # cnt v.8b
                a.e(0x0E31B800 | (F0 << 5) | F0)            # addv b, v.8b
                a.fmov_to_x(d, F0)
                a.logici("and", d, d, 0xFF)
            elif base == "bswap":
                a.e(0xDAC00C00 | (x << 5) | d)              # rev
                if w < 64:
                    a.shifti("lshr", d, d, 64 - w)
            else:                                           # bitreverse
                a.e(0xDAC00000 | (x << 5) | d)
                if w < 64:
                    a.shifti("lshr", d, d, 64 - w)
            return self.iput(ins, d)
        if base == "va_start" and APPLE[0]:               # Apple: va_list is the address of the first one
            p = self.ival(args[0], S1)
            if p != S1:
                a.mov(S1, p)
            a.addi(S0, FP, 16 + self.named_st)
            a.str_(S0, S1, 0)
            return
        if base == "va_start":                            # the AAPCS64 va_list: stack, gr_top, vr_top, offsets
            if self.va_save is None:
                raise Unsupported("va_start outside a variadic function")
            p = self.ival(args[0], S1)
            if p != S1:
                a.mov(S1, p)
            a.addi(S0, FP, 16 + self.named_st)
            a.str_(S0, S1, 0)
            a.addi(S0, SP, self.va_save + 64)
            a.str_(S0, S1, 8)
            a.addi(S0, SP, self.va_save + 192)
            a.str_(S0, S1, 16)
            a.movi(S0, (-(8 - self.named_gr) * 8) & 0xFFFFFFFF)
            a.str_(S0, S1, 24, 4)
            a.movi(S0, (-(8 - self.named_fr) * 16) & 0xFFFFFFFF)
            a.str_(S0, S1, 28, 4)
            return
        if base in ("va_end", "va_copy"):
            if base == "va_copy":
                d = self.ival(args[0], S0)
                if d != S0:
                    a.mov(S0, d)
                src = self.ival(args[1], S1)
                self.copy(S0, 0, src, 0, 8 if APPLE[0] else 32)
            return
        if base == "stacksave":
            d = self.idst(ins)
            a.mov(d, SP)
            return self.iput(ins, d)
        if base == "stackrestore":
            a.mov(SP, self.ival(args[0], S0))
            return
        if base in ("memcpy", "memmove", "memset"):
            return self.c_call(base, args[:3], ins)
        if base in _CFUN and _is_dbl(ins.type):
            return self.c_call(_CFUN[base], args, ins)
        raise Unsupported(f"intrinsic {name}")


# ------------------------------------------------------------------------------------------- module
def compile_module(module, exported, optimize=True, c_code=False, apple=False):
    """bytes of an ELF64 AArch64 object with the module's functions and data; `exported`: {function name: symbol}.
    c_code: a C program (ANX C): every function and global, data with addresses in it"""
    import os as _os
    plain = set(_os.environ.get("APSI_A64_PLAIN", "").split(","))    # (debugging: these functions not optimized)
    noregs = set(_os.environ.get("APSI_A64_NOREGS", "").split(","))  # (debugging: these with no registers)
    APPLE[0] = apple
    data_globals = [g for g in module.global_values if _tn(g) == "GlobalVariable" and not (
        g.name in ("apsi_err", "apsi_native_stack_floor") and g.initializer is None and
        getattr(g, "_anx_data", None) is None)]
    if not c_code:
        for g in data_globals:
            if g.name not in ("apsi_err", "apsi_native_stack_floor"):
                raise Unsupported(f"global {g.name}")
        data_globals = []
    asm = Asm()
    fns = [f for f in module.functions if f.blocks]
    labels = {id(f): f"F{id(f)}_@start" for f in fns}
    order = [f for f in fns if f.linkage not in ("internal", "private")] if optimize else list(fns)
    done = {}
    addr_taken = set()
    for gv in data_globals:                                   # functions whose address is in data: called from C
        for _, tgt, _ in getattr(gv, "_anx_relocs", []):
            if _tn(tgt) == "Function" and getattr(tgt, "blocks", None):
                addr_taken.add(id(tgt))
                if tgt not in order:
                    order.append(tgt)
    if optimize:
        from .x64opt import convert, optimize as opt, simplify

        class _Bodies(dict):
            def __init__(self, fs):
                super().__init__()
                self.fs = {id(f): f for f in fs if f.linkage in ("internal", "private")
                           and not getattr(getattr(f, "function_type", None), "var_arg", False)
                           and "returns_twice" not in getattr(f, "attributes", ())}   # (own frame needed)

            def __contains__(self, k):
                if k in self.fs and not dict.__contains__(self, k):
                    try:
                        b = convert(self.fs[k])
                        simplify(b)
                        self[k] = b
                    except Exception:                       # noqa: BLE001 - not inlined then
                        self.fs.pop(k)
                return dict.__contains__(self, k)
        bodies = _Bodies(fns)
    k = 0
    while k < len(order):
        f = order[k]
        k += 1
        rt = _calls_returns_twice(f) or f.name in plain or "*" in plain
        big = c_code and sum(len(b.instructions) for b in f.blocks) > _BIG    # (as the x86-64 back end: quick passes)
        g = (opt(convert(f), bodies, quick=big) if not rt else convert(f)) if optimize else f
        done[id(f)] = g
        for b in g.blocks:
            for i in b.instructions:
                c = getattr(i, "callee", None) if i.opname == "call" else None
                if c is not None and getattr(c, "blocks", None) and id(c) not in done and c not in order:
                    order.append(c)
                for o in ([v for v, _ in i.incomings] if i.opname == "phi" else i.operands):
                    if _tn(o) == "Function" and getattr(o, "blocks", None):
                        addr_taken.add(id(o))
                        if id(o) not in done and o not in order:
                            order.append(o)
    cconv = set(addr_taken)
    for f in order:
        if regs_only(f):
            cconv.add(id(f))
    starts = {}
    if c_code:
        cconv |= {id(f) for f in order}                       # (C: every function in the C convention)
    for f in order:
        if f.linkage not in ("internal", "private") and id(f) not in cconv:
            raise Unsupported(f"exported function {f.name} needs the memory convention")
        starts[f.name] = 4 * asm.pos()
        g = done[id(f)]
        fg = FnGen(g, asm, labels, cconv, f"F{id(f)}_", c=id(f) in cconv)
        fg.name = f.name
        fg.far = c_code
        fg.sret = bool(getattr(f, "_anx_sret", False)) and id(f) in cconv
        fg.variadic = bool(getattr(getattr(f, "function_type", None), "var_arg", False))
        fg.noregs = _calls_returns_twice(f) or f.name in noregs
        state = (len(asm.w), dict(asm.labels), len(asm.fix), len(asm.relocs))
        extra = 0
        while True:
            fg.extra_frame = extra
            try:
                fg.gen()
                break
            except _Regrow as e:                            # roll the function back, write it with the room it needs
                extra += (e.args[0] + 15) // 16 * 16
                del asm.w[state[0]:]
                asm.labels = dict(state[1])
                del asm.fix[state[2]:]
                del asm.relocs[state[3]:]
                fg = FnGen(g, asm, labels, cconv, f"F{id(f)}_", c=id(f) in cconv)
                fg.name, fg.far = f.name, c_code
                fg.sret = bool(getattr(f, "_anx_sret", False)) and id(f) in cconv
                fg.variadic = bool(getattr(getattr(f, "function_type", None), "var_arg", False))
                fg.noregs = _calls_returns_twice(f)
    text = asm.finish()
    syms = {sym: starts[n] for n, sym in exported.items() if n in starts}
    if c_code:
        from .x64 import _data_of
        local_fns = {f.name: starts[f.name] for f in order if f.name in starts and f.name not in exported}
        return _elf_full(text, syms, local_fns, asm.relocs, _data_of(data_globals))
    return _elf(text, syms, asm.relocs)


def _elf_full(text, syms, local_fns, relocs, datas):
    """an AArch64 ELF object with .text, .data, .rodata (and .bss), their relocations and symbols"""
    secs = {".data": bytearray(), ".rodata": bytearray()}
    where, drel, undefined = {}, {".data": [], ".rodata": []}, set()
    for name, data, align, writable, local, defined, rel, tls in datas:
        if not defined:
            undefined.add(name)
            continue
        if tls:
            raise Unsupported(f"thread-local {name} (ANX C lowers __thread for this target)")
        sec = ".data" if writable or rel else ".rodata"
        b = secs[sec]
        while len(b) % align:
            b.append(0)
        where[name] = (sec, len(b), local, len(data))
        for off, sym, add in rel:
            drel[sec].append((len(b) + off, sym, add))
        b.extend(data)
    strtab = bytearray(b"\0")

    def sname(n):
        off = len(strtab)
        strtab.extend(n.encode() + b"\0")
        return off
    secidx = {".text": 1, ".data": 3, ".rodata": 5}
    symtab = bytearray(24)
    index = {}
    for sec in (".text", ".data", ".rodata"):
        symtab += struct.pack("<IBBHQQ", 0, 3, 0, secidx[sec], 0, 0)
    for n, off in local_fns.items():
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x02, 0, 1, off, 0)
    for n, (sec, off, local, size) in where.items():
        if local:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x01, 0, secidx[sec], off, size)
    nlocal = len(symtab) // 24
    for n, off in syms.items():
        if n in index:
            continue
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x12, 0, 1, off, 0)
    for n, (sec, off, local, size) in where.items():
        if not local:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x11, 0, secidx[sec], off, size)
    refs = {s for _, s, _, _ in relocs} | {s for r in drel.values() for _, s, _ in r} | undefined
    for n in sorted(refs):
        if n not in index:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x10, 0, 0, 0, 0)
    rtext = bytearray()
    for off, s_, typ, add in relocs:
        rtext += struct.pack("<QQq", off, (index[s_] << 32) | typ, add)
    rdata = {}
    for sec in (".data", ".rodata"):
        r = bytearray()
        for pos, sym, add in drel[sec]:
            r += struct.pack("<QQq", pos, (index[sym] << 32) | 257, add)      # R_AARCH64_ABS64
        rdata[sec] = r
    shstr = b"\0.text\0.rela.text\0.data\0.rela.data\0.rodata\0.rela.rodata\0.symtab\0.strtab\0.shstrtab\0" \
            b".note.GNU-stack\0"

    def nm(s_):
        return shstr.index(s_.encode() + b"\0")
    pos = 64
    parts = []

    def place(data, align):
        nonlocal pos
        pos = (pos + align - 1) // align * align
        start = pos
        parts.append((start, data))
        pos += len(data)
        return start
    o_text = place(text, 16)
    o_rtext = place(bytes(rtext), 8)
    o_data = place(bytes(secs[".data"]), 16)
    o_rdata = place(bytes(rdata[".data"]), 8)
    o_ro = place(bytes(secs[".rodata"]), 16)
    o_rro = place(bytes(rdata[".rodata"]), 8)
    o_sym = place(bytes(symtab), 8)
    o_str = place(bytes(strtab), 1)
    o_shs = place(shstr, 1)
    shoff = (pos + 7) // 8 * 8
    sh = bytearray(64)
    sh += struct.pack("<IIQQQQIIQQ", nm(".text"), 1, 6, 0, o_text, len(text), 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", nm(".rela.text"), 4, 0x40, 0, o_rtext, len(rtext), 7, 1, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", nm(".data"), 1, 3, 0, o_data, len(secs[".data"]), 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", nm(".rela.data"), 4, 0x40, 0, o_rdata, len(rdata[".data"]), 7, 3, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", nm(".rodata"), 1, 2, 0, o_ro, len(secs[".rodata"]), 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", nm(".rela.rodata"), 4, 0x40, 0, o_rro, len(rdata[".rodata"]), 7, 5, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", nm(".symtab"), 2, 0, 0, o_sym, len(symtab), 8, nlocal, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", nm(".strtab"), 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", nm(".shstrtab"), 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", nm(".note.GNU-stack"), 1, 0, 0, o_shs, 0, 0, 0, 1, 0)
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 11, 9)
    out = bytearray(hdr)
    for start, data in parts:
        out.extend(b"\0" * (start - len(out)))
        out.extend(data)
    out.extend(b"\0" * (shoff - len(out)))
    out.extend(sh)
    return bytes(out)


def _elf(text, syms, relocs):
    names = sorted({s for _, s, _, _ in relocs} - set(syms))
    strtab = bytearray(b"\0")

    def sname(n):
        off = len(strtab)
        strtab.extend(n.encode() + b"\0")
        return off
    symtab = bytearray(24)
    symtab += struct.pack("<IBBHQQ", 0, 3, 0, 1, 0, 0)       # STT_SECTION .text (local)
    nlocal = 2
    index = {}
    k = nlocal
    for n, off in sorted(syms.items(), key=lambda x: x[1]):
        symtab += struct.pack("<IBBHQQ", sname(n), (1 << 4) | 2, 0, 1, off, 0)   # GLOBAL FUNC
        index[n] = k
        k += 1
    for n in names:
        symtab += struct.pack("<IBBHQQ", sname(n), (1 << 4) | 0, 0, 0, 0, 0)    # GLOBAL NOTYPE UND
        index[n] = k
        k += 1
    rela = bytearray()
    for off, s, typ, add in relocs:
        rela += struct.pack("<QQq", off, (index[s] << 32) | typ, add)
    shstr = bytearray(b"\0")

    def shname(n):
        off = len(shstr)
        shstr.extend(n.encode() + b"\0")
        return off
    n_text, n_rela, n_sym, n_str, n_shstr, n_note = (shname(x) for x in
                                                     (".text", ".rela.text", ".symtab", ".strtab", ".shstrtab",
                                                      ".note.GNU-stack"))
    body = bytearray()
    off = 64

    def put(data, align):
        nonlocal off
        while (off + len(body)) % align:
            body.append(0)
        at = off + len(body)
        body.extend(data)
        return at
    o_text = put(text, 16)
    o_rela = put(bytes(rela), 8)
    o_sym = put(bytes(symtab), 8)
    o_str = put(bytes(strtab), 1)
    o_shstr = put(bytes(shstr), 1)
    while (off + len(body)) % 8:
        body.append(0)
    shoff = off + len(body)
    sh = bytearray(64)                                        # null section
    sh += struct.pack("<IIQQQQIIQQ", n_text, 1, 6, 0, o_text, len(text), 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", n_rela, 4, 0x40, 0, o_rela, len(rela), 3, 1, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", n_sym, 2, 0, 0, o_sym, len(symtab), 4, nlocal, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", n_str, 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", n_shstr, 3, 0, 0, o_shstr, len(shstr), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", n_note, 1, 0, 0, o_shstr, 0, 0, 0, 1, 0)
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 1, 183, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 7, 5)
    return hdr + bytes(body) + bytes(sh)
