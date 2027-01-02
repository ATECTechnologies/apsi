"""Apsi's own machine-code back end: the IR the native compiler and ANX C build (apsi/ir objects, in memory, LLVM's
instruction set) to an x86-64 object file (ELF on Linux, COFF on Windows) with no LLVM and no C compiler.

    obj_bytes = compile_module(module, exported=["apsi_direct_..."], fmt="elf")

It takes the subset of LLVM IR that apsi/native/compiler.py writes for scalar code, lists and arrays: integer
arithmetic of 1 to 64 bits, double arithmetic and comparisons, the overflow intrinsics, loads, stores, getelementptr,
structs and arrays as values, phi, select, calls between the module's functions and calls of C library functions.
Anything else raises Unsupported and the caller says what is missing (there is no other compiler to fall back to).

The code is simple and checkable rather than fast: every IR value has its own stack slot, each instruction loads its
operands into rax / rcx / xmm0 / xmm1, computes and stores the result. It is several times slower than LLVM -O3 on
tight loops (docs/NATIVE.md has measurements) and many times faster than the ordinary compiled body.

Calling conventions: functions the module exports follow the platform's C convention (System V or Windows x64) for
scalar and pointer arguments; the module's own functions call each other with rdi = the address of their arguments
(laid out one after the other, 8-byte aligned) and rsi = the address where the result goes.
"""
import os
import math
import struct

INT_REGS_SYSV = [7, 6, 2, 1, 8, 9]          # rdi rsi rdx rcx r8 r9
INT_REGS_WIN = [1, 2, 8, 9]                 # rcx rdx r8 r9
RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = range(8)


def has_avx():
    """the processor this runs on (and its operating system) has AVX: 256-bit ymm registers; APSI_X64_AVX=0 / 1
    decides instead"""
    import os
    e = os.environ.get("APSI_X64_AVX")
    if e in ("0", "1"):
        return e == "1"
    try:
        if os.name == "nt":
            import ctypes
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(39))   # PF_AVX_INSTRUCTIONS_AVAILABLE
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("flags"):
                        return " avx " in line + " "
            return False
        import subprocess
        r = subprocess.run(["sysctl", "-n", "hw.optional.avx1_0"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() == "1"
    except Exception:                                   # noqa: BLE001 - unknown: SSE2 only
        return False


class Unsupported(Exception):
    pass


# ----------------------------------------------------------------------------------------------- types and layout
def _tn(t):
    n = type(t).__name__
    return "PointerType" if n in ("_TypedPointerType", "PointerType") else n


def size_align(t):
    n = _tn(t)
    if n == "IntType":
        w = t.width
        b = 1 if w <= 8 else 2 if w <= 16 else 4 if w <= 32 else 8 if w <= 64 else None
        if b is None:
            if w == 128:
                return 16, 16
            raise Unsupported(f"i{w}")
        return b, b
    if n == "DoubleType":
        return 8, 8
    if n == "FloatType":
        return 4, 4
    if n == "PointerType":
        return 8, 8
    if n in ("LiteralStructType", "IdentifiedStructType"):
        if getattr(t, "packed", False):
            raise Unsupported("packed struct")
        off, al = 0, 1
        for e in t.elements:
            s, a = size_align(e)
            off = (off + a - 1) // a * a + s
            al = max(al, a)
        return (off + al - 1) // al * al, al
    if n == "ArrayType":
        s, a = size_align(t.element)
        return s * t.count, a
    if n == "VoidType":
        return 0, 1
    raise Unsupported(f"type {t}")


def field_offset(t, i):
    n = _tn(t)
    if n in ("LiteralStructType", "IdentifiedStructType"):
        off = 0
        for k, e in enumerate(t.elements):
            s, a = size_align(e)
            off = (off + a - 1) // a * a
            if k == i:
                return off, e
            off += s
        raise Unsupported("struct index")
    if n == "ArrayType":
        return size_align(t.element)[0] * i, t.element
    raise Unsupported(f"field of {t}")


def _slot(t):
    s, _ = size_align(t)
    return max(8, (s + 7) // 8 * 8)


def _is_int(t):
    return _tn(t) == "IntType"


def _is_dbl(t):
    return _tn(t) == "DoubleType"


# float32 in single precision (APSI_X64_F32=0: the older way, each float held as its double and rounded after each
# operation, with a conversion at every load, store and call)
_F32N = os.environ.get("APSI_X64_F32", "1") != "0"


def _is_flt(t):
    """float: held in single precision in the low 4 bytes of xmm registers and value slots (with _F32N; else as a
    double, rounded to float after each operation), 4 bytes in memory"""
    return _tn(t) == "FloatType"


def _f32n(t):
    """a float held in single precision"""
    return _F32N and _tn(t) == "FloatType"


def _fbits(t, c):
    """the bits of constant c as t is held in a register: a float's single precision bits (with _F32N), or a
    double's"""
    c = 0.0 if c is None or not isinstance(c, (int, float)) else float(c)
    if _f32n(t):
        try:
            return struct.unpack("<I", struct.pack("<f", c))[0]
        except OverflowError:
            return 0x7F800000 if c > 0 else 0xFF800000
    if _tn(t) == "FloatType":
        c = struct.unpack("<f", struct.pack("<f", c))[0] if abs(c) < 3.5e38 or c != c else c
    return struct.unpack("<Q", struct.pack("<d", c))[0]


def _is_fp(t):
    return _tn(t) in ("DoubleType", "FloatType")


def _is_ptr(t):
    return _tn(t) == "PointerType"


def _scalar_int(t):
    return (_is_int(t) and t.width <= 64) or _is_ptr(t)


def _nonneg(v, depth=0):
    """an i64 value known to be 0 or more: x * x (checked for overflow: used only where it did not overflow), a
    zero extension, an unsigned shift right by 1 or more, `and` with a non-negative constant, a remainder of a
    non-negative value, a small constant"""
    if depth > 4:
        return False
    n = getattr(v, "opname", None)
    if _tn(v) == "Constant":
        c = getattr(v, "constant", None)
        return isinstance(c, int) and 0 <= c < (1 << 62)
    if n == "extractvalue" and list(v.indices) == [0]:
        c = v.operands[0]
        if getattr(c, "opname", None) == "call" and _tn(c.callee) == "Function" and \
                c.callee.name.startswith("llvm.smul.with.overflow") and c.operands[0] is c.operands[1]:
            return True
        return False
    if n == "mul" and v.operands[0] is v.operands[1] and "nsw" in (getattr(v, "flags", None) or ()):
        return True
    if n == "zext" or n == "lshr" and _tn(v.operands[1]) == "Constant" and (v.operands[1].constant or 0) > 0:
        return True
    if n == "and":
        return any(_tn(x) == "Constant" and isinstance(x.constant, int) and 0 <= x.constant < (1 << 63) for x in v.operands)
    if n in ("srem", "urem", "sdiv", "udiv"):
        return n[0] == "u" or _nonneg(v.operands[0], depth + 1) and _nonneg(v.operands[1], depth + 1)
    return False


def _mul_small(a, r, t, c):
    """r = r * c for a constant c (t: a register it may use): 2^k +- 1 as a shift and an add or a subtract (one
    cycle each, beside the multiplier: a remainder by 3, 5, 7, 9, 15, 17 ... keeps the multiply port free)"""
    k1, k2 = (c - 1).bit_length() - 1, (c + 1).bit_length() - 1
    if c > 2 and (c - 1) & (c - 2) == 0 and k1 > 0:          # c = 2^k + 1
        a.mov_rr(t, r)
        a.shift_imm("shl", r, k1)
        a.alu("add", r, t)
    elif c > 2 and (c + 1) & c == 0 and k2 > 0:              # c = 2^k - 1
        a.mov_rr(t, r)
        a.shift_imm("shl", r, k2)
        a.alu("sub", r, t)
    else:
        a.mov_imm(t, c)
        a.imul(r, t)


def _sdiv_magic(d):
    """(M, s) for signed 64-bit division by d > 2 (not a power of two): q = (hi(M * n) [+ n when M < 0]) >> s,
    plus 1 when n < 0 (Hacker's Delight, figure 10-1)"""
    two63 = 1 << 63
    anc = two63 - 1 - two63 % d
    p = 63
    q1, r1 = divmod(two63, anc)
    q2, r2 = divmod(two63, d)
    while True:
        p += 1
        q1, r1 = 2 * q1, 2 * r1
        if r1 >= anc:
            q1, r1 = q1 + 1, r1 - anc
        q2, r2 = 2 * q2, 2 * r2
        if r2 >= d:
            q2, r2 = q2 + 1, r2 - d
        delta = d - r2
        if not (q1 < delta or (q1 == delta and r1 == 0)):
            break
    m = q2 + 1
    return (m - (1 << 64) if m >= 1 << 63 else m), p - 64


def _inline_fminmax(i):
    """a call of C's fmin / fmax on doubles: done inline (op_call), so it is no call for the registers"""
    f = getattr(i, "callee", None)
    return i.opname == "call" and _tn(f) == "Function" and f.name in ("fmin", "fmax") and \
        len(i.operands) == 2 and all(_is_dbl(x.type) for x in i.operands) and _is_dbl(i.type)


def _udiv_magic(d):
    """(M, s) for unsigned 64-bit division by d > 2, not a power of two: q = hi(M * n) >> s when M < 2^64, else
    the 65-bit form (Hacker's Delight 10-8)"""
    n_ = 64
    nc = (1 << n_) - 1 - ((1 << n_) - d) % d
    p = n_
    while (1 << p) <= nc * (d - 1 - ((1 << p) - 1) % d):
        p += 1
    return ((1 << p) + d - 1 - ((1 << p) - 1) % d) // d, p - n_


def _is_i128(t):
    return _is_int(t) and t.width == 128


_I128_OPS = {"add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "udiv", "urem", "sdiv", "srem", "zext",
             "sext", "trunc", "icmp", "sitofp", "uitofp", "fptosi", "fptoui"}


def _i128_call(i):
    """an i128 instruction done by a C helper (a call: the pool's registers do not survive it)"""
    op = i.opname
    return (op in ("udiv", "urem", "sdiv", "srem", "fptosi", "fptoui") and _is_i128(i.type)) or \
        (op in ("sitofp", "uitofp") and _is_i128(i.operands[0].type))


# ---------------------------------------------------------------------------------------------------- encoder
class Asm:
    def __init__(self):
        self.b = bytearray()
        self.labels = {}
        self.fix = []              # (position of rel32, label)
        self.relocs = []           # (position of rel32, symbol, kind) kind: "call" | "gotpc"

    def e(self, *bs):
        self.b.extend(bs)

    def label(self, name, keep=False):
        j = getattr(self, "last_jmp", None)            # a jump to the very next instruction: dropped
        if j is not None and j[0] + 5 == len(self.b) and j[1] == name and self.fix and self.fix[-1][0] == j[0] + 1:
            end = j[0] + 5
            del self.b[j[0]:]
            self.fix.pop()
            by_pos = self.__dict__.setdefault("by_pos", {})
            for k in by_pos.pop(end, ()):                # labels placed after the jump's start (only at its end:
                if self.labels.get(k) == end:            # nothing is inside a jump) now point here
                    self.labels[k] = j[0]
                    by_pos.setdefault(j[0], []).append(k)
        self.last_jmp = None
        self.labels[name] = len(self.b)
        self.__dict__.setdefault("by_pos", {}).setdefault(len(self.b), []).append(name)
        if not keep:
            self.nlabels = getattr(self, "nlabels", 0) + 1   # a register's value from before a label is not known

    def rel32_to(self, label):
        self.fix.append((len(self.b), label))
        self.b.extend(b"\0\0\0\0")

    def const_f64(self, x, bits):                    # movsd x, [rip + constant]  (the constants follow the code)
        if bits == 0:
            self._rr([0x0F, 0x57], x, x, w=False, pre=(0x66,))     # xorpd x, x
            return
        self.b.append(0xF2)
        if x & 8:
            self.b.append(0x44)
        self.b.extend([0x0F, 0x10, 0x05 | ((x & 7) << 3)])
        self.cfix = getattr(self, "cfix", [])
        self.cfix.append((len(self.b), bits))
        self.b.extend(b"\0\0\0\0")

    def finish(self):
        cfix = getattr(self, "cfix", [])
        if cfix:                                        # the constant pool, after the code (8-byte aligned)
            while len(self.b) % 16:
                self.b.append(0xCC)
            where = {}
            for _, bits in cfix:
                if bits not in where:
                    where[bits] = len(self.b)
                    self.b.extend(struct.pack("<Q", bits))
            for pos, bits in cfix:
                struct.pack_into("<i", self.b, pos, where[bits] - (pos + 4))
        for pos, lab in self.fix:
            if lab not in self.labels:
                raise Unsupported(f"label {lab}" + (f" (function {self.names[lab]})" if lab in getattr(self, "names", {}) else ""))
            struct.pack_into("<i", self.b, pos, self.labels[lab] - (pos + 4))

    # REX + opcode + ModRM for register-register (reg, rm)
    def _rr(self, ops, reg, rm, w=True, pre=()):
        self.b.extend(pre)
        rex = 0x40 | (8 if w else 0) | (4 if reg & 8 else 0) | (1 if rm & 8 else 0)
        if rex != 0x40 or w:
            self.b.append(rex)
        self.b.extend(ops)
        self.b.append(0xC0 | ((reg & 7) << 3) | (rm & 7))

    # memory operand [base + disp32]
    def _rm(self, ops, reg, base, disp, w=True, pre=(), force_rex=False):
        """memory operand [base + disp32], or [b + i*scale + disp32] when base is (b, i, scale)"""
        if isinstance(base, tuple):
            b, i, sc = base
            if (i & 15) == 4:
                raise Unsupported("rsp index")
            self.b.extend(pre)
            rex = 0x40 | (8 if w else 0) | (4 if reg & 8 else 0) | (2 if i & 8 else 0) | (1 if b & 8 else 0)
            if rex != 0x40 or force_rex:
                self.b.append(rex)
            self.b.extend(ops)
            mod = 0x00 if disp == 0 and (b & 7) != 5 else (0x40 if -128 <= disp < 128 else 0x80)
            self.b.append(mod | ((reg & 7) << 3) | 4)
            self.b.append({1: 0, 2: 1, 4: 2, 8: 3}[sc] << 6 | (i & 7) << 3 | (b & 7))
            self._disp(mod, disp)
            return
        self.b.extend(pre)
        rex = 0x40 | (8 if w else 0) | (4 if reg & 8 else 0) | (1 if base & 8 else 0)
        if rex != 0x40 or force_rex:
            self.b.append(rex)
        self.b.extend(ops)
        mod = 0x00 if disp == 0 and (base & 7) != 5 else (0x40 if -128 <= disp < 128 else 0x80)
        self.b.append(mod | ((reg & 7) << 3) | (base & 7))
        if (base & 7) == 4:
            self.b.append(0x24)                           # (rsp / r12 as the base: a SIB byte with no index)
        self._disp(mod, disp)

    def _disp(self, mod, disp):                      # the shortest displacement: none, 8 or 32 bits
        if mod == 0x40:
            self.b.append(disp & 0xFF)
        elif mod == 0x80:
            self.b.extend(struct.pack("<i", disp))

    # loads and stores
    def load(self, r, base, disp, size=8):          # zero-extending
        if size == 8:
            self._rm([0x8B], r, base, disp)
        elif size == 4:
            self._rm([0x8B], r, base, disp, w=False)
        elif size == 2:
            self._rm([0x0F, 0xB7], r, base, disp)
        elif size == 1:
            self._rm([0x0F, 0xB6], r, base, disp)
        else:
            raise Unsupported("load size")

    def store(self, base, disp, r, size=8):
        if size == 8:
            self._rm([0x89], r, base, disp)
        elif size == 4:
            self._rm([0x89], r, base, disp, w=False)
        elif size == 2:
            self._rm([0x89], r, base, disp, w=False, pre=(0x66,))
        elif size == 1:
            self._rm([0x88], r, base, disp, w=False, force_rex=True)
        else:
            raise Unsupported("store size")

    def store_imm(self, base, disp, v, size=8):
        """mov [mem], imm (8 bytes: a sign-extended imm32)"""
        if size == 1:
            self._rm([0xC6], 0, base, disp, w=False)
            self.b.append(v & 0xFF)
        elif size == 2:
            self._rm([0xC7], 0, base, disp, w=False, pre=(0x66,))
            self.b.extend(struct.pack("<H", v & 0xFFFF))
        elif size == 4:
            self._rm([0xC7], 0, base, disp, w=False)
            self.b.extend(struct.pack("<I", v & 0xFFFFFFFF))
        else:
            self._rm([0xC7], 0, base, disp)
            self.b.extend(struct.pack("<i", v))

    def lea(self, r, base, disp):
        self._rm([0x8D], r, base, disp)

    def mov_imm(self, r, v):
        v &= (1 << 64) - 1
        if v == 0:                                      # xor r32, r32
            self._rr([0x31], r, r, w=False)
            return
        if v < (1 << 32):                               # mov r32, imm32 (zero-extends)
            if r & 8:
                self.b.append(0x41)
            self.b.append(0xB8 + (r & 7))
            self.b.extend(struct.pack("<I", v))
            return
        if v >= (1 << 64) - (1 << 31):                  # mov r64, simm32
            self._rr([0xC7], 0, r)
            self.b.extend(struct.pack("<i", v - (1 << 64)))
            return
        self.b.append(0x48 | (1 if r & 8 else 0))
        self.b.append(0xB8 + (r & 7))
        self.b.extend(struct.pack("<Q", v))

    def mov_rr(self, dst, src):
        self._rr([0x89], src, dst)

    def alu(self, op, dst, src):                    # add or and sub xor cmp: dst op= src
        code = {"add": 0x01, "or": 0x09, "and": 0x21, "sub": 0x29, "xor": 0x31, "cmp": 0x39, "test": 0x85}[op]
        self._rr([code], src, dst)

    def alu_m(self, op, dst, base, disp):            # dst op= [base + disp]
        code = {"add": 0x03, "or": 0x0B, "and": 0x23, "sub": 0x2B, "xor": 0x33, "cmp": 0x3B}[op]
        self._rm([code], dst, base, disp)

    def imul_m(self, dst, base, disp):
        self._rm([0x0F, 0xAF], dst, base, disp)

    def sse_m(self, op, dst, base, disp, single=False):   # addsd dst, [base + disp] ... (addss: single)
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E}[op]
        self._rm([0x0F, code], dst, base, disp, w=False, pre=(0xF3 if single else 0xF2,))

    def alu_imm(self, op, dst, v):                  # dst op= simm32
        ext = {"add": 0, "or": 1, "and": 4, "sub": 5, "xor": 6, "cmp": 7}[op]
        self._rr([0x81], ext, dst)
        self.b.extend(struct.pack("<i", v))

    def movapd(self, dst, src):
        self._rr([0x0F, 0x28], dst, src, w=False, pre=(0x66,))

    def raw_rr(self, ops, reg, rm, w=True, pre=()):     # any other register-register form (flushes first)
        self._rr(ops, reg, rm, w, pre)

    def raw_rm(self, ops, reg, base, disp, w=True, pre=()):
        self._rm(ops, reg, base, disp, w, pre)

    def align16(self):
        """multi-byte NOPs up to the next 16-byte boundary"""
        nops = {1: b"\x90", 2: b"\x66\x90", 3: b"\x0f\x1f\x00", 4: b"\x0f\x1f\x40\x00",
                5: b"\x0f\x1f\x44\x00\x00", 6: b"\x66\x0f\x1f\x44\x00\x00",
                7: b"\x0f\x1f\x80\x00\x00\x00\x00", 8: b"\x0f\x1f\x84\x00\x00\x00\x00\x00"}
        n = (-len(self.b)) % 16
        while n:
            k = min(n, 8)
            self.b.extend(nops[k])
            n -= k

    def movupd_load(self, x, base, disp):
        self._rm([0x0F, 0x10], x, base, disp, w=False, pre=(0x66,))

    def movupd_store(self, base, disp, x):
        self._rm([0x0F, 0x11], x, base, disp, w=False, pre=(0x66,))

    def vex(self, op, reg, vvvv, rm, L=1, mmmmm=1, mem=None, imm=None, pp=1, W=0):
        """a VEX-encoded instruction (66 prefix, W0): reg in modrm.reg, rm a register or mem=(base, index, scale,
        disp) / (base, disp)"""
        X = B = 0
        if mem is None:
            B = rm >> 3
        elif len(mem) == 4:
            X, B = mem[1] >> 3, mem[0] >> 3
        else:
            B = mem[0] >> 3
        R = reg >> 3
        self.b.append(0xC4)
        self.b.append(((R ^ 1) << 7) | ((X ^ 1) << 6) | ((B ^ 1) << 5) | mmmmm)
        self.b.append((W << 7) | (((~vvvv) & 15) << 3) | (L << 2) | pp)
        self.b.append(op)
        if mem is None:
            self.b.append(0xC0 | ((reg & 7) << 3) | (rm & 7))
        elif len(mem) == 4:
            b, i, sc, disp = mem
            if (i & 15) == 4:
                raise Unsupported("rsp index")
            self.b.append(0x80 | ((reg & 7) << 3) | 4)
            self.b.append({1: 0, 2: 1, 4: 2, 8: 3}[sc] << 6 | (i & 7) << 3 | (b & 7))
            self.b.extend(struct.pack("<i", disp))
        else:
            self.b.append(0x80 | ((reg & 7) << 3) | (mem[0] & 7))
            if (mem[0] & 7) == 4:
                self.b.append(0x24)                       # (rsp / r12 as the base: a SIB byte with no index)
            self.b.extend(struct.pack("<i", mem[1]))
        if imm is not None:
            self.b.append(imm & 255)

    def evex(self, op, reg, vvvv, rm, mm=1, pp=0, W=0, mem=None, bcst=False, L=2, k=0, zero=False):
        """an EVEX-encoded (AVX-512) instruction on registers 0-31: reg in modrm.reg, vvvv the second source, rm a
        register or mem=(base, disp) (disp32, so no scaled disp8); bcst: one element of memory to every lane"""
        R, R2, V2 = (reg >> 3) & 1, (reg >> 4) & 1, (vvvv >> 4) & 1
        if mem is None:
            B, X = (rm >> 3) & 1, (rm >> 4) & 1
        else:                                                 # (base, disp) or (base, index, log2 scale, disp)
            B, X = (mem[0] >> 3) & 1, ((mem[1] >> 3) & 1 if len(mem) == 4 else 0)
        self.b.append(0x62)
        self.b.append(((R ^ 1) << 7) | ((X ^ 1) << 6) | ((B ^ 1) << 5) | ((R2 ^ 1) << 4) | mm)
        self.b.append((W << 7) | (((~vvvv) & 15) << 3) | 4 | pp)
        self.b.append((int(zero) << 7) | (L << 5) | (int(bcst) << 4) | ((V2 ^ 1) << 3) | (k & 7))   # (k: an opmask;
        # zero: masked-off lanes zeroed, else kept)
        self.b.append(op)
        if mem is None:
            self.b.append(0xC0 | ((reg & 7) << 3) | (rm & 7))
        elif len(mem) == 4:
            self.b.append(0x80 | ((reg & 7) << 3) | 4)
            self.b.append((mem[2] << 6) | ((mem[1] & 7) << 3) | (mem[0] & 7))
            self.b.extend(struct.pack("<i", mem[3]))
        else:
            self.b.append(0x80 | ((reg & 7) << 3) | (mem[0] & 7))
            if (mem[0] & 7) == 4:
                self.b.append(0x24)
            self.b.extend(struct.pack("<i", mem[1]))

    def vscalar(self, op, dst, a, b=None, mem=None, single=False):  # vaddsd dst, a, b / [mem] (vaddss: single)
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E}[op]
        self.vex(code, dst, a, b if b is not None else 0, L=0, pp=2 if single else 3, mem=mem)

    def vscalar_const(self, op, dst, a, bits, single=False):   # vaddsd dst, a, [rip + constant]
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E}[op]
        self.b.extend([0xC4, (((dst >> 3) ^ 1) << 7) | 0x60 | 1, (((~a) & 15) << 3) | (2 if single else 3), code,
                       0x05 | ((dst & 7) << 3)])
        self.cfix = getattr(self, "cfix", [])
        self.cfix.append((len(self.b), bits))
        self.b.extend(b"\0\0\0\0")

    def vpacked(self, op, dst, a, b):              # vaddpd ymm ... (dst = a op b); vsqrtpd dst, b
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E, "sqrt": 0x51}[op]
        self.vex(code, dst, 0 if op == "sqrt" else a, b)

    def vmovupd_load(self, y, mem):
        self.vex(0x10, y, 0, 0, mem=mem)

    def vmovupd_store(self, mem, y):
        self.vex(0x11, y, 0, 0, mem=mem)

    def vbroadcastsd(self, y, base, disp):         # ymm <- the double at [base + disp], in all four lanes
        self.vex(0x19, y, 0, 0, mmmmm=2, mem=(base, disp))

    def vzeroupper(self):
        self.e(0xC5, 0xF8, 0x77)

    def packed(self, op, dst, src):                 # addpd subpd mulpd divpd sqrtpd unpcklpd
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E, "sqrt": 0x51, "unpcklo": 0x14}[op]
        self._rr([0x0F, code], dst, src, w=False, pre=(0x66,))

    def cmov(self, cc, dst, src):
        self._rr([0x0F, 0x40 | cc], dst, src)

    def imul(self, dst, src):
        self._rr([0x0F, 0xAF], dst, src)

    def shift_cl(self, kind, r):                    # r <<= cl ...
        self._rr([0xD3], {"shl": 4, "shr": 5, "sar": 7}[kind], r)

    def shift_imm(self, kind, r, n):
        self._rr([0xC1], {"shl": 4, "shr": 5, "sar": 7}[kind], r)
        self.b.append(n & 63)

    def cqo(self):
        self.e(0x48, 0x99)

    def idiv(self, r):
        self._rr([0xF7], 7, r)

    def div(self, r):
        self._rr([0xF7], 6, r)

    def setcc(self, cc, r=RAX):                     # r = cc ? 1 : 0 (64 bits)
        self.e(0x40 | (1 if r & 8 else 0), 0x0F, 0x90 | cc, 0xC0 | (r & 7))
        self._rr([0x0F, 0xB6], r, r)               # movzx r64, r8

    def jcc(self, cc, label):
        self.e(0x0F, 0x80 | cc)
        self.rel32_to(label)

    def jmp(self, label):
        start = len(self.b)
        self.e(0xE9)
        self.rel32_to(label)
        self.last_jmp = (start, label)

    def call_label(self, label):
        self.e(0xE8)
        self.rel32_to(label)

    def call_sym(self, sym):
        self.e(0xE8)
        self.relocs.append((len(self.b), sym, "call"))
        self.b.extend(b"\0\0\0\0")

    def load_tls_addr(self, r, sym):                # r = &sym, a thread-local variable of the program (local exec)
        self.b.extend([0x64, 0x48 | (4 if r & 8 else 0), 0x8B, 0x04 | ((r & 7) << 3), 0x25, 0, 0, 0, 0])  # fs:[0]
        self.b.extend([0x48 | (1 if r & 8 else 0), 0x81, 0xC0 | (r & 7)])                               # add r, imm
        self.relocs.append((len(self.b), sym, "tpoff"))
        self.b.extend(b"\0\0\0\0")

    def rip_rm(self, ops, reg, sym, add, w=True, pre=()):    # op reg, [rip + sym + add] (a static datum of this
        self.b.extend(pre)                                     # object: one instruction, no address register)
        rex = 0x40 | (8 if w else 0) | (4 if reg & 8 else 0)
        if rex != 0x40:
            self.b.append(rex)
        self.b.extend(ops)
        self.b.append(0x05 | ((reg & 7) << 3))
        self.relocs.append((len(self.b), sym, "pc32"))
        self.b.extend(struct.pack("<i", add))                  # (the addend: COFF reads it here, ELF from RELA)

    def load_sym_addr(self, r, sym):                # r = &sym (through the GOT on ELF, directly on COFF)
        self.b.append(0x48 | (4 if r & 8 else 0))
        self.b.extend([0x8B, 0x05 | ((r & 7) << 3)])   # mov r, [rip + disp32]  (patched to lea for COFF)
        self.relocs.append((len(self.b), sym, "gotpc"))
        self.b.extend(b"\0\0\0\0")

    # SSE
    def movsd_load(self, x, base, disp):
        self._rm([0x0F, 0x10], x, base, disp, w=False, pre=(0xF2,))

    def movsd_store(self, base, disp, x):
        self._rm([0x0F, 0x11], x, base, disp, w=False, pre=(0xF2,))

    def sse(self, op, dst, src, single=False):      # addsd subsd mulsd divsd sqrtsd (..ss: single)
        code = {"add": 0x58, "mul": 0x59, "sub": 0x5C, "div": 0x5E, "sqrt": 0x51, "min": 0x5D, "max": 0x5F}[op]
        if op == "sqrt" and dst != src and os.environ.get("APSI_X64_XZ", "1") == "1":
            self._rr([0x0F, 0x57], dst, dst, w=False, pre=(0x66,))   # (sqrtsd keeps dst's upper half: no wait)
        self._rr([0x0F, code], dst, src, w=False, pre=(0xF3 if single else 0xF2,))

    def ucomisd(self, a, b, single=False):          # (ucomiss: single)
        self._rr([0x0F, 0x2E], a, b, w=False, pre=() if single else (0x66,))

    def cvtsi2ss(self, x, r):
        if os.environ.get("APSI_X64_XZ", "1") == "1":
            self._rr([0x0F, 0x57], x, x, w=False, pre=(0x66,))
        self._rr([0x0F, 0x2A], x, r, pre=(0xF3,))

    def cvtsi2sd(self, x, r):
        if os.environ.get("APSI_X64_XZ", "1") == "1":
            self._rr([0x0F, 0x57], x, x, w=False, pre=(0x66,))     # xorpd x, x: no wait on x's old value
        self._rr([0x0F, 0x2A], x, r, pre=(0xF2,))

    def round_f32(self, x):                          # x = (double)(float)x
        self._rr([0x0F, 0x5A], x, x, w=False, pre=(0xF2,))   # cvtsd2ss
        self._rr([0x0F, 0x5A], x, x, w=False, pre=(0xF3,))   # cvtss2sd

    def to_f32(self, x):                             # cvtsd2ss x, x (the float in the low 4 bytes)
        self._rr([0x0F, 0x5A], x, x, w=False, pre=(0xF2,))

    def from_f32(self, x):                           # cvtss2sd x, x
        self._rr([0x0F, 0x5A], x, x, w=False, pre=(0xF3,))

    def movss_load(self, x, base, disp):
        self._rm([0x0F, 0x10], x, base, disp, w=False, pre=(0xF3,))

    def movss_store(self, base, disp, x):
        self._rm([0x0F, 0x11], x, base, disp, w=False, pre=(0xF3,))

    def cvttsd2si(self, r, x):
        self._rr([0x0F, 0x2C], r, x, pre=(0xF2,))

    def movq_x_r(self, x, r):
        self._rr([0x0F, 0x6E], x, r, pre=(0x66,))

    def movq_r_x(self, r, x):
        self._rr([0x0F, 0x7E], x, r, pre=(0x66,))

    def ret(self):
        self.e(0xC3)


_RIP = os.environ.get("APSI_X64_RIP", "1") == "1"
_RIP_LOCAL = os.environ.get("APSI_X64_RIP_LOCAL", "1") == "1"
_RIP_CAST = os.environ.get("APSI_X64_RIP_CAST", "1") == "1"
_RETIV = os.environ.get("APSI_X64_RETIV", "1") == "1"
_BYTECMP = os.environ.get("APSI_X64_BYTECMP", "1") == "1"
_STORE_REG = os.environ.get("APSI_X64_STORE_REG", "1") == "1"   # a store from the value's own register
_COPY16 = os.environ.get("APSI_X64_COPY16", "1") == "1"
_PRESET = os.environ.get("APSI_X64_PRESET", "1") == "1"         # a struct result's fields straight from rax / rdx                # static data addressed from rip
_ARG_POOL = os.environ.get("APSI_X64_ARG_POOL", "1") == "1"   # a call's argument in any register the call leaves be
_WPOW = float(os.environ.get("APSI_X64_WPOW", "1"))   # spill weight: uses per (range length ** this)
_MOVE_COAL = os.environ.get("APSI_X64_MOVE_COAL", "1") == "1"   # a move's result in its source's register
_EVICT_ANY = os.environ.get("APSI_X64_EVICT_ANY", "1") == "1"   # a scratch value may take a callee-saved register
_ARG_DIRECT = os.environ.get("APSI_X64_ARG_DIRECT", "1") == "1"   # an argument kept in an argument register
_COMM_COAL = os.environ.get("APSI_X64_COMM_COAL", "1") == "1"   # or its other operand's, when it commutes
_MOVES = ("zext", "trunc", "ptrtoint", "inttoptr", "bitcast", "freeze",
          "add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "rotl")   # (an operation: its first operand's)
_CALLEE_SPILL = os.environ.get("APSI_X64_CALLEE_POOL", "1") == "1"
_SHARE = os.environ.get("APSI_X64_SHARE_SLOTS", "1") == "1"      # values whose ranges do not overlap: one slot
_SHARE_MAX = int(os.environ.get("APSI_X64_SHARE_MAX", "6000"))    # (instructions: liveness of every value costs)


def _with_flush(cls):
    """every instruction an Asm method writes first writes a store that was held back (FnGen.put_int: a result
    that the next instruction may take from its register, so the store is not needed when that was its only use)"""
    import functools
    for name in list(vars(cls)):
        if name.startswith("_") or name in ("finish", "rel32_to", "flush"):
            continue
        f = getattr(cls, name)
        if not callable(f):
            continue

        def wrap(f):
            @functools.wraps(f)
            def g(self, *a, **k):
                if self.pending is not None:
                    self.flush()
                return f(self, *a, **k)
            return g
        setattr(cls, name, wrap(f))
    return cls


def _flush(self):
    disp, reg, kind = self.pending
    self.pending = None
    if kind == "i":
        self.store(RBP, disp, reg)
    else:
        self.movsd_store(RBP, disp, reg)


Asm.pending = None
Asm.flush = _flush
Asm = _with_flush(Asm)

def _is_vsqrt(v):
    """a square root the vector loops compute (any other call is a value from outside the loop)"""
    return getattr(v, "opname", None) == "call" and getattr(getattr(v, "callee", None), "name", "") == "llvm.sqrt.f64"


# ANX's vector operations: they use rax, rcx, rdx and xmm0-1 (the kernels save what else they use)
_VEC_INTR = ("llvm.anx.vop.", "llvm.anx.vsplat.", "llvm.anx.vcopy.", "llvm.anx.vzero.", "llvm.anx.vsqrt.", "llvm.anx.gemmk.", "llvm.anx.gemms.",
             "llvm.anx.gemmd.",
             "llvm.anx.vmuladd.", "llvm.anx.vdot.", "llvm.anx.axpy.", "llvm.anx.dq8.", "llvm.anx.dq8x4.", "llvm.anx.vbin.", "llvm.anx.vun.")

# condition codes
CC = {"o": 0, "no": 1, "b": 2, "ae": 3, "e": 4, "ne": 5, "be": 6, "a": 7, "s": 8, "ns": 9, "p": 10, "np": 11,
      "l": 12, "ge": 13, "le": 14, "g": 15}
ICC = {"eq": "e", "ne": "ne", "slt": "l", "sle": "le", "sgt": "g", "sge": "ge", "ult": "b", "ule": "be", "ugt": "a",
       "uge": "ae"}

# llvm intrinsics that are calls of C functions (double arguments)
_CFUN = {"pow": "pow", "exp": "exp", "log": "log", "log10": "log10", "log2": "log2", "sin": "sin", "cos": "cos",
         "floor": "floor", "ceil": "ceil", "trunc": "trunc", "round": "round", "rint": "rint",
         "nearbyint": "nearbyint", "minnum": "fmin", "maxnum": "fmax", "fma": "fma", "exp2": "exp2",
         "copysign": "copysign", "tan": "tan", "atan": "atan", "atan2": "atan2", "tanh": "tanh", "sinh": "sinh",
         "cosh": "cosh", "asin": "asin", "acos": "acos", "expm1": "expm1", "log1p": "log1p", "cbrt": "cbrt",
         "hypot": "hypot", "fmod": "fmod", "erf": "erf", "erfc": "erfc", "roundeven": "rint",
         "minimum": "fminimum", "maximum": "fmaximum"}


# -------------------------------------------------------------------------------------------------- functions
class FnGen:
    def __init__(self, mod, fn, asm, win, internal_names, lab=None, avx=False, cconv=None, fma=False):
        self.mod, self.fn, self.a, self.win = mod, fn, asm, win
        self.avx = avx
        self.use_fma = fma
        self.internal = internal_names
        self.cconv = cconv if cconv is not None else set()   # module functions called with the C convention
        self.slots = {}            # id(value) -> rbp offset (negative)
        self.frame = 56            # bytes used below rbp: saved rsi, rdi, rbx, r12 - r15
        self.out_area = 0          # outgoing arguments of the module's own calls
        self.exported = fn.linkage not in ("internal", "private")
        self.lab = lab or f"F{id(fn)}_"

    def alloc(self, size, align=8):
        self.frame = (self.frame + size + align - 1) // align * align
        return -self.frame

    def slot(self, v):
        k = id(v)
        if k not in self.slots:
            g = getattr(self, "slot_group", {}).get(k)
            if g is None:
                self.slots[k] = self.alloc(_slot(v.type))
            else:
                if g not in self.group_off:
                    self.group_off[g] = self.alloc(_slot(v.type))
                self.slots[k] = self.group_off[g]
        return self.slots[k]

    # ------------------------------------------------------------------- values into registers
    def is_const(self, v):
        return _tn(v) in ("Constant", "GlobalVariable", "Function")

    def int_into(self, r, v):
        """an integer or pointer value into r (zero-extended to 64 bits)"""
        n = _tn(v)
        if id(v) in self.k:
            self.a.mov_imm(r, self.k[id(v)])
            return
        ka = self.known_addr(v) if n != "Constant" else None
        if ka is not None:
            self.a.lea(r, RBP, ka)
            return
        c = self.cached(v, "i")
        if c is None and id(v) in self.inreg:
            c = self.inreg[id(v)][0]
        if c is not None:
            if c != r:
                self.a.mov_rr(r, c)
            return
        if getattr(v, "opname", None) == "bitcast" and _is_ptr(v.type) and \
                _tn(v.operands[0]) in ("GlobalVariable", "Function"):
            # a global's address under another pointer type: made again where it is needed (such values get
            # no register and are not kept in their slot either, see plan_pool)
            self.int_into(r, v.operands[0])
            return
        if n == "Constant":
            c = v.constant
            if c is None or _tn(c) == "_Undefined" or str(c) in ("undef", "poison"):
                c = 0
            if isinstance(c, bool):
                c = int(c)
            if not isinstance(c, int):
                raise Unsupported(f"constant {v}")
            w = v.type.width if _is_int(v.type) else 64
            self.a.mov_imm(r, c & ((1 << w) - 1))
            return
        if n == "GlobalVariable":
            if getattr(v, "_anx_tls", False):
                self.a.load_tls_addr(r, v.name)
            else:
                self.a.load_sym_addr(r, v.name)
            return
        if n == "Function":                                   # one of the module's functions: its address
            lab = self.internal.get(id(v))
            if lab is None:                                   # another object's function: through the GOT
                self.a.load_sym_addr(r, v.name)
                return
            if self.a.pending is not None:                    # (raw bytes next: a deferred store goes first)
                self.a.flush()
            self.a.b.append(0x48 | (4 if r & 8 else 0))
            self.a.b.extend([0x8D, 0x05 | ((r & 7) << 3)])   # lea r, [rip + label]
            self.a.rel32_to(lab)
            return
        self._value(v)
        self.a.load(r, RBP, self.slot(v), 8)

    def fmem_load(self, x, base, disp, t):
        """a Float / Double from memory (a float widened)"""
        if _is_flt(t):
            self.a.movss_load(x, base, disp)
            if not _F32N:
                self.a.from_f32(x)
        else:
            self.a.movsd_load(x, base, disp)

    def fmem_store(self, base, disp, x, t):
        """xmm x to memory as t (a float narrowed: x is kept)"""
        if _is_flt(t) and _F32N:
            self.a.movss_store(base, disp, x)
        elif _is_flt(t):
            if x != 0:
                self.a.movapd(0, x)                           # (xmm0 is scratch; x keeps its value)
            self.a.to_f32(0)
            self.a.movss_store(base, disp, 0)
        else:
            self.a.movsd_store(base, disp, x)

    def dbl_into_mem_or_spill(self, v):
        """v's value in its slot: a value held in a register is written there (one not in a register is there
        already, or in a deferred store that the next instruction writes first)"""
        c = self.cached(v, "x")
        if c is None and id(v) in self.inreg and self.inreg[id(v)][1] == "x":
            c = self.inreg[id(v)][0]
        if c is not None:
            self.a.movsd_store(RBP, self.slot(v), c)

    def dbl_into(self, x, v):
        if _tn(v) == "Constant":
            self.a.const_f64(x, _fbits(v.type, v.constant))
            return
        self._value(v)
        c = self.cached(v, "x")
        if c is None and id(v) in self.inreg:
            c = self.inreg[id(v)][0]
        if c is not None:
            if c != x:
                self.a.movapd(x, c)
            return
        self.a.movsd_load(x, RBP, self.slot(v))

    def put_int(self, ins, r=RAX, clean=False):
        """clean: r already holds the value zero-extended to its width (setcc, and / or / xor of clean values)"""
        w = ins.type.width if _is_int(ins.type) else 64
        if w < 64 and not clean:
            self.mask(r, w)
        self.hold(ins, r, "i")

    def hold(self, ins, r, kind):
        """the result's store is held back: written before the next instruction unless that one takes the value
        from r and is its only use. A value used only in its own block takes a free register of the pool instead
        (no store at all)."""
        if self.a.pending is not None:
            self.a.flush()
        if id(ins) in self.inreg:
            p = self.inreg[id(ins)][0]
            if p != r:
                if kind == "i":
                    self.a.mov_rr(p, r)
                else:
                    self.a.movapd(p, r)
            self.last = (len(self.a.b), id(ins), r, kind, getattr(self.a, "nlabels", 0))
            return
        self.a.pending = (self.slot(ins), r, kind)
        self.last = (len(self.a.b), id(ins), r, kind, getattr(self.a, "nlabels", 0))      # still in r for an instruction right after

    def put_dbl(self, ins, x=0):
        self.hold(ins, x, "x")

    def put_arith(self, ins, x, flt):
        """an arithmetic result; a float's is rounded to float (and kept as that float's double)"""
        if flt and not _F32N:
            if self.a.pending is not None:
                self.a.flush()
            self.a.round_f32(x)
        self.hold(ins, x, "x")

    def cached(self, v, kind, peek=False):
        last = getattr(self, "last", None)
        if last and last[0] == len(self.a.b) and last[1] == id(v) and last[3] == kind and \
                last[4] == getattr(self.a, "nlabels", 0):
            if not peek and self.uses.get(id(v), 0) == 1 and self.a.pending is not None and self.a.pending[0] == self.slot(v):
                self.a.pending = None                     # its only use: no store
            return last[2]
        return None

    def mask(self, r, w):
        if w >= 64:
            return
        if w == 32:
            self.a.raw_rr([0x8B], r, r, w=False)              # mov r32, r32: the top half cleared
            return
        if w in (8, 16):                                      # movzx r32, r8 / r16 (REX for sil / dil: a byte
            if w == 8 and r in (4, 5, 6, 7):                  # register, not ah ... bh)
                if self.a.pending is not None:
                    self.a.flush()
                self.a.b.extend([0x40 | (4 if r & 8 else 0) | (1 if r & 8 else 0), 0x0F, 0xB6,
                                 0xC0 | ((r & 7) << 3) | (r & 7)])
                return
            self.a.raw_rr([0x0F, 0xB6 if w == 8 else 0xB7], r, r, w=False)
            return
        self.a.shift_imm("shl", r, 64 - w)
        self.a.shift_imm("shr", r, 64 - w)

    def sext(self, r, w):
        if w >= 64:
            return
        if w in (8, 16, 32):                                  # movsx / movsxd r, r: one instruction
            self.a.raw_rr({32: [0x63], 16: [0x0F, 0xBF], 8: [0x0F, 0xBE]}[w], r, r, w=True)
            return
        self.a.shift_imm("shl", r, 64 - w)
        self.a.shift_imm("sar", r, 64 - w)

    # copy a value of any type (its slot bytes) to memory at [base + disp]
    def copy_value_to(self, v, base, disp, size, ssa=False):
        """ssa: the destination is a value slot (a float is kept as its double there)"""
        t = v.type
        if _is_i128(t):
            lo, hi = [r for r in (RAX, RCX, RDX) if r != base][:2]
            self.i128_into(lo, hi, v)
            self.a.store(base, disp, lo)
            self.a.store(base, disp + 8, hi)
            return
        if _tn(v) == "Constant" and not (_scalar_int(t) or _is_fp(t)):
            c = v.constant
            if isinstance(c, (list, tuple)):                  # a constant aggregate: element by element
                for i, e in enumerate(c):
                    off, et = field_offset(t, i)
                    if not hasattr(e, "type"):
                        raise Unsupported("constant aggregate")
                    self.copy_value_to(e, base, disp + off, size_align(et)[0])
                return
            if c is None:                                     # zeroinitializer
                if size <= 32 and base != RCX:
                    o = 0
                    while o < size:
                        n = 8 if size - o >= 8 else 4 if size - o >= 4 else 2 if size - o >= 2 else 1
                        self.a.store_imm(base, disp + o, 0, n)
                        o += n
                    return
                self.a.alu("xor", RCX, RCX)
                o = 0
                while o < size:
                    n = 8 if size - o >= 8 else 4 if size - o >= 4 else 2 if size - o >= 2 else 1
                    self.a.store(base, disp + o, RCX, n)
                    o += n
                return
            if _tn(c) == "_Undefined":
                return
            raise Unsupported(f"constant {v}")
        if _scalar_int(t):
            c = self.const_of(v)
            if isinstance(c, int) and size in (1, 2, 4, 8):
                cv = c & ((1 << (8 * size)) - 1)
                cv = cv - (1 << (8 * size)) if cv >> (8 * size - 1) else cv
                if size < 8 or -(1 << 31) <= cv < (1 << 31):
                    self.a.store_imm(base, disp, cv, size)     # (the constant in the instruction: no register)
                    return
            w = self.where(v, "i") if (hasattr(v, "opname") or _tn(v) == "Argument") else None
            if w is not None and w[0] == "reg":
                self.a.store(base, disp, w[1], size)              # (straight from the value's register)
                return
            self.int_into(RCX, v)
            self.a.store(base, disp, RCX, size)
            return
        if _is_dbl(t):
            w = self.where(v, "x") if (hasattr(v, "opname") or _tn(v) == "Argument") else None
            if w is not None and w[0] == "reg":
                self.a.movsd_store(base, disp, w[1])
                return
            self.dbl_into(1, v)
            self.a.movsd_store(base, disp, 1)
            return
        if _is_flt(t):
            self.dbl_into(1, v)
            if ssa:
                self.a.movsd_store(base, disp, 1)
            else:
                self.fmem_store(base, disp, 1, t)
            return
        self._value(v)
        src = self.slot(v)
        self.copy_mem(RBP, src, base, disp, size)

    def _value(self, v):
        if not (hasattr(v, "opname") or _tn(v) == "Argument"):
            raise Unsupported(f"operand {_tn(v)}")            # a constant expression, a metadata value

    def copy_mem(self, sbase, sdisp, dbase, ddisp, size):
        o = 0
        while o < size:
            n = 8 if size - o >= 8 else 4 if size - o >= 4 else 2 if size - o >= 2 else 1
            self.a.load(RCX, sbase, sdisp + o, n)
            self.a.store(dbase, ddisp + o, RCX, n)
            o += n

    # ---------------------------------------------------------------------------------------- body
    def analyse(self):
        """uses of each value; values that are constants (folded here); addresses known at compile time
        (rbp + offset: allocas and constant getelementptrs of them); comparisons fused into their branch"""
        self.uses = {}
        for bb in self.fn.blocks:
            for ins in bb.instructions:
                ops = [v for v, _ in ins.incomings] if ins.opname == "phi" else list(ins.operands)
                for v in ops:
                    self.uses[id(v)] = self.uses.get(id(v), 0) + 1
        # the most used 8-byte integer / pointer variables (allocas only loaded and stored) live in rbx, r12-r15
        cand = {}
        bad = set()
        for bb in self.fn.blocks:
            for ins in bb.instructions:
                if ins.opname == "alloca":
                    t = ins.allocated_type
                    if not ins.operands and ((_is_int(t) and t.width == 64) or _is_ptr(t) or _is_dbl(t)):
                        cand.setdefault(id(ins), [ins, 0])
                    continue
                ops = [v for v, _ in ins.incomings] if ins.opname == "phi" else list(ins.operands)
                for k, v in enumerate(ops):
                    if getattr(v, "opname", None) != "alloca":
                        continue
                    t = v.allocated_type
                    if not ((_is_int(t) and t.width == 64) or _is_ptr(t) or _is_fp(t)) or v.operands:
                        continue
                    if ins.opname in ("load", "load atomic") and k == 0 and str(ins.type) == str(t):
                        cand.setdefault(id(v), [v, 0])[1] += 1
                    elif ins.opname == "store" and k == 1 and str(ins.operands[0].type) == str(t):
                        cand.setdefault(id(v), [v, 0])[1] += 1
                    else:
                        bad.add(id(v))                        # its address escapes: stays in memory
        ok = sorted((c for k, c in cand.items() if k not in bad and c[1] > 0), key=lambda c: -c[1])
        if getattr(self.fn, "_anx_returns_twice", False):
            ok = []                                           # setjmp: every variable lives in memory
        ints = [c for c in ok if not _is_fp(c[0].allocated_type)][:5]
        dbls = [c for c in ok if _is_fp(c[0].allocated_type)][:8]
        self.preg = {id(c[0]): r for c, r in zip(ints, [RBX, 12, 13, 14, 15])}
        self.xreg = {id(c[0]): x for c, x in zip(dbls, range(8, 16))}     # Float variables in xmm8 - xmm15
        self.k = {}                     # id(value) -> int constant (zero-extended to its width)
        self.addr = {}                  # id(value) -> rbp offset of the memory it points to
        self.fused = set()              # comparisons emitted by their branch
        self.testand = {}               # icmp (and x, imm), 0 -> (x, imm): test x, imm
        self.selfuse = set()            # icmps emitted by their select (cmp + cmov)
        self.fma = {}                   # id(fadd / fsub) -> (fmul, the other operand, form): one fused multiply-add
        for bb in self.fn.blocks:
            ins_list = bb.instructions
            for ins in ins_list:
                self.fold(ins)
            if self.use_fma:                                  # a * b right before + / - c, used once: one rounding
                for k in range(len(ins_list) - 1):
                    m, s_ = ins_list[k], ins_list[k + 1]
                    if m.opname != "fmul" or not _is_dbl(m.type) or s_.opname not in ("fadd", "fsub") or \
                            self.uses.get(id(m), 0) != 1 or any(_tn(o) == "Constant" for o in m.operands):
                        continue
                    x, y = s_.operands
                    if s_.opname == "fadd" and y is m and x is not m:
                        self.fma[id(s_)] = (m, x, 0xB9)           # vfmadd231sd: a*b + c
                    elif s_.opname == "fadd" and x is m and y is not m:
                        self.fma[id(s_)] = (m, y, 0xB9)
                    elif s_.opname == "fsub" and x is m and y is not m:
                        self.fma[id(s_)] = (m, y, 0xBB)           # vfmsub231sd: a*b - c
                    elif s_.opname == "fsub" and y is m and x is not m:
                        self.fma[id(s_)] = (m, x, 0xBD)           # vfnmadd231sd: c - a*b
                    else:
                        continue
                    self.fused.add(id(m))
            for ins in ins_list:                              # select on an icmp of its block: cmp, then cmov
                if ins.opname == "select" and _scalar_int(ins.type):
                    c = ins.operands[0]
                    if getattr(c, "opname", None) == "icmp" and getattr(c, "parent", None) is bb and \
                            not _is_i128(c.operands[0].type) and \
                            self.uses.get(id(c), 0) == 1 and id(c) not in self.k:
                        self.fused.add(id(c))
                        self.selfuse.add(id(c))
            term = ins_list[-1] if ins_list else None
            if term is not None and term.opname == "br" and len(term.operands) == 3:
                c = term.operands[0]
                while True:
                    if id(c) in self.k or self.uses.get(id(c), 0) != 1 or getattr(c, "parent", None) is not bb:
                        break
                    if c.opname == "icmp" and _is_i128(c.operands[0].type):
                        break                                   # (a 128-bit compare makes its own 0 / 1)
                    if c.opname in ("icmp", "fcmp"):
                        self.fused.add(id(c))
                        if c.opname == "icmp" and c.op in ("eq", "ne") and self.const_of(c.operands[1]) == 0:
                            x = c.operands[0]
                            if getattr(x, "opname", None) == "and" and self.uses.get(id(x), 0) == 1 and \
                                    getattr(x, "parent", None) is bb and _is_int(x.type) and x.type.width == 64:
                                im = self.imm32(x.operands[1])
                                if im is not None:
                                    self.fused.add(id(x))       # test x, imm and jump
                                    self.testand[id(c)] = (x.operands[0], im)
                        break
                    if c.opname == "xor" and _is_int(c.type) and c.type.width == 1 and \
                            self.const_of(c.operands[1]) == 1:
                        self.fused.add(id(c))
                        c = c.operands[0]
                        continue
                    break

    def plan_addr(self):
        """a getelementptr read only by loads and stores in its own block, with one variable index over elements
        of 1, 2, 4 or 8 bytes, becomes their addressing mode [base + index*size + offset] (an index `i + c` folds
        c into the offset); it is not computed on its own"""
        self.agep = {}
        self.addfold = set()
        users = {}
        for bb in self.fn.blocks:
            for k, i in enumerate(bb.instructions):
                for v in ([x for x, _ in i.incomings] if i.opname == "phi" else i.operands):
                    users.setdefault(id(v), []).append((i, bb, k))
        for bb in self.fn.blocks:
            for k, g in enumerate(bb.instructions):
                if g.opname != "getelementptr" or id(g) in self.addr or id(g) in self.k:
                    continue
                us = users.get(id(g), [])
                const_off = all(self.const_of(ix) is not None for ix in list(g.indices)[1:]) and \
                    self.const_of(list(g.indices)[0]) is not None
                if not us or any((not const_off and (b is not bb or kk <= k)) or not (
                        (u.opname in ("load", "load atomic") and u.operands[0] is g) or
                        (u.opname == "store" and u.operands[1] is g and u.operands[0] is not g))
                        or not (_scalar_int(u.type if u.opname != "store" else u.operands[0].type)
                                or _is_fp(u.type if u.opname != "store" else u.operands[0].type))
                        for u, b, kk in us):
                    continue                          # (a constant offset: its loads and stores anywhere use
                                                      # [base + offset], the base kept alive to them)
                t = g.source_etype if hasattr(g, "source_etype") else g.pointer.type.pointee
                idxs = list(g.indices)
                try:
                    disp, var, scale, cur = 0, None, 1, t
                    for n, ix in enumerate(idxs):
                        if n == 0:
                            step = size_align(cur)[0]
                        elif _tn(cur) in ("LiteralStructType", "IdentifiedStructType"):
                            c = self.const_of(ix)
                            if c is None:
                                raise Unsupported("var field")
                            off, cur = field_offset(cur, c)
                            disp += off
                            continue
                        elif _tn(cur) == "ArrayType":
                            cur = cur.element
                            step = size_align(cur)[0]
                        else:
                            raise Unsupported("gep")
                        c = self.const_of(ix)
                        if c is not None:
                            w = ix.type.width
                            disp += (c - (1 << w) if c >> (w - 1) & 1 else c) * step
                        else:
                            if var is not None or step not in (1, 2, 4, 8) or not _is_int(ix.type) or ix.type.width != 64:
                                raise Unsupported("two variable indices")
                            var, scale = ix, step
                except Unsupported:
                    continue
                if not (-(1 << 31) < disp < (1 << 31)):
                    continue
                if var is not None and getattr(var, "opname", None) in ("add", "sub") and \
                        getattr(var, "parent", None) is bb and len(users.get(id(var), [])) == 1:
                    c = self.const_of(var.operands[1])
                    if c is not None and var.type.width == 64:
                        c = c - (1 << 64) if c >> 63 else c
                        d2 = disp + (c if var.opname == "add" else -c) * scale
                        if -(1 << 31) < d2 < (1 << 31):
                            self.addfold.add(id(var))
                            disp, var = d2, var.operands[0]
                last = max([kk for _, b, kk in us if b is bb] or [k])
                if any(b is not bb or kk <= k for _, b, kk in us):
                    # a load or store away from the getelementptr reads its base there: only a base that is a
                    # value of its own (a register or a slot), not one made again at each use from other values,
                    # whose own ranges end where the uses near them end
                    p = g.pointer
                    own = _tn(p) in ("Argument", "GlobalVariable") or (
                        getattr(p, "opname", None) in ("phi", "load", "call", "select", "inttoptr", "alloca",
                                                       "extractvalue") and
                        id(p) not in self.addr and id(p) not in self.agep and id(p) not in self.k)
                    if not own:
                        continue
                self.agep[id(g)] = (g.pointer, var, scale, disp, last)
                for v in (g.pointer, var):                    # (each load / store reads them: none is a value's
                    if v is not None:                         # one use, whose store to its slot may be left out)
                        self.uses[id(v)] = self.uses.get(id(v), 0) + len(us)

    def rip_global(self, v):
        """a static (internal) datum of this object, addressed from rip: (symbol, 0)"""
        if _RIP and _tn(v) == "GlobalVariable" and not getattr(v, "_anx_tls", False) and (
                (getattr(v, "linkage", "") in ("internal", "private") and getattr(v, "initializer", None) is not None)
                or (getattr(v, "_anx_local", False) and _RIP_LOCAL)):   # (or declared anx_local: in the program)
            return v.name, 0
        return None

    def rip_addr(self, p):
        """(symbol, offset) when p is a static datum or a constant getelementptr of one"""
        r = self.rip_global(p)
        if r is not None:
            return r
        return self.ripinfo.get(id(p))

    def plan_copy16(self):
        """16 bytes copied as two 8-byte loads and stores (an AV from args[] or K[] into a frame slot, one slot to
        another): one movups through xmm0 at the first store; the loads and the second store are not made"""
        self.copy16 = {}
        if not _COPY16:
            return
        from .x64opt import _byte_offset
        uses_of = {}
        for bb in self.fn.blocks:
            for i in bb.instructions:
                for v in ([x for x, _ in i.incomings] if i.opname == "phi" else i.operands):
                    uses_of.setdefault(id(v), []).append(i)

        def root_kind(r):
            t = _tn(r)
            if getattr(r, "opname", None) == "alloca":
                return "alloca"
            return "arg" if t == "Argument" else "global" if t == "GlobalVariable" else None

        def apart(p, q):                                      # p's and q's 16 bytes cannot overlap partly
            bp, bq = _byte_offset(p), _byte_offset(q)
            if bp is None or bq is None:
                return False
            if bp[0] is bq[0]:
                return not bp[2] and not bq[2] and (bp[1] == bq[1] or abs(bp[1] - bq[1]) >= 16)
            kp, kq = root_kind(bp[0]), root_kind(bq[0])
            if kp is None or kq is None:
                return False
            return kp != kq and "alloca" in (kp, kq) or (kp == kq == "alloca") or (kp == kq == "global")

        def plus8(a, b):                                      # b is a + 8 bytes
            ba, bb_ = _byte_offset(a), _byte_offset(b)
            return ba is not None and bb_ is not None and ba[0] is bb_[0] and not ba[2] and not bb_[2] and \
                bb_[1] == ba[1] + 8 and (getattr(b, "opname", None) == "getelementptr" and b.operands[0] is a)
        quiet = ("getelementptr", "bitcast", "load")
        for bb in self.fn.blocks:
            ins = bb.instructions
            pos = {id(x): k for k, x in enumerate(ins)}
            for k, l1 in enumerate(ins):
                if l1.opname != "load" or not _scalar_int(l1.type) or size_align(l1.type)[0] != 8:
                    continue
                u1 = uses_of.get(id(l1), [])
                if len(u1) != 1 or u1[0].opname != "store" or u1[0].operands[0] is not l1 or id(u1[0]) not in pos:
                    continue
                s1 = u1[0]
                p, q = l1.operands[0], s1.operands[1]
                if id(p) in self.preg or id(q) in self.preg or id(p) in self.xreg or id(q) in self.xreg:
                    continue
                l2 = s2 = None
                for x in ins[k + 1:pos[id(s1)] + 12]:
                    if x.opname == "load" and plus8(p, x.operands[0]) and _scalar_int(x.type) and \
                            size_align(x.type)[0] == 8:
                        u2 = uses_of.get(id(x), [])
                        if len(u2) == 1 and u2[0].opname == "store" and u2[0].operands[0] is x and \
                                plus8(q, u2[0].operands[1]) and id(u2[0]) in pos:
                            l2, s2 = x, u2[0]
                        break
                if l2 is None or not (pos[id(s1)] < pos[id(l2)] < pos[id(s2)]):
                    continue                                  # (p is still read after s1: by l2's address)
                g8 = l2.operands[0]
                if id(g8) not in self.agep and id(g8) not in self.ripskip and pos.get(id(g8), -1) < pos[id(s1)]:
                    continue
                lo, hi = k, pos[id(s2)]
                mid = [x for x in ins[lo + 1:hi] if x is not s1 and x is not l2]
                if any(x.opname not in quiet for x in mid) or not apart(p, q):
                    continue
                if any(id(x) in self.copy16 or id(x) in self.fused for x in (l1, s1, l2, s2)):
                    continue
                self.copy16[id(s1)] = (p, q)
                for x in (l1, l2, s2):
                    self.fused.add(id(x))

    def plan_retiv(self):
        """ret of a two-field struct built by insertvalues of single use (an AV from its parts): the parts go
        straight to rax / rdx (or the result's memory); the insertvalues move to just before the ret (no other
        value is made between, so the parts stay where they are) and are not made"""
        self.retiv = {}
        if not _RETIV or (self.exported and self.win):        # (Windows: a struct result through memory)
            return
        for bb in self.fn.blocks:
            ins = bb.instructions
            if not ins or ins[-1].opname != "ret" or not ins[-1].operands:
                continue
            r = ins[-1]
            v = r.operands[0]
            t = v.type
            if _tn(t) != "LiteralStructType" or len(t.elements) != 2 or \
                    not all(_scalar_int(e) and size_align(e)[0] == 8 for e in t.elements):
                continue
            chain, vals = [], {}
            x = v
            while getattr(x, "opname", None) == "insertvalue" and x in ins and self.uses.get(id(x), 0) == 1 and \
                    len(x.indices) == 1:
                chain.append(x)
                vals.setdefault(x.indices[0], x.value)
                x = x.aggregate
            if not chain or len(vals) != 2 or not (_tn(x) == "Constant" and (
                    x.constant is None or _tn(x.constant) == "_Undefined" or
                    str(x.constant) in ("undef", "poison", "zeroinitializer"))):
                continue
            for c in chain:
                ins.remove(c)
            for c in reversed(chain):
                ins.insert(len(ins) - 1, c)
            for c in chain:
                self.fused.add(id(c))
            self.retiv[id(r)] = (vals[0], vals[1])

    def plan_preset(self):
        """a call that returns a small struct of two integers whose only uses are reads of its fields right after it
        (the next instructions): each field goes from rax / rdx to where that read keeps its value"""
        self.preset, self.preset_of = set(), {}
        if self.win or not _PRESET:
            return
        for bb in self.fn.blocks:
            ins = bb.instructions
            for k, c in enumerate(ins):
                if c.opname != "call" or _tn(c.type) != "LiteralStructType":
                    continue
                fn_ = getattr(c, "callee", None)
                if getattr(fn_, "name", "").startswith("llvm.") or (
                        id(fn_) in self.internal and id(fn_) not in self.cconv and not getattr(c, "indirect", False)):
                    continue                                  # (a C call only: rax / rdx)
                el = list(c.type.elements)
                if len(el) != 2 or not all(_scalar_int(e) and size_align(e)[0] == 8 for e in el):
                    continue
                us = []
                j = k + 1
                while j < len(ins) and ins[j].opname == "extractvalue" and ins[j].operands[0] is c and \
                        len(ins[j].indices) == 1:
                    us.append(ins[j])
                    j += 1
                if not us or self.uses.get(id(c), 0) != len(us) or any(id(u) in self.k for u in us):
                    continue
                self.preset_of[id(c)] = [(u.indices[0], u) for u in us]
                self.preset.update(id(u) for u in us)

    def plan_rip(self):
        """constant getelementptrs of static data (K[59], a field of a static struct): their loads and stores
        address [rip + symbol + offset] directly; one read only that way is not computed at all"""
        self.ripinfo, self.ripskip = {}, set()
        if not _RIP:
            return
        for bb in self.fn.blocks:
            for g in bb.instructions:
                if g.opname == "bitcast" and _tn(g.type) == "PointerType" and _RIP_CAST:
                    b = self.rip_addr(g.operands[0])          # (C's globals are i8 arrays: a cast first)
                    if b is not None:
                        self.ripinfo[id(g)] = b
                    continue
                if g.opname != "getelementptr" or (id(g) in self.agep and self.agep[id(g)][1] is not None):
                    continue
                b = self.rip_addr(g.pointer)
                if b is None or any(self.const_of(ix) is None for ix in g.indices):
                    continue
                try:
                    off = b[1] + self.gep_const(g)
                except Unsupported:
                    continue
                if -(1 << 30) < off < (1 << 30):
                    self.ripinfo[id(g)] = (b[0], off)
                    self.agep.pop(id(g), None)                # ([rip + x] instead of a base register)
        if not self.ripinfo:
            return
        users = {}
        for bb in self.fn.blocks:
            for i in bb.instructions:
                for v in ([x for x, _ in i.incomings] if i.opname == "phi" else i.operands):
                    users.setdefault(id(v), []).append(i)

        def direct(u, k):                                     # a load / store of 1-8 bytes through it
            if u.opname == "load" and u.operands[0] is k and id(u) in self.lazy:
                return True                                   # (its fields are read where they are used)
            if u.opname == "load" and u.operands[0] is k:
                t = u.type
            elif u.opname == "store" and u.operands[1] is k and u.operands[0] is not k:
                t = u.operands[0].type
            elif u.opname in ("getelementptr", "bitcast") and id(u) in self.ripinfo and u.operands[0] is k:
                return True
            else:
                return False
            return (_scalar_int(t) and size_align(t)[0] in (1, 2, 4, 8)) or _is_dbl(t)
        for bb in reversed(self.fn.blocks):                   # (users first: a getelementptr of one)
            for g in reversed(bb.instructions):
                k = id(g)
                if k in self.ripinfo and all(direct(u, g) and (u.opname not in ("getelementptr", "bitcast") or
                                                               id(u) in self.ripskip)
                                             for u in users.get(k, [])):
                    self.ripskip.add(k)

    def plan_overflow(self):
        """`call llvm.sadd.with.overflow; extractvalue [1]; (xor true;) br`: the arithmetic and one `jo` to the
        failure block, the result straight into the extractvalue [0] that reads it"""
        self.ovf, self.ovf_br, self.early = {}, {}, {}
        users = {}
        for bb in self.fn.blocks:
            for i in bb.instructions:
                for v in ([x for x, _ in i.incomings] if i.opname == "phi" else i.operands):
                    users.setdefault(id(v), []).append(i)
        for bb in self.fn.blocks:
            ins = bb.instructions
            for k, c in enumerate(ins):
                if c.opname != "call" or _tn(c.callee) != "Function":
                    continue
                nm = c.callee.name.split(".")
                if len(nm) < 3 or nm[0] != "llvm" or nm[1] not in ("sadd", "ssub", "smul") or nm[2] != "with" \
                        or _tn(c.operands[0].type) != "IntType" or c.operands[0].type.width != 64:
                    continue
                rest = ins[k + 1:]
                if not rest or rest[-1].opname != "br" or len(rest[-1].operands) != 3:
                    continue
                term = rest[-1]
                e1s = [x for x in rest[:-1] if x.opname == "extractvalue" and x.operands[0] is c and list(x.indices) == [1]]
                if len(e1s) != 1:
                    continue
                e1 = e1s[0]
                others = [x for x in rest[:-1] if x is not e1]
                cond = term.operands[0]
                if cond is e1 and not others:
                    ok, fail = term.operands[2], term.operands[1]
                elif len(others) == 1 and others[0] is cond and cond.opname == "xor" and cond.operands[0] is e1 \
                        and self.const_of(cond.operands[1]) == 1:
                    ok, fail = term.operands[1], term.operands[2]
                else:
                    continue
                if len(users.get(id(e1), [])) != 1 or (cond is not e1 and len(users.get(id(cond), [])) != 1):
                    continue
                if any(i.opname == "phi" for i in fail.instructions) or ok is fail:
                    continue
                us = users.get(id(c), [])
                e0s = [u for u in us if u.opname == "extractvalue" and list(u.indices) == [0]]
                if len(e0s) + 1 != len(us):
                    continue
                e0 = e0s[0] if len(e0s) == 1 and _is_int(e0s[0].type) else None
                self.ovf[id(c)] = (fail, ok, e0)
                self.ovf_br[id(term)] = ok
                self.fused.add(id(e1))
                if cond is not e1:
                    self.fused.add(id(cond))
                if e0 is not None:
                    self.early[id(e0)] = c
        # the others (checks combined with other conditions, after if-conversion): value and flag straight into
        # the registers of their extractvalues, written at the arithmetic
        self.split = {}
        for bb in self.fn.blocks:
            for c in bb.instructions:
                if c.opname != "call" or id(c) in self.ovf or _tn(c.callee) != "Function":
                    continue
                nm = c.callee.name.split(".")
                if len(nm) < 3 or nm[0] != "llvm" or nm[1] not in ("sadd", "ssub", "smul") or nm[2] != "with" \
                        or c.operands[0].type.width != 64:
                    continue
                us = users.get(id(c), [])
                if not us or any(u.opname != "extractvalue" or u.parent is not bb for u in us):
                    continue
                e0s = [u for u in us if list(u.indices) == [0]]
                e1s = [u for u in us if list(u.indices) == [1]]
                if len(e0s) > 1 or len(e1s) > 1:
                    continue
                e0 = e0s[0] if e0s else None
                e1 = e1s[0] if e1s else None
                self.split[id(c)] = (e0, e1)
                for e in (e0, e1):
                    if e is not None:
                        self.early[id(e)] = c

    def plan_pool(self):
        """Linear-scan register allocation over the whole function: a scalar value made through hold() gets one
        of rsi rdi r8-r11 (Int, pointer) or xmm2-xmm5 (Float) for its whole live range when no call happens
        inside that range and no call takes it as an argument; the others keep their stack slot. Live ranges come
        from liveness over the control-flow graph (a value live into a block is live over all of it), without
        holes, so two values with a register never overlap."""
        blocks = self.fn.blocks
        pos, start, end = {}, {}, {}
        n = 0
        for bb in blocks:
            start[id(bb)] = n
            for ins in bb.instructions:
                pos[id(ins)] = n
                n += 1
            end[id(bb)] = n - 1
        calls = [pos[id(i)] for bb in blocks for i in bb.instructions if _i128_call(i)]
        calls += [pos[id(i)] for bb in blocks for i in bb.instructions if i.opname == "call" and not (
            _tn(i.callee) == "Function" and i.callee.name.split(".")[0] == "llvm" and len(i.callee.name.split(".")) > 1
            and (i.callee.name.split(".")[1] in ("sadd", "ssub", "smul", "uadd", "usub", "umul", "sqrt", "fabs",
                                                 "lifetime", "assume")
                 or i.callee.name.startswith(_VEC_INTR))) and not _inline_fminmax(i)]
        cand = {}
        for bb in blocks:
            for ins in bb.instructions:
                t = ins.type
                if not (_scalar_int(t) or _is_fp(t)) or ins.opname == "alloca":
                    continue
                if ins.opname == "call" and not self._call_result_in_reg(ins):
                    continue
                if id(ins) in self.k or id(ins) in self.addr or id(ins) in self.fused or id(ins) in self.agep or \
                        id(ins) in self.addfold or id(ins) in self.ripskip:
                    continue
                cand[id(ins)] = ins
        for arg in self.fn.args:                       # an argument: live from the entry
            if (_scalar_int(arg.type) or _is_fp(arg.type)) and id(arg) not in self.k:
                cand[id(arg)] = arg
                pos[id(arg)] = 0
        # every value with a stack slot of its own: liveness for all of them, so values whose ranges do not
        # overlap share a slot (a smaller frame: less stack per call, for deep recursion fewer cache misses)
        allv = dict(cand)
        self.slot_share = _SHARE and n <= _SHARE_MAX and not getattr(self.fn, "_anx_returns_twice", False)
        if self.slot_share:
            skip = set(self.k) | set(self.addr) | set(self.fused) | set(self.agep) | set(self.addfold) | \
                set(self.lazy) | set(self.early) | set(self.ripskip)
            for bb in blocks:
                for ins in bb.instructions:
                    if id(ins) in skip or id(ins) in allv or ins.opname == "alloca" or ins.type is None or \
                            _tn(ins.type) == "VoidType" or str(ins.type) == "void":
                        continue
                    allv[id(ins)] = ins
        succ = {}
        for bb in blocks:
            term = bb.instructions[-1] if bb.instructions else None
            succ[id(bb)] = [x for x in (term.operands if term is not None and term.opname == "br" else [])
                            if _tn(x) == "Block"]
        use_at = {}                                   # value -> [positions]
        gen = {id(bb): set() for bb in blocks}        # used in the block before / without a definition there
        phi_out = {id(bb): set() for bb in blocks}    # values a successor's phi takes from this block
        bad = set()
        arg_regs = {}                                 # a call's argument: the registers those calls' arguments go in
        for bb in blocks:
            term_i = end[id(bb)]
            defined = set()
            for ins in bb.instructions:
                if ins.opname == "phi":
                    for v, blk in ins.incomings:
                        if id(v) in allv:
                            phi_out[id(blk)].add(id(v))
                            use_at.setdefault(id(v), []).append(end[id(blk)])
                    defined.add(id(ins))
                    continue
                at = term_i if id(ins) in self.fused else pos[id(ins)]
                if id(ins) in self.lazy:
                    at = start[id(bb)] + self.lazy_end[id(ins)]
                if id(ins) in self.agep:                    # read where its loads and stores are
                    at = start[id(bb)] + self.agep[id(ins)][4]
                if id(ins) in self.addfold:                 # (folded into such an address)
                    at = end[id(bb)]
                ops = list(ins.operands)
                for v in ins.operands:                      # an address folded into this load / store: its base is
                    ag = self.agep.get(id(v))               # read here (where the getelementptr is not)
                    if ag is not None:
                        ops.append(ag[0])
                        if ag[1] is not None:
                            ops.append(ag[1])
                for v in ops:
                    if id(v) in allv:
                        use_at.setdefault(id(v), []).append(at)
                        if id(v) not in defined:
                            gen[id(bb)].add(id(v))
                        if ins.opname == "call" and id(v) in cand and not self._pure_intrinsic(ins):
                            bad.add(id(v))
                            arg_regs.setdefault(id(v), set()).update(self._call_arg_regs(ins))
                defined.add(id(ins))
        live_in = {id(bb): set() for bb in blocks}
        live_out = {id(bb): set() for bb in blocks}
        defs = {id(bb): {id(i) for i in bb.instructions} for bb in blocks}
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
        lo = {k: pos[k] for k in allv}
        hi = {k: max(use_at.get(k, [pos[k]])) for k in allv}
        for bb in blocks:
            for k in live_in[id(bb)]:
                lo[k] = min(lo[k], start[id(bb)])
            for k in live_out[id(bb)]:
                hi[k] = max(hi[k], end[id(bb)])
        for k, c in self.early.items():               # written at the overflow check, read later
            if k in lo and id(c) in pos:
                lo[k] = min(lo[k], pos[id(c)])
        for bb in blocks:                              # a phi is written at the end of each predecessor
            for ins in bb.instructions:
                if ins.opname == "phi" and id(ins) in allv:
                    for _, pb in ins.incomings:
                        if id(pb) in end:
                            lo[id(ins)] = min(lo[id(ins)], end[id(pb)])
                            hi[id(ins)] = max(hi[id(ins)], end[id(pb)])
                    use_at.setdefault(id(ins), []).append(pos[id(ins)])
        self.inreg = {}
        self.xacross = set()
        callee = [r for r in (15, 14, 13, 12, RBX) if r not in set(self.preg.values())]
        if getattr(self.fn, "_anx_returns_twice", False):
            callee = []                                       # (longjmp restores them to their setjmp values)
        xfree = [x for x in range(15, 1, -1) if x not in set(self.xreg.values())]   # xmm2 - xmm15
        free = {"i": [11, 10, 9, 8, RDI, RSI], "x": xfree, "c": callee}
        active = []
        # values live across a call (precisely: live after the call in the call's block) keep their slot
        across = set()
        blk_of = {}
        for bb in blocks:
            for ins in bb.instructions:
                blk_of[pos[id(ins)]] = bb
        uses_in = {}                                   # (block, value) -> positions of uses there
        for k, ps in use_at.items():
            for q in ps:
                uses_in.setdefault((id(blk_of[q]), k), []).append(q)
        # (only values live into the call's block or made in it can be: one that is neither is not live out of
        # it nor used in it, as the liveness above has every such value in live_in)
        last_use = {key: max(ps) for key, ps in uses_in.items()}
        made_in = {}
        for k in cand:
            p_ = pos[k]
            if p_ in blk_of:
                made_in.setdefault(id(blk_of[p_]), []).append(k)
        # (per block: its calls sorted, each value checked against them with a binary search; the same answer as
        # trying every call against every value of the block, which took seconds in a 33,000-instruction function)
        import bisect as _bis
        calls_in = {}
        for c in calls:
            calls_in.setdefault(id(blk_of[c]), []).append(c)
        for b, cs in calls_in.items():
            cs.sort()
            li = live_in[b]
            lout = live_out[b]
            for k in set(li) | set(made_in.get(b, [])):
                if k not in cand:
                    continue
                lu = last_use.get((b, k), -1)
                if k in li:                           # alive before every call of the block
                    if k in lout or (lu > cs[0]):
                        across.add(k)
                    continue
                if pos[k] < start[b]:
                    continue
                j = _bis.bisect_right(cs, lo[k])      # the first call after the value is made
                if j < len(cs) and (k in lout or lu > cs[j]):
                    across.add(k)
        # spill weight: uses, 8 times more for each loop around them, per unit of range length
        depth = {id(bb): 0 for bb in blocks}
        bidx = {id(bb): n for n, bb in enumerate(blocks)}
        preds_ = {id(bb): [] for bb in blocks}
        for bb in blocks:
            for sb in succ[id(bb)]:
                preds_[id(sb)].append(bb)
        for bb in blocks:                              # back edges (to an earlier block): a loop body
            for sb in succ[id(bb)]:
                if bidx[id(sb)] <= bidx[id(bb)]:
                    body, work = {id(sb)}, [bb]
                    while work:
                        x = work.pop()
                        if id(x) in body:
                            continue
                        body.add(id(x))
                        work.extend(preds_[id(x)])
                    for x in body:
                        depth[x] += 1
        blk_at = {}
        for bb in blocks:
            for q in range(start[id(bb)], end[id(bb)] + 1):
                blk_at[q] = id(bb)
        weight = {}
        for k in cand:
            w = sum(8.0 ** min(depth.get(blk_at.get(q), 0), 6) for q in use_at.get(k, []))
            w += 8.0 ** min(depth.get(blk_at.get(pos[k]), 0), 6)
            weight[k] = w / (hi[k] - lo[k] + 1) ** _WPOW
        # coalescing: a value whose only use is one phi's incoming, defined after the phi's last use, takes the
        # phi's register (the copy on the loop's back edge disappears)
        into_phi = {}
        self._cand_of = cand
        for bb in blocks:
            for ins in bb.instructions:
                if ins.opname == "phi" and id(ins) in cand:
                    for v, _ in ins.incomings:
                        if id(v) in cand and v is not ins:
                            into_phi.setdefault(id(v), []).append(ins)
        cls_of = {}
        shared = {}
        for k in sorted((k for k in cand if k in use_at), key=lambda k: lo[k]):
            dbl = _is_fp(cand[k].type)
            if (k in across or k in bad) and dbl:
                # kept over a call: xmm8-15 (xmm6-15 on Windows), which the module's own functions keep, and
                # which are saved around C calls on System V
                for e in list(active):
                    if hi[e] < lo[k]:
                        active.remove(e)
                        r, _ = self.inreg[e]
                        if not any(shared.get(x) == e and hi[x] >= lo[k] for x in shared):
                            free[cls_of[e]].append(r)
                okx = [x for x in free["x"] if x >= (6 if self.win else 8)] if os.environ.get("APSI_X64_XAC", "1") == "1" else []
                if not okx:
                    continue
                x = okx[-1]
                free["x"].remove(x)
                self.inreg[k] = (x, "x")
                self.xacross.add(x)
                cls_of[k] = "x"
                active.append(k)
                continue
            for e in list(active):
                if hi[e] < lo[k]:
                    active.remove(e)
                    r, _ = self.inreg[e]
                    if not any(shared.get(x) == e and hi[x] >= lo[k] for x in shared):
                        free[cls_of[e]].append(r)
            ps = into_phi.get(k, [])
            nuse = len(use_at.get(k, [])) - (1 if getattr(cand[k], "opname", None) == "phi" else 0)   # (a phi's own mark)
            if len(ps) == 1 and nuse == 1 and id(ps[0]) in self.inreg and _COAL and \
                    id(ps[0]) in cls_of and (cls_of[id(ps[0])] == "x") == dbl and \
                    not ((k in across or k in bad) and cls_of[id(ps[0])] != "c") and \
                    self._phi_dead_after(ps[0], k, pos, blocks, live_in, live_out, use_at, start, end) and \
                    not any(sh == id(ps[0]) and hi[x] >= lo[k] for x, sh in shared.items()) and \
                    id(ps[0]) not in shared and k not in shared.values():   # (no chains)
                if os.environ.get("APSI_X64_DBGCOAL"):
                    print("coal", self.fn.name, cand[k].opname, getattr(cand[k], "parent", None) and cand[k].parent.name,
                          "->", ps[0].parent.name, self.inreg[id(ps[0])], lo[k], hi[k], lo[id(ps[0])], hi[id(ps[0])])
                self.inreg[k] = self.inreg[id(ps[0])]
                cls_of[k] = cls_of[id(ps[0])]
                shared[k] = id(ps[0])
                continue
            # a move (zext, trunc, a cast between integers and pointers) of a value whose range ends here takes
            # that value's register: the move disappears (src and result never live at once)
            ck0 = cand[k]
            sks = []
            if _MOVE_COAL and not dbl and getattr(ck0, "opname", None) in _MOVES and ck0.operands:
                sks.append(id(ck0.operands[0]))
                if _COMM_COAL and ck0.opname in ("add", "mul", "and", "or", "xor") and len(ck0.operands) == 2:
                    sks.append(id(ck0.operands[1]))     # (either operand: the operation takes them either way)
            took = False
            for sk in sks:
                need_c = k in across or k in bad
                if sk in self.inreg and sk in active and hi.get(sk) == lo[k] and sk not in shared and \
                        sk not in shared.values() and cls_of.get(sk) in ("i", "c") and \
                        (cls_of[sk] == "c" or not need_c) and self.inreg[sk][1] == "i" and \
                        not (ck0.opname in ("bitcast", "freeze") and not _scalar_int(ck0.operands[0].type)):
                    self.inreg[k] = self.inreg[sk]
                    cls_of[k] = cls_of[sk]
                    active.remove(sk)
                    active.append(k)
                    took = True
                    break
            if took:
                continue
            # live across a call, or a call's argument: a callee-saved register (rbx r12-r15)
            kind = "c" if (k in across or k in bad) else ("x" if dbl else "i")
            ck = cand[k]
            if kind == "c" and getattr(ck, "opname", None) == "getelementptr" and \
                    _tn(ck.operands[0]) == "GlobalVariable" and all(_tn(x) == "Constant" for x in ck.operands[1:]):
                continue                               # a global's address: cheaper to make again than to keep
            okr = [r for r in free["i"] if r not in arg_regs.get(k, ())] if _ARG_POOL else \
                [r for r in free["i"] if r in (10, 11)]
            if kind == "c" and k not in across and not dbl and okr:
                kind = "i"                             # only calls' argument, dead after them: a scratch register
                r = okr[-1]                            # none of those calls puts an argument in (no save)
                free["i"].remove(r)
                free["i"].append(r)
            if kind == "i" and not free["i"] and free["c"] and _CALLEE_SPILL:
                kind = "c"                             # (the scratch registers taken: a callee-saved one, saved
                                                       # once in the prologue, rather than the frame)
            cls_of[k] = kind
            rk = "x" if kind == "x" else "i"
            if free[kind]:
                self.inreg[k] = (free[kind].pop(), rk)
                active.append(k)
            else:                                      # none free: the cheapest range to keep in memory gives
                owners = set(shared.values())                            # its register (not one that values
                kinds = ("i", "c") if kind == "i" and _EVICT_ANY else (kind,)   # coalesced into still use;
                same = [e for e in active if cls_of[e] in kinds and e not in owners]   # a value of no call takes
                low = min(same, key=lambda e: weight[e]) if same else None              # a callee-saved one too)
                if low is not None and weight[low] < weight[k]:
                    self.inreg[k] = self.inreg.pop(low)
                    cls_of[k] = cls_of[low]
                    active.remove(low)
                    active.append(k)
        self.poolable = set(self.inreg)
        self.iv_lo, self.iv_hi, self.iv_pos = lo, hi, pos
        # shared slots: by start of range, a value takes a slot of its size whose last holder's range has ended
        # (strictly before this one starts: an instruction may read its operands after it begins its result)
        self.slot_group = {}
        if self.slot_share:
            ends = {}                                  # size -> [(hi of the last holder, group)]
            ng = 0
            order_of = {k: j for j, k in enumerate(allv)}
            for k in sorted(allv, key=lambda k: (lo[k], order_of[k])):     # (one in a register may be stored too)
                sz = _slot(allv[k].type)
                pool = ends.setdefault(sz, [])
                for j, (h, g) in enumerate(pool):
                    if h < lo[k]:
                        pool[j] = (hi[k], g)
                        self.slot_group[k] = g
                        break
                else:
                    self.slot_group[k] = ng
                    pool.append((hi[k], ng))
                    ng += 1
            self.group_off = {}

    def _phi_dead_after(self, p, k, pos, blocks, live_in, live_out, use_at, start, end):
        """phi p holds no needed value anywhere k is alive (k: defined at pos[k], read only at p's back edge)"""
        pk = id(p)
        db = None
        for bb in blocks:
            if start[id(bb)] <= pos[k] <= end[id(bb)]:
                db = bb
                break
        if db is None or pk in live_out[id(db)]:
            return False
        # (read by k's own instruction: fine for the binary operations, which read their operands first)
        own = getattr(self._cand_of.get(k), "opname", None) in ("add", "sub", "mul", "and", "or", "xor", "shl",
                                                                 "lshr", "ashr")
        if any((pos[k] < u if own else pos[k] <= u) and u <= end[id(db)] for u in use_at.get(pk, [])):
            return False                               # read later in k's own block
        for bb in blocks:
            if k in live_in[id(bb)] and pk in live_in[id(bb)]:
                return False
        return True

    def release(self, i):
        pass

    def spill_all(self):
        if self.a.pending is not None:
            self.a.flush()
        self.last = None

    def plan_lazy(self):
        """aggregate loads whose only uses are extractvalues soon after in the same block, with no store or call
        between: the fields are read from memory there instead of copying the whole aggregate"""
        self.lazy = set()
        self.lazy_end = {}
        users = {}
        for bb in self.fn.blocks:
            for i, ins in enumerate(bb.instructions):
                ops = [v for v, _ in ins.incomings] if ins.opname == "phi" else list(ins.operands)
                for v in ops:
                    users.setdefault(id(v), []).append((bb, i, ins))
        for bb in self.fn.blocks:
            insts = bb.instructions
            for i, ins in enumerate(insts):
                if ins.opname != "load" or _scalar_int(ins.type) or _is_dbl(ins.type):
                    continue
                us = users.get(id(ins), [])
                if not us or any(b is not bb or u.opname != "extractvalue" or j <= i for b, j, u in us):
                    continue
                last = max(j for _, j, _ in us)
                if any(insts[j].opname in ("store", "store atomic", "call", "atomicrmw", "cmpxchg")
                       for j in range(i + 1, last)):
                    continue
                p = ins.operands[0]
                if self.known_addr(p) is None and not (id(p) in getattr(self, "inreg", {}) or hasattr(p, "opname")
                                                        or _tn(p) == "Argument"):
                    continue
                self.lazy.add(id(ins))
                self.lazy_end[id(ins)] = last          # its pointer is read there

    def const_of(self, v):
        if id(v) in self.k:
            return self.k[id(v)]
        if _tn(v) == "Constant" and (_is_int(v.type) or _is_ptr(v.type)):
            c = v.constant
            if c is None:
                return 0
            if isinstance(c, bool):
                c = int(c)
            if isinstance(c, int):
                w = v.type.width if _is_int(v.type) else 64
                return c & ((1 << w) - 1)
        return None

    def fold(self, ins):
        op = ins.opname
        if op == "alloca":
            return                                            # (its address: self.slots[("mem", ..)])
        if op in ("bitcast",) and _is_ptr(ins.type) and self.known_addr(ins.operands[0]) is not None:
            self.addr[id(ins)] = self.known_addr(ins.operands[0])
            return
        if op == "getelementptr":
            base = self.known_addr(ins.pointer)
            if base is not None and all(self.const_of(i) is not None for i in ins.indices):
                try:
                    self.addr[id(ins)] = base + self.gep_const(ins)
                except Unsupported:
                    pass
            return
        if not _is_int(ins.type):
            return
        w = ins.type.width
        mask = (1 << w) - 1

        def sx(v, bits):
            return v - (1 << bits) if v >> (bits - 1) & 1 else v
        vals = [self.const_of(x) for x in ins.operands] if op != "phi" else [None]
        if any(v is None for v in vals):
            return
        r = None
        if op in ("add", "sub", "mul", "and", "or", "xor"):
            x, y = vals
            r = {"add": x + y, "sub": x - y, "mul": x * y, "and": x & y, "or": x | y, "xor": x ^ y}[op]
        elif op == "icmp":
            ow = ins.operands[0].type.width if _is_int(ins.operands[0].type) else 64
            x, y = vals
            if ins.op.startswith("s"):
                x, y = sx(x, ow), sx(y, ow)
            r = int({"eq": x == y, "ne": x != y, "slt": x < y, "sle": x <= y, "sgt": x > y, "sge": x >= y,
                     "ult": x < y, "ule": x <= y, "ugt": x > y, "uge": x >= y}[ins.op])
        elif op == "select":
            c, x, y = vals
            r = x if c else y
        elif op in ("zext", "trunc"):
            r = vals[0]
        elif op == "sext":
            r = sx(vals[0], ins.operands[0].type.width)
        if r is not None:
            self.k[id(ins)] = r & mask

    def known_addr(self, v):
        if id(v) in getattr(self, "preg", {}) or id(v) in getattr(self, "xreg", {}):
            return None
        if _tn(v) != "Constant" and getattr(v, "opname", None) == "alloca" and ("mem", id(v)) in self.slots:
            return self.slots[("mem", id(v))]
        return self.addr.get(id(v))

    def gep_const(self, ins):
        t = ins.source_etype if hasattr(ins, "source_etype") else ins.pointer.type.pointee
        total, cur = 0, None
        for k, idx in enumerate(ins.indices):
            c = self.const_of(idx)
            if _is_int(idx.type) and idx.type.width < 64 and c >> (idx.type.width - 1) & 1:
                c -= 1 << idx.type.width
            elif c >> 63 & 1:
                c -= 1 << 64
            if k == 0:
                cur = t
                total += c * size_align(t)[0]
            elif _tn(cur) in ("LiteralStructType", "IdentifiedStructType"):
                off, cur = field_offset(cur, c)
                total += off
            elif _tn(cur) == "ArrayType":
                cur = cur.element
                total += c * size_align(cur)[0]
            else:
                raise Unsupported("gep")
        return total

    def gen(self):
        a, fn = self.a, self.fn
        # slots for arguments and every value first (frame size known before the prologue is patched)
        # (when values may share slots, after the plans below: the sharing comes from their live ranges)
        early_slots = not (_SHARE and sum(len(b.instructions) for b in fn.blocks) <= _SHARE_MAX)
        if early_slots:
            for arg in fn.args:
                self.slot(arg)
        for bb in fn.blocks:
            for ins in bb.instructions:
                if early_slots and _tn(ins.type) != "VoidType" and ins.opname not in ("store", "br", "ret"):
                    self.slot(ins)
                if ins.opname == "icmp" and _is_i128(ins.operands[0].type):
                    self.slots[("tmp", id(ins))] = self.alloc(16, 16)
                if _i128_call(ins):
                    self.slots[("tmp", id(ins))] = self.alloc(48, 16)
                if ins.opname == "call" and getattr(ins.callee, "name", "") == "llvm.anx.sha256":
                    self.slots[("tmp", id(ins))] = self.alloc(512, 16)
                if ins.opname == "call" and getattr(ins.callee, "name", "") == "llvm.anx.cpuid":
                    self.slots[("tmp", id(ins))] = self.alloc(32, 16)
                if ins.opname == "call" and getattr(ins.callee, "name", "").startswith(("llvm.anx.gemmk.",
                                                                                         "llvm.anx.gemms.",
                                                                                         "llvm.anx.gemmd.",
                                                                                         "llvm.anx.vdot.",
                                                                                         "llvm.anx.axpy.",
                                                                                         "llvm.anx.dq8.",
                                                                                         "llvm.anx.dq8x4.",
                                                                                         "llvm.anx.vbin.")):
                    self.slots[("tmp", id(ins))] = self.alloc(16 * 22, 16)
                if ins.opname == "call" and getattr(ins.callee, "name", "").startswith("llvm.anx.vun."):
                    self.slots[("tmp", id(ins))] = self.alloc(1280, 16)
                if ins.opname == "alloca":
                    if ins.operands:                          # a run-time size (C's VLAs, alloca()): below rsp
                        continue
                    s, al = size_align(ins.allocated_type)
                    al = min(max(al, 8, getattr(ins, "align", 0) or 0), 16)   # (rbp is 16-aligned; ANX's own
                    # vector moves do not need more)
                    self.slots[("mem", id(ins))] = self.alloc(max(s, 1), al)
        self.analyse()
        self.plan_addr()
        self.plan_overflow()
        self.plan_lazy()
        self.plan_rip()
        self.plan_preset()
        self.plan_retiv()
        self.plan_copy16()
        self.plan_pool()
        if not early_slots:
            for arg in fn.args:
                self.slot(arg)
            for bb in fn.blocks:
                for ins in bb.instructions:
                    if _tn(ins.type) != "VoidType" and ins.opname not in ("store", "br", "ret"):
                        self.slot(ins)
        self.plan_vector()
        self.retp = self.alloc(8)
        self.va_save = self.alloc(176, 16) if getattr(fn, "_anx_variadic", False) and not self.win else None
        # callee-saved: xmm6 - xmm15 on Windows; xmm8 - xmm15 between Apsi's own functions on System V (callers
        # keep promoted variables there)
        used_x = set(self.xreg.values()) | {r for r, kind in self.inreg.values() if kind == "x"}
        keep = range(6, 16) if self.win else range(8, 16)
        self.xsave = {x: self.alloc(16, 16) for x in sorted(used_x) if x in keep}
        self.xcall = {x: self.alloc(8) for x in sorted(set(self.xreg.values()) | self.xacross)}   # around C calls
        # (System V)
        self.phitmp = {}
        for bb in fn.blocks:
            for ins in bb.instructions:
                if ins.opname == "phi":
                    self.phitmp[id(ins)] = self.alloc(_slot(ins.type))
        # outgoing area for the module's own calls and C calls with stacked arguments
        out = 0
        for bb in fn.blocks:
            for ins in bb.instructions:
                if ins.opname == "call":
                    out = max(out, sum(_slot(x.type) for x in ins.args) + _slot(ins.type) + 16)
        self.outp = self.alloc(out) if out else 0
        nargs = max([sum(x.type.count if _tn(x.type) == "ArrayType" else 1 for x in ins.args)
                     for bb in fn.blocks for ins in bb.instructions if ins.opname == "call"] or [0])
        bottom = 32 + 8 * max(0, nargs - 4)                 # Windows' 32-byte shadow space + stacked C arguments
        self.bottom = (bottom + 15) // 16 * 16
        frame = (self.frame + bottom + 15) // 16 * 16
        self.rsp_off = -frame                               # rsp = rbp - frame (fixed for the whole body)
        # prologue: push rbp; mov rbp, rsp; push rsi; push rdi; sub rsp, frame - 16
        a.label(self.lab + "@start")
        a.e(0x55)
        a.mov_rr(RBP, RSP)
        if self.win and frame >= 4096:                        # Windows grows the stack one guard page at a time:
            a.mov_imm(11, frame // 4096)                      # touch each page on the way down (as __chkstk)
            top = len(a.b)
            a.raw_rr([0x81], 5, RSP)                          # sub rsp, 4096
            a.b.extend(struct.pack("<i", 4096))
            a.b.extend([0x83, 0x0C, 0x24, 0x00])              # or dword [rsp], 0
            a.b.extend([0x49, 0xFF, 0xCB])                    # dec r11
            a.b.extend([0x75, (top - (len(a.b) + 2)) & 0xFF])  # jnz top
            a.raw_rr([0x81], 5, RSP)
            a.b.extend(struct.pack("<i", frame % 4096))
        else:
            a.raw_rr([0x81], 5, RSP)
            a.b.extend(struct.pack("<i", frame))
        # the callee-saved registers this function writes (rdi / rsi only on Windows, where they are callee-saved),
        # kept at [rbp-8] ... [rbp-56]: a short function saves none
        used = set(self.preg.values()) | {r for r, kind in self.inreg.values() if kind != "x"}
        if self.vec:
            used |= {RBX, 12, 13, 14, 15}                     # (vector loops take free registers as scratch)
        self.saved = [(r, off) for r, off in ((RSI, -8), (RDI, -16), (RBX, -24), (12, -32), (13, -40), (14, -48),
                                               (15, -56))
                      if (r in (RSI, RDI) and self.win) or (r not in (RSI, RDI) and r in used)]
        for r, off in self.saved:
            a.store(RBP, off, r)
        for x, off in self.xsave.items():
            a.raw_rm([0x0F, 0x11], x, RBP, off, w=False, pre=(0x66,))     # movupd [rbp+off], x
        if getattr(fn, "_anx_variadic", False):          # va_start reads the argument registers from memory
            if self.win:
                for k, r in enumerate(INT_REGS_WIN):          # the caller's home area: rcx rdx r8 r9
                    a.store(RBP, 16 + 8 * k, r)
            else:
                for k, r in enumerate(INT_REGS_SYSV):
                    a.store(RBP, self.va_save + 8 * k, r)
                for x in range(8):
                    a.movsd_store(RBP, self.va_save + 48 + 16 * x, x)
        self.take_args()
        self.args_into_regs()
        lay = self.layout()
        self.block_at = []                                  # (code offset, block) as laid out
        npred = {}
        for bb in lay:
            t = bb.instructions[-1] if bb.instructions else None
            for o in (t.operands if t is not None and t.opname == "br" else []):
                if _tn(o) == "Block":
                    npred.setdefault(id(o), set()).add(id(bb))
        at = {id(bb): n for n, bb in enumerate(lay)}
        for n, bb in enumerate(lay):
            self.next_block = lay[n + 1] if n + 1 < len(lay) else None
            # reached only by falling through from the block before: what the registers held is still known
            only = npred.get(id(bb), set())
            keep = n > 0 and only == {id(lay[n - 1])}
            lj = getattr(a, "last_jmp", None)
            falls = lj is not None and lj[1] == self.lab + "B" + bb.name and lj[0] + 5 == len(a.b)
            if any(at.get(p, -1) >= n for p in only) and not falls:   # a loop's head: 16-byte aligned
                a.align16()
            a.label(self.lab + "B" + bb.name, keep=keep)
            self.block_at.append((len(a.b), id(bb)))
            for i, ins in enumerate(bb.instructions):
                self.ins(ins, bb)
                self.release(i)
        a.label(self.lab + "@exit")
        self.block_at.append((len(a.b), None))
        for x, off in self.xsave.items():
            a.raw_rm([0x0F, 0x10], x, RBP, off, w=False, pre=(0x66,))     # movupd x, [rbp+off]
        for r, off in self.saved:
            a.load(r, RBP, off)
        a.mov_rr(RSP, RBP)
        a.e(0x5D)                                           # pop rbp
        a.ret()

    def layout(self):
        """the blocks in a good order: the entry first, then depth-first along the fall-through successors, with
        the blocks of error paths (a store to apsi_err, and what only they reach) at the end"""
        blocks = self.fn.blocks
        if not blocks:
            return blocks

        def succ(b):
            t = b.instructions[-1] if b.instructions else None
            return [o for o in (t.operands if t is not None and t.opname == "br" else []) if _tn(o) == "Block"]
        cold = set()
        for b in blocks[1:]:                                  # (never the entry: the code starts there)
            for i in b.instructions:
                if i.opname == "store atomic":
                    cold.add(id(b))
        preds = {id(b): [] for b in blocks}
        for b in blocks:
            for x in succ(b):
                preds[id(x)].append(b)
        changed = True
        while changed:                                        # blocks reached only from cold blocks are cold
            changed = False
            for b in blocks[1:]:
                if id(b) not in cold and preds[id(b)] and all(id(p) in cold for p in preds[id(b)]):
                    cold.add(id(b))
                    changed = True
        order, seen = [], set()
        stack = [blocks[0]]
        while stack:
            b = stack.pop()
            if id(b) in seen or id(b) in cold:
                continue
            seen.add(id(b))
            order.append(b)
            ss = succ(b)
            for x in reversed(ss):                            # the first successor next (falls through)
                stack.append(x)
        rest = [b for b in blocks if id(b) not in seen and id(b) not in cold]
        order = order + rest
        # a loop's test after its body: the latch falls through into the header, whose jump back to the body is
        # the only taken branch per round (the loop is entered by one jump to the test)
        if os.environ.get("APSI_X64_ROTATE", "1") != "0":
            for h in list(order):
                ins = h.instructions
                if not ins or ins[-1].opname != "br" or len(ins[-1].operands) != 3:
                    continue
                if sum(1 for i in ins if i.opname != "phi") > 4:
                    continue
                k = order.index(h)
                if k == 0 or k + 1 >= len(order) or order[k + 1] is not ins[-1].operands[1]:
                    continue
                latches = [p for p in preds[id(h)] if id(p) not in cold and order.index(p) > k and
                           p.instructions and p.instructions[-1].opname == "br" and
                           len(p.instructions[-1].operands) == 1]
                if len(latches) != 1:
                    continue
                order.remove(h)
                order.insert(order.index(latches[0]) + 1, h)
        return order + [b for b in blocks if id(b) in cold]

    def _call_result_in_reg(self, ins):
        """a call whose result comes back in rax / xmm0 (C functions and the module's register-convention ones)"""
        f = ins.callee
        if _tn(f) != "Function":
            return False
        n = f.name
        if n.startswith("llvm."):
            return self._pure_intrinsic(ins) and _is_dbl(ins.type)
        if id(f) in self.internal and id(f) not in self.cconv:
            return False
        return _is_dbl(ins.type) or (_scalar_int(ins.type) and not (_is_int(ins.type) and ins.type.width == 32))

    @staticmethod
    def _pure_intrinsic(ins):
        """llvm.sqrt / llvm.fabs on a double: done inline, no call"""
        f = ins.callee
        n = f.name if _tn(f) == "Function" else ""
        return (n.startswith("llvm.") and n.split(".")[1:2] in (["sqrt"], ["fabs"]) and _is_dbl(ins.type)) or \
            _inline_fminmax(ins)

    def _arg_regs(self):
        return set(INT_REGS_WIN[:4] if self.win else INT_REGS_SYSV[:6]) | {RAX}

    def args_into_regs(self):
        for arg in self.fn.args:
            if id(arg) in self.inreg and id(arg) not in self.direct_args:
                r, kind = self.inreg[id(arg)]
                if kind == "x":
                    self.a.movsd_load(r, RBP, self.slot(arg))
                else:
                    self.a.load(r, RBP, self.slot(arg))

    def take_args(self):
        a = self.a
        self.direct_args = set()
        if not self.exported:                                # rdi: the arguments, rsi: where the result goes
            a.store(RBP, self.retp, RSI)
            off = 0
            for arg in self.fn.args:
                n = _slot(arg.type)
                self.copy_mem(RDI, off, RBP, self.slot(arg), n)
                off += n
            return
        ints = INT_REGS_WIN if self.win else INT_REGS_SYSV
        ni = nf = 0
        nstack = 0                                   # arguments the caller put on the stack (past the registers)

        def from_stack():
            nonlocal nstack
            off = (16 + 32 + 8 * nstack) if self.win else (16 + 8 * nstack)   # (above the return address)
            nstack += 1
            return off
        arrive = []                                  # the register each integer argument comes in (None: stack)
        ni_ = 0
        for k_, arg_ in enumerate(self.fn.args):
            if _scalar_int(arg_.type):
                if self.win:
                    arrive.append(ints[k_] if k_ < 4 else None)
                else:
                    arrive.append(ints[ni_] if ni_ < 6 else None)
                    ni_ += 1
            else:
                arrive.append(None)
                if _is_i128(arg_.type) and not self.win:
                    ni_ += 2
        taken = set()                                # registers earlier arguments were moved into
        for k, arg in enumerate(self.fn.args):
            t = arg.type
            if _is_fp(t):
                if self.win:
                    if k >= 4:
                        off = 16 + 32 + 8 * (k - 4)
                        self.fmem_load(0, RBP, off, t)
                        a.movsd_store(RBP, self.slot(arg), 0)
                        continue
                    if _is_flt(t) and not _F32N:
                        a.from_f32(k)
                    a.movsd_store(RBP, self.slot(arg), k)
                else:
                    if nf >= 8:
                        self.fmem_load(0, RBP, from_stack(), t)
                        a.movsd_store(RBP, self.slot(arg), 0)
                        continue
                    if _is_flt(t) and not _F32N:
                        a.from_f32(nf)
                    a.movsd_store(RBP, self.slot(arg), nf)
                    nf += 1
            elif _scalar_int(t):
                if self.win:
                    if k >= 4:
                        a.load(RAX, RBP, 16 + 32 + 8 * (k - 4))
                        r = RAX
                    else:
                        r = ints[k]
                else:
                    if ni >= 6:
                        a.load(RAX, RBP, from_stack())
                        r = RAX
                    else:
                        r = ints[ni]
                        ni += 1
                # rsi / rdi were pushed: their values are still in the registers (we have not changed them)
                if _is_int(t) and t.width == 32:
                    a.raw_rr([0x8B], r, r, w=False)           # mov r32, r32: zero-extended in place
                    clean = True
                else:
                    clean = not (_is_int(t) and t.width < 64)
                tgt = self.inreg.get(id(arg))
                later = {x for x in arrive[k + 1:] if x is not None}
                if tgt is not None and tgt[1] == "i" and clean and tgt[0] != RAX and \
                        (tgt[0] not in self._arg_regs() or (_ARG_DIRECT and tgt[0] not in later and
                                                            tgt[0] not in taken)):
                    if tgt[0] != r:                       # straight into its register (an argument register
                        a.mov_rr(tgt[0], r)               # only when no later argument still arrives there)
                    taken.add(tgt[0])
                    self.direct_args.add(id(arg))
                    continue
                a.store(RBP, self.slot(arg), r)
                if not clean:
                    a.load(RAX, RBP, self.slot(arg))
                    self.mask(RAX, t.width)
                    a.store(RBP, self.slot(arg), RAX)
            elif _is_i128(t) and not self.win:
                if ni <= 4:
                    a.store(RBP, self.slot(arg), ints[ni])
                    a.store(RBP, self.slot(arg) + 8, ints[ni + 1])
                    ni += 2
                else:
                    ni = 6
                    nstack += nstack % 2
                    off = 16 + 8 * nstack
                    nstack += 2
                    self.copy_mem(RBP, off, RBP, self.slot(arg), 16)
            elif _tn(t) == "ArrayType" and not self.win:         # System V memory class: words on the stack
                n = t.count
                off = 16 + 8 * nstack
                nstack += n
                self.copy_mem(RBP, off, RBP, self.slot(arg), 8 * n)
            else:
                raise Unsupported(f"an exported function with a struct argument ({t})")

    # -------------------------------------------------------------------------------------- instructions
    def ins(self, ins, bb):
        a = self.a
        op = ins.opname
        if id(ins) in self.k or id(ins) in self.fused or id(ins) in self.addr or id(ins) in self.agep or \
                id(ins) in self.addfold or id(ins) in self.ripskip:
            return
        if op in _I128_OPS and (_is_i128(ins.type) or (op in ("trunc", "sitofp", "uitofp", "icmp")
                                                        and _is_i128(ins.operands[0].type))):
            return self.i128(ins)
        m = getattr(self, "op_" + op.replace(" ", "_"), None)
        if m is not None:
            return m(ins, bb)
        if op in ("add", "sub", "mul", "and", "or", "xor", "shl", "lshr", "ashr", "sdiv", "srem", "udiv", "urem",
                  "rotl"):
            return self.int_binop(ins)
        if id(ins) in getattr(self, "fma", {}):
            m, c, opc = self.fma[id(ins)]
            self.dbl_into(0, c)
            self.dbl_into(1, m.operands[0])
            b = m.operands[1]
            w = self.where(b, "x")
            if w is not None and w[0] == "reg" and w[1] not in (0, 1):
                r = w[1]
                a.e(0xC4, 0xE2 if r < 8 else 0xC2, 0xF1, opc, 0xC0 | (r & 7))   # vfm...231sd xmm0, xmm1, r
            else:
                self.dbl_into_mem_or_spill(b)
                a.e(0xC4, 0xE2, 0xF1, opc, 0x85)                                 # vfm...231sd xmm0, xmm1, [rbp+d]
                a.b.extend(struct.pack("<i", self.slot(b)))
            return self.put_dbl(ins, 0)
        if op in ("fadd", "fsub", "fmul", "fdiv"):
            if not (_is_dbl(ins.type) or _is_flt(ins.type)):
                raise Unsupported(f"{op} on {ins.type}")
            flt = _is_flt(ins.type)                           # a float: single precision (_F32N), or in double,
            sg = _f32n(ins.type)                              # then rounded (double holds its exact result)
            x, y = ins.operands
            wx, wy = self.where(x, "x"), self.where(y, "x")
            d = self.dest(ins, "x")
            if self.avx:                                     # VEX: d = x op y, the operands stay
                if op in ("fadd", "fmul") and _tn(x) == "Constant" and _tn(y) != "Constant":
                    x, y, wx, wy = y, x, wy, wx              # (the constant second: read from memory)
                if wx is not None and wx[0] == "reg":
                    rx = wx[1]
                else:
                    rx = 0 if not (wy is not None and wy[0] == "reg" and wy[1] == 0) else 1
                    if wx is not None and wx[0] == "mem":
                        a.movsd_load(rx, RBP, wx[1])
                    else:
                        self.dbl_into(rx, x)
                if wy is not None and wy[0] == "reg":
                    a.vscalar(op[1:], d, rx, wy[1], single=sg)
                elif wy is not None and wy[0] == "mem":
                    a.vscalar(op[1:], d, rx, mem=(RBP, wy[1]), single=sg)
                elif _tn(y) == "Constant":
                    a.vscalar_const(op[1:], d, rx, _fbits(ins.type, y.constant), single=sg)
                else:
                    t = 1 if rx != 1 else 0
                    self.dbl_into(t, y)
                    a.vscalar(op[1:], d, rx, t, single=sg)
                self.put_arith(ins, d, flt)
                return
            if op in ("fadd", "fmul") and wy is not None and wy[0] == "reg" and wy[1] == d and \
                    not (wx is not None and wx[0] == "reg" and wx[1] == d):
                x, y, wx, wy = y, x, wy, wx                  # commutative: d already holds an operand
            if wy is not None and wy[0] == "reg" and wy[1] == d:
                a.movapd(1, d)                               # y is in d, which receives x
                wy = ("reg", 1)
            if wx is not None and wx[0] == "reg":
                if wx[1] != d:
                    a.movapd(d, wx[1])
            elif wx is not None and wx[0] == "mem":
                a.movsd_load(d, RBP, wx[1])
            else:
                self.dbl_into(d, x)
            if wy is not None and wy[0] == "reg":
                a.sse(op[1:], d, wy[1], single=sg)
            elif wy is not None and wy[0] == "mem":
                a.sse_m(op[1:], d, RBP, wy[1], single=sg)
            else:
                t = 1 if d != 1 else 0
                self.dbl_into(t, y)
                a.sse(op[1:], d, t, single=sg)
            self.put_arith(ins, d, flt)
            return
        if op in ("zext", "sext", "trunc", "bitcast", "ptrtoint", "inttoptr", "sitofp", "fptosi", "uitofp",
                  "fptoui", "freeze"):
            return self.cast(ins)
        raise Unsupported(f"instruction {op}")

    def where(self, v, kind, peek=False):
        """("imm", c) | ("reg", r) | ("mem", rbp offset) | None (needs loading) for an operand; peek: only asked
        (a value just made and used once keeps its store to its slot, as code may come before its use)"""
        if kind == "i":
            c = self.imm32(v)
            if c is not None:
                return ("imm", c)
        if _tn(v) == "Constant" or _tn(v) in ("GlobalVariable", "Function"):
            return None
        if kind == "i" and self.known_addr(v) is not None:
            return None
        if id(v) in self.k:
            return None
        c = self.cached(v, kind, peek)
        if c is not None:
            return ("reg", c)
        if id(v) in self.inreg:
            return ("reg", self.inreg[id(v)][0])
        if not (hasattr(v, "opname") or _tn(v) == "Argument"):
            return None
        return ("mem", self.slot(v))

    def dest(self, ins, kind):
        """the register a result is computed in: its own when it has one"""
        if id(ins) in self.inreg:
            return self.inreg[id(ins)][0]
        return RAX if kind == "i" else 0

    def imm32(self, v):
        """the signed 32-bit immediate of a constant operand, or None"""
        c = self.const_of(v)
        if c is None:
            return None
        w = v.type.width if _is_int(v.type) else 64
        if c >> (w - 1) & 1:
            c -= 1 << w
        return c if -(1 << 31) <= c < (1 << 31) else None

    def int_binop(self, ins):
        a, op = self.a, ins.opname
        t = ins.type
        if not _is_int(t):
            raise Unsupported(f"{op} on {t}")
        w = t.width
        if op == "rotl":                                  # rol r, c on the result's register (32 bits: rol r32)
            d = self.dest(ins, "i")
            self.int_into(d, ins.operands[0])
            a.raw_rr([0xC1], 0, d, w=w == 64)
            a.b.append(self.const_of(ins.operands[1]) & (w - 1))
            return self.put_int(ins, r=d, clean=True)
        if w == 32 and op in ("shl", "lshr", "ashr") and self.const_of(ins.operands[1]) is not None and \
                0 <= self.const_of(ins.operands[1]) < 32:
            # a 32-bit shift by a constant: the 32-bit instruction on the result's register (its top half cleared)
            k = self.const_of(ins.operands[1])
            d = self.dest(ins, "i")
            wx = self.where(ins.operands[0], "i")
            if wx is not None and wx[0] == "reg":
                if wx[1] != d:
                    a.raw_rr([0x8B], d, wx[1], w=False)
            elif wx is not None and wx[0] == "mem":
                a.load(d, RBP, wx[1], 4)
            else:
                self.int_into(d, ins.operands[0])
            if k:
                a.raw_rr([0xC1], {"shl": 4, "lshr": 5, "ashr": 7}[op], d, w=False)
                a.b.append(k)
            elif wx is None or wx[0] != "mem":
                a.raw_rr([0x8B], d, d, w=False)
            return self.put_int(ins, r=d, clean=True)
        if w in (32, 64) and op in ("add", "sub", "and", "or", "xor", "mul"):
            W = w == 64                                   # (32 bits: the 32-bit instructions, which clear the top)
            x, y = ins.operands
            wx, wy = self.where(x, "i"), self.where(y, "i")
            if op in ("add", "and", "or", "xor", "mul") and wx is not None and wx[0] == "imm" and \
                    (wy is None or wy[0] != "imm"):
                x, y, wx, wy = y, x, wy, wx                  # the constant second
            d = self.dest(ins, "i")
            if wy is not None and wy[0] == "reg" and wy[1] == d:
                if op == "sub" or (wx is not None and wx[0] == "reg" and wx[1] == d):
                    d = next(r for r in (RAX, RCX, RDX) if r != wy[1] and not (wx and wx[0] == "reg" and wx[1] == r))
                else:
                    x, y, wx, wy = y, x, wy, wx
            if wx is not None and wx[0] == "reg":
                if wx[1] != d:
                    a.raw_rr([0x8B], d, wx[1], w=W)
            elif wx is not None and wx[0] == "mem":
                a.load(d, RBP, wx[1], 8 if W else 4)
            else:
                self.int_into(d, x)
            if wy is not None and wy[0] == "imm" and op != "mul":
                if wy[1] != 0 or op in ("and",):
                    a.raw_rr([0x81], {"add": 0, "or": 1, "and": 4, "sub": 5, "xor": 6}[op], d, w=W)
                    a.b.extend(struct.pack("<i", wy[1] if W else (wy[1] - (1 << 32) if wy[1] >= 1 << 31 else wy[1])))
                elif not W:
                    a.raw_rr([0x8B], d, d, w=False)          # (x + 0: the top half still cleared)
            elif wy is not None and wy[0] == "imm":                 # x * constant: a shift, or imul d, d, imm32
                c_ = wy[1] if W else (wy[1] - (1 << 32) if wy[1] >= 1 << 31 else wy[1])
                if c_ > 0 and c_ & (c_ - 1) == 0:
                    if c_ > 1:
                        a.raw_rr([0xC1], 4, d, w=W)
                        a.b.append(c_.bit_length() - 1)
                    elif not W:
                        a.raw_rr([0x8B], d, d, w=False)
                else:
                    a.raw_rr([0x69], d, d, w=W)
                    a.b.extend(struct.pack("<i", c_))
            elif wy is not None and wy[0] == "reg":
                if op == "mul":
                    a.raw_rr([0x0F, 0xAF], d, wy[1], w=W)
                else:
                    a.raw_rr([{"add": 0x01, "or": 0x09, "and": 0x21, "sub": 0x29, "xor": 0x31}[op]], wy[1], d, w=W)
            elif wy is not None and wy[0] == "mem":
                if op == "mul":
                    a.raw_rm([0x0F, 0xAF], d, RBP, wy[1], w=W)
                else:
                    a.raw_rm([{"add": 0x03, "or": 0x0B, "and": 0x23, "sub": 0x2B, "xor": 0x33}[op]], d, RBP, wy[1],
                             w=W)
            else:
                r = next(q for q in (RCX, RDX, RAX) if q != d)
                self.int_into(r, y)
                if op == "mul":
                    a.raw_rr([0x0F, 0xAF], d, r, w=W)
                else:
                    a.raw_rr([{"add": 0x01, "or": 0x09, "and": 0x21, "sub": 0x29, "xor": 0x31}[op]], r, d, w=W)
            return self.put_int(ins, r=d, clean=True)
        c = self.const_of(ins.operands[1])
        if w == 64 and op in ("sdiv", "srem") and c is not None and 1 < c < (1 << 62) and c & (c - 1) == 0:
            k = c.bit_length() - 1                          # by a power of two: shifts (rounding toward zero)
            self.int_into(RAX, ins.operands[0])
            a.mov_rr(RCX, RAX)
            a.shift_imm("sar", RCX, 63)
            a.shift_imm("shr", RCX, 64 - k)                 # bias: 2^k - 1 for negative x, else 0
            a.alu("add", RCX, RAX)
            if op == "sdiv":
                a.shift_imm("sar", RCX, k)
                a.mov_rr(RAX, RCX)
            else:
                a.mov_imm(RDX, -c)
                a.alu("and", RCX, RDX)
                a.alu("sub", RAX, RCX)
            return self.put_int(ins)
        if w == 64 and op in ("sdiv", "srem") and c is not None and 2 < c < (1 << 62) and c & (c - 1):
            # by another constant: a multiply by its magic number and shifts (Hacker's Delight 10-1), no idiv
            # (tens of cycles): rounding toward zero as idiv does
            M, sh = _sdiv_magic(c)
            nonneg = _nonneg(ins.operands[0])
            self.int_into(RCX, ins.operands[0])
            a.mov_imm(RAX, M)
            if a.pending is not None:
                a.flush()
            a.e(0x48, 0xF7, 0xE9)                           # imul rcx: rdx:rax = rax * rcx
            if M < 0:
                a.alu("add", RDX, RCX)
            if sh:
                a.shift_imm("sar", RDX, sh)
            if not nonneg:                                  # (a square, a remainder ...: never negative)
                a.mov_rr(RAX, RCX)
                a.shift_imm("shr", RAX, 63)
                a.alu("add", RDX, RAX)                      # (+1 for a negative dividend)
            if op == "sdiv":
                a.mov_rr(RAX, RDX)
            else:
                _mul_small(a, RDX, RAX, c)                  # q * c (c = 2^k +- 1: a shift and an add, no multiply)
                a.mov_rr(RAX, RCX)
                a.alu("sub", RAX, RDX)
            return self.put_int(ins)
        if w in (32, 64) and op in ("udiv", "urem") and c is not None and 1 < c < (1 << w):
            # unsigned division by a constant (the digits of a number, a hash bucket): a multiply by its magic
            # number and shifts, no div (tens of cycles). (an i32 is kept zero-extended: the 64-bit way holds)
            self.int_into(RCX, ins.operands[0])
            if c & (c - 1) == 0:
                k = c.bit_length() - 1
                a.mov_rr(RAX, RCX)
                if op == "udiv":
                    a.shift_imm("shr", RAX, k)
                else:
                    a.mov_imm(RDX, c - 1)
                    a.alu("and", RAX, RDX)
                return self.put_int(ins, clean=True)
            M, sh = _udiv_magic(c)
            a.mov_imm(RAX, M & ((1 << 64) - 1))
            if a.pending is not None:
                a.flush()
            a.e(0x48, 0xF7, 0xE1)                           # mul rcx: rdx:rax = rax * rcx (unsigned)
            if M < (1 << 64):
                if sh:
                    a.shift_imm("shr", RDX, sh)
                a.mov_rr(RAX, RDX)
            else:                                           # (a 65-bit magic: q = ((x - t) / 2 + t) >> (s - 1))
                a.mov_rr(RAX, RCX)
                a.alu("sub", RAX, RDX)
                a.shift_imm("shr", RAX, 1)
                a.alu("add", RAX, RDX)
                if sh > 1:
                    a.shift_imm("shr", RAX, sh - 1)
            if op == "urem":
                _mul_small(a, RAX, RDX, c)
                a.mov_rr(RDX, RAX)
                a.mov_rr(RAX, RCX)
                a.alu("sub", RAX, RDX)
            return self.put_int(ins, clean=True)
        if w == 64 and op in ("shl", "lshr", "ashr") and c is not None and 0 <= c < 64:
            d = self.dest(ins, "i")                         # in the result's own register
            self.int_into(d, ins.operands[0])
            if c:
                a.shift_imm({"shl": "shl", "lshr": "shr", "ashr": "sar"}[op], d, c)
            return self.put_int(ins, r=d)
        im = self.imm32(ins.operands[1]) if op in ("add", "sub", "and", "or", "xor") else None
        if im is not None and (w == 64 or op in ("and", "or", "xor") and 0 <= im):
            self.int_into(RAX, ins.operands[0])
            if not (im == 0 and op in ("add", "sub", "or", "xor")):
                a.alu_imm(op, RAX, im if w == 64 or op != "xor" else im)
            return self.put_int(ins, clean=op in ("and", "or", "xor") and (w == 64 or im < (1 << w)))
        self.int_into(RAX, ins.operands[0])
        if not (op in ("shl", "lshr", "ashr") and self.const_of(ins.operands[1]) is not None):
            self.int_into(RCX, ins.operands[1])
        if op in ("add", "sub", "and", "or", "xor"):
            a.alu(op, RAX, RCX)
            if op in ("and", "or", "xor"):
                return self.put_int(ins, clean=True)
        elif op == "mul":
            a.imul(RAX, RCX)
        elif op in ("shl", "lshr", "ashr"):
            if op == "ashr":
                self.sext(RAX, w)
            k = self.const_of(ins.operands[1])
            if k is not None and k < 64:
                a.shift_imm({"shl": "shl", "lshr": "shr", "ashr": "sar"}[op], RAX, k)
            else:
                a.shift_cl({"shl": "shl", "lshr": "shr", "ashr": "sar"}[op], RAX)
        else:
            if op in ("sdiv", "srem"):
                self.sext(RAX, w)
                self.sext(RCX, w)
                a.cqo()
                a.idiv(RCX)
            else:
                a.alu("xor", RDX, RDX)
                a.div(RCX)
            if op in ("srem", "urem"):
                a.mov_rr(RAX, RDX)
        self.put_int(ins)

    def cast(self, ins):
        a, op = self.a, ins.opname
        src = ins.operands[0]
        st, dt = src.type, ins.type
        if op in ("zext", "trunc", "ptrtoint", "inttoptr") or (op in ("bitcast", "freeze") and _scalar_int(st)
                                                                and _scalar_int(dt)):
            d = self.dest(ins, "i")                           # (in the result's own register)
            self.int_into(d, src)
            return self.put_int(ins, r=d, clean=op == "zext")   # (a value is kept zero-extended: zext is a move)
        if op == "sext":
            sw, dw = st.width, (dt.width if _is_int(dt) else 64)
            w_ = self.where(src, "i") if sw in (8, 16, 32) else None
            if w_ is not None and w_[0] in ("reg", "mem") and not (sw == 32 and dw < 64):
                d = self.dest(ins, "i")                       # movsxd / movsx d, src: one instruction
                code = {32: [0x63], 16: [0x0F, 0xBF], 8: [0x0F, 0xBE]}[sw]
                wide = dw > 32
                if w_[0] == "reg":
                    a.raw_rr(code, d, w_[1], w=wide or sw == 8)
                else:
                    a.raw_rm(code, d, RBP, w_[1], w=wide)
                if not wide and sw == 8 and dw == 32:
                    a.raw_rr([0x8B], d, d, w=False)           # (REX.W was only for the byte register: clear the top)
                return self.put_int(ins, r=d, clean=dw in (32, 64))
            self.int_into(RAX, src)
            self.sext(RAX, st.width)
            return self.put_int(ins)
        if op in ("sitofp", "uitofp") and _is_fp(dt):
            if op == "uitofp" and st.width == 64:              # an unsigned 64-bit value: halved when too large
                self.int_into(RAX, src)
                a.mov_rr(RCX, RAX)
                a.shift_imm("shr", RCX, 1)
                a.mov_rr(RDX, RAX)
                a.alu_imm("and", RDX, 1)
                a.alu("or", RCX, RDX)                         # (x >> 1) | (x & 1): rounds as x would
                a.alu("test", RAX, RAX)
                sg = _f32n(dt)
                (a.cvtsi2ss if sg else a.cvtsi2sd)(0, RAX)    # (no flags changed)
                (a.cvtsi2ss if sg else a.cvtsi2sd)(1, RCX)
                a.sse("add", 1, 1, single=sg)
                a.e(0x79)                                     # jns: below 2^63, xmm0 is right
                at = len(a.b)
                a.b.append(0)
                a.movapd(0, 1)
                a.b[at] = len(a.b) - at - 1
                if _is_flt(dt) and not sg:
                    a.round_f32(0)
                return self.put_dbl(ins, 0)
            if op == "uitofp" or _is_flt(dt):
                self.int_into(RAX, src)
                if op == "sitofp":
                    self.sext(RAX, st.width)
                if _f32n(dt):
                    a.cvtsi2ss(0, RAX)                        # (one rounding, also from 64 bits)
                else:
                    a.cvtsi2sd(0, RAX)
                    if _is_flt(dt):
                        a.round_f32(0)
                return self.put_dbl(ins, 0)
        if op == "sitofp" and _is_dbl(dt):
            w = self.where(src, "i") if st.width == 64 else None
            r = w[1] if w is not None and w[0] == "reg" else None
            if r is None:
                self.int_into(RAX, src)
                self.sext(RAX, st.width)
                r = RAX
            d = self.dest(ins, "x")
            a.cvtsi2sd(d, r)
            self.put_dbl(ins, d)
            return
        if op == "fptosi" and _is_fp(st):
            self.dbl_into(0, src)
            if _f32n(st):
                a.from_f32(0)                                 # (exact)
            a.cvttsd2si(RAX, 0)
            return self.put_int(ins)
        if op == "fptoui" and _is_fp(st):                     # 2^63 and above: through x - 2^63
            self.dbl_into(0, src)
            if _f32n(st):
                a.from_f32(0)
            a.cvttsd2si(RAX, 0)
            if dt.width == 64:
                a.const_f64(1, 0x43E0000000000000)
                a.sse("sub", 0, 1)
                a.cvttsd2si(RCX, 0)
                a.mov_imm(RDX, -(1 << 63))
                a.alu("xor", RCX, RDX)
                a.alu("test", RAX, RAX)
                a.raw_rr([0x0F, 0x48], RAX, RCX, w=True)      # cmovs rax, rcx
            return self.put_int(ins)
        if op in ("bitcast", "freeze") and _is_flt(st) and _is_flt(dt):
            self.dbl_into(0, src)
            return self.put_dbl(ins)
        if op == "bitcast" and _is_flt(st) and _is_int(dt) and dt.width == 32:
            self.dbl_into(0, src)
            if not _F32N:
                a.to_f32(0)
            a._rr([0x0F, 0x7E], 0, RAX, w=False, pre=(0x66,))  # movd eax, xmm0
            return self.put_int(ins, clean=True)
        if op == "bitcast" and _is_int(st) and st.width == 32 and _is_flt(dt):
            self.int_into(RAX, src)
            a._rr([0x0F, 0x6E], 0, RAX, w=False, pre=(0x66,))  # movd xmm0, eax
            if not _F32N:
                a.from_f32(0)
            return self.put_dbl(ins)
        if op in ("bitcast", "freeze") and _is_dbl(st) and _is_dbl(dt):
            self.dbl_into(0, src)
            return self.put_dbl(ins)
        if op == "bitcast" and _is_dbl(st) and _is_int(dt) and dt.width == 64:
            self.dbl_into(0, src)
            a.movq_r_x(RAX, 0)
            return self.put_int(ins)
        if op == "bitcast" and _is_int(st) and st.width == 64 and _is_dbl(dt):
            self.int_into(RAX, src)
            a.movq_x_r(0, RAX)
            return self.put_dbl(ins)
        raise Unsupported(f"{op} {st} to {dt}")

    # ---- 128-bit integers: two words in a 16-byte value slot (lo, hi)
    def i128_into(self, lo, hi, v):
        """v (any integer) as 128 bits: lo / hi registers"""
        a = self.a
        t = v.type
        if _is_i128(t):
            if _tn(v) == "Constant":
                c = v.constant if isinstance(v.constant, int) else 0
                c &= (1 << 128) - 1
                a.mov_imm(lo, c & ((1 << 64) - 1) if c & (1 << 63) == 0 else (c & ((1 << 64) - 1)) - (1 << 64))
                h = c >> 64
                a.mov_imm(hi, h if h < (1 << 63) else h - (1 << 64))
                return
            self._value(v)
            a.load(lo, RBP, self.slot(v), 8)
            a.load(hi, RBP, self.slot(v) + 8, 8)
            return
        self.int_into(lo, v)
        a.alu("xor", hi, hi)

    def i128_put(self, ins, lo, hi):
        d = self.slot(ins)
        self.a.store(RBP, d, lo)
        self.a.store(RBP, d + 8, hi)

    def helper_ptrs(self, fn, slots, k):
        """fn(&slot0, &slot1 ..., k): pointers into this frame and a number, in either convention"""
        a = self.a
        regs = INT_REGS_WIN if self.win else INT_REGS_SYSV
        for r, off in zip(regs, slots):
            a.lea(r, RBP, off)
        a.mov_imm(regs[len(slots)], k)
        self.helper_call(fn)

    def helper_call(self, fn):
        """a call of a C helper (arguments already in place): xmm8-15 saved around it on System V"""
        for x, off in self.xcall.items():
            self.a.movsd_store(RBP, off, x)
        self.a.call_sym(fn)
        for x, off in self.xcall.items():
            self.a.movsd_load(x, RBP, off)

    def i128(self, ins):
        a = self.a
        op = ins.opname
        if op in ("add", "sub", "and", "or", "xor"):
            self.i128_into(RAX, RDX, ins.operands[0])
            a.store(RBP, self.slot(ins), RAX)
            a.store(RBP, self.slot(ins) + 8, RDX)
            self.i128_into(RAX, RCX, ins.operands[1])
            d = self.slot(ins)
            if op in ("add", "sub"):
                a.load(RDX, RBP, d, 8)
                a.alu(op, RDX, RAX)                            # lo
                a.store(RBP, d, RDX)
                a.load(RDX, RBP, d + 8, 8)
                a._rr([0x11 if op == "add" else 0x19], RCX, RDX)   # adc / sbb rdx, rcx
                a.store(RBP, d + 8, RDX)
            else:
                a.load(RDX, RBP, d, 8)
                a.alu(op, RDX, RAX)
                a.store(RBP, d, RDX)
                a.load(RDX, RBP, d + 8, 8)
                a.alu(op, RDX, RCX)
                a.store(RBP, d + 8, RDX)
            return
        if op == "mul":                                      # (a1 a0) (b1 b0): a0 b0 full, + (a0 b1 + a1 b0) << 64
            d = self.slot(ins)
            self.i128_into(RAX, RDX, ins.operands[0])
            a.store(RBP, d, RAX)
            a.store(RBP, d + 8, RDX)
            self.i128_into(RAX, RCX, ins.operands[1])         # rax = b0, rcx = b1
            a.imul_m(RCX, RBP, d)                             # rcx = b1 * a0
            a.load(RDX, RBP, d + 8, 8)
            a.raw_rr([0x0F, 0xAF], RDX, RAX)                  # rdx = a1 * b0
            a.alu("add", RCX, RDX)
            a.raw_rm([0xF7], 4, RBP, d)                       # mul qword [a0]: rdx:rax = b0 * a0
            a.alu("add", RDX, RCX)
            a.store(RBP, d, RAX)
            a.store(RBP, d + 8, RDX)
            return
        if op in ("shl", "lshr", "ashr"):
            d = self.slot(ins)
            self.int_into(RCX, ins.operands[1]) if not _is_i128(ins.operands[1].type) else \
                a.load(RCX, RBP, self.slot(ins.operands[1]), 8) if _tn(ins.operands[1]) != "Constant" else \
                a.mov_imm(RCX, int(ins.operands[1].constant) & 127)
            a.store(RBP, d, RCX)                              # (the count, kept)
            self.i128_into(RAX, RDX, ins.operands[0])
            a.load(RCX, RBP, d, 8)
            a.alu_imm("and", RCX, 127)
            if op == "shl":
                a.raw_rr([0x0F, 0xA5], RAX, RDX)              # shld rdx, rax, cl
                a.raw_rr([0xD3], 4, RAX)                      # shl rax, cl
            else:
                a.raw_rr([0x0F, 0xAD], RDX, RAX)              # shrd rax, rdx, cl
                a.raw_rr([0xD3], 7 if op == "ashr" else 5, RDX)   # sar / shr rdx, cl
            a.alu_imm("cmp", RCX, 64)                         # 64 and more: the words move over
            a.e(0x72)                                         # jb done
            at = len(a.b)
            a.b.append(0)
            if op == "shl":
                a.mov_rr(RDX, RAX)
                a.alu("xor", RAX, RAX)
            else:
                a.mov_rr(RAX, RDX)
                if op == "ashr":
                    a.shift_imm("sar", RDX, 63)
                else:
                    a.alu("xor", RDX, RDX)
            a.b[at] = len(a.b) - at - 1
            a.store(RBP, d, RAX)
            a.store(RBP, d + 8, RDX)
            return
        if op in ("udiv", "urem", "sdiv", "srem"):            # anx_support.c, through memory (either convention)
            t = self.slots[("tmp", id(ins))]
            self.spill_all()
            self.i128_into(RAX, RDX, ins.operands[0])
            a.store(RBP, t + 16, RAX)
            a.store(RBP, t + 24, RDX)
            self.i128_into(RAX, RDX, ins.operands[1])
            a.store(RBP, t + 32, RAX)
            a.store(RBP, t + 40, RDX)
            self.helper_ptrs("__anx_divmod128", [t, t + 16, t + 32], ["udiv", "urem", "sdiv", "srem"].index(op))
            a.load(RAX, RBP, t, 8)
            a.load(RDX, RBP, t + 8, 8)
            self.i128_put(ins, RAX, RDX)
            return
        if op in ("zext", "sext"):
            self.int_into(RAX, ins.operands[0])
            w = ins.operands[0].type.width
            if op == "sext":
                self.sext(RAX, w)
                a.mov_rr(RDX, RAX)
                a.shift_imm("sar", RDX, 63)
            else:
                a.alu("xor", RDX, RDX)
            return self.i128_put(ins, RAX, RDX)
        if op == "trunc":
            self.i128_into(RAX, RDX, ins.operands[0])
            if _is_i128(ins.type):
                return self.i128_put(ins, RAX, RDX)
            return self.put_int(ins)
        if op == "icmp":
            x, y = ins.operands
            p = ins.op
            if p in ("ugt", "ule", "sgt", "sle"):             # y < x / y >= x
                x, y = y, x
                p = {"ugt": "ult", "ule": "uge", "sgt": "slt", "sle": "sge"}[p]
            tmp = self.slots[("tmp", id(ins))]
            self.i128_into(RAX, RDX, y)
            a.store(RBP, tmp, RAX)
            a.store(RBP, tmp + 8, RDX)
            self.i128_into(RAX, RDX, x)
            if p in ("eq", "ne"):
                a.alu_m("xor", RAX, RBP, tmp)
                a.alu_m("xor", RDX, RBP, tmp + 8)
                a.alu("or", RAX, RDX)
                a.setcc(CC["e" if p == "eq" else "ne"])
                return self.put_int(ins, clean=True)
            a.alu_m("cmp", RAX, RBP, tmp)
            a._rm([0x1B], RDX, RBP, tmp + 8)                  # sbb rdx, [y.hi]: the flags of x - y
            a.setcc(CC[{"ult": "b", "uge": "ae", "slt": "l", "sge": "ge"}[p]])
            return self.put_int(ins, clean=True)
        if op in ("sitofp", "uitofp"):                        # anx_support.c, through memory
            t = self.slots[("tmp", id(ins))]
            self.spill_all()
            self.i128_into(RAX, RDX, ins.operands[0])
            a.store(RBP, t + 16, RAX)
            a.store(RBP, t + 24, RDX)
            kind = (0 if op == "sitofp" else 1) + (2 if _is_flt(ins.type) else 0)
            self.helper_ptrs("__anx_i128_conv", [t, t + 16], kind)
            if _is_flt(ins.type):
                a.movss_load(0, RBP, t)
                if not _F32N:
                    a.from_f32(0)
            else:
                a.movsd_load(0, RBP, t)
            return self.put_dbl(ins, 0)
        if op in ("fptosi", "fptoui"):
            t = self.slots[("tmp", id(ins))]
            self.spill_all()
            self.dbl_into(0, ins.operands[0])
            if _f32n(ins.operands[0].type):
                a.from_f32(0)
            a.movsd_store(RBP, t + 16, 0)
            self.helper_ptrs("__anx_i128_conv", [t, t + 16], 4 if op == "fptosi" else 5)
            a.load(RAX, RBP, t, 8)
            a.load(RDX, RBP, t + 8, 8)
            return self.i128_put(ins, RAX, RDX)
        if op in ("select",):
            raise Unsupported("i128 select")
        raise Unsupported(f"{op} on i128")

    def op_icmp(self, ins, bb):
        a = self.a
        lhs, rhs = ins.operands
        self.compare(lhs, rhs, ins.op)
        a.setcc(CC[ICC[ins.op]])
        self.put_int(ins, clean=True)

    def compare(self, lhs, rhs, op):
        """flags of lhs ? rhs (an icmp's operands)"""
        a = self.a
        w = lhs.type.width if _is_int(lhs.type) else 64
        im = self.imm32(rhs)
        if w == 64:
            wl = self.where(lhs, "i")
            if wl is not None and wl[0] == "reg":
                L = wl[1]
            else:
                self.int_into(RAX, lhs)
                L = RAX
            wr = self.where(rhs, "i")                         # (after lhs: a cached rhs in rax is gone now)
            if wr is not None and wr[0] == "reg" and wr[1] == L and lhs is not rhs:
                wr = None
            if wr is not None and wr[0] == "imm":
                if wr[1] == 0:
                    a.alu("test", L, L)
                else:
                    a.alu_imm("cmp", L, wr[1])
            elif wr is not None and wr[0] == "reg":
                a.alu("cmp", L, wr[1])
            elif wr is not None and wr[0] == "mem":
                a.alu_m("cmp", L, RBP, wr[1])
            else:
                self.int_into(RCX, rhs)
                a.alu("cmp", L, RCX)
            return
        if w == 32:                                           # a 32-bit compare reads only the low halves: the
            wl = self.where(lhs, "i")                         # registers as they are (no copy, no sign extension)
            if wl is not None and wl[0] == "reg":
                L = wl[1]
            else:
                self.int_into(RAX, lhs)
                L = RAX
            wr = self.where(rhs, "i")
            if wr is not None and wr[0] == "reg" and wr[1] == L and lhs is not rhs:
                wr = None
            if wr is not None and wr[0] == "imm":
                if wr[1] == 0:
                    a._rr([0x85], L, L, w=False)              # test r32, r32
                else:
                    a._rr([0x81], 7, L, w=False)              # cmp r32, imm32
                    a.b.extend(struct.pack("<I", wr[1] & 0xFFFFFFFF))
            elif wr is not None and wr[0] == "reg":
                a._rr([0x39], wr[1], L, w=False)              # cmp r32, r32
            elif wr is not None and wr[0] == "mem":
                a._rm([0x3B], L, RBP, wr[1], w=False)         # cmp r32, [mem]
            else:
                self.int_into(RCX, rhs)
                a._rr([0x39], RCX, L, w=False)
            return
        if w == 8 and _BYTECMP:                               # a byte compare on the registers as they are (a
            wl = self.where(lhs, "i")                         # value's low byte: no zero extension first)
            if wl is not None and wl[0] == "reg":
                L = wl[1]
            else:
                self.int_into(RAX, lhs)
                L = RAX
            wr = self.where(rhs, "i")
            if wr is not None and wr[0] == "reg" and wr[1] == L and lhs is not rhs:
                wr = None

            def rr(op_, reg, rm):                             # op r/m8, r8 (a REX for sil / dil / r8b..)
                if (reg | rm) & 8 or 4 <= reg <= 7 or 4 <= rm <= 7:
                    a.b.append(0x40 | (4 if reg & 8 else 0) | (1 if rm & 8 else 0))
                a.b.extend([op_, 0xC0 | ((reg & 7) << 3) | (rm & 7)])
            if a.pending is not None:
                a.flush()
            if wr is not None and wr[0] == "imm":
                if wr[1] & 0xFF == 0:
                    rr(0x84, L, L)                            # test r8, r8
                else:
                    if L & 8 or 4 <= L <= 7:
                        a.b.append(0x40 | (1 if L & 8 else 0))
                    a.b.extend([0x80, 0xC0 | (7 << 3) | (L & 7), wr[1] & 0xFF])   # cmp r8, imm8
            else:
                if wr is not None and wr[0] == "reg":
                    R = wr[1]
                else:
                    self.int_into(RCX, rhs)
                    R = RCX
                rr(0x38, R, L)                                # cmp L8, R8
            return
        self.int_into(RAX, lhs)
        if op.startswith("s") and w < 64:
            self.sext(RAX, w)
        if im is not None and (w == 64 or not op.startswith("s") and im >= 0 or op.startswith("s")):
            if im == 0:
                a.alu("test", RAX, RAX)
            else:
                a.alu_imm("cmp", RAX, im)
            return
        self.int_into(RCX, rhs)
        if op.startswith("s") and w < 64:
            self.sext(RCX, w)
        a.alu("cmp", RAX, RCX)

    def op_fcmp(self, ins, bb):
        self.fcmp_value(ins)
        self.put_int(ins, clean=True)

    def fcmp_value(self, ins):
        a = self.a
        op = ins.op
        if op in ("false", "true"):
            a.mov_imm(RAX, 1 if op == "true" else 0)
            return
        neg = False
        if op[0] == "u" and op != "uno":                    # unordered-or-x = not (ordered-and-not-x)
            neg = True
            op = {"ueq": "one", "une": "oeq", "ult": "oge", "ule": "ogt", "ugt": "ole", "uge": "olt"}[op]
        x, y = ins.operands
        if op in ("olt", "ole"):
            x, y = y, x
            op = {"olt": "ogt", "ole": "oge"}[op]
        self.dbl_into(0, x)
        self.dbl_into(1, y)
        a.ucomisd(0, 1, single=_f32n(x.type))
        if op == "ogt":
            a.setcc(CC["a"])
        elif op == "oge":
            a.setcc(CC["ae"])
        elif op == "ord":
            a.setcc(CC["np"])
        elif op == "uno":
            a.setcc(CC["p"])
        elif op in ("oeq", "one"):
            a.setcc(CC["e" if op == "oeq" else "ne"], RAX)
            a.setcc(CC["np"], RCX)
            a.alu("and", RAX, RCX)
        else:
            raise Unsupported(f"fcmp {op}")
        if neg:
            a.mov_imm(RCX, 1)
            a.alu("xor", RAX, RCX)

    def fcmp_branch(self, cond, label, negate):
        """ucomisd and conditional jumps: to label when cond is false (true with negate)"""
        a = self.a
        op = cond.op
        jump_when_true = negate
        if op[0] == "u" and op != "uno":                    # unordered-or-x = not (ordered-and-not-x)
            jump_when_true = not jump_when_true
            op = {"ueq": "one", "une": "oeq", "ult": "oge", "ule": "ogt", "ugt": "ole", "uge": "olt"}[op]
        x, y = cond.operands
        if op in ("olt", "ole"):
            x, y = y, x
            op = {"olt": "ogt", "ole": "oge"}[op]
        wx = self.where(x, "x")
        rx = wx[1] if wx is not None and wx[0] == "reg" else None
        if rx is None:
            self.dbl_into(0, x)
            rx = 0
        wy = self.where(y, "x")
        sg = _f32n(x.type)
        if wy is not None and wy[0] == "reg":
            a.ucomisd(rx, wy[1], single=sg)
        else:
            self.dbl_into(1, y)
            a.ucomisd(rx, 1, single=sg)
        # now: op is ogt / oge / oeq / one / ord / uno; jump to label when (op holds) == jump_when_true
        if op == "ogt":
            a.jcc(CC["a"] if jump_when_true else CC["be"], label)
        elif op == "oge":
            a.jcc(CC["ae"] if jump_when_true else CC["b"], label)
        elif op == "ord":
            a.jcc(CC["np"] if jump_when_true else CC["p"], label)
        elif op == "uno":
            a.jcc(CC["p"] if jump_when_true else CC["np"], label)
        elif op in ("oeq", "one"):
            eq = op == "oeq"
            if eq != jump_when_true:                          # jump when not (ordered and equal / not equal)
                a.jcc(CC["p"], label)
                a.jcc(CC["ne"] if eq else CC["e"], label)
            else:                                             # jump when ordered and (not) equal
                skip = self.newlab()
                a.jcc(CC["p"], skip)
                a.jcc(CC["e"] if eq else CC["ne"], label)
                a.label(skip)
        else:
            raise Unsupported(f"fcmp {op}")

    def op_select(self, ins, bb):
        a = self.a
        cond, x, y = ins.operands
        if id(x) in self.k or id(y) in self.k:
            # a value computed here (a load through a pointer, an address) may use rax, rcx and rdx itself: the
            # condition first, then each value on its own path, so nothing is overwritten
            if _scalar_int(ins.type) or _is_fp(ins.type):
                l1, l2 = self.newlab(), self.newlab()
                self.int_into(RAX, cond)
                a.alu("test", RAX, RAX)
                a.jcc(CC["e"], l1)
                if _scalar_int(ins.type):
                    self.int_into(RAX, x)
                else:
                    self.dbl_into(0, x)
                self.last = None
                a.jmp(l2)
                a.label(l1)
                if _scalar_int(ins.type):
                    self.int_into(RAX, y)
                else:
                    self.dbl_into(0, y)
                a.label(l2)
                self.last = None
                return self.put_int(ins, clean=True) if _scalar_int(ins.type) else self.put_dbl(ins)
        if _scalar_int(ins.type) and id(cond) in self.selfuse:
            D = self.dest(ins, "i")
            locs = [self.where(v, "i", peek=True) for v in cond.operands]
            if D in (RAX, RCX, RDX) or any(w is not None and w[0] == "reg" and w[1] == D for w in locs):
                D = None
            if D is not None:
                self.int_into(RDX, x)
                self.int_into(D, y)
                self.compare(cond.operands[0], cond.operands[1], cond.op)
                a.cmov(CC[ICC[cond.op]], D, RDX)
                return self.put_int(ins, r=D)
            self.compare(cond.operands[0], cond.operands[1], cond.op)
            a.setcc(CC[ICC[cond.op]], RDX)                  # (the condition kept, then the values loaded)
            self.int_into(RCX, y)
            self.int_into(RAX, x)
            a.alu("test", RDX, RDX)
            a.cmov(CC["e"], RAX, RCX)
            return self.put_int(ins, clean=True)
        if _scalar_int(ins.type):
            self.int_into(RDX, cond)                      # (first: a compare made here may use rax / rcx)
            self.int_into(RCX, y)
            self.int_into(RAX, x)
            a.alu("test", RDX, RDX)
            a.cmov(CC["e"], RAX, RCX)
            return self.put_int(ins, clean=True)
        if _is_dbl(ins.type) and getattr(cond, "opname", None) == "fcmp" and cond.op in ("olt", "ogt") and \
                {id(cond.operands[0]), id(cond.operands[1])} == {id(x), id(y)} and x is not y:
            # c ? x : y of the two compared doubles: a min or a max, exactly (minsd gives its second operand when
            # the two are not ordered, as the select does)
            lo = (cond.op == "olt") == (cond.operands[0] is x)    # (x < y ? x : y) or (y > x ? x : y): the min
            self.dbl_into(1, y)
            self.dbl_into(0, x)
            a.sse("min" if lo else "max", 0, 1)
            self.last = None
            return self.put_dbl(ins)
        if _is_dbl(ins.type):                         # no branch (the condition is often unpredictable): the
            self.int_into(RDX, cond)                      # two doubles' bits chosen by cmov (the condition
            self.dbl_into(0, y)                           # first: an fcmp made here uses rax / rcx itself)
            self.dbl_into(1, x)
            a._rr([0x0F, 0x7E], 0, RCX, w=True, pre=(0x66,))   # movq rcx, xmm0 (y)
            a._rr([0x0F, 0x7E], 1, RAX, w=True, pre=(0x66,))   # movq rax, xmm1 (x)
            a.alu("test", RDX, RDX)
            a.cmov(CC["e"], RAX, RCX)
            a._rr([0x0F, 0x6E], 0, RAX, w=True, pre=(0x66,))   # movq xmm0, rax
            self.last = None
            return self.put_dbl(ins)
        if _is_fp(ins.type):
            l1 = self.newlab()
            self.int_into(RDX, cond)
            self.dbl_into(0, y)
            self.dbl_into(1, x)
            a.alu("test", RDX, RDX)
            a.jcc(CC["e"], l1)
            a.movapd(0, 1)
            a.label(l1)
            return self.put_dbl(ins)
        n = _slot(ins.type)
        d = self.slot(ins)
        l1, l2 = self.newlab(), self.newlab()
        self.int_into(RAX, cond)
        a.alu("test", RAX, RAX)
        a.jcc(CC["e"], l1)
        self.copy_value_to(x, RBP, d, n if not (_scalar_int(ins.type) or _is_fp(ins.type)) else 8, ssa=True)
        a.jmp(l2)
        a.label(l1)
        self.copy_value_to(y, RBP, d, n if not (_scalar_int(ins.type) or _is_fp(ins.type)) else 8, ssa=True)
        a.label(l2)

    def newlab(self):
        self._n = getattr(self, "_n", 0) + 1
        return f"{self.lab}@L{self._n}"

    def op_alloca(self, ins, bb):
        if id(ins) in self.preg or id(ins) in self.xreg:
            return
        if ins.operands:                                      # rsp moves down (the outgoing area stays at rsp)
            a = self.a
            self.int_into(RAX, ins.operands[0])
            n = size_align(ins.allocated_type)[0]
            if n != 1:
                a.mov_imm(RCX, n)
                a.raw_rr([0x0F, 0xAF], RAX, RCX)              # imul rax, rcx
            a.mov_imm(RCX, 15)
            a.alu("add", RAX, RCX)
            a.mov_imm(RCX, -16)
            a.alu("and", RAX, RCX)
            a.alu("sub", RSP, RAX)
            a.lea(RAX, RSP, self.bottom)
            self.a.store(RBP, self.slot(ins), RAX)
            return
        if os.environ.get("APSI_X64_ALLOCA_SLOT") == "1":     # (its address is made again where it is used:
            self.a.lea(RAX, RBP, self.slots[("mem", id(ins))])  # known_addr; nothing reads this slot)
            self.a.store(RBP, self.slot(ins), RAX)

    def ptr_base(self, p, scalar=False, rax_ok=False):
        """(base, displacement) of the memory p points to; base is a register, or (base, index, scale) for an
        address-folded getelementptr (only for scalar loads and stores: scalar=True)"""
        ka = self.known_addr(p)
        if ka is not None:
            return RBP, ka
        if id(p) in getattr(self, "agep", {}):
            ptr, var, scale, disp = self.agep[id(p)][:4]
            b = self.reg_of(ptr, RDX)
            if var is None:
                return b, disp
            i = self.reg_of(var, RCX)
            if not scalar:
                self.a.lea(RDX, (b, i, scale), disp)
                return RDX, 0
            return (b, i, scale), disp
        w = self.where(p, "i") if (hasattr(p, "opname") or _tn(p) == "Argument") else None
        if w is not None and w[0] == "reg" and (w[1] not in (RAX, RCX) or (rax_ok and w[1] == RAX)):
            return w[1], 0                                    # (rax / rcx: the value's scratch registers; a scalar
                                                              # load reads rax before it writes its result)
        self.int_into(RDX, p)
        return RDX, 0

    def reg_of(self, v, scratch):
        """the register holding v, or v loaded into scratch"""
        w = self.where(v, "i") if (hasattr(v, "opname") or _tn(v) == "Argument") else None
        if w is not None and w[0] == "reg":
            return w[1]
        self.int_into(scratch, v)
        return scratch

    def op_load(self, ins, bb):
        a = self.a
        if id(ins) in self.lazy:
            return
        r = self.preg.get(id(ins.operands[0]))
        if r is not None:                                     # a variable in a register
            self.hold(ins, r, "i")
            return
        x = self.xreg.get(id(ins.operands[0]))
        if x is not None:
            self.hold(ins, x, "x")
            return
        t = ins.type
        sc = _scalar_int(t) or _is_fp(t)
        rp = self.rip_addr(ins.operands[0]) if sc else None
        if rp is not None and ((_scalar_int(t) and size_align(t)[0] in (1, 2, 4, 8)) or _is_dbl(t)):
            s = size_align(t)[0]
            if _is_dbl(t):
                d = self.dest(ins, "x")
                a.rip_rm([0x0F, 0x10], d, rp[0], rp[1], w=False, pre=(0xF2,))     # movsd d, [rip + x]
                return self.put_dbl(ins, d)
            d = self.dest(ins, "i")
            ops = {8: [0x8B], 4: [0x8B], 2: [0x0F, 0xB7], 1: [0x0F, 0xB6]}[s]
            a.rip_rm(ops, d, rp[0], rp[1], w=s == 8)
            if _is_int(t) and 1 < t.width < 8 * s:
                self.mask(d, t.width)
            return self.put_int(ins, r=d, clean=True)
        base, disp = self.ptr_base(ins.operands[0], scalar=sc, rax_ok=sc)
        s, _ = size_align(t)
        if _scalar_int(t):
            d = self.dest(ins, "i")
            a.load(d, base, disp, s)
            if _is_int(t) and 1 < t.width < 8 * s:
                self.mask(d, t.width)
            self.put_int(ins, r=d, clean=True)
        elif _is_dbl(t):
            d = self.dest(ins, "x")
            a.movsd_load(d, base, disp)
            self.put_dbl(ins, d)
        elif _is_flt(t):
            d = self.dest(ins, "x")
            self.fmem_load(d, base, disp, t)
            self.put_dbl(ins, d)
        else:
            self.copy_mem(base, disp, RBP, self.slot(ins), s)

    op_load_atomic = op_load

    def op_store(self, ins, bb, atomic=False):
        a = self.a
        if id(ins) in self.copy16:                            # 16 bytes through xmm0 (plan_copy16)
            p, q = self.copy16[id(ins)]
            rp = self.rip_addr(p)
            if rp is not None:
                a.rip_rm([0x0F, 0x10], 0, rp[0], rp[1], w=False)   # movups xmm0, [rip + x]
            else:
                b, d = self.ptr_base(p)
                a.raw_rm([0x0F, 0x10], 0, b, d, w=False)
            rq = self.rip_addr(q)
            if rq is not None:
                a.rip_rm([0x0F, 0x11], 0, rq[0], rq[1], w=False)
            else:
                b, d = self.ptr_base(q)
                a.raw_rm([0x0F, 0x11], 0, b, d, w=False)
            self.last = None
            return
        val, ptr = ins.operands
        t = val.type
        s, _ = size_align(t)
        rp = self.rip_addr(ptr) if not atomic and id(ptr) not in self.preg and id(ptr) not in self.xreg else None
        if rp is not None and ((_scalar_int(t) and s in (1, 2, 4, 8)) or _is_dbl(t)):
            if _is_dbl(t):
                w = self.where(val, "x") if (hasattr(val, "opname") or _tn(val) == "Argument") else None
                src = w[1] if w is not None and w[0] == "reg" else None
                if src is None:
                    self.dbl_into(1, val)
                    src = 1
                a.rip_rm([0x0F, 0x11], src, rp[0], rp[1], w=False, pre=(0xF2,))   # movsd [rip + x], src
                return
            w = self.where(val, "i") if (hasattr(val, "opname") or _tn(val) == "Argument") else None
            r = w[1] if w is not None and w[0] == "reg" else None
            if r is None or (s == 1 and r in (4, 5, 6, 7)):  # (sil / dil as bytes need a REX: cl instead)
                self.int_into(RCX, val)
                r = RCX
            ops = [0x88] if s == 1 else [0x89]
            a.rip_rm(ops, r, rp[0], rp[1], w=s == 8, pre=(0x66,) if s == 2 else ())
            return
        r = self.preg.get(id(ptr))
        if r is not None:
            self.int_into(r, val)
            return
        x = self.xreg.get(id(ptr))
        if x is not None:
            self.dbl_into(x, val)
            return
        if id(ptr) in self.agep and (_scalar_int(t) or _is_fp(t)) and not atomic:
            # the value first (it may use rcx / rdx), then the address
            if _is_fp(t):
                w = self.where(val, "x") if (hasattr(val, "opname") or _tn(val) == "Argument") else None
                src = w[1] if w is not None and w[0] == "reg" and w[1] not in (0, 1) else None
                if src is None:
                    self.dbl_into(1, val)
                    src = 1
                base, disp = self.ptr_base(ptr, scalar=True)
                if _is_flt(t):
                    self.fmem_store(base, disp, src, t)       # (narrowed in xmm0: src keeps its value)
                else:
                    a.movsd_store(base, disp, src)            # (straight from the value's register)
            else:
                c = self.const_of(val)
                if isinstance(c, int) and s in (1, 2, 4, 8):
                    cv = c & ((1 << (8 * s)) - 1)
                    cv = cv - (1 << (8 * s)) if cv >> (8 * s - 1) else cv
                    if s < 8 or -(1 << 31) <= cv < (1 << 31):
                        base, disp = self.ptr_base(ptr, scalar=True)
                        a.store_imm(base, disp, cv, s)           # (no register: the constant in the instruction)
                        return
                w = self.where(val, "i") if _STORE_REG and (hasattr(val, "opname") or _tn(val) == "Argument") \
                    else None
                r = w[1] if w is not None and w[0] == "reg" and w[1] not in (RAX, RCX, RDX) and \
                    not (s == 1 and w[1] in (4, 5, 6, 7)) else None
                if r is None:                                 # (straight from the value's own register)
                    self.int_into(RAX, val)
                    r = RAX
                base, disp = self.ptr_base(ptr, scalar=True)
                a.store(base, disp, r, s)
            return
        base, disp = self.ptr_base(ptr, rax_ok=not atomic and (_scalar_int(t) or _is_fp(t)) and not _is_i128(t))
        if atomic:                                            # (a scalar is stored from its register or rcx / an
                                                              # xmm: a pointer in rax stays where it is)
            if not (_scalar_int(t) and s == 8):
                raise Unsupported("atomic store size")
            self.int_into(RCX, val)
            a.raw_rm([0x87], RCX, base, disp)               # xchg [mem], rcx: a sequentially consistent store
            return
        self.copy_value_to(val, base, disp, s)

    def op_store_atomic(self, ins, bb):
        t = ins.operands[0].type
        if _scalar_int(t) and size_align(t)[0] != 8:          # xchg of the value's own size
            s = size_align(t)[0]
            self.int_into(RCX, ins.operands[0])
            self.int_into(RDX, ins.operands[1])
            self._xchg(RCX, RDX, s)
            return
        self.op_store(ins, bb, atomic=True)

    def _xchg(self, r, base, s):
        """xchg [base], r (size s; always locked)"""
        pre = (0x66,) if s == 2 else ()
        self.a.raw_rm([0x86] if s == 1 else [0x87], r, base, 0, w=(s == 8), pre=pre)

    def op_atomicrmw(self, ins, bb):
        """old = *p; *p = old op v (lock xadd / xchg; a cmpxchg loop for and, or, xor, nand, max ...)"""
        a = self.a
        op = getattr(ins, "operation", None) or getattr(ins, "op", None)
        t = ins.type
        if not _scalar_int(t):
            raise Unsupported("atomicrmw of this type")
        s = size_align(t)[0]
        w = s == 8
        pre = (0x66,) if s == 2 else ()
        self.int_into(RDX, ins.operands[0])                   # the address
        self.int_into(RCX, ins.operands[1])
        if op in ("add", "sub"):
            if op == "sub":
                a.raw_rr([0xF7], 3, RCX, w=True)             # neg rcx
            a.e(0xF0)                                         # lock xadd [rdx], rcx
            a.raw_rm([0x0F, 0xC0] if s == 1 else [0x0F, 0xC1], RCX, RDX, 0, w=w, pre=pre)
            a.mov_rr(RAX, RCX)
        elif op == "xchg":
            self._xchg(RCX, RDX, s)
            a.mov_rr(RAX, RCX)
        elif op in ("and", "or", "xor"):
            tmp = self.slot(ins)                              # (v kept here: only rax rcx rdx are free)
            a.store(RBP, tmp, RCX)
            a.load(RAX, RDX, 0, s)                            # rax = old
            loop = self.lab + f"rmw{id(ins)}"
            a.label(loop)
            a.mov_rr(RCX, RAX)
            a.alu_m(op, RCX, RBP, tmp)                        # rcx = old op v
            a.e(0xF0)                                         # lock cmpxchg [rdx], rcx
            a.raw_rm([0x0F, 0xB0] if s == 1 else [0x0F, 0xB1], RCX, RDX, 0, w=w, pre=pre)
            a.e(0x75)                                         # jne loop (rax: the value seen)
            a.b.append((a.labels[loop] - (len(a.b) + 1)) & 0xFF)
        else:
            raise Unsupported(f"atomicrmw {op}")
        if s < 8:
            self.mask(RAX, 8 * s)
        self.put_int(ins)

    def op_fence(self, ins, bb):
        self.a.e(0x0F, 0xAE, 0xF0)                            # mfence

    def op_cmpxchg(self, ins, bb):
        """{old, ok}: lock cmpxchg; ok when the memory held the expected value"""
        a = self.a
        t = ins.operands[1].type
        if not _scalar_int(t):
            raise Unsupported("cmpxchg of this type")
        s = size_align(t)[0]
        pre = (0x66,) if s == 2 else ()
        self.int_into(RDX, ins.operands[0])
        self.int_into(RCX, ins.operands[2])
        self.int_into(RAX, ins.operands[1])
        a.e(0xF0)
        a.raw_rm([0x0F, 0xB0] if s == 1 else [0x0F, 0xB1], RCX, RDX, 0, w=(s == 8), pre=pre)
        a.raw_rr([0x0F, 0x94], 0, RCX, w=False)               # sete cl
        d = self.slot(ins)
        a.store(RBP, d, RAX, s)
        a.store(RBP, d + s, RCX, 1)

    def op_getelementptr(self, ins, bb):
        a = self.a
        t = ins.source_etype if hasattr(ins, "source_etype") else ins.pointer.type.pointee
        idxs = list(ins.indices)
        if len(idxs) == 1:                                    # p + i * size (one index): one lea into the result's
            step = size_align(t)[0]                           # own register, the operands where they are
            idx = idxs[0]
            wp = self.where(ins.pointer, "i") if (hasattr(ins.pointer, "opname") or
                                                  _tn(ins.pointer) == "Argument") else None
            if wp is not None and wp[0] == "reg":
                d = self.dest(ins, "i")
                c = self.const_of(idx)
                if c is not None:
                    w_ = idx.type.width
                    c = c - (1 << w_) if c >> (w_ - 1) & 1 else c
                    off = c * step
                    if -(1 << 31) <= off < (1 << 31):
                        a.lea(d, wp[1], off)
                        return self.put_int(ins, r=d)
                elif step in (1, 2, 4, 8) and _is_int(idx.type) and idx.type.width == 64:
                    wi = self.where(idx, "i")
                    if wi is not None and wi[0] == "reg" and wi[1] != 4:   # (rsp is no index)
                        a.lea(d, (wp[1], wi[1], step), 0)
                        return self.put_int(ins, r=d)
        self.int_into(RAX, ins.pointer)
        cur = None
        for k, idx in enumerate(ins.indices):
            if k == 0:
                step = size_align(t)[0]
                cur = t
            else:
                if _tn(cur) in ("LiteralStructType", "IdentifiedStructType"):
                    if _tn(idx) != "Constant":
                        raise Unsupported("variable struct index")
                    off, cur = field_offset(cur, int(idx.constant))
                    if off:
                        a.mov_imm(RCX, off)
                        a.alu("add", RAX, RCX)
                    continue
                if _tn(cur) != "ArrayType":
                    raise Unsupported(f"gep into {cur}")
                cur = cur.element
                step = size_align(cur)[0]
            if _tn(idx) == "Constant":
                off = int(idx.constant) * step
                if off and -(1 << 31) <= off < (1 << 31):
                    a.alu_imm("add", RAX, off)
                elif off:
                    a.mov_imm(RCX, off)
                    a.alu("add", RAX, RCX)
            else:
                self.int_into(RCX, idx)
                self.sext(RCX, idx.type.width)
                if step in (1, 2, 4, 8):
                    a.lea(RAX, (RAX, RCX, step), 0)            # rax + rcx * step
                    continue
                if step > 0 and step & (step - 1) == 0:
                    a.shift_imm("shl", RCX, step.bit_length() - 1)
                else:
                    a.mov_imm(RDX, step)
                    a.imul(RCX, RDX)
                a.alu("add", RAX, RCX)
        self.put_int(ins)

    def _path(self, t, indices):
        off = 0
        for i in indices:
            o, t = field_offset(t, int(i))
            off += o
        return off, t

    def op_extractvalue(self, ins, bb):
        if id(ins) in self.early or id(ins) in self.preset:
            return                                            # (written at its overflow check / by its call)
        agg = ins.aggregate
        if _tn(agg) == "Constant":
            raise Unsupported("extractvalue of a constant")
        off, t = self._path(agg.type, ins.indices)
        s, _ = size_align(t)
        rp = self.rip_addr(agg.operands[0]) if id(agg) in self.lazy else None
        if rp is not None and _scalar_int(t) and s in (1, 2, 4, 8):   # a field of static data: [rip + x + off]
            d = self.dest(ins, "i")
            self.a.rip_rm({8: [0x8B], 4: [0x8B], 2: [0x0F, 0xB7], 1: [0x0F, 0xB6]}[s], d, rp[0], rp[1] + off,
                          w=s == 8)
            if _is_int(t) and 1 < t.width < 8 * s:
                self.mask(d, t.width)
            return self.put_int(ins, r=d, clean=True)
        if id(agg) in self.lazy:                              # a field read straight from where it was loaded
            base, disp = self.ptr_base(agg.operands[0])
            disp += off
        else:
            base, disp = RBP, self.slot(agg) + off
        if _scalar_int(t):
            d = self.dest(ins, "i")                           # (in the result's own register)
            self.a.load(d, base, disp, s)
            if _is_int(t) and 1 < t.width < 8 * s:              # (an i1 in memory is always 0 or 1)
                self.mask(d, t.width)
            return self.put_int(ins, r=d, clean=True)
        if _is_fp(t):
            self.fmem_load(0, base, disp, t)
            return self.put_dbl(ins)
        self.copy_mem(base, disp, RBP, self.slot(ins), s)

    def op_insertvalue(self, ins, bb):
        d = self.slot(ins)
        n = size_align(ins.type)[0]
        agg = ins.aggregate
        if _tn(agg) == "Constant":
            if not (agg.constant is None or _tn(agg.constant) == "_Undefined"
                    or str(agg.constant) in ("undef", "poison", "zeroinitializer")):
                self.copy_value_to(agg, RBP, d, n)
        else:
            self.copy_mem(RBP, self.slot(agg), RBP, d, n)
        off, t = self._path(ins.type, ins.indices)
        self.copy_value_to(ins.value, RBP, d + off, size_align(t)[0])

    # phi: values are copied on the edges
    def op_phi(self, ins, bb):
        pass

    def edge(self, src_bb, dst_bb):
        phis = [i for i in dst_bb.instructions if i.opname == "phi"]
        if not phis:
            return self.put_phi_done(src_bb, dst_bb)
        moves = []
        for p in phis:
            v = next((val for val, blk in p.incomings if blk is src_bb), None)
            if v is None:
                raise Unsupported("phi without this edge")
            if v is not p:
                moves.append((p, v))
        if not moves:
            return self.put_phi_done(src_bb, dst_bb)
        self.last = None

        def loc(x):
            if id(x) in self.inreg:
                r, kind = self.inreg[id(x)]
                return (kind, r)
            return ("m", id(x))
        src_loc = {id(p): loc(v) for p, v in moves if hasattr(v, "opname") or _tn(v) == "Argument"}
        pending = list(moves)
        # sequential order for the parallel copy: a move whose destination no other pending move still reads goes
        # first; a cycle is broken by moving one value into its temporary slot
        diverted = {}
        while pending:
            progress = False
            for k, (p, v) in enumerate(pending):
                d = loc(p)
                if any(src_loc.get(id(q)) == d for q, _ in pending if q is not p):
                    continue
                self.put_phi(p, diverted.get(id(p), v))
                pending.pop(k)
                progress = True
                break
            if progress:
                continue
            p, _ = pending[0]                                  # a cycle: what reads p's place reads a copy
            d = loc(p)
            for q, w in pending:
                if q is not p and src_loc.get(id(q)) == d and id(q) not in diverted:
                    self.copy_value_to(w, RBP, self.phitmp[id(q)], _slot(q.type) if not (
                        _scalar_int(q.type) or _is_fp(q.type)) else 8, ssa=True)
                    diverted[id(q)] = ("tmp", q)
                    src_loc[id(q)] = ("m", ("tmp", id(q)))
        return self.put_phi_done(src_bb, dst_bb)

    def put_phi_done(self, src_bb, dst_bb):
        plan = self.vec.get((id(src_bb), id(dst_bb)))
        if plan is not None:                                  # a map loop: two elements at a time first
            self.emit_vector(plan)

    def put_phi(self, p, v):
        if isinstance(v, tuple) and v[0] == "tmp":             # from its temporary slot
            off = self.phitmp[id(v[1])]
            if id(p) in self.inreg:
                r, kind = self.inreg[id(p)]
                if kind == "i":
                    self.a.load(r, RBP, off)
                else:
                    self.a.movsd_load(r, RBP, off)
            else:
                self.copy_mem(RBP, off, RBP, self.slot(p), _slot(p.type))
            return
        if id(p) in self.inreg:
            r, kind = self.inreg[id(p)]
            if kind == "i":
                self.int_into(r, v)
            else:
                self.dbl_into(r, v)
            return
        self.copy_value_to(v, RBP, self.slot(p), _slot(p.type) if not (_scalar_int(p.type) or _is_fp(p.type))
                           else 8, ssa=True)

    # ------------------------------------------------------------------------------- SIMD for map loops
    def plan_vector(self):
        """Counting loops that set each element of a list of floats from elements at the same index (plus fixed
        offsets) of others, `for j in range(a, b): d[j] = f(s1[j - 1], s2[j], c ...)` with + - * / and sqrt: two
        elements at a time in SSE2 registers (addpd, mulpd ...), exactly the same operations per element, so the
        results are the same bits; a check at run time keeps the plain loop when the store could overlap a
        load at another element."""
        self.vec = {}
        if os.environ.get("APSI_X64_VEC") == "0" or getattr(self, "c_code", False):
            return                                    # (made for Apsi's loops; C's loops break its assumptions)
        preds = {}
        for bb in self.fn.blocks:
            t = bb.instructions[-1] if bb.instructions else None
            for o in (t.operands if t is not None and t.opname == "br" else []):
                if _tn(o) == "Block":
                    preds.setdefault(id(o), []).append(bb)
        for h in self.fn.blocks:
            try:
                plan = self._vec_loop(h, preds)
            except Unsupported:
                plan = None
            if plan is not None:
                self.vec[(id(plan["pre_br"].parent), id(plan["h"]))] = plan

    def _vec_loop(self, h, preds):
        ins = h.instructions
        if len(ins) != 3 or ins[0].opname != "phi" or ins[1].opname != "icmp" or ins[2].opname != "br":
            return None
        j, cmp, br = ins
        if cmp.op != "slt" or cmp.operands[0] is not j or len(br.operands) != 3 or br.operands[0] is not cmp:
            return None
        body, exitb = br.operands[1], br.operands[2]
        ps = preds.get(id(h), [])
        if len(ps) != 2 or body not in ps or len(preds.get(id(body), [])) != 1:
            return None
        pre = ps[0] if ps[1] is body else ps[1]
        pt = pre.instructions[-1]
        if pt.opname != "br":
            return None
        bt = body.instructions[-1]
        if bt.opname != "br" or bt.operands != [h]:
            return None
        inc = [v for v, blk in j.incomings if blk is body]
        if len(inc) != 1 or getattr(inc[0], "opname", None) != "add" or inc[0].operands[0] is not j or \
                self.const_of(inc[0].operands[1]) != 1:
            return None
        if id(j) not in self.inreg or self.inreg[id(j)][1] != "i":
            return None
        limit = cmp.operands[1]
        inside = {id(i) for i in body.instructions} | {id(i) for i in ins}
        stores, nodes = [], {}
        for i in body.instructions[:-1]:
            op = i.opname
            if i is inc[0] or id(i) in self.agep or id(i) in self.addfold:
                continue
            if op == "store":
                v, p = i.operands
                if id(p) not in self.agep or not _is_dbl(v.type):
                    return None
                stores.append(i)
                continue
            if op == "load":
                p = i.operands[0]
                if id(p) not in self.agep or not _is_dbl(i.type):
                    return None
                continue
            if op in ("fadd", "fsub", "fmul", "fdiv") and _is_dbl(i.type):
                continue
            if op == "call" and getattr(i.callee, "name", "") == "llvm.sqrt.f64":
                continue
            return None
        if not stores or len(stores) > 1:
            return None
        bases = []
        mem = {}                                        # load / store -> (base, byte offset from base + 8*j)
        for i in body.instructions:
            if i.opname in ("load", "store"):
                p = i.operands[0] if i.opname == "load" else i.operands[1]
                base, var, scale, disp, _ = self.agep[id(p)]
                if var is inc[0]:
                    var, disp = j, (disp + 8 if scale == 8 else None)
                if var is not j or scale != 8 or id(base) in inside or disp is None:
                    return None
                mem[id(i)] = (base, disp)
                if base not in bases:
                    bases.append(base)
        # every other value the body reads comes from outside the loop (loop-invariant)
        for i in body.instructions[:-1]:
            for v in i.operands:
                if hasattr(v, "opname") and id(v) not in inside and not _is_dbl(v.type) and \
                        not any(v is b for b in bases) and v is not j:
                    if i.opname in ("load", "store"):
                        continue
                    return None
        if hasattr(limit, "opname") and id(limit) in inside:
            return None
        # registers free where the loop starts (not holding a value alive there)
        at = self.iv_pos.get(id(pt))
        busy_i = {r for k, (r, kind) in self.inreg.items() if kind == "i" and self.iv_lo[k] <= at <= self.iv_hi[k]}
        busy_i |= set(self.preg.values())
        iscratch = [RCX, RDX] + [r for r in (RSI, RDI, 8, 9, 10, 11, RBX, 12, 13, 14, 15) if r not in busy_i]
        need_scratch = sum(1 for b in bases if not (id(b) in self.inreg and self.inreg[id(b)][1] == "i"))
        if need_scratch > len(iscratch):
            return None
        busy = {r for k, (r, kind) in self.inreg.items() if kind == "x" and self.iv_lo[k] <= at <= self.iv_hi[k]}
        busy |= set(self.xreg.values())
        xfree = [x for x in range(6 if self.win else 8) if x not in busy]   # (caller-saved ones only)

        def depth(v):
            if getattr(v, "opname", None) in ("fadd", "fsub", "fmul", "fdiv"):
                return max(depth(v.operands[0]), depth(v.operands[1]) + 1)
            if _is_vsqrt(v):
                return depth(v.operands[0])
            return 1
        if depth(stores[0].operands[0]) > len(xfree):
            return None
        loads = [i for i in body.instructions if i.opname == "load"]
        leaves = []                                     # constants and values from outside the loop

        def walk(v):
            op = getattr(v, "opname", None)
            if op in ("fadd", "fsub", "fmul", "fdiv"):
                walk(v.operands[0])
                walk(v.operands[1])
            elif _is_vsqrt(v):
                walk(v.operands[0])
            elif not (op == "load" and id(v) in mem) and not any(v is x for x, _ in leaves):
                leaves.append((v, self.alloc(8)))
        walk(stores[0].operands[0])
        return {"leaves": leaves, "pre_br": pt, "h": h, "j": j, "limit": limit, "store": stores[0], "bases": bases,
                "loads": loads, "xfree": xfree, "limslot": self.alloc(8), "mem": mem, "iscratch": iscratch}

    def emit_vector(self, plan):
        """the two-at-a-time loop, before the plain one; leaves j at the first element it did not do"""
        a = self.a
        rj = self.inreg[id(plan["j"])][0]
        store = plan["store"]
        done, again = self.newlab(), self.newlab()
        self.last = None
        breg = {}
        scratch = list(plan["iscratch"])
        for b in plan["bases"]:                               # base pointers: their register, or rcx / rdx
            w = self.where(b, "i") if (hasattr(b, "opname") or _tn(b) == "Argument") else None
            if w is not None and w[0] == "reg":
                breg[id(b)] = w[1]
            else:
                r = scratch.pop(0)
                self.int_into(r, b)
                breg[id(b)] = r
        # limit - 1 (j < limit - 1: two elements left), in its slot
        self.int_into(RAX, plan["limit"])
        a.alu_imm("sub", RAX, 1)
        a.jcc(CC["o"], done)
        a.store(RBP, plan["limslot"], RAX)
        # a load one element after the store's element (lane 0 would feed lane 1): the plain loop
        mem = plan["mem"]
        sb, sd = mem[id(store)]
        for ld in plan["loads"]:
            lb, ldd = mem[id(ld)]
            if sd - ldd - 8 == 0 and lb is sb:
                return a.label(done)                          # statically the same stream: never
            a.mov_rr(RAX, breg[id(lb)])
            a.alu("sub", RAX, breg[id(sb)])
            a.alu_imm("cmp", RAX, sd - ldd - 8)
            a.jcc(CC["e"], done)
        free = list(plan["xfree"])
        if self.avx:
            self.emit_vector4(plan, breg, free, scratch)
        a.label(again)
        a.alu_m("cmp", rj, RBP, plan["limslot"])
        a.jcc(CC["ge"], done)

        def ev(v, regs):
            """v into regs[0] (two lanes); regs[1:] free for subexpressions"""
            x = regs[0]
            if getattr(v, "opname", None) == "load" and id(v) in mem:
                b, disp = mem[id(v)]
                a.movupd_load(x, (breg[id(b)], rj, 8), disp)
                return
            if getattr(v, "opname", None) in ("fadd", "fsub", "fmul", "fdiv"):
                if len(regs) < 2:
                    raise Unsupported("vector registers")
                ev(v.operands[0], regs)
                ev(v.operands[1], regs[1:])
                a.packed(v.opname[1:], x, regs[1])
                return
            if _is_vsqrt(v):
                ev(v.operands[0], regs)
                a.packed("sqrt", x, x)
                return
            self.dbl_into(x, v)                               # a constant or a value from outside: both lanes
            a.packed("unpcklo", x, x)
        ev(store.operands[0], free)
        a.movupd_store((breg[id(sb)], rj, 8), sd, free[0])
        a.alu_imm("add", rj, 2)
        a.jmp(again)
        a.label(done)
        self.last = None

    def emit_vector4(self, plan, breg, free, iscratch):
        """four elements at a time in ymm registers (AVX), before the two-at-a-time loop: the same operations per
        element. Loads one to three elements after the store's element would see old values: the overlap check
        sends those to the narrower loops."""
        a = self.a
        rj = self.inreg[id(plan["j"])][0]
        store, mem = plan["store"], plan["mem"]
        done, again = self.newlab(), self.newlab()
        sb, sd = mem[id(store)]
        for ld in plan["loads"]:
            lb, ldd = mem[id(ld)]
            if lb is sb:
                if ldd - sd in (-24, -16, -8):
                    return a.label(done)
                continue
            # (lb + ldd) - (sb + sd) in {-24, -16, -8}: unsigned (diff + 24) < 24
            a.mov_rr(RAX, breg[id(lb)])
            a.alu("sub", RAX, breg[id(sb)])
            a.alu_imm("add", RAX, ldd - sd + 24)
            a.alu_imm("cmp", RAX, 24)
            a.jcc(CC["b"], done)
        leaves = plan["leaves"]
        free = list(free)

        def depth(v):
            op = getattr(v, "opname", None)
            if op in ("fadd", "fsub", "fmul", "fdiv"):
                return max(depth(v.operands[0]), depth(v.operands[1]) + 1)
            if _is_vsqrt(v):
                return depth(v.operands[0])
            return 1
        pin = {}
        if len(free) - len(leaves) >= depth(store.operands[0]):
            for v, off in leaves:                             # constants and invariants: a register each
                y = free.pop()
                self.dbl_into(0, v)
                a.movsd_store(RBP, off, 0)
                pin[id(v)] = y
        else:
            for v, off in leaves:                             # ... or a slot each
                self.dbl_into(0, v)
                a.movsd_store(RBP, off, 0)
        leaf = {id(v): off for v, off in leaves}
        for v, off in leaves:
            if id(v) in pin:
                a.vbroadcastsd(pin[id(v)], RBP, off)
        lim = iscratch[0] if iscratch else None
        unroll = len(free) >= 2 * depth(store.operands[0])

        def ev(v, regs, extra):
            """v in a register: its own when pinned, else regs[0]; regs[1:] free for subexpressions"""
            op = getattr(v, "opname", None)
            if id(v) in pin:
                return pin[id(v)]
            y = regs[0]
            if op == "load" and id(v) in mem:
                b, disp = mem[id(v)]
                a.vmovupd_load(y, (breg[id(b)], rj, 8, disp + extra))
                return y
            if op in ("fadd", "fsub", "fmul", "fdiv"):
                r0 = ev(v.operands[0], regs, extra)
                r1 = ev(v.operands[1], regs[1:] if r0 == y else regs, extra)
                a.vpacked(op[1:], y, r0, r1)
                return y
            if op == "call":
                r = ev(v.operands[0], regs, extra)
                a.vpacked("sqrt", y, 0, r)
                return y
            a.vbroadcastsd(y, RBP, leaf[id(v)])
            return y

        def loop(step):
            """j < limit - (step - 1): step elements per round"""
            top, out = self.newlab(), self.newlab()
            a.load(RAX, RBP, plan["limslot"])
            a.alu_imm("sub", RAX, step - 2)                   # (limslot holds limit - 1)
            a.jcc(CC["o"], done)
            if lim is not None:
                a.mov_rr(lim, RAX)
            else:
                lslot = self.alloc(8)
                a.store(RBP, lslot, RAX)
            a.align16()
            a.label(top)
            if lim is not None:
                a.alu("cmp", rj, lim)
            else:
                a.alu_m("cmp", rj, RBP, lslot)
            a.jcc(CC["ge"], out)
            if step == 8:                                     # two independent halves: their own registers
                half = len(free) // 2
                r = ev(store.operands[0], free[:half], 0)
                a.vmovupd_store((breg[id(sb)], rj, 8, sd), r)  # (stored first: a later load may read it)
                r2 = ev(store.operands[0], free[half:], 32)
                a.vmovupd_store((breg[id(sb)], rj, 8, sd + 32), r2)
            else:
                r = ev(store.operands[0], free, 0)
                a.vmovupd_store((breg[id(sb)], rj, 8, sd), r)
            a.alu_imm("add", rj, step)
            a.jmp(top)
            a.label(out)
        if unroll:
            loop(8)
        loop(4)
        a.label(done)
        a.vzeroupper()
        self.last = None

    def op_br(self, ins, bb):
        a = self.a
        if id(ins) in self.ovf_br:                            # (the failure jump was made at the check)
            ok = self.ovf_br[id(ins)]
            self.edge(bb, ok)
            a.jmp(self.lab + "B" + ok.name)
            return
        if len(ins.operands) == 1:
            self.edge(bb, ins.operands[0])
            a.jmp(self.lab + "B" + ins.operands[0].name)
            return
        cond, tb, fb = ins.operands
        c = self.const_of(cond)
        if c is not None:                                     # a branch on a constant: a jump
            dst = tb if c else fb
            self.edge(bb, dst)
            a.jmp(self.lab + "B" + dst.name)
            return
        def has_phi(blk):                                    # (moves on this edge: a phi already in its place has none)
            if (id(bb), id(blk)) in self.vec:
                return True
            for p in blk.instructions:
                if p.opname != "phi":
                    continue
                v = next((val for val, blk2 in p.incomings if blk2 is bb), None)
                if v is p:
                    continue
                if v is None or id(p) not in self.inreg or id(v) not in self.inreg or \
                        self.inreg[id(p)] != self.inreg[id(v)]:
                    return True
            return False
        if getattr(self, "next_block", None) is fb and not has_phi(tb):   # the false block falls through
            self.branch_false(cond, self.lab + "B" + tb.name, negate=True)
            self.edge(bb, fb)
            a.jmp(self.lab + "B" + fb.name)
            return
        if not has_phi(fb):                                   # straight to the false block
            self.branch_false(cond, self.lab + "B" + fb.name)
            self.edge(bb, tb)
            a.jmp(self.lab + "B" + tb.name)
            return
        if not has_phi(tb):                                   # straight to the true block
            self.branch_false(cond, self.lab + "B" + tb.name, negate=True)
            self.edge(bb, fb)
            a.jmp(self.lab + "B" + fb.name)
            return
        lf = self.newlab()
        self.branch_false(cond, lf)
        self.edge(bb, tb)
        a.jmp(self.lab + "B" + tb.name)
        a.label(lf)
        self.edge(bb, fb)
        a.jmp(self.lab + "B" + fb.name)

    def branch_false(self, cond, label, negate=False):
        """jump to label when cond is false (true with negate), comparing in place when the condition was fused"""
        a = self.a
        if id(cond) in self.fused:
            if cond.opname == "xor":
                return self.branch_false(cond.operands[0], label, not negate)
            if cond.opname == "icmp" and id(cond) in self.testand:
                x, im = self.testand[id(cond)]
                r = self.reg_of(x, RAX)
                a.raw_rr([0xF7], 0, r)                        # test r, imm32
                a.b.extend(struct.pack("<i", im))
                cc = CC["e" if cond.op == "eq" else "ne"]
                a.jcc(cc if negate else cc ^ 1, label)
                return
            if cond.opname == "icmp":
                lhs, rhs = cond.operands
                self.compare(lhs, rhs, cond.op)
                cc = CC[ICC[cond.op]]
                a.jcc(cc if negate else cc ^ 1, label)       # x86: cc ^ 1 is the opposite condition
                return
            if cond.opname == "fcmp" and cond.op not in ("false", "true"):
                return self.fcmp_branch(cond, label, negate)
            self.fcmp_value(cond)
            r = RAX
        else:
            r = self.reg_of(cond, RAX)                        # (a value already in a register is tested there)
        a.alu("test", r, r)
        a.jcc(CC["ne"] if negate else CC["e"], label)

    def op_ret(self, ins, bb):
        a = self.a
        v = ins.return_value if hasattr(ins, "return_value") else (ins.operands[0] if ins.operands else None)
        if v is not None and id(ins) in self.retiv:          # (the parts of a struct built just for this)
            p0, p1 = self.retiv[id(ins)]
            if self.exported:
                self.int_into(RDX, p1)
                self.int_into(RAX, p0)
            else:
                a.load(RDX, RBP, self.retp)
                self.int_into(RAX, p0)
                a.store(RDX, 0, RAX)
                self.int_into(RAX, p1)
                a.store(RDX, 8, RAX)
            a.jmp(self.lab + "@exit")
            return
        if v is not None:
            t = v.type
            if self.exported:
                if _is_fp(t):
                    self.dbl_into(0, v)
                    if _is_flt(t) and not _F32N:
                        a.to_f32(0)
                elif _scalar_int(t):
                    self.int_into(RAX, v)
                elif _is_i128(t) and not self.win:
                    self.i128_into(RAX, RDX, v)
                elif _tn(t) == "LiteralStructType" and not self.win and len(t.elements) <= 2:
                    if _tn(v) == "Constant":                    # (zeroinitializer / undef / literal parts)
                        K_ = type(v)                            # (the constant class of the IR at hand)
                        c = v.constant if isinstance(v.constant, (list, tuple)) else [None] * len(t.elements)
                        ri, rx = [RAX, RDX], [0, 1]
                        for et, ec in zip(t.elements, c):
                            ev = ec if ec is not None and _tn(ec) == "Constant" else K_(et, 0) \
                                if not _is_fp(et) else K_(et, 0.0)
                            if _is_fp(et):
                                x = rx.pop(0)
                                self.dbl_into(x, ev)
                                if _is_flt(et) and not _F32N:
                                    a.to_f32(x)
                            else:
                                self.int_into(ri.pop(0), ev)
                        src = None
                    else:
                        src = self.slot(v)
                    ri, rx = [RAX, RDX], [0, 1]
                    for k, et in enumerate(t.elements if src is not None else []):
                        if _is_fp(et):
                            x = rx.pop(0)
                            if _is_flt(et):
                                a.movss_load(x, RBP, src + 8 * k)
                            else:
                                a.movsd_load(x, RBP, src + 8 * k)
                        else:
                            a.load(ri.pop(0), RBP, src + 8 * k, 8)
                else:
                    raise Unsupported("an exported function returning a struct")
            else:
                a.load(RDX, RBP, self.retp)
                self.copy_value_to(v, RDX, 0, size_align(t)[0] if not _is_flt(t) else 8, ssa=True)
        a.jmp(self.lab + "@exit")

    def op_fpext(self, ins, bb):
        self.dbl_into(0, ins.operands[0])                     # (without _F32N a float is its double already)
        if _f32n(ins.operands[0].type) and _is_dbl(ins.type):
            self.a.from_f32(0)
        return self.put_dbl(ins)

    def op_fptrunc(self, ins, bb):
        self.dbl_into(0, ins.operands[0])
        if _f32n(ins.type):
            self.a.to_f32(0)
        else:
            self.a.round_f32(0)
        return self.put_dbl(ins)

    def op_fneg(self, ins, bb):
        """-x: the sign bit flipped (also for 0.0 and NaN, as LLVM's fneg)"""
        if not _is_fp(ins.type):
            raise Unsupported("fneg of this type")
        a = self.a
        self.dbl_into(0, ins.operands[0])
        a.movq_r_x(RAX, 0)
        a.mov_imm(RCX, 0x80000000 if _f32n(ins.type) else -(1 << 63))   # (a single's sign: bit 31)
        a.alu("xor", RAX, RCX)
        a.movq_x_r(0, RAX)
        return self.put_dbl(ins)

    def op_ret_void(self, ins, bb):
        self.a.jmp(self.lab + "@exit")

    def op_unreachable(self, ins, bb):
        self.a.e(0x0F, 0x0B)                                  # ud2

    def op_call(self, ins, bb):
        a = self.a
        f = ins.operands[-1] if getattr(ins, "indirect", False) else ins.callee
        n = f.name if _tn(f) == "Function" else ""
        if not (n.startswith("llvm.") and n.split(".")[1] in ("sadd", "ssub", "smul", "uadd", "usub", "umul",
                                                              "sqrt", "fabs", "lifetime", "assume")
                or n.startswith(_VEC_INTR)):   # (rax rcx rdx xmm0 xmm1 only; the kernels keep the rest)
            self.spill_all()
        if _tn(f) != "Function":                              # through a pointer: the C convention
            return self.c_call(None, list(ins.args), ins, target=f)
        name = f.name
        args = list(ins.args)
        if name.startswith("llvm."):
            return self.intrinsic(ins, name, args)
        if name == "memset" and len(args) == 3 and self.zero_fill(ins, args):
            return
        if name in ("fmin", "fmax") and len(args) == 2 and all(_is_dbl(x.type) for x in args) and _is_dbl(ins.type):
            # C's fmin / fmax, inline: a NaN y gives x (ucomisd y, y sets PF), otherwise minsd / maxsd, which give y
            # when x is NaN; no call, no registers saved around one
            self.dbl_into(1, args[1])
            self.dbl_into(0, args[0])
            a._rr([0x0F, 0x2E], 1, 1, w=False, pre=(0x66,))  # ucomisd xmm1, xmm1
            a.e(0x7A, 0)                                       # jp over the min
            at = len(a.b)
            a.sse("min" if name == "fmin" else "max", 0, 1)
            a.b[at - 1] = len(a.b) - at
            self.last = None
            return self.put_dbl(ins, 0)
        if id(f) in self.internal and id(f) in self.cconv:   # one of the module's functions, numbers only:
            return self.c_call(name, args, ins, label=self.internal[id(f)])   # arguments in registers
        if id(f) in self.internal:                            # one of the module's functions: our convention
            off = self.outp
            for x in args:
                n = _slot(x.type)
                self.copy_value_to(x, RBP, off, n if not (_scalar_int(x.type) or _is_fp(x.type)) else 8, ssa=True)
                off += n
            a.lea(RDI, RBP, self.outp)
            if _tn(ins.type) != "VoidType":
                a.lea(RSI, RBP, self.slot(ins))
            else:
                a.lea(RSI, RBP, off)
            a.call_label(self.internal[id(f)])
            if _is_int(ins.type) and ins.type.width < 64:
                a.load(RAX, RBP, self.slot(ins), size_align(ins.type)[0])
                self.put_int(ins)
            return
        self.c_call(name, args, ins)

    def zero_fill(self, ins, args):
        """memset(p, 0, n) of a small constant n (a function's frame of values, a struct): 16-byte stores of a
        zeroed xmm0, no call (a call costs more than the stores; xmm0 is scratch)"""
        c, n = self.const_of(args[1]), self.const_of(args[2])
        if c is None or c & 0xFF or not isinstance(n, int) or not 0 < n <= 512:
            return False
        a = self.a
        base, disp = self.ptr_base(args[0])
        o = 0
        if n >= 16:
            a.raw_rr([0x0F, 0x57], 0, 0, w=False)            # xorps xmm0, xmm0
            while n - o >= 16:
                a.raw_rm([0x0F, 0x11], 0, base, disp + o, w=False)   # movups [base + disp + o], xmm0
                o += 16
        while o < n:
            k = 8 if n - o >= 8 else 4 if n - o >= 4 else 2 if n - o >= 2 else 1
            a.store_imm(base, disp + o, 0, k)
            o += k
        self.last = None
        if self.uses.get(id(ins), 0) and _tn(ins.type) != "VoidType":
            self.int_into(RAX, args[0])                       # (memset's result: the pointer)
            self.put_int(ins)
        return True

    def _call_arg_regs(self, ins):
        """the integer registers a call writes before it reads its arguments' values (c_call's order: each into its
        register in turn), or every pool register when unsure"""
        f = ins.operands[-1] if getattr(ins, "indirect", False) else ins.callee
        allr = {RSI, RDI, 8, 9}                        # (r10 / r11: no argument register anywhere)
        if _tn(f) == "Function":
            n = f.name
            if n.startswith("llvm.") or n in ("memset", "fmin", "fmax"):
                return allr                            # (intrinsics and inline forms: their own registers)
            if id(f) in self.internal and id(f) not in self.cconv:
                return allr                            # (our convention: kept as it was)
        regs = set()
        ints = INT_REGS_WIN if self.win else INT_REGS_SYSV
        ni = 0
        for k, x in enumerate(ins.args):
            if not (_is_fp(x.type) or _scalar_int(x.type)):
                return allr
            if self.win:
                if k < 4:
                    regs.add(ints[k])
            elif not _is_fp(x.type):
                if ni < 6:
                    regs.add(ints[ni])
                ni += 1
        if _tn(f) != "Function":
            regs.add(11)                               # (the called pointer: r11)
        return regs

    def c_call(self, name, args, ins, label=None, target=None):
        """a C function: arguments in registers by the platform's convention (target: a pointer to call)"""
        a = self.a
        ints = INT_REGS_WIN if self.win else INT_REGS_SYSV
        plan = []
        ni = nf = 0
        stack = []                                            # (rsp offset, value): arguments past the registers
        mem = []                                              # (rsp offset, value, bytes): System V memory class
        for k, x in enumerate(args):
            if _tn(x.type) == "ArrayType" and not self.win:
                n = 8 * x.type.count
                mem.append((8 * len(stack) + sum(m[2] for m in mem), x, n))
                continue
            if _is_i128(x.type) and not self.win:              # two integer registers, or 16 aligned bytes
                if ni <= 4:
                    plan.append(("r128", (ints[ni], ints[ni + 1]), x))
                    ni += 2
                else:
                    ni = 6
                    o = 8 * len(stack) + sum(m[2] for m in mem)
                    if o % 16:
                        stack.append((o, None))
                        o += 8
                    mem.append((o, x, 16))
                continue
            if not (_is_fp(x.type) or _scalar_int(x.type)):
                raise Unsupported(f"a C call with a struct argument ({name or 'a pointer'}: {x.type})")
            if self.win:
                if k >= 4:
                    stack.append((32 + 8 * (k - 4), x))
                else:
                    plan.append(("x", k, x) if _is_fp(x.type) else ("r", ints[k], x))
            elif _is_fp(x.type):
                if nf >= 8:
                    stack.append((8 * len(stack) + sum(m[2] for m in mem), x))
                else:
                    plan.append(("x", nf, x))
                    nf += 1
            else:
                if ni >= 6:
                    stack.append((8 * len(stack) + sum(m[2] for m in mem), x))
                else:
                    plan.append(("r", ints[ni], x))
                    ni += 1
        for off, x, n in mem:
            if _tn(x) == "Constant":
                self.copy_value_to(x, RSP, off, n)
            else:
                self.copy_mem(RBP, self.slot(x), RSP, off, n)
        stack = [(o, x) for o, x in stack if x is not None]
        for off, x in stack:
            if _is_fp(x.type):
                self.dbl_into(0, x)
                if _is_flt(x.type) and not _F32N:
                    a.to_f32(0)
                a.movsd_store(RSP, off, 0)
            else:
                self.int_into(RAX, x)
                if _is_int(x.type) and 1 < x.type.width < 64:
                    self.sext(RAX, x.type.width)
                a.store(RSP, off, RAX)
        for kind, r, x in plan:                               # floats first (dbl_into uses rax)
            if kind == "x":
                self.dbl_into(r, x)
                if _is_flt(x.type) and not _F32N:
                    a.to_f32(r)                               # (a float argument: single precision)
                if self.win and getattr(getattr(getattr(ins, "callee", None), "function_type", None), "var_arg",
                                        False):
                    a.movq_r_x(ints[r], r)                    # Windows varargs: in the integer register too
        for kind, r, x in plan:
            if kind == "r128":
                self.i128_into(r[0], r[1], x)
        for kind, r, x in plan:
            if kind == "r":
                if _is_int(x.type) and x.type.width < 64:
                    self.int_into(r, x)
                    self.sext(r, x.type.width) if x.type.width > 1 else None
                else:
                    self.int_into(r, x)
        if not self.win:
            for x, off in self.xcall.items():                 # xmm8-15 are not kept by System V C functions
                a.movsd_store(RBP, off, x)
            if label is None or getattr(getattr(getattr(ins, "callee", None), "function_type", None), "var_arg",
                                        False):
                a.mov_imm(RAX, nf)                            # al: vector registers used (varargs rule)
        if target is not None:
            self.int_into(11, target)                         # r11: not an argument register in either convention
            a.raw_rr([0xFF], 2, 11, w=False)                  # call r11
        elif label is not None:
            a.call_label(label)
        else:
            a.call_sym(name)
        if not self.win:
            for x, off in self.xcall.items():
                a.movsd_load(x, RBP, off)
        t = ins.type
        if _is_fp(t):
            if _is_flt(t) and not _F32N:
                a.from_f32(0)
            self.put_dbl(ins, 0)
        elif _scalar_int(t):
            if _is_int(t) and t.width == 32:
                a.raw_rr([0x63], RAX, RAX)                    # movsxd rax, eax
            self.put_int(ins)
        elif _is_i128(t):
            self.i128_put(ins, RAX, RDX)
        elif _tn(t) == "LiteralStructType" and not self.win and id(ins) in self.preset_of:
            ri = [RAX, RDX]                                   # the fields read right after: straight from rax / rdx
            for j, u in self.preset_of[id(ins)]:
                self.put_int(u, r=ri[j])
        elif _tn(t) == "LiteralStructType" and not self.win:  # two eightbytes: rax / rdx, xmm0 / xmm1
            d = self.slot(ins)
            ri, rx = [RAX, RDX], [0, 1]
            off = 0
            for et in t.elements:
                if _is_fp(et):
                    x = rx.pop(0)
                    if _is_flt(et):
                        a.movss_store(RBP, d + off, x)
                    else:
                        a.movsd_store(RBP, d + off, x)
                else:
                    a.store(RBP, d + off, ri.pop(0))
                off += 8
        elif _tn(t) != "VoidType":
            raise Unsupported("a C call returning a struct")

    # GCC vectors (ANX C): whole-vector operations memory to memory, 16 bytes (SSE) or 32 (AVX) at a time
    _VCODE = {"add": 0x58, "sub": 0x5C, "mul": 0x59, "div": 0x5E}
    _VICODE = {("add", "i32"): 0xFE, ("add", "i64"): 0xD4, ("sub", "i32"): 0xFA, ("sub", "i64"): 0xFB,
               ("band", "i32"): 0xDB, ("band", "i64"): 0xDB, ("bor", "i32"): 0xEB, ("bor", "i64"): 0xEB,
               ("bxor", "i32"): 0xEF, ("bxor", "i64"): 0xEF}

    def vector_mem(self, name, args):
        a = self.a
        parts = name.split(".")
        if parts[2] in ("vcopy", "vzero"):
            size = int(parts[3])
            wide = self.avx and size % 32 == 0             # (32-byte stores for 32-byte loads: a store read by a
            step = 32 if wide else 16                       # wider load than itself is not forwarded: a stall)
            if parts[2] == "vcopy":
                self.int_into(RCX, args[1])
            elif wide:
                a.vex(0x57, 0, 0, 0, L=1, pp=0)             # vxorps ymm0, ymm0, ymm0
            else:
                a.raw_rr([0x0F, 0x57], 0, 0, w=False)       # xorps xmm0, xmm0
            self.int_into(RAX, args[0])
            for off in range(0, size, step):
                if wide:
                    if parts[2] == "vcopy":
                        a.vex(0x10, 0, 0, 0, L=1, pp=0, mem=(RCX, off))
                    a.vex(0x11, 0, 0, 0, L=1, pp=0, mem=(RAX, off))
                else:
                    if parts[2] == "vcopy":
                        a.raw_rm([0x0F, 0x10], 0, RCX, off, w=False)
                    a.raw_rm([0x0F, 0x11], 0, RAX, off, w=False)
            if wide:
                a.vzeroupper()
            return
        if parts[2] == "vsplat":
            kind, size = parts[3], int(parts[4])
            out, x = args
            if kind[0] == "f":
                self.dbl_into(0, x)
                if kind == "f32":
                    if not _f32n(x.type):
                        a.to_f32(0)
                    a.raw_rr([0x0F, 0xC6], 0, 0, w=False)    # shufps xmm0, xmm0, 0: four copies
                    a.b.append(0)
                else:
                    a.raw_rr([0x0F, 0x14], 0, 0, w=False, pre=(0x66,))   # unpcklpd xmm0, xmm0: two copies
            else:
                self.int_into(RCX, x)
                if kind == "i32":
                    a.raw_rr([0x0F, 0x6E], 0, RCX, w=False, pre=(0x66,))  # movd xmm0, ecx
                    a.raw_rr([0x0F, 0x70], 0, 0, w=False, pre=(0x66,))    # pshufd xmm0, xmm0, 0
                    a.b.append(0)
                else:
                    a.raw_rr([0x0F, 0x6E], 0, RCX, w=True, pre=(0x66,))   # movq xmm0, rcx
                    a.raw_rr([0x0F, 0x6C], 0, 0, w=False, pre=(0x66,))    # punpcklqdq xmm0, xmm0
            self.int_into(RAX, out)
            if self.avx and size % 32 == 0:
                a.vex(0x18, 0, 0, 0, L=1, mmmmm=3, imm=1, pp=1)        # vinsertf128 ymm0, ymm0, xmm0, 1
                for off in range(0, size, 32):
                    a.vex(0x11, 0, 0, 0, L=1, pp=0, mem=(RAX, off))   # vmovups [rax + off], ymm0
                a.vzeroupper()
                return
            for off in range(0, size, 16):
                a.raw_rm([0x0F, 0x11], 0, RAX, off, w=False)       # movups [rax + off], xmm0
            return
        if parts[2] == "vsqrt":                               # out = sqrt(x), lane by lane (correctly rounded)
            kind, size = parts[3], int(parts[4])
            out, x = args
            self.int_into(RCX, x)
            self.int_into(RAX, out)
            pp = 1 if kind == "f64" else 0
            if self.avx and size % 32 == 0:
                for off in range(0, size, 32):
                    a.vex(0x51, 0, 0, 0, L=1, pp=pp, mem=(RCX, off))       # vsqrtp? ymm0, [rcx + off]
                    a.vex(0x11, 0, 0, 0, L=1, pp=pp, mem=(RAX, off))
                a.vzeroupper()
                return
            for off in range(0, size, 16):
                a.raw_rm([0x0F, 0x51], 0, RCX, off, w=False, pre=(0x66,) if kind == "f64" else ())   # sqrtp?
                a.raw_rm([0x0F, 0x11], 0, RAX, off, w=False)
            return
        if parts[2] == "vmuladd":                             # p = p + x * y (two roundings, as written)
            kind, size = parts[3], int(parts[4])
            p_, x, y = args
            self.int_into(RCX, x)
            self.int_into(RDX, y)
            self.int_into(RAX, p_)
            if self.avx and size % 32 == 0:
                pp = 1 if kind == "f64" else 0
                for off in range(0, size, 32):
                    a.vex(0x10, 0, 0, 0, L=1, pp=pp, mem=(RCX, off))
                    a.vex(0x59, 0, 0, 0, L=1, pp=pp, mem=(RDX, off))
                    a.vex(0x58, 0, 0, 0, L=1, pp=pp, mem=(RAX, off))
                    a.vex(0x11, 0, 0, 0, L=1, pp=pp, mem=(RAX, off))
                a.vzeroupper()
                return
            pre = (0x66,) if kind == "f64" else ()
            for off in range(0, size, 16):
                a.raw_rm([0x0F, 0x10], 0, RCX, off, w=False)
                a.raw_rm([0x0F, 0x10], 1, RDX, off, w=False)
                a.raw_rr([0x0F, 0x59], 0, 1, w=False, pre=pre)
                a.raw_rm([0x0F, 0x10], 1, RAX, off, w=False)
                a.raw_rr([0x0F, 0x58], 0, 1, w=False, pre=pre)
                a.raw_rm([0x0F, 0x11], 0, RAX, off, w=False)
            return
        op, kind, size = parts[3], parts[4], int(parts[5])
        out, x, y = args
        self.int_into(RCX, x)
        self.int_into(RDX, y)
        self.int_into(RAX, out)
        flt = kind[0] == "f"
        if self.avx and flt and size % 32 == 0:
            pp = 1 if kind == "f64" else 0
            for off in range(0, size, 32):
                a.vex(0x10, 0, 0, 0, L=1, pp=pp, mem=(RCX, off))              # vmovup? ymm0, [rcx + off]
                a.vex(self._VCODE[op], 0, 0, 0, L=1, pp=pp, mem=(RDX, off))   # v<op>p? ymm0, ymm0, [rdx + off]
                a.vex(0x11, 0, 0, 0, L=1, pp=pp, mem=(RAX, off))              # vmovup? [rax + off], ymm0
            a.vzeroupper()
            return
        for off in range(0, size, 16):
            a.raw_rm([0x0F, 0x10], 0, RCX, off, w=False)                     # movups xmm0, [rcx + off]
            a.raw_rm([0x0F, 0x10], 1, RDX, off, w=False)                     # movups xmm1, [rdx + off]
            if flt:
                a.raw_rr([0x0F, self._VCODE[op]], 0, 1, w=False, pre=(0x66,) if kind == "f64" else ())
            else:
                a.raw_rr([0x0F, self._VICODE[(op, kind)]], 0, 1, w=False, pre=(0x66,))
            a.raw_rm([0x0F, 0x11], 0, RAX, off, w=False)                     # movups [rax + off], xmm0

    def gemm_kernel_z(self, ins, name, args, strided=False, direct=False):
        """the AVX-512 micro-kernel (apsi_gemm.c's kern_zd / kern_zf ...): 8 rows x 2 512-bit vectors of sums in
        zmm16-31, B's two vectors in zmm0-1, each element of A broadcast from memory into its fused multiply-add;
        kc steps. zmm16-31 are no register of the function's (nothing saved around)."""
        a = self.a
        kind = name.rsplit(".", 1)[1]                         # zd zf, zd1 zf1 (one vector of columns), zdm1 zdm2
        dbl = kind[1] == "d"                                  # zfm1 zfm2 (C written in place: the last vector of
        masked = "m" in kind                                  # columns masked, mr of the 8 rows: a tile's edge)
        nv = 1 if kind.endswith("1") else 2
        ain = "a" in kind[2:]                                 # …a…: A read in place (row-major, lda from add >> 24)
        if direct:
            kc, pa, pb, ldb, pc, ldc, add = args
        elif strided:
            kc, pa, pb, ldb, c0, c1 = args
        else:
            kc, pa, pb, c0, c1 = args
        t = self.slots[("tmp", id(ins))]
        W, pp = (1, 1) if dbl else (0, 0)
        es = 8 if dbl else 4
        zbc = os.environ.get("APSI_X64_ZBC", "1") == "1"
        if zbc:
            for k in range(2, 6):                             # (the function's own values in xmm2-5 are kept)
                a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        if strided:
            self.int_into(RAX, ldb)
            a.store(RBP, t + 224, RAX)
        vl = 8 if dbl else 16
        if ain or masked:                                     # (everything read before r8-r10 become the rows')
            self.int_into(RCX, add)
            a.store(RBP, t + 64, RCX)
        if masked:                                            # k1: the last vector's columns (add bits 8-15),
            a.mov_rr(RDX, RCX)                                # for B's loads and C's
            a.raw_rr([0xC1], 5, RDX)                          # shr rdx, 8
            a.b.append(8)
            a.alu_imm("and", RDX, 0xFF)
            if nv == 2:
                a.alu_imm("sub", RDX, vl)                     # (the columns of the second vector)
            a.mov_rr(RCX, RDX)
            a.mov_imm(RAX, 1)
            a.raw_rr([0xD3], 4, RAX)                          # shl rax, cl
            a.alu_imm("sub", RAX, 1)
            a.b.extend(b"\xC5\xF8\x92\xC8")           # kmovw k1, eax
        self.int_into(RCX, kc)
        self.int_into(RAX, pa)
        self.int_into(RDX, pb)
        if ain:                                               # r8 = lda bytes, r9 = 3 lda, r10 = A + 3 lda: the 8
            for j, r in enumerate((8, 9, 10)):                # rows at [rax] [rax+r8] [rax+2r8] [rax+r9] [rax+4r8]
                a.store(RBP, t + 80 + 8 * j, r)               # [r10+2r8] [r10+r9] [r10+4r8]
            a.load(8, RBP, t + 64)
            a.raw_rr([0xC1], 5, 8)                            # shr r8, 32 (bits 24-31: rows skipped)
            a.b.append(32)
            a.raw_rr([0xC1], 4, 8)                            # shl r8, log2(es)
            a.b.append(3 if dbl else 2)
            a.mov_rr(9, 8)
            a.alu("add", 9, 8)
            a.alu("add", 9, 8)
            a.mov_rr(10, RAX)
            a.alu("add", 10, 9)
        rowsib = [(RAX, None, 0), (RAX, 8, 0), (RAX, 8, 1), (RAX, 9, 0), (RAX, 8, 2), (10, 8, 1), (10, 9, 0), (10, 8, 2)]
        for k in range(16, 32):
            if nv == 2 or k % 2 == 0:
                a.evex(0xEF, k, k, k, mm=1, pp=1)             # vpxord zmm_k, zmm_k, zmm_k
        done, top = self.newlab(), self.newlab()

        def step(da, db):                                     # one k: B's row, then the 8 rows' FMAs
            # vmovup? zmm0, [rdx + db]; zmm1, [rdx + db + 64]: the last one masked (k1, zeroing) in an edge tile, so
            # B can be read in place to its last column
            a.evex(0x10, 0, 0, 0, mm=1, pp=pp, W=W, mem=(RDX, db), k=1 if masked and nv == 1 else 0, zero=masked and nv == 1)
            if nv == 2:
                a.evex(0x10, 1, 0, 0, mm=1, pp=pp, W=W, mem=(RDX, db + 64), k=1 if masked else 0, zero=masked)
            for i in range(8):
                if zbc:                                       # A's element once into zmm2-5, then two FMAs
                    x = 2 + (i & 3)                           # (18 loads a step otherwise: past 2 a cycle)
                    if ain:
                        bs, ix, sc = rowsib[i]
                        m = (bs, da) if ix is None else (bs, ix, sc, da)
                    else:
                        m = (RAX, da + es * i)
                    a.evex(0x19 if dbl else 0x18, x, 0, 0, mm=2, pp=1, W=W, mem=m)
                    for half in range(nv):
                        a.evex(0xB8, 16 + 2 * i + half, half, x, mm=2, pp=1, W=W)
                    continue
                for half in range(nv):                        # vfmadd231p? zmm_acc, zmm_b, [rax + es i]{1toN}
                    a.evex(0xB8, 16 + 2 * i + half, half, 0, mm=2, pp=1, W=W, mem=(RAX, da + es * i), bcst=True)
        two = not strided and os.environ.get("APSI_X64_ZUNROLL", "1") == "1"
        if two:                                               # two k a turn (packed B): half the loop's own work
            odd = self.newlab()
            a.alu("test", RCX, RCX)
            a.jcc(CC["le"], done)
            a.raw_rr([0xD1], 5, RCX)                          # shr rcx, 1 (CF: kc was odd)
            a.jcc(CC["b"], odd)
            a.align16()
            a.label(top)
            step(0, 0)
            step(8 * es, 128)
            a.alu_imm("add", RAX, 16 * es)
            a.alu_imm("add", RDX, 256)
            a.alu_imm("sub", RCX, 1)
            a.jcc(CC["ne"], top)
            a.jmp(done)
            a.label(odd)                                      # the odd step first, then the pairs (if any)
            step(0, 0)
            a.alu_imm("add", RAX, 8 * es)
            a.alu_imm("add", RDX, 128)
            a.alu("test", RCX, RCX)
            a.jcc(CC["ne"], top)
        else:
            a.alu("test", RCX, RCX)
            a.jcc(CC["le"], done)
            a.align16()
            a.label(top)
            step(0, 0)
            a.alu_imm("add", RAX, es if ain else 8 * es)
            if ain:
                a.alu_imm("add", 10, es)
            if strided:
                a.alu_m("add", RDX, RBP, t + 224)
            else:
                a.alu_imm("add", RDX, 128)
            a.alu_imm("sub", RCX, 1)
            a.jcc(CC["ne"], top)
        a.label(done)
        if ain:
            for j, r in enumerate((8, 9, 10)):
                a.load(r, RBP, t + 80 + 8 * j)
        if direct:
            self.int_into(RAX, ldc)
            a.store(RBP, t + 232, RAX)
            self.int_into(RCX, add)
            if ain and not masked:
                a.alu_imm("and", RCX, 1)                      # (the rest of add: lda)
            if masked:                                        # add | columns << 8 | rows << 16 (k1 made above)
                a.raw_rr([0xC1], 5, RCX)                      # shr rcx, 16: the rows
                a.b.append(16)
                if ain:
                    a.mov_rr(RDX, RCX)
                    a.raw_rr([0xC1], 5, RDX)                  # shr rdx, 8: the rows skipped (bits 24-31)
                    a.b.append(8)
                    a.alu_imm("and", RDX, 0xFF)
                    a.store(RBP, t + 104, RDX)
                a.alu_imm("and", RCX, 0xFF)
                a.store(RBP, t + 72, RCX)
                a.load(RCX, RBP, t + 64)
                a.alu_imm("and", RCX, 1)
            self.int_into(RAX, pc)
            plain, out = self.newlab(), self.newlab()
            a.alu("test", RCX, RCX)
            a.jcc(CC["e"], plain)

            def rows(addup):
                for i in range(8):
                    if i:
                        if masked:                            # (rows past mr: not written)
                            a.load(RDX, RBP, t + 72)
                            a.alu_imm("cmp", RDX, i)
                            a.jcc(CC["le"], out)
                        a.alu_m("add", RAX, RBP, t + 232)
                    nxt = None
                    if masked and ain and i < 7:              # (the first rows of a block moved up to the
                        nxt = self.newlab()                   # matrix's last 8: done by the block before)
                        a.load(RDX, RBP, t + 104)
                        a.alu_imm("cmp", RDX, i)
                        a.jcc(CC["g"], nxt)
                    for half in range(nv):
                        r = 16 + 2 * i + half
                        k = 1 if masked and half == nv - 1 else 0
                        if addup:                             # vaddp? zmm_r{k}, zmm_r, [..]: C += the sums
                            a.evex(0x58, r, r, 0, mm=1, pp=pp, W=W, mem=(RAX, 64 * half), k=k)
                        a.evex(0x11, r, 0, 0, mm=1, pp=pp, W=W, mem=(RAX, 64 * half), k=k)
                    if nxt is not None:
                        a.label(nxt)
            rows(True)
            a.jmp(out)
            a.label(plain)
            rows(False)
            a.label(out)
        else:
            self.int_into(RAX, c0)
            self.int_into(RDX, c1)
            for i in range(8):
                a.evex(0x11, 16 + 2 * i, 0, 0, mm=1, pp=pp, W=W, mem=(RAX, 64 * i))
                if nv == 2:
                    a.evex(0x11, 17 + 2 * i, 0, 0, mm=1, pp=pp, W=W, mem=(RDX, 64 * i))
        a.vzeroupper()
        if zbc:
            for k in range(2, 6):
                a.raw_rm([0x0F, 0x10], k, RBP, t + 16 * (k - 2), w=False)

    def gemm_kernel_sse(self, ins, name, args, strided):
        """the micro-kernel for processors without AVX (SSE2, every x86-64): 6 rows x 2 vectors of 16 bytes of sums
        in xmm0-11, B's two vectors in xmm12-13, A's element in both lanes of xmm14 (movsd + unpcklpd / movss +
        shufps), xmm15 a product; kc steps of packed A; the sums to c0[] and c1[] (apsi_gemm.c's kern_ / kerns_
        write them to C)"""
        a = self.a
        dbl = name.rsplit(".", 1)[1] == "sd"
        if strided:
            kc, pa, pb, ldb, c0, c1 = args
        else:
            kc, pa, pb, c0, c1 = args
        t = self.slots[("tmp", id(ins))]
        es = 8 if dbl else 4
        pp = (0x66,) if dbl else ()
        for k in range(2, 16):                                # (the function's own values in xmm2-15 are kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        if strided:
            self.int_into(RAX, ldb)
            a.store(RBP, t + 224, RAX)
        self.int_into(RCX, kc)
        self.int_into(RAX, pa)
        self.int_into(RDX, pb)

        def rr(op, d, src):                                   # op xmm_d, xmm_src (packed: 66 for double)
            a.raw_rr([0x0F, op], d, src, w=False, pre=pp)
        for k in range(12):
            rr(0x57, k, k)                                    # xorp? xmm_k, xmm_k
        a.alu("test", RCX, RCX)
        done, top = self.newlab(), self.newlab()
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        for h in range(2):
            a.raw_rm([0x0F, 0x10], 12 + h, RDX, 16 * h, w=False, pre=pp)   # movup? xmm12 / 13, [rdx (+ 16)]
        for i in range(6):
            a.raw_rm([0x0F, 0x10], 14, RAX, es * i, w=False, pre=(0xF2,) if dbl else (0xF3,))   # movs? xmm14, [a]
            if dbl:
                rr(0x14, 14, 14)                              # unpcklpd xmm14, xmm14
            else:
                a.raw_rr([0x0F, 0xC6], 14, 14, w=False)       # shufps xmm14, xmm14, 0
                a.b.append(0)
            a.raw_rr([0x0F, 0x28], 15, 14, w=False)           # movaps xmm15, xmm14
            rr(0x59, 15, 12)                                  # mulp? xmm15, xmm12
            rr(0x58, 2 * i, 15)                               # addp? acc, xmm15
            rr(0x59, 14, 13)                                  # mulp? xmm14, xmm13
            rr(0x58, 2 * i + 1, 14)
        a.alu_imm("add", RAX, 6 * es)
        if strided:
            a.alu_m("add", RDX, RBP, t + 224)
        else:
            a.alu_imm("add", RDX, 32)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        self.int_into(RAX, c0)
        self.int_into(RDX, c1)
        for i in range(6):                                    # movup? [c0 + 16 i], xmm; [c1 + 16 i], xmm
            a.raw_rm([0x0F, 0x11], 2 * i, RAX, 16 * i, w=False, pre=pp)
            a.raw_rm([0x0F, 0x11], 2 * i + 1, RDX, 16 * i, w=False, pre=pp)
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x10], k, RBP, t + 16 * (k - 2), w=False)

    def gemm_kernel(self, ins, name, args, strided=False, direct=False):
        """the matrix product's micro-kernel (apsi_gemm.c's kern_*): 6 rows x 2 vectors of accumulators in ymm0-11,
        the two vectors of B in ymm12-13, A's element broadcast in ymm14; kc steps; then the accumulators to c0[] and
        c1[], or (direct) to C itself. Each step is one fused multiply-add where the processor has FMA3 (else a
        multiply and an add). Kinds after the type letter: 1 one vector of columns; m an edge tile (C written in
        place, the last vector's columns masked with vmaskmov through ymm15, B's loads of it too, mr of the rows,
        the rows skipped first); a A read in place (row-major: lda from add >> 32)."""
        if name.rsplit(".", 1)[1][:2] in ("zd", "zf"):
            return self.gemm_kernel_z(ins, name, args, strided, direct)
        if name.rsplit(".", 1)[1] in ("sd", "sf"):
            return self.gemm_kernel_sse(ins, name, args, strided)
        a = self.a
        kind = name.rsplit(".", 1)[1]
        dbl = kind[0] == "d"
        masked = "m" in kind
        ain = "a" in kind[1:]
        tin = "t" in kind[1:]                                 # A transposed, read in place: a k step's 6 elements
        nv = 1 if kind.endswith("1") else 2                   # side by side, the next k lda bytes on
        if direct:                                            # (and the 6 x 2 vectors written to C itself: rows
            kc, pa, pb, ldb, pc, ldc, add = args              # ldc bytes apart, added to what is there when add)
        elif strided:                                         # (B read in place: its rows ldb bytes apart)
            kc, pa, pb, ldb, c0, c1 = args
        else:
            kc, pa, pb, c0, c1 = args
        fma = os.environ.get("APSI_X64_FMA") != "0" and (getattr(self.mod, "anx_fma", False) if getattr(self.mod, "anx_avx", False) else cpu_fma())   # (as a C compiler's -march=native makes this
        # loop: a matrix product's sums are not in the order of three plain loops anyway; APSI_X64_FMA=0: never)
        t = self.slots[("tmp", id(ins))]
        HOW, ROWS, SKIP, RSAVE, MASK, FULL = t + 240, t + 248, t + 256, t + 264, t + 288, t + 320
        es = 8 if dbl else 4
        vl = 32 // es
        pp = 1 if dbl else 0
        for k in range(2, 16):                                # (the function's own values in xmm2-15 are kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        if strided:                                           # (the row stride kept in the slot: added from memory)
            self.int_into(RAX, ldb)
            a.store(RBP, t + 224, RAX)
        if masked or ain or tin:                              # (read before r8-r10 become the rows' addresses)
            self.int_into(RCX, add)
            a.store(RBP, HOW, RCX)
        if masked:                                            # the mask: lanes j < the last vector's columns
            a.mov_rr(RDX, RCX)
            a.raw_rr([0xC1], 5, RDX)                          # shr rdx, 8
            a.b.append(8)
            a.alu_imm("and", RDX, 0xFF)
            if nv == 2:
                a.alu_imm("sub", RDX, vl)
            a.mov_imm(RAX, 0)                                 # FULL: the last vector has all its columns
            a.alu_imm("cmp", RDX, vl)
            a.raw_rr([0x0F, 0x9D], 0, RAX, w=False)           # setge al
            a.store(RBP, FULL, RAX)
            for j in range(vl):
                a.mov_imm(RAX, 0)
                a.alu_imm("cmp", RDX, j)
                a.raw_rr([0x0F, 0x9F], 0, RAX, w=False)       # setg al
                a.raw_rr([0xF7], 3, RAX)                      # neg rax
                a.store(RBP, MASK + es * j, RAX, es)
            a.mov_rr(RDX, RCX)                                # rows, skipped rows
            a.raw_rr([0xC1], 5, RDX)
            a.b.append(16)
            a.alu_imm("and", RDX, 0xFF)
            a.store(RBP, ROWS, RDX)
            a.mov_rr(RDX, RCX)
            a.raw_rr([0xC1], 5, RDX)
            a.b.append(24)
            a.alu_imm("and", RDX, 0xFF)
            a.store(RBP, SKIP, RDX)
        self.int_into(RCX, kc)
        self.int_into(RAX, pa)
        self.int_into(RDX, pb)
        if tin:                                               # r8 = lda bytes
            a.store(RBP, RSAVE, 8)
            a.load(8, RBP, HOW)
            a.raw_rr([0xC1], 5, 8)                            # shr r8, 32
            a.b.append(32)
            a.raw_rr([0xC1], 4, 8)                            # shl r8, log2(es)
            a.b.append(3 if dbl else 2)
        if ain:                                               # r8 = lda bytes, r9 = 3 lda, r10 = A + 3 lda: rows at
            for j, r in enumerate((8, 9, 10)):                # [rax] [rax+r8] [rax+2r8] [rax+r9] [rax+4r8] [r10+2r8]
                a.store(RBP, RSAVE + 8 * j, r)
            a.load(8, RBP, HOW)
            a.raw_rr([0xC1], 5, 8)                            # shr r8, 32
            a.b.append(32)
            a.raw_rr([0xC1], 4, 8)                            # shl r8, log2(es)
            a.b.append(3 if dbl else 2)
            a.mov_rr(9, 8)
            a.alu("add", 9, 8)
            a.alu("add", 9, 8)
            a.mov_rr(10, RAX)
            a.alu("add", 10, 9)
        rowsib = [(RAX, None, 1), (RAX, 8, 1), (RAX, 8, 2), (RAX, 9, 1), (RAX, 8, 4), (10, 8, 2)]
        mload = 0x2D if dbl else 0x2C                         # vmaskmovp? ymm, mask, [m]
        mstore = 0x2F if dbl else 0x2E                        # vmaskmovp? [m], mask, ymm

        def mask_in():                                        # ymm15: the mask (kept with FMA; else made again)
            a.vex(0x10, 15, 0, 0, L=1, pp=0, mem=(RBP, MASK))
        if masked and fma:
            mask_in()
        for k in range(12):
            if nv == 2 or k % 2 == 0:
                a.vex(0x57, k, k, k, L=1, pp=0)               # vxorps ymm_k
        unroll = not ain and not tin and os.environ.get("APSI_X64_GUNROLL", "1") != "0"   # (packed A: two k a turn; a B
        if unroll and strided:                                # ldb bytes apart: r8 = ldb, kept)
            a.store(RBP, RSAVE, 8)
            a.load(8, RBP, t + 224)
        a.alu("test", RCX, RCX)
        done = self.newlab()
        a.jcc(CC["le"], done)

        def loop(colmask):                                    # (two copies: the mask only where it is needed)
            def step(db, da):                                 # one k: B's vectors at [rdx + db], A's at + da
                for h in range(nv if db is not None else 0):                           # vmovup? ymm12 / 13, [rdx (+ 32)]; the last masked
                    if colmask and h == nv - 1:
                        if not fma:
                            mask_in()
                        a.vex(mload, 12 + h, 15, 0, L=1, mmmmm=2, pp=1, mem=(RDX, db + 32 * h))
                    else:
                        a.vex(0x10, 12 + h, 0, 0, L=1, pp=pp, mem=(RDX, db + 32 * h))
                for i in range(6):
                    if ain:
                        bs, ix, sc = rowsib[i]
                        m = (bs, da) if ix is None else (bs, ix, sc, da)
                    else:
                        m = (RAX, da + es * i)
                    a.vex(0x19 if dbl else 0x18, 14, 0, 0, L=1, mmmmm=2, pp=1, mem=m)   # vbroadcasts? ymm14
                    for h in range(nv):
                        jj, b = 2 * i + h, 12 + h
                        if fma:
                            a.vex(0xB8, jj, 14, b, L=1, mmmmm=2, pp=1, W=1 if dbl else 0)  # vfmadd231p? ymm_j, ymm14, b
                        else:
                            a.vex(0x59, 15, 14, b, L=1, pp=pp)          # vmulp? ymm15, ymm14, ymm_b
                            a.vex(0x58, jj, jj, 15, L=1, pp=pp)         # vaddp? ymm_j, ymm_j, ymm15

            def advance(n):
                if tin:
                    for _ in range(n):
                        a.alu("add", RAX, 8)
                else:
                    a.alu_imm("add", RAX, n * (es if ain else 6 * es))
                if ain:
                    a.alu_imm("add", 10, n * es)
                if strided and n == 2 and unroll:
                    a.alu("add", RDX, 8)
                    a.alu("add", RDX, 8)
                elif strided:
                    for _ in range(n):
                        a.alu_m("add", RDX, RBP, t + 224)
                else:
                    a.alu_imm("add", RDX, 64 * n)
            if unroll:
                pairs = self.newlab()
                a.raw_rr([0xF7], 0, RCX)                      # test rcx, 1
                a.b.extend((1, 0, 0, 0))
                a.jcc(CC["e"], pairs)
                step(0, 0)                                    # (an odd kc: one step first)
                advance(1)
                a.alu_imm("sub", RCX, 1)
                a.jcc(CC["e"], done)
                a.label(pairs)
                a.raw_rr([0xC1], 5, RCX)                      # shr rcx, 1
                a.b.append(1)
            top = self.newlab()
            a.align16()
            a.label(top)
            if unroll:
                step(0, 0)
                if strided:
                    for h in range(nv):                       # (step's B at [rdx + r8])
                        if colmask and h == nv - 1:
                            if not fma:
                                mask_in()
                            a.vex(mload, 12 + h, 15, 0, L=1, mmmmm=2, pp=1, mem=(RDX, 8, 1, 32 * h))
                        else:
                            a.vex(0x10, 12 + h, 0, 0, L=1, pp=pp, mem=(RDX, 8, 1, 32 * h))
                    step(None, 6 * es)
                else:
                    step(64, 6 * es)
                advance(2)
            else:
                step(0, 0)
                advance(1)
            a.alu_imm("sub", RCX, 1)
            a.jcc(CC["ne"], top)
            a.jmp(done)
        if masked:                                            # every column there (a block of skipped rows):
            mloop = self.newlab()                             # plain loads and stores (vmaskmov is slow on AMD)
            a.raw_rm([0x83], 7, RBP, FULL)                    # cmp qword [rbp + FULL], 0
            a.b.append(0)
            a.jcc(CC["e"], mloop)
            loop(False)
            a.label(mloop)
            loop(True)
        else:
            loop(False)
        a.label(done)
        if ain:
            for j, r in enumerate((8, 9, 10)):
                a.load(r, RBP, RSAVE + 8 * j)
        elif tin or (unroll and strided):
            a.load(8, RBP, RSAVE)
        if direct:
            self.int_into(RAX, ldc)
            a.store(RBP, t + 232, RAX)
            if masked or ain or tin:
                a.load(RCX, RBP, HOW)
                a.alu_imm("and", RCX, 1)                      # (the rest: columns, rows, lda)
            else:
                self.int_into(RCX, add)
            self.int_into(RAX, pc)
            plain, out = self.newlab(), self.newlab()
            a.alu("test", RCX, RCX)
            a.jcc(CC["e"], plain)

            def rows(addup, colmask):
                for i in range(6):
                    if i:
                        if masked:                            # (rows past mr: not written)
                            a.load(RDX, RBP, ROWS)
                            a.alu_imm("cmp", RDX, i)
                            a.jcc(CC["le"], out)
                        a.alu_m("add", RAX, RBP, t + 232)
                    nxt = None
                    if masked and i < 5:                      # (rows the block before did: skipped)
                        nxt = self.newlab()
                        a.load(RDX, RBP, SKIP)
                        a.alu_imm("cmp", RDX, i)
                        a.jcc(CC["g"], nxt)
                    for h in range(nv):
                        r = 2 * i + h
                        last = colmask and h == nv - 1
                        if last and not fma:
                            mask_in()
                        if addup:                             # C += the sums
                            if last:
                                a.vex(mload, 14, 15, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 32 * h))
                                a.vex(0x58, r, r, 14, L=1, pp=pp)
                            else:
                                a.vex(0x58, r, r, 0, L=1, pp=pp, mem=(RAX, 32 * h))   # vaddp? ymm_r, ymm_r, [..]
                        if last:
                            a.vex(mstore, r, 15, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 32 * h))
                        else:
                            a.vex(0x11, r, 0, 0, L=1, pp=pp, mem=(RAX, 32 * h))
                    if nxt is not None:
                        a.label(nxt)
            if masked:                                        # (all columns there: plain stores)
                madd, mplain = self.newlab(), self.newlab()
                a.raw_rm([0x83], 7, RBP, FULL)
                a.b.append(0)
                a.jcc(CC["e"], madd)
                rows(True, False)
                a.jmp(out)
                a.label(madd)
                rows(True, True)
                a.jmp(out)
                a.label(plain)
                a.raw_rm([0x83], 7, RBP, FULL)
                a.b.append(0)
                a.jcc(CC["e"], mplain)
                rows(False, False)
                a.jmp(out)
                a.label(mplain)
                rows(False, True)
            else:
                rows(True, False)
                a.jmp(out)
                a.label(plain)
                rows(False, False)
            a.label(out)
        else:
            self.int_into(RAX, c0)
            self.int_into(RDX, c1)
            for i in range(6):
                a.vex(0x11, 2 * i, 0, 0, L=1, pp=pp, mem=(RAX, 32 * i))
                if nv == 2:
                    a.vex(0x11, 2 * i + 1, 0, 0, L=1, pp=pp, mem=(RDX, 32 * i))
        a.vzeroupper()
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x10], k, RBP, t + 16 * (k - 2), w=False)

    _K256 = (0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
             0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
             0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
             0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
             0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
             0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
             0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
             0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2)

    def sha256_kernel(self, ins, args):
        """SHA-256 of n 64-byte blocks with the processor's SHA extensions (sha256rnds2 / msg1 / msg2): the state's
        8 words, then the blocks; the round constants and the byte-order mask are laid out in the slot first.
        xmm0 the message words (sha256rnds2 takes them there), xmm1-2 the state, xmm3-6 the schedule, xmm7 a
        temporary, xmm8 the mask, xmm9-10 the state at the block's start (xmm2-10 kept for the function)."""
        a = self.a
        if a.pending is not None:
            a.flush()
        st, data, nb = args
        t = self.slots[("tmp", id(ins))]
        save, kt, mk = t, t + 160, t + 160 + 256
        for k in range(2, 11):
            a.raw_rm([0x0F, 0x11], k, RBP, save + 16 * (k - 2), w=False)
        K = self._K256
        for i in range(0, 64, 2):
            a.mov_imm(RAX, K[i] | (K[i + 1] << 32))
            a.store(RBP, kt + 4 * i, RAX)
        a.mov_imm(RAX, 0x0405060700010203)
        a.store(RBP, mk, RAX)
        a.mov_imm(RAX, 0x0c0d0e0f08090a0b)
        a.store(RBP, mk + 8, RAX)
        def op(pre, ops, x, y, imm=None):
            a._rr(ops, x, y, w=False, pre=pre)
            if imm is not None:
                a.b.append(imm)
        def opm(pre, ops, x, base, disp):
            a._rm(ops, x, base, disp, w=False, pre=pre)
        pshufb = lambda x, y: op((0x66,), [0x0F, 0x38, 0x00], x, y)
        paddd = lambda x, y: op((0x66,), [0x0F, 0xFE], x, y)
        pshufd = lambda x, y, i: op((0x66,), [0x0F, 0x70], x, y, i)
        palignr = lambda x, y, i: op((0x66,), [0x0F, 0x3A, 0x0F], x, y, i)
        pblendw = lambda x, y, i: op((0x66,), [0x0F, 0x3A, 0x0E], x, y, i)
        movdqa = lambda x, y: op((0x66,), [0x0F, 0x6F], x, y)
        rnds2 = lambda x, y: op((), [0x0F, 0x38, 0xCB], x, y)
        msg1 = lambda x, y: op((), [0x0F, 0x38, 0xCC], x, y)
        msg2 = lambda x, y: op((), [0x0F, 0x38, 0xCD], x, y)
        load = lambda x, b, d: opm((0xF3,), [0x0F, 0x6F], x, b, d)
        store = lambda x, b, d: opm((0xF3,), [0x0F, 0x7F], x, b, d)
        MSG, S0, S1, M, TMP, MASK, SA, SB = 0, 1, 2, (3, 4, 5, 6), 7, 8, 9, 10
        self.int_into(RAX, st)
        self.int_into(RDX, data)
        self.int_into(RCX, nb)
        load(MASK, RBP, mk)
        load(S0, RAX, 0)
        load(S1, RAX, 16)
        pshufd(TMP, S0, 0xB1)                             # CDAB
        pshufd(S1, S1, 0x1B)                              # EFGH
        movdqa(S0, TMP)
        palignr(S0, S1, 8)                                # ABEF
        pblendw(S1, TMP, 0xF0)                            # CDGH
        done, top = self.newlab(), self.newlab()
        a.alu("test", RCX, RCX)
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        movdqa(SA, S0)
        movdqa(SB, S1)
        for g in range(16):
            cur, nxt, prv = M[g % 4], M[(g + 1) % 4], M[(g + 3) % 4]
            if g < 4:
                load(cur, RDX, 16 * g)
                pshufb(cur, MASK)
            movdqa(MSG, cur)
            opm((0x66,), [0x0F, 0xFE], MSG, RBP, kt + 16 * g)   # paddd xmm0, K[4g..4g+3]
            rnds2(S1, S0)
            if 3 <= g <= 14:
                movdqa(TMP, cur)
                palignr(TMP, prv, 4)
                paddd(nxt, TMP)
                msg2(nxt, cur)
            pshufd(MSG, MSG, 0x0E)
            rnds2(S0, S1)
            if 1 <= g <= 12:
                msg1(prv, cur)
        paddd(S0, SA)
        paddd(S1, SB)
        a.alu_imm("add", RDX, 64)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        pshufd(TMP, S0, 0x1B)                             # FEBA
        pshufd(S1, S1, 0xB1)                              # DCHG
        movdqa(S0, TMP)
        pblendw(S0, S1, 0xF0)                             # DCBA
        palignr(S1, TMP, 8)                               # HGFE
        store(S0, RAX, 0)
        store(S1, RAX, 16)
        for k in range(2, 11):
            a.raw_rm([0x0F, 0x10], k, RBP, save + 16 * (k - 2), w=False)

    def dot_kernel(self, ins, name, args):
        """apsi_gemm.c's dot loop: v0 += a[k..] * b[k..], v1 += a[k+VL..] * b[k+VL..] for `it` steps of two vectors,
        v0 and v1 in ymm0 / ymm1 the whole time (a fused multiply-add where the processor has FMA3)"""
        a = self.a
        dbl = name.endswith(".d")
        it, pa, pb, v0, v1 = args
        fma = os.environ.get("APSI_X64_FMA") != "0" and (getattr(self.mod, "anx_fma", False) if getattr(self.mod, "anx_avx", False) else cpu_fma())
        pp = 1 if dbl else 0
        t = self.slots[("tmp", id(ins))]
        for k in (2, 3):                                      # (the function's own values in xmm2-3 are kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        self.int_into(RAX, v0)
        a.vex(0x10, 0, 0, 0, L=1, pp=pp, mem=(RAX, 0))
        self.int_into(RAX, v1)
        a.vex(0x10, 1, 0, 0, L=1, pp=pp, mem=(RAX, 0))
        self.int_into(RCX, it)
        self.int_into(RAX, pa)
        self.int_into(RDX, pb)
        a.alu("test", RCX, RCX)
        done, top = self.newlab(), self.newlab()
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        for acc, off in ((0, 0), (1, 32)):
            a.vex(0x10, 2 + acc, 0, 0, L=1, pp=pp, mem=(RAX, off))        # vmovup? ymm2+acc, [rax + off]
            if fma:
                a.vex(0xB8, acc, 2 + acc, 0, L=1, mmmmm=2, pp=1, W=1 if dbl else 0, mem=(RDX, off))
            else:
                a.vex(0x59, 2 + acc, 2 + acc, 0, L=1, pp=pp, mem=(RDX, off))   # vmulp? ymm, ymm, [rdx + off]
                a.vex(0x58, acc, acc, 2 + acc, L=1, pp=pp)                    # vaddp? acc, acc, ymm
        a.alu_imm("add", RAX, 64)
        a.alu_imm("add", RDX, 64)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        self.int_into(RAX, v0)
        a.vex(0x11, 0, 0, 0, L=1, pp=pp, mem=(RAX, 0))
        self.int_into(RAX, v1)
        a.vex(0x11, 1, 0, 0, L=1, pp=pp, mem=(RAX, 0))
        a.vzeroupper()

    def axpy_kernel(self, ins, name, args):
        """apsi_gemm.c's row update: y[0 .. 2 * VL * it) += x * b[...], two vectors a step, y and the vectors of b
        streamed, x broadcast once into ymm2 (a fused multiply-add where the processor has FMA3)"""
        a = self.a
        dbl = name.endswith(".d")
        it, py, pb, px, _unused = args
        fma = os.environ.get("APSI_X64_FMA") != "0" and (getattr(self.mod, "anx_fma", False) if getattr(self.mod, "anx_avx", False) else cpu_fma())
        pp = 1 if dbl else 0
        t = self.slots[("tmp", id(ins))]
        for k in (2, 3):                                      # (the function's own values in xmm2-3 are kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        self.int_into(RAX, px)
        a.vex(0x19 if dbl else 0x18, 2, 0, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 0))   # vbroadcasts? ymm2, [x]
        self.int_into(RCX, it)
        self.int_into(RAX, py)
        self.int_into(RDX, pb)
        a.alu("test", RCX, RCX)
        done, top = self.newlab(), self.newlab()
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        for acc, off in ((0, 0), (1, 32)):
            a.vex(0x10, acc, 0, 0, L=1, pp=pp, mem=(RAX, off))            # vmovup? ymm, [y + off]
            if fma:
                a.vex(0xB8, acc, 2, 0, L=1, mmmmm=2, pp=1, W=1 if dbl else 0, mem=(RDX, off))   # += x * [b + off]
            else:
                a.vex(0x59, 3, 2, 0, L=1, pp=pp, mem=(RDX, off))
                a.vex(0x58, acc, acc, 3, L=1, pp=pp)
            a.vex(0x11, acc, 0, 0, L=1, pp=pp, mem=(RAX, off))            # vmovup? [y + off], ymm
        a.alu_imm("add", RAX, 64)
        a.alu_imm("add", RDX, 64)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        a.vzeroupper()

    def dq8_kernel(self, ins, name, args):
        """y[0 .. 16 * it) += x * float(b[...]) for b signed bytes (int8 weights): 8 bytes widened to 8 int32
        (vpmovsxbd), made floats (vcvtdq2ps) and added in with one multiply-add, two vectors a step. AVX2."""
        a = self.a
        it, py, pb, px, _unused = args
        fma = os.environ.get("APSI_X64_FMA") != "0" and (getattr(self.mod, "anx_fma", False) if getattr(self.mod, "anx_avx", False) else cpu_fma())
        t = self.slots[("tmp", id(ins))]
        for k in (2, 3, 4):                                   # (the function's own values in xmm2-4 are kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        self.int_into(RAX, px)
        a.vex(0x18, 2, 0, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 0))  # vbroadcastss ymm2, [x]
        self.int_into(RCX, it)
        self.int_into(RAX, py)
        self.int_into(RDX, pb)
        a.alu("test", RCX, RCX)
        done, top = self.newlab(), self.newlab()
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        for acc, oy, ob in ((0, 0, 0), (1, 32, 8)):
            a.vex(0x21, 3, 0, 0, L=1, mmmmm=2, pp=1, mem=(RDX, ob))   # vpmovsxbd ymm3, [b + ob]
            a.vex(0x5B, 3, 0, 3, L=1, mmmmm=1, pp=0)                  # vcvtdq2ps ymm3, ymm3
            a.vex(0x10, acc, 0, 0, L=1, pp=0, mem=(RAX, oy))          # vmovups ymm, [y + oy]
            if fma:
                a.vex(0xB8, acc, 2, 3, L=1, mmmmm=2, pp=1, W=0)       # vfmadd231ps ymm, ymm2, ymm3
            else:
                a.vex(0x59, 4, 2, 3, L=1, pp=0)                       # vmulps ymm4, ymm2, ymm3
                a.vex(0x58, acc, acc, 4, L=1, pp=0)                   # vaddps
            a.vex(0x11, acc, 0, 0, L=1, pp=0, mem=(RAX, oy))          # vmovups [y + oy], ymm
        a.alu_imm("add", RAX, 64)
        a.alu_imm("add", RDX, 16)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        a.vzeroupper()
        for k in (2, 3, 4):
            a.raw_rm([0x0F, 0x10], k, RBP, t + 16 * (k - 2), w=False)

    def dq8x4_kernel(self, ins, name, args):
        """y[0 .. 16 * it) += x0 * b[0] + x1 * b[ldb] + x2 * b[2 ldb] + x3 * b[3 ldb] (four rows of int8 weights
        a pass: y read and written once for four rows). x: four floats; the last argument is ldb. AVX2 + FMA."""
        a = self.a
        it, py, pb, px, pld = args
        t = self.slots[("tmp", id(ins))]
        for k in range(2, 9):                                 # (xmm2-8 kept)
            a.raw_rm([0x0F, 0x11], k, RBP, t + 16 * (k - 2), w=False)
        a.store(RBP, t + 16 * 7, 8)                            # (r8, r9 kept)
        a.store(RBP, t + 16 * 7 + 8, 9)
        for k, v in enumerate((it, py, pb, pld)):              # (every argument read before r8 / r9 change)
            self.int_into(RAX, v)
            a.store(RBP, t + 160 + 8 * k, RAX)
        self.int_into(RAX, px)
        for r, reg in enumerate((2, 5, 6, 7)):
            a.vex(0x18, reg, 0, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 4 * r))   # vbroadcastss ymm, [x + 4 r]
        a.load(8, RBP, t + 184)
        a.lea(9, 8, 0)
        a.alu("add", 9, 8)
        a.alu("add", 9, 8)                                     # r9 = 3 ldb
        a.load(RCX, RBP, t + 160)
        a.load(RAX, RBP, t + 168)
        a.load(RDX, RBP, t + 176)
        a.alu("test", RCX, RCX)
        done, top = self.newlab(), self.newlab()
        a.jcc(CC["le"], done)
        a.align16()
        a.label(top)
        for acc, oy, ob in ((0, 0, 0), (1, 32, 8)):
            a.vex(0x10, acc, 0, 0, L=1, pp=0, mem=(RAX, oy))                       # vmovups ymm, [y + oy]
            for xr, mem in ((2, (RDX, ob)), (5, (RDX, 8, 1, ob)), (6, (RDX, 8, 2, ob)), (7, (RDX, 9, 1, ob))):
                a.vex(0x21, 3, 0, 0, L=1, mmmmm=2, pp=1, mem=mem)                   # vpmovsxbd ymm3, [row + ob]
                a.vex(0x5B, 3, 0, 3, L=1, mmmmm=1, pp=0)                            # vcvtdq2ps ymm3, ymm3
                a.vex(0xB8, acc, xr, 3, L=1, mmmmm=2, pp=1, W=0)                    # vfmadd231ps ymm, x, ymm3
            a.vex(0x11, acc, 0, 0, L=1, pp=0, mem=(RAX, oy))                       # vmovups [y + oy], ymm
        a.alu_imm("add", RAX, 64)
        a.alu_imm("add", RDX, 16)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], top)
        a.label(done)
        a.vzeroupper()
        for k in range(2, 9):
            a.raw_rm([0x0F, 0x10], k, RBP, t + 16 * (k - 2), w=False)
        a.load(8, RBP, t + 16 * 7)
        a.load(9, RBP, t + 16 * 7 + 8)

    def vbin_kernel_sse(self, ins, f32, op, mode, args):
        """vbin_kernel for processors without AVX: SSE2, 16 bytes a step (xmm0-2; xmm2 kept in the slot)"""
        a = self.a
        n, x, y, r = args
        t = self.slots[("tmp", id(ins))]
        es = 4 if f32 else 8
        pk = () if f32 else (0x66,)                           # packed: ..ps / ..pd
        sc = (0xF3,) if f32 else (0xF2,)                      # scalar: ..ss / ..sd
        opc = (0x58, 0x5C, 0x59, 0x5E)[op]
        a.store(RBP, t, 8)
        a.raw_rm([0x0F, 0x11], 2, RBP, t + 32, w=False)       # (xmm2 kept)
        self.int_into(RCX, n)
        a.store(RBP, t + 8, RCX)
        self.int_into(RAX, x)
        a.store(RBP, t + 16, RAX)
        self.int_into(RDX, y)
        a.store(RBP, t + 24, RDX)
        self.int_into(8, r)
        a.load(RAX, RBP, t + 16)
        a.load(RDX, RBP, t + 24)
        a.load(RCX, RBP, t + 8)
        if mode:                                              # xmm1 = the number in every lane
            a.raw_rm([0x0F, 0x10], 1, RDX if mode == 1 else RAX, 0, w=False, pre=sc)
            if f32:
                a.raw_rr([0x0F, 0xC6], 1, 1, w=False)         # shufps xmm1, xmm1, 0
                a.b.append(0)
            else:
                a.raw_rr([0x0F, 0x14], 1, 1, w=False, pre=(0x66,))   # unpcklpd xmm1, xmm1
        top, tail, ttop, done = self.newlab(), self.newlab(), self.newlab(), self.newlab()
        a.alu_imm("cmp", RCX, 16 // es)
        a.jcc(CC["l"], tail)
        a.align16()
        a.label(top)
        if mode == 2:                                         # xmm0 = x op [y]
            a.raw_rm([0x0F, 0x10], 2, RDX, 0, w=False, pre=pk)
            a.raw_rr([0x0F, 0x28], 0, 1, w=False)             # movaps xmm0, xmm1
            a.raw_rr([0x0F, opc], 0, 2, w=False, pre=pk)
        else:
            a.raw_rm([0x0F, 0x10], 0, RAX, 0, w=False, pre=pk)    # movup? xmm0, [x]
            if mode == 1:
                a.raw_rr([0x0F, opc], 0, 1, w=False, pre=pk)
            else:
                a.raw_rm([0x0F, 0x10], 2, RDX, 0, w=False, pre=pk)
                a.raw_rr([0x0F, opc], 0, 2, w=False, pre=pk)
        a.raw_rm([0x0F, 0x11], 0, 8, 0, w=False, pre=pk)      # movup? [r], xmm0
        if mode != 2:
            a.alu_imm("add", RAX, 16)
        if mode != 1:
            a.alu_imm("add", RDX, 16)
        a.alu_imm("add", 8, 16)
        a.alu_imm("sub", RCX, 16 // es)
        a.alu_imm("cmp", RCX, 16 // es)
        a.jcc(CC["ge"], top)
        a.label(tail)                                         # the rest one at a time
        a.alu("test", RCX, RCX)
        a.jcc(CC["le"], done)
        a.label(ttop)
        if mode == 2:
            a.raw_rr([0x0F, 0x28], 0, 1, w=False)
            a.raw_rm([0x0F, opc], 0, RDX, 0, w=False, pre=sc)
        else:
            a.raw_rm([0x0F, 0x10], 0, RAX, 0, w=False, pre=sc)
            if mode == 1:
                a.raw_rr([0x0F, opc], 0, 1, w=False, pre=sc)
            else:
                a.raw_rm([0x0F, opc], 0, RDX, 0, w=False, pre=sc)
        a.raw_rm([0x0F, 0x11], 0, 8, 0, w=False, pre=sc)
        if mode != 2:
            a.alu_imm("add", RAX, es)
        if mode != 1:
            a.alu_imm("add", RDX, es)
        a.alu_imm("add", 8, es)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], ttop)
        a.label(done)
        a.raw_rm([0x0F, 0x10], 2, RBP, t + 32, w=False)
        a.load(8, RBP, t)

    def vbin_kernel(self, ins, name, args):
        """r[i] = x[i] op y[i], i < n (apsi_tensor.c's elementwise loops): code = float32 + 2 op (add sub mul div)
        + 8 mode (0 two arrays, 1 y one number, 2 x one number). 32 bytes a step in ymm0 (the number in ymm1), the
        last elements one by one; r8 is kept in the slot"""
        a = self.a
        code = int(name.rsplit(".", 1)[1])
        f32, op, mode = code & 1, (code >> 1) & 3, (code >> 3) & 3
        if code & 32:                                         # (+ 32: the SSE2 form, any x86-64)
            return self.vbin_kernel_sse(ins, f32, op, mode, args)
        n, x, y, r = args
        t = self.slots[("tmp", id(ins))]
        pp = 0 if f32 else 1
        es = 4 if f32 else 8
        opc = (0x58, 0x5C, 0x59, 0x5E)[op]                    # add sub mul div
        sp = 0xF3 if f32 else 0xF2                            # (the scalar form's prefix: ss / sd)
        a.store(RBP, t, 8)
        self.int_into(RCX, n)
        a.store(RBP, t + 8, RCX)
        self.int_into(RAX, x)
        a.store(RBP, t + 16, RAX)
        self.int_into(RDX, y)
        a.store(RBP, t + 24, RDX)
        self.int_into(8, r)
        a.load(RAX, RBP, t + 16)
        a.load(RDX, RBP, t + 24)
        a.load(RCX, RBP, t + 8)
        if mode == 1:                                         # ymm1 = y[0] in every lane
            a.vex(0x18 if f32 else 0x19, 1, 0, 0, L=1, mmmmm=2, pp=1, mem=(RDX, 0))
        elif mode == 2:
            a.vex(0x18 if f32 else 0x19, 1, 0, 0, L=1, mmmmm=2, pp=1, mem=(RAX, 0))
        top, tail, ttop, done = self.newlab(), self.newlab(), self.newlab(), self.newlab()
        a.alu_imm("cmp", RCX, 32 // es)
        a.jcc(CC["l"], tail)
        a.align16()
        a.label(top)
        if mode == 2:                                         # ymm0 = x op [y]
            a.vex(opc, 0, 1, 0, L=1, pp=pp, mem=(RDX, 0))
        else:
            a.vex(0x10, 0, 0, 0, L=1, pp=pp, mem=(RAX, 0))        # vmovup? ymm0, [x]
            if mode == 1:
                a.vex(opc, 0, 0, 1, L=1, pp=pp)
            else:
                a.vex(opc, 0, 0, 0, L=1, pp=pp, mem=(RDX, 0))
        a.vex(0x11, 0, 0, 0, L=1, pp=pp, mem=(8, 0))              # vmovup? [r], ymm0
        if mode != 2:
            a.alu_imm("add", RAX, 32)
        if mode != 1:
            a.alu_imm("add", RDX, 32)
        a.alu_imm("add", 8, 32)
        a.alu_imm("sub", RCX, 32 // es)
        a.alu_imm("cmp", RCX, 32 // es)
        a.jcc(CC["ge"], top)
        a.label(tail)                                         # the rest, one element at a time (vmovs? / vop s?)
        a.alu("test", RCX, RCX)
        a.jcc(CC["le"], done)
        a.label(ttop)
        lds = lambda reg, base: a.vex(0x10, reg, 0, 0, L=0, pp=2 if f32 else 3, mem=(base, 0))   # vmovs? xmm, [m]
        if mode == 2:
            a.vex(opc, 0, 1, 0, L=0, pp=2 if f32 else 3, mem=(RDX, 0))
        else:
            lds(0, RAX)
            if mode == 1:
                a.vex(opc, 0, 0, 1, L=0, pp=2 if f32 else 3)
            else:
                a.vex(opc, 0, 0, 0, L=0, pp=2 if f32 else 3, mem=(RDX, 0))
        a.vex(0x11, 0, 0, 0, L=0, pp=2 if f32 else 3, mem=(8, 0))     # vmovs? [r], xmm0
        if mode != 2:
            a.alu_imm("add", RAX, es)
        if mode != 1:
            a.alu_imm("add", RDX, es)
        a.alu_imm("add", 8, es)
        a.alu_imm("sub", RCX, 1)
        a.jcc(CC["ne"], ttop)
        a.label(done)
        a.vzeroupper()
        a.load(8, RBP, t)
        del sp

    _VUN_K = {"one": 1.0, "hi": 88.7228, "lo": -103.98, "log2e": 1.4426950408889634, "c1": 0.693359375,
              "c2": -2.12194440e-4, "p0": 1.9875691500e-4, "p1": 1.3981999507e-3, "p2": 8.3334519073e-3,
              "p3": 4.1665795894e-2, "p4": 1.6666665459e-1, "p5": 5.0000001201e-1, "inf_at": 88.72284,
              "zero_at": -103.98, "two": 2.0, "nine": 9.0, "small": 0.625, "t0": -5.70498872745e-3,
              "t1": 2.06390887954e-2, "t2": -5.37397155531e-2, "t3": 1.33314422036e-1, "t4": -3.33332819422e-1}

    _VUN_D = dict([("one", 1.0), ("two", 2.0), ("neg2", -2.0), ("log2e", 1.4426950408889634),
                   ("l1", 0.6931471803691238), ("l2", 1.9082149292705877e-10)] +
                  [("c%d" % i, 1.0 / math.factorial(i)) for i in range(14, 2, -1)] +
                  [("half", 0.5), ("hi", 709.0), ("hi_exp", 709.78), ("lo60", -60.0), ("lo708", -708.0), ("inf_at", 709.78),
                   ("zero_at", -745.2), ("twenty", 20.0), ("inf", float("inf"))])

    def _vemit(self, sse):
        """V(op, d, s1, s2, mem, pp, mm, imm): a VEX 256-bit instruction d = s1 op s2 / [mem], or with sse its
        128-bit SSE form (two operands: a copy of s1 first, through xmm15 when d is s2; vblendv as and / andn / or,
        its mask register taken)"""
        a = self.a
        if not sse:
            def V(op, d, s1, s2=0, mem=None, pp=0, mm=1, imm=None):
                a.vex(op, d, s1, s2, L=1, pp=pp, mmmmm=mm, mem=mem, imm=imm)
            return V
        pre_of = {0: (), 1: (0x66,), 2: (0xF3,), 3: (0xF2,)}
        esc = {1: [0x0F], 2: [0x0F, 0x38], 3: [0x0F, 0x3A]}

        def ins2(op, d, src, mem, pp, mm, imm):              # op d, src / [mem]
            if mem is not None:
                base, disp = mem
                a.raw_rm(esc[mm] + [op], d, base, disp, w=False, pre=pre_of[pp])
            else:
                a.raw_rr(esc[mm] + [op], d, src, w=False, pre=pre_of[pp])
            if imm is not None:
                a.b.append(imm)

        def mov(d, src):
            if d != src:
                a.raw_rr([0x0F, 0x28], d, src, w=False)       # movaps
        two = {(0x10, 1), (0x11, 1), (0x28, 1), (0x5B, 1), (0xE6, 1), (0x25, 2), (0x08, 3), (0x09, 3)}

        def V(op, d, s1, s2=0, mem=None, pp=0, mm=1, imm=None):
            if (op, mm) in two:
                if op == 0x11:                                # a store: movup? [mem], d
                    ins2(op, d, 0, mem, pp, mm, imm)
                else:
                    ins2(op, d, s2, mem, pp, mm, imm)
                return
            if op in (0x72, 0x73) and mm == 1:                # shifts by imm: /d of the destination s1, from s2
                mov(s1, s2)
                a.raw_rr([0x0F, op], d, s1, w=False, pre=(0x66,))
                a.b.append(imm)
                return
            if op in (0x4A, 0x4B) and mm == 3:                # d = mask ? s2 : s1
                m = imm >> 4
                mov(15, m)
                a.raw_rr([0x0F, 0x54], 15, s2, w=False)       # andps xmm15, s2
                a.raw_rr([0x0F, 0x55], m, s1, w=False)        # andnps m, s1
                a.raw_rr([0x0F, 0x56], m, 15, w=False)        # orps m, xmm15
                mov(d, m)
                return
            if op == 0xC2 and mm == 1:                        # (SSE compares: predicates 0-7; > as not <=,
                imm = {0x1E: 6, 0x11: 1}.get(imm, imm)        # true for NaN too: the NaN step comes after)
            if d == s1:
                ins2(op, d, s2, mem, pp, mm, imm)
            elif mem is not None or d != s2:
                mov(d, s1)
                ins2(op, d, s2, mem, pp, mm, imm)
            else:
                mov(15, s1)
                ins2(op, 15, s2, None, pp, mm, imm)
                mov(d, 15)
        return V

    def _vconst(self, off, sse, es):
        """the constant stored at [rbp + off] (rax: its bits, es bytes) into every lane of the 32 bytes there"""
        a = self.a
        if sse:
            for j in range(1, 16 // es):
                a.store(RBP, off + es * j, RAX, es)
            return
        a.vex(0x18 if es == 4 else 0x19, 1, 0, 0, L=1, mmmmm=2, pp=1, mem=(RBP, off))   # vbroadcasts? ymm1
        a.vex(0x11, 1, 0, 0, L=1, pp=0 if es == 4 else 1, mem=(RBP, off))

    def _vloop(self, V, body, es, sse, MB):
        """r[i] = body(x[i]) over rcx elements at rax -> rdx, a vector (ymm0 / xmm0) a step; the last ones: a mask
        (AVX), or copied through the 16 bytes at MB (SSE); r8 free"""
        a = self.a
        step = 16 if sse else 32
        lanes = step // es
        top, tail, done = self.newlab(), self.newlab(), self.newlab()
        a.alu_imm("cmp", RCX, lanes)
        a.jcc(CC["l"], tail)
        a.align16()
        a.label(top)
        V(0x10, 0, 0, mem=(RAX, 0), pp=0)
        body()
        V(0x11, 0, 0, mem=(RDX, 0), pp=0)
        a.alu_imm("add", RAX, step)
        a.alu_imm("add", RDX, step)
        a.alu_imm("sub", RCX, lanes)
        a.alu_imm("cmp", RCX, lanes)
        a.jcc(CC["ge"], top)
        a.label(tail)
        a.alu("test", RCX, RCX)
        a.jcc(CC["le"], done)
        if sse:
            mv = [0x0F, 0x10], [0x0F, 0x11]
            pre = (0xF3,) if es == 4 else (0xF2,)
            a.raw_rr([0x0F, 0x57], 0, 0, w=False)             # xorps xmm0: the unused lanes 0
            a.raw_rm([0x0F, 0x11], 0, RBP, MB, w=False)
            for j in range(lanes - 1):                        # x[j], j < rcx, to the buffer
                skip = self.newlab()
                a.alu_imm("cmp", RCX, j + 1)
                a.jcc(CC["l"], skip)
                a.raw_rm(mv[0], 1, RAX, es * j, w=False, pre=pre)
                a.raw_rm(mv[1], 1, RBP, MB + es * j, w=False, pre=pre)
                a.label(skip)
            a.raw_rm([0x0F, 0x10], 0, RBP, MB, w=False)
            body()
            a.raw_rm([0x0F, 0x11], 0, RBP, MB, w=False)
            for j in range(lanes - 1):
                skip = self.newlab()
                a.alu_imm("cmp", RCX, j + 1)
                a.jcc(CC["l"], skip)
                a.raw_rm(mv[0], 1, RBP, MB + es * j, w=False, pre=pre)
                a.raw_rm(mv[1], 1, RDX, es * j, w=False, pre=pre)
                a.label(skip)
        else:
            a.mov_rr(8, RCX)                                  # the mask: lanes j < rcx
            for j in range(lanes):
                a.mov_imm(RCX, 0)
                a.alu_imm("cmp", 8, j)
                a.raw_rr([0x0F, 0x9F], 0, RCX, w=False)       # setg cl
                a.raw_rr([0xF7], 3, RCX)                      # neg rcx
                a.store(RBP, MB + es * j, RCX, es)
            a.mov_rr(RCX, 8)
            V(0x10, 9, 0, mem=(RBP, MB))
            mm_ld, mm_st = (0x2C, 0x2E) if es == 4 else (0x2D, 0x2F)
            V(mm_ld, 0, 9, mem=(RAX, 0), pp=1, mm=2)          # vmaskmovp? ymm0, ymm9, [x]
            body()
            V(mm_st, 0, 9, mem=(RDX, 0), pp=1, mm=2)          # vmaskmovp? [r], ymm9, ymm0
        a.label(done)
        if not sse:
            a.vzeroupper()

    def vun_kernel_d(self, ins, fn, n, x, r, sse=False):
        """vun_kernel's float64 forms, 4 lanes a step: the same steps as apsi_tensor.c's vexp / vexpm1 / vtanh
        (range reduction by ln 2 in two parts, expm1 of the rest by Taylor to r^14, 2^k into the exponent)"""
        a = self.a
        t = self.slots[("tmp", id(ins))]
        SAVE, R8S, CB = t, t + 224, t + 256
        names = list(self._VUN_D) + ["absm", "sign", "bias", "bias1"]
        C = {k: CB + 32 * i for i, k in enumerate(names)}
        MB = CB + 32 * len(names)
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x11], k, RBP, SAVE + 16 * (k - 2), w=False)
        a.store(RBP, R8S, 8)
        bits = {k: struct.unpack("<Q", struct.pack("<d", v))[0] for k, v in self._VUN_D.items()}
        bits.update(absm=0x7FFFFFFFFFFFFFFF, sign=0x8000000000000000, bias=1023, bias1=1022)
        for k in names:
            a.mov_imm(RAX, bits[k])
            a.store(RBP, C[k], RAX)
            self._vconst(C[k], sse, 8)
        self.int_into(RCX, n)
        a.store(RBP, t + 248, RCX)
        self.int_into(RAX, x)
        a.store(RBP, t + 240, RAX)
        self.int_into(RDX, r)
        a.load(RAX, RBP, t + 240)
        a.load(RCX, RBP, t + 248)

        V0 = self._vemit(sse)

        def V(op, d, s1, s2=0, mem=None, pp=1, mm=1, imm=None):   # (packed double: 66)
            V0(op, d, s1, s2, mem=mem, pp=pp, mm=mm, imm=imm)

        def K(k):
            return (RBP, C[k])

        def ld(d, k):
            V(0x10, d, 0, mem=K(k))

        def core(d, w, bias):                                 # ymm_d = xc -> e = expm1(r), ymm_w = k, ymm_w+3 = 2^k
            # (bias "bias1": 2^(k - 1), for k up to 1024)
            V(0x59, w, d, mem=K("log2e"))                     # k = rint(xc log2 e)
            V(0x09, w, 0, w, mm=3, imm=0)                     # vroundpd
            V(0x59, w + 1, w, mem=K("l1"))                    # r = (xc - k l1) - k l2
            V(0x5C, d, d, w + 1)
            V(0x59, w + 1, w, mem=K("l2"))
            V(0x5C, d, d, w + 1)
            V(0x59, w + 2, d, d)                              # r r
            ld(w + 1, "c14")
            for i in range(13, 2, -1):
                V(0x59, w + 1, w + 1, d)
                V(0x58, w + 1, w + 1, mem=K("c%d" % i))
            V(0x59, w + 1, w + 1, d)
            V(0x58, w + 1, w + 1, mem=K("half"))
            V(0x59, w + 1, w + 2, w + 1)                      # e = r + r r p
            V(0x58, d, d, w + 1)
            V(0xE6, w + 3, 0, w, pp=3)                        # 2^k: vcvtpd2dq xmm, ymm; vpmovsxdq; + 1023; << 52
            V(0x25, w + 3, 0, w + 3, mm=2)
            V(0xD4, w + 3, w + 3, mem=K(bias))
            V(0x73, 6, w + 3, w + 3, imm=52)

        def vexp(d, w):                                       # exp(ymm_d); ymm_w .. w+3 and ymm_m scratch
            m = w + 4
            V(0x28, m, 0, d)                                  # (x kept)
            ld(w, "hi_exp")                                   # xc = min(709.78, max(-708, x)) (NaN stays)
            V(0x5D, d, w, d)
            ld(w, "lo708")
            V(0x5F, d, w, d)
            core(d, w, "bias1")
            V(0x58, d, d, mem=K("one"))                       # (e + 1) 2^(k - 1) 2
            V(0x59, d, d, w + 3)
            V(0x59, d, d, mem=K("two"))
            V(0xC2, w, m, mem=K("inf_at"), imm=0x1E)          # x > 709.78: inf
            ld(w + 1, "inf")
            V(0x4B, d, d, w + 1, mm=3, imm=w << 4)            # vblendvpd
            V(0xC2, w, m, mem=K("zero_at"), imm=0x11)         # x < -745.2: 0
            V(0x55, d, w, d)
            V(0xC2, w, m, m, imm=3)                           # NaN: x
            V(0x4B, d, d, m, mm=3, imm=w << 4)

        def vexpm1(d, w):                                     # expm1(ymm_d), as vexpm1 (x is finite here)
            ld(w, "hi")
            V(0x5D, d, w, d)
            ld(w, "lo60")
            V(0x5F, d, w, d)
            core(d, w, "bias")
            V(0x28, w + 1, 0, d)                              # k == 0: e; else (e + 1) 2^k - 1
            V(0x58, w + 1, w + 1, mem=K("one"))
            V(0x59, w + 1, w + 1, w + 3)
            V(0x5C, w + 1, w + 1, mem=K("one"))
            V(0x57, w + 2, w + 2, w + 2)
            V(0xC2, w, w, w + 2, imm=4)                       # k != 0 (NEQ_UQ)
            V(0x4B, d, d, w + 1, mm=3, imm=w << 4)

        def body():                                           # ymm0 = f(ymm0)
            if fn == 0:
                vexp(0, 4)
            elif fn == 2:
                V(0x57, 1, 1, 1)
                V(0x5C, 0, 1, 0)
                vexp(0, 4)
                V(0x58, 0, 0, mem=K("one"))
                ld(1, "one")
                V(0x5E, 0, 1, 0)
            else:                                             # t = -e / (e + 2), e = expm1(-2 min(|x|, 20))
                V(0x28, 1, 0, 0)
                V(0x54, 0, 0, mem=K("absm"))
                ld(2, "twenty")
                V(0x5D, 0, 2, 0)                              # (min(20, |x|): NaN stays)
                V(0x59, 0, 0, mem=K("neg2"))
                vexpm1(0, 4)
                V(0x58, 2, 0, mem=K("two"))
                V(0x57, 0, 0, mem=K("sign"))                  # -e
                V(0x5E, 0, 0, 2)
                V(0x54, 3, 1, mem=K("sign"))                  # x < 0: -t (x's sign bit flips t's)
                V(0x57, 0, 0, 3)
        self._vloop(V0, body, 8, sse, MB)
        a.load(8, RBP, R8S)
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x10], k, RBP, SAVE + 16 * (k - 2), w=False)

    def vun_kernel(self, ins, name, args):
        """r[i] = f(x[i]), i < n, float32, 8 lanes a step (apsi_tensor.c's unary loops): code = 1 + 2 f, f 0 exp,
        1 tanh, 2 sigmoid (code 2 f: float64, vun_kernel_d). exp as Cephes' expf (range reduction by ln 2, a degree-6 polynomial, 2^k into the
        exponent in two halves; above 88.72 inf, below -103.98 0, NaN kept); tanh: an odd polynomial below |x| 0.625, else
        1 - 2 / (exp(2|x|) + 1) with x's sign; sigmoid 1 / (1 + exp(-x)). The last n % 8 through a mask."""
        a = self.a
        code = int(name.rsplit(".", 1)[1])
        fn, sse = (code >> 1) & 3, bool(code & 64)            # (+ 64: the SSE4.1 form, 4 / 2 lanes)
        n, x, r = args
        if not code & 1:
            return self.vun_kernel_d(ins, fn, n, x, r, sse)
        t = self.slots[("tmp", id(ins))]
        SAVE, MASK, CB = t, t + 224, t + 256                  # xmm2-15 kept; the tail's mask; the constants
        names = list(self._VUN_K) + ["absm", "sign", "bias"]
        C = {k: CB + 32 * i for i, k in enumerate(names)}
        MB = CB + 32 * len(names)                             # (1088: the slot is 1280 bytes)
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x11], k, RBP, SAVE + 16 * (k - 2), w=False)
        a.store(RBP, MASK, 8)                                 # (r8 kept: in the mask's place until the end)
        bits = {k: struct.unpack("<I", struct.pack("<f", v))[0] for k, v in self._VUN_K.items()}
        bits.update(absm=0x7FFFFFFF, sign=0x80000000, bias=127)
        for k in names:                                       # each constant in all 8 lanes
            a.mov_imm(RAX, bits[k])
            a.store(RBP, C[k], RAX, 4)
            self._vconst(C[k], sse, 4)
        self.int_into(RCX, n)
        a.store(RBP, t + 248, RCX)
        self.int_into(RAX, x)
        a.store(RBP, t + 240, RAX)
        self.int_into(RDX, r)
        a.load(RAX, RBP, t + 240)
        a.load(RCX, RBP, t + 248)

        V = self._vemit(sse)

        def K(k):
            return (RBP, C[k])

        def vexp(d, w):                                       # ymm_d = exp(ymm_d); ymm_w .. w+3 scratch
            V(0x28, w + 3, 0, d, pp=0)                        # vmovaps: the argument, for inf / 0 / NaN
            V(0x5D, d, d, mem=K("hi"))                        # min, max: k stays in [-150, 128]
            V(0x5F, d, d, mem=K("lo"))
            V(0x59, w, d, mem=K("log2e"))                     # k = round(x log2 e)
            V(0x08, w, 0, w, pp=1, mm=3, imm=0)
            V(0x59, w + 1, w, mem=K("c1"))                    # x -= k c1; x -= k c2
            V(0x5C, d, d, w + 1)
            V(0x59, w + 1, w, mem=K("c2"))
            V(0x5C, d, d, w + 1)
            V(0x59, w + 2, d, d)                              # z = x x
            V(0x59, w + 1, d, mem=K("p0"))                    # the polynomial
            for c in ("p1", "p2", "p3", "p4"):
                V(0x58, w + 1, w + 1, mem=K(c))
                V(0x59, w + 1, w + 1, d)
            V(0x58, w + 1, w + 1, mem=K("p5"))
            V(0x59, w + 1, w + 1, w + 2)                      # y = p z + x + 1
            V(0x58, w + 1, w + 1, d)
            V(0x58, w + 1, w + 1, mem=K("one"))
            V(0x5B, w, 0, w, pp=1)                            # 2^k as 2^(k >> 1) 2^(k - (k >> 1)): (.. + 127) << 23
            V(0x72, 4, w + 2, w, pp=1, imm=1)                 # vpsrad ymm_w2, ymm_w, 1 (z no longer needed)
            V(0xFA, w, w, w + 2, pp=1)                        # vpsubd
            V(0xFE, w, w, mem=K("bias"), pp=1)
            V(0x72, 6, w, w, pp=1, imm=23)                    # vpslld ymm_w, ymm_w, 23
            V(0xFE, w + 2, w + 2, mem=K("bias"), pp=1)
            V(0x72, 6, w + 2, w + 2, pp=1, imm=23)
            V(0x59, d, w + 1, w)
            V(0x59, d, d, w + 2)                              # (so results below 2^-126 come out subnormal)
            V(0xC2, w, w + 3, mem=K("inf_at"), imm=0x1E)      # x > 88.72: inf (the constant's mask, all ones
            V(0x5F, w + 1, d, mem=K("inf_at"))                # ... ) : max(y, 88.72) then over the top
            V(0x59, w + 1, w + 1, mem=K("inf_at"))
            V(0x59, w + 1, w + 1, mem=K("inf_at"))
            V(0x4A, d, d, w + 1, pp=1, mm=3, imm=w << 4)      # vblendvps
            V(0xC2, w, w + 3, mem=K("zero_at"), imm=0x11)     # x < -103.98: 0
            V(0x55, d, w, d)                                  # vandnps: ~mask & y
            V(0xC2, w, w + 3, w + 3, imm=3)                   # NaN: x itself
            V(0x4A, d, d, w + 3, pp=1, mm=3, imm=w << 4)

        def body():                                           # ymm0 = f(ymm0)
            if fn == 0:
                vexp(0, 4)
            elif fn == 2:
                V(0x57, 1, 1, 1)                              # -x
                V(0x5C, 0, 1, 0)
                vexp(0, 4)
                V(0x58, 0, 0, mem=K("one"))
                V(0x10, 1, 0, mem=K("one"))
                V(0x5E, 0, 1, 0)
            else:
                V(0x28, 1, 0, 0)                              # ymm1 = x
                V(0x54, 2, 1, mem=K("absm"))                  # ymm2 = |x|
                V(0x59, 3, 1, 1)                              # small: x + x z (t0 z^4 + .. + t4), z = x x
                V(0x59, 0, 3, mem=K("t0"))
                for c in ("t1", "t2", "t3"):
                    V(0x58, 0, 0, mem=K(c))
                    V(0x59, 0, 0, 3)
                V(0x58, 0, 0, mem=K("t4"))
                V(0x59, 0, 0, 3)
                V(0x59, 0, 0, 1)
                V(0x58, 0, 0, 1)
                V(0x28, 8, 0, 0)                              # ymm8 = the small result
                V(0x10, 0, 0, mem=K("nine"))                  # big: e = exp(2 min(9, |x|))
                V(0x5D, 0, 0, 2)
                V(0x59, 0, 0, mem=K("two"))
                vexp(0, 4)
                V(0x58, 0, 0, mem=K("one"))                   # 1 - 2 / (e + 1), x's sign
                V(0x10, 3, 0, mem=K("two"))
                V(0x5E, 0, 3, 0)
                V(0x10, 3, 0, mem=K("one"))
                V(0x5C, 0, 3, 0)
                V(0x54, 3, 1, mem=K("sign"))
                V(0x56, 0, 0, 3)
                V(0xC2, 3, 2, mem=K("small"), imm=0x11)       # |x| < 0.625: the polynomial
                V(0x4A, 0, 0, 8, pp=1, mm=3, imm=3 << 4)
        self._vloop(V, body, 4, sse, MB)
        a.load(8, RBP, MASK)
        for k in range(2, 16):
            a.raw_rm([0x0F, 0x10], k, RBP, SAVE + 16 * (k - 2), w=False)

    def intrinsic(self, ins, name, args):
        a = self.a
        base = name.split(".")[1]
        if base == "anx" and name == "llvm.anx.cpuid":        # rbx is kept (cpuid writes it)
            t = self.slots[("tmp", id(ins))]
            a.store(RBP, t + 16, RBX)
            self.int_into(RAX, args[2])
            a.store(RBP, t + 24, RAX)
            self.int_into(RCX, args[1])
            self.int_into(RAX, args[0])
            a.e(0x0F, 0xA2)                                   # cpuid
            a.store(RBP, t, RAX, 4)
            a.store(RBP, t + 4, RBX, 4)
            a.store(RBP, t + 8, RCX, 4)
            a.store(RBP, t + 12, RDX, 4)
            a.load(RBX, RBP, t + 16, 8)
            a.load(RAX, RBP, t + 24, 8)
            self.copy_mem(RBP, t, RAX, 0, 16)
            return
        if base == "anx" and name.startswith("llvm.anx.gemmk."):
            return self.gemm_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.gemms."):
            return self.gemm_kernel(ins, name, args, strided=True)
        if base == "anx" and name.startswith("llvm.anx.gemmd."):
            return self.gemm_kernel(ins, name, args, strided=True, direct=True)
        if base == "anx" and name.startswith("llvm.anx.vdot."):
            return self.dot_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.axpy."):
            return self.axpy_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.dq8x4."):
            return self.dq8x4_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.dq8."):
            return self.dq8_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.vbin."):
            return self.vbin_kernel(ins, name, args)
        if base == "anx" and name.startswith("llvm.anx.vun."):
            return self.vun_kernel(ins, name, args)
        if base == "anx" and name.startswith(("llvm.anx.vop.", "llvm.anx.vsplat.", "llvm.anx.vcopy.", "llvm.anx.vsqrt.",
                                               "llvm.anx.vzero.", "llvm.anx.vmuladd.")):
            return self.vector_mem(name, args)
        if base == "anx" and name == "llvm.anx.sha256":
            return self.sha256_kernel(ins, args)
        if base == "anx" and name in ("llvm.anx.movsb", "llvm.anx.stosb"):   # rdi, rsi (or al), rcx
            self.int_into(RDI, args[0])
            if name.endswith("movsb"):
                self.int_into(RSI, args[1])
            else:
                self.int_into(RAX, args[1])
            self.int_into(RCX, args[2])
            if a.pending is not None:
                a.flush()
            a.e(0xF3, 0xA4) if name.endswith("movsb") else a.e(0xF3, 0xAA)
            return
        if base == "anx" and name == "llvm.anx.syscall":      # rax = number; rdi rsi rdx r10 r8 r9 (the
            for r, v in zip((RDI, RSI, RDX, 10, 8, 9), args[1:7]):   # kernel's order); rcx and r11 are lost
                self.int_into(r, v)
            self.int_into(RAX, args[0])
            if a.pending is not None:
                a.flush()
            a.e(0x0F, 0x05)                                   # syscall
            return self.put_int(ins)
        if base == "anx" and name == "llvm.anx.pause":
            if a.pending is not None:
                a.flush()
            a.b.extend([0xF3, 0x90])                          # pause
            return
        if base == "anx" and name == "llvm.anx.readfs":
            off = int(args[0].constant)
            if a.pending is not None:
                a.flush()
            a.b.extend([0x64, 0x48, 0x8B, 0x04, 0x25]); a.b.extend(struct.pack("<i", off))   # mov rax, fs:[off]
            return self.put_int(ins)
        if base == "anx" and name == "llvm.anx.readgs":
            off = int(args[0].constant)
            if a.pending is not None:
                a.flush()
            a.b.extend([0x65, 0x48, 0x8B, 0x04, 0x25]); a.b.extend(struct.pack("<i", off))   # mov rax, gs:[off]
            return self.put_int(ins)
        if base == "anx" and name == "llvm.anx.xgetbv":
            self.int_into(RCX, args[0])
            a.e(0x0F, 0x01, 0xD0)                             # xgetbv: edx:eax
            a.shift_imm("shl", RDX, 32)
            a._rr([0x89], RAX, RAX, w=False)                  # mov eax, eax (zero the top)
            a.alu("or", RAX, RDX)
            return self.put_int(ins)
        if base == "va_start":
            nint = sum(1 for x in self.fn.args if not _is_dbl(x.type))
            nflt = sum(1 for x in self.fn.args if _is_dbl(x.type))
            self.int_into(RAX, args[0])
            if self.win:                                      # char *: past the named arguments
                a.lea(RCX, RBP, 16 + 8 * len(self.fn.args))
                a.store(RAX, 0, RCX)
                return
            stacked = max(0, nint - 6) + max(0, nflt - 8)
            a.mov_imm(RCX, min(nint, 6) * 8)
            a.store(RAX, 0, RCX, 4)
            a.mov_imm(RCX, 48 + min(nflt, 8) * 16)
            a.store(RAX, 4, RCX, 4)
            a.lea(RCX, RBP, 16 + 8 * stacked)
            a.store(RAX, 8, RCX)
            a.lea(RCX, RBP, self.va_save)
            a.store(RAX, 16, RCX)
            return
        if base in ("sadd", "ssub", "smul", "uadd", "usub", "umul") and "with" in name:
            w = args[0].type.width
            if w != 64:
                raise Unsupported(f"{name}")
            x, y = args
            if base in ("sadd", "smul") and self.imm32(x) is not None and self.imm32(y) is None:
                x, y = y, x                                   # (commutative: the constant second)
            im = self.imm32(y)
            D = RAX
            if id(ins) in self.ovf and self.ovf[id(ins)][2] is not None:
                D = self.dest(self.ovf[id(ins)][2], "i")      # straight into the result's register
            elif id(ins) in self.split and self.split[id(ins)][0] is not None:
                D = self.dest(self.split[id(ins)][0], "i")
                if D == RCX:
                    D = RAX
            wx = self.where(x, "i")
            wy = self.where(y, "i") if im is None else None
            if wy is not None and wy[0] == "reg" and wy[1] == D and base in ("sadd", "smul") and \
                    not (wx is not None and wx[0] == "reg" and wx[1] == D):
                x, y, wx, wy = y, x, wy, wx                  # d already holds an operand: it becomes the first
            if wy is not None and wy[0] == "reg" and wy[1] == D:
                wy = None                                     # (y would be overwritten: through rcx)
            if im is not None and base == "smul" and wx is not None and wx[0] == "reg":
                a.raw_rr([0x69], D, wx[1])                    # imul d, x, imm32 (x stays)
                a.b.extend(struct.pack("<i", im))
            else:
                self.int_into(D, x)
            if im is not None and base == "smul" and wx is not None and wx[0] == "reg":
                pass
            elif im is not None and base in ("sadd", "ssub", "smul"):
                if base == "smul":
                    a.raw_rr([0x69], D, D)                    # imul d, d, imm32
                    a.b.extend(struct.pack("<i", im))
                else:
                    a.alu_imm("add" if base == "sadd" else "sub", D, im)
            else:
                ry = wy[1] if wy is not None and wy[0] == "reg" else None
                if ry is None:
                    self.int_into(RCX, y)
                    ry = RCX
                if base in ("sadd", "uadd"):
                    a.alu("add", D, ry)
                elif base in ("ssub", "usub"):
                    a.alu("sub", D, ry)
                elif base == "smul":
                    a.imul(D, ry)
                else:
                    raise Unsupported(name)
            if id(ins) in self.ovf:                           # jo straight to the failure block
                fail, ok, e0 = self.ovf[id(ins)]
                a.jcc(CC["o"], self.lab + "B" + fail.name)
                if e0 is not None:
                    self.put_int(e0, r=D)
                else:
                    a.store(RBP, self.slot(ins), D)
                return
            if id(ins) in self.split:
                e0, e1 = self.split[id(ins)]
                a.setcc(CC["o"], RCX)                         # (keeps the flags until it writes rcx)
                if e0 is not None:
                    self.put_int(e0, r=D)
                if e1 is not None:
                    self.put_int(e1, r=RCX, clean=True)
                return
            a.setcc(CC["o"] if base[0] == "s" else CC["b"], RCX)   # (setcc keeps the flags until it writes rcx)
            d = self.slot(ins)
            a.store(RBP, d, RAX)
            a.store(RBP, d + 8, RCX, 1)
            return
        if base == "sqrt" and _is_dbl(ins.type):
            w = self.where(args[0], "x")
            src = w[1] if w is not None and w[0] == "reg" else None
            if src is None:
                self.dbl_into(1, args[0])
                src = 1
            d = self.dest(ins, "x")
            a.sse("sqrt", d, src)
            self.put_dbl(ins, d)
            return
        if base == "fabs" and _is_dbl(ins.type):
            self.dbl_into(0, args[0])
            a.movq_r_x(RAX, 0)
            a.mov_imm(RCX, (1 << 63) - 1)
            a.alu("and", RAX, RCX)
            a.movq_x_r(0, RAX)
            return self.put_dbl(ins)
        if base in ("sqrt", "fabs") and _is_flt(ins.type):     # (single: sqrtss; else exact in double, rounded)
            self.dbl_into(0, args[0])
            if base == "sqrt":
                a.sse("sqrt", 0, 0, single=_F32N)
                if not _F32N:
                    a.round_f32(0)
            else:
                a.movq_r_x(RAX, 0)
                a.mov_imm(RCX, 0x7FFFFFFF if _F32N else (1 << 63) - 1)
                a.alu("and", RAX, RCX)
                a.movq_x_r(0, RAX)
            return self.put_dbl(ins)
        if base in ("ctlz", "cttz", "ctpop", "bswap") and _scalar_int(ins.type):
            w = ins.type.width
            self.int_into(RAX, args[0])
            if w < 64:
                self.mask(RAX, w)
            if base == "ctpop":
                a._rr([0x0F, 0xB8], RAX, RAX, w=True, pre=(0xF3,))   # popcnt rax, rax
            elif base == "bswap":
                if w == 16:
                    a.raw_rr([0xC1], 0, RAX, w=False, pre=(0x66,))     # rol ax, 8
                    a.e(8)
                else:
                    a.e(0x48 if w == 64 else 0x40, 0x0F, 0xC8)          # bswap rax / eax
                self.mask(RAX, w)
            else:
                a.mov_imm(RCX, 127 if base == "ctlz" else 64)   # (the value for 0)
                a._rr([0x0F, 0xBD if base == "ctlz" else 0xBC], RAX, RAX, w=True)   # bsr / bsf rax, rax
                a.cmov(CC["e"], RAX, RCX)
                if base == "ctlz":                            # 63 - index (0: 63 - 127 = -64 -> 64)
                    a.mov_rr(RCX, RAX)
                    a.mov_imm(RAX, 63)
                    a.alu("sub", RAX, RCX)
                    if w < 64:
                        a.alu_imm("sub", RAX, 64 - w)
                elif w < 64:
                    a.mov_imm(RCX, w)
                    a.alu_imm("cmp", RAX, w)
                    a.cmov(CC["a"], RAX, RCX)
            return self.put_int(ins)
        if base == "frameaddress":
            a.mov_rr(RAX, RBP)
            return self.put_int(ins)
        if base in ("lifetime", "assume", "dbg", "experimental", "stacksave", "stackrestore", "prefetch"):
            if base == "stacksave":
                a.mov_rr(RAX, RSP)
                return self.put_int(ins)
            return
        if base in ("memcpy", "memmove", "memset"):
            return self.c_call(base, args[:3], ins)
        if base in _CFUN and _is_dbl(ins.type):
            return self.c_call(_CFUN[base], args, ins)
        raise Unsupported(f"intrinsic {name}")


# --------------------------------------------------------------------------------------------- object files
_TRACE = __import__("os").environ.get("APSI_X64_TRACE")              # each function's name as it starts
_TRACE_TO = __import__("sys").stderr
_COAL = __import__("os").environ.get("APSI_X64_COAL", "1") != "0"
_BIG = int(__import__("os").environ.get("APSI_X64_BIG", "4000"))    # instructions: above it, the quick passes (600 before: converted Python's loops, as nbody, missed inlining and ran at 0.4x CPython)
# (for C code: the runtime's long functions are not hot loops; Apsi's own machine-code functions are, so they get
# every pass up to a much larger size)
_BIG_APSI = int(__import__("os").environ.get("APSI_X64_BIG_APSI", "12000"))


def _optimized(module, f, bodies, win, labels, avx, cconv_guess, c_code, opt):
    """f through the passes (a converted copy; f itself is not changed)"""
    import os as _os
    from .x64opt import convert, optimize
    rt = _returns_twice(f)                                    # setjmp: a second return sees memory as it is then
    big = sum(len(b.instructions) for b in f.blocks) > (
        int(_os.environ.get("APSI_X64_BIG", _BIG)) if c_code else _BIG_APSI)
    g = optimize(convert(f), bodies, quick=big) if opt and not rt else f   # inlining, mem2reg, folding, GVN, LICM
    va = getattr(getattr(f, "function_type", None), "var_arg", False)
    if opt and not rt and not big and not va and _os.environ.get("APSI_X64_PICK", "1") != "0":
        g = _pick(module, f, g, bodies, win, labels, avx, cconv_guess)
    if rt:
        g._anx_returns_twice = True
    if va:
        g._anx_variadic = True
    if opt and not rt:
        from .x64opt import strip_ptr_casts
        strip_ptr_casts(g)
    return g


def _merge_asm(asm, sub):
    """one function's code (assembled on its own) appended to the module's"""
    o = len(asm.b)
    asm.b.extend(sub.b)
    for k, v in sub.labels.items():
        asm.labels[k] = v + o
    asm.fix.extend((p + o, lab) for p, lab in sub.fix)
    asm.relocs.extend((p + o, sym, kind) for p, sym, kind in sub.relocs)
    cf = getattr(sub, "cfix", None)
    if cf:
        asm.cfix = getattr(asm, "cfix", [])
        asm.cfix.extend((p + o, bits) for p, bits in cf)


# off unless asked for (APSI_X64_FNCACHE=1 or a folder): its key has missed a dependency more than once (a struct's
# layout, a string literal's contents, and one more not found yet: tests/test_x64.py seed 7 got another program's
# code); the program's parts and whole programs are still cached by their full text
_FNCACHE_DIR = (os.path.join(os.path.expanduser("~"), ".apsi", "native-cache", "fn")
                if os.environ.get("APSI_X64_FNCACHE", "0") == "1" else
                os.environ["APSI_X64_FNCACHE"] if os.environ.get("APSI_X64_FNCACHE", "0") not in ("0", "1") else "")
_SRC_HASH = None


def _src_hash():
    """the code generator's own sources and knobs: a change to them makes every cached function again"""
    global _SRC_HASH
    if _SRC_HASH is None:
        import hashlib
        h = hashlib.sha256()
        d = os.path.dirname(os.path.abspath(__file__))
        for n in ("x64.py", "x64opt.py"):
            try:
                with open(os.path.join(d, n), "rb") as fh:
                    h.update(fh.read())
            except OSError:
                h.update(n.encode())
        h.update("".join(f"{k}={v};" for k, v in sorted(os.environ.items()) if k.startswith("APSI_X64_") and k not in ("APSI_X64_FNCACHE", "APSI_X64_JOBS", "APSI_X64_SPAWN")).encode())
        _SRC_HASH = h.hexdigest()
    return _SRC_HASH


class _FnCache:
    """machine code of single functions kept between builds (C code: a program built again after an edit makes
    only the functions whose text, or the text of a function they may inline, changed). The key is the function's
    IR text with that of every module function it calls, directly or not; the code is stored with the module's
    function labels by name, so it fits a module whose functions are other objects"""

    def __init__(self, fns, flags):
        import hashlib
        import pickle                                         # (both, or no cache: a program with no Python)
        self.h = hashlib
        self.pk = pickle
        self.fns = fns
        self.base = _src_hash() + repr(flags)
        self.text, self.key1 = {}, {}
        self.id2name = {id(f): f.name for f in fns}
        self.name2id = {f.name: id(f) for f in fns}
        os.makedirs(_FNCACHE_DIR, exist_ok=True)

    def _text(self, f):
        t = self.text.get(id(f))
        if t is None:
            t = self.text[id(f)] = str(f)
        return t

    def _key1(self, f):
        k = self.key1.get(id(f))
        if k is not None:
            return k
        seen, work, parts, ctx = {id(f)}, [f], [], set()
        while work:                                           # every module function reachable through calls
            x = work.pop()
            parts.append(self._text(x))
            ctx.add(f"{x.name}:{x.linkage}")
            for b in x.blocks:
                for i in b.instructions:
                    for o in ([v for v, _ in i.incomings] if i.opname == "phi" else i.operands):
                        tn = _tn(o)
                        if tn == "Function" and getattr(o, "blocks", None) and id(o) not in seen:
                            seen.add(id(o))
                            work.append(o)
                        elif tn in ("Function", "GlobalVariable") and id(o) not in seen:
                            # what the code depends on outside the text: whether a function or a global is this
                            # module's own (called / addressed directly) or another's, and a constant's contents
                            seen.add(id(o))
                            ini = getattr(o, "initializer", None)
                            ctx.add(f"{o.name}:{tn}:{getattr(o, 'linkage', '')}:{bool(getattr(o, 'blocks', None))}:"
                                    f"{getattr(o, 'value_type', '')}:{getattr(o, 'align', '')}:"
                                    f"{ini is not None}:{getattr(o, 'global_constant', False)}:"
                                    f"{self._init_text(o, ini)}")
        h = self.h.sha256(self.base.encode())
        h.update(parts[0].encode())
        for t in sorted(parts[1:]):
            h.update(t.encode())
        for t in sorted(ctx):
            h.update(t.encode())
        h.update(self._types(parts, f).encode())
        h.update(self._globals_named(parts, f, seen).encode())
        k = self.key1[id(f)] = h.hexdigest()[:32]
        return k

    def _init_text(self, o, ini):
        """a global's initial contents: they are in the code's key whether or not the global is marked constant
        (a C string literal, a table: the same text with other contents is other code)"""
        data = getattr(o, "_anx_data", None)
        if data is not None:
            return self.h.sha256(bytes(data)).hexdigest()[:16] + repr(getattr(o, "_anx_relocs", None) and
                                                                     [(a, getattr(t, "name", ""), c) for a, t, c in o._anx_relocs])
        if ini is None:
            return ""
        t = str(ini)
        return t if len(t) < 256 else self.h.sha256(t.encode()).hexdigest()[:16]

    def _globals_named(self, parts, f, seen):
        """the globals the texts name anywhere (inside constant expressions too: a string literal's address is a
        constant gep of @".str.N", not an operand of its own), with their contents"""
        import re
        gl = getattr(getattr(f, "module", None), "globals", None) or {}
        out = []
        for n in sorted({m for t in parts for m in re.findall(r'@"([^"]+)"', t)}):
            o = gl.get(n)
            if o is None or _tn(o) != "GlobalVariable":
                continue
            out.append(f"{n}:{getattr(o, 'value_type', '')}:{getattr(o, 'linkage', '')}:"
                       f"{self._init_text(o, getattr(o, 'initializer', None))}")
        return ";".join(out)

    def _types(self, parts, f):
        """the bodies of the named structs the texts use (a struct that changed while a function's text did not:
        its fields' offsets moved), nested ones too"""
        import re
        types = getattr(getattr(getattr(f, "module", None), "context", None), "identified_types", None) or {}
        names, out, work = set(), [], []
        for t in parts:
            work += re.findall(r'%"([^"]+)"', t)
        while work:
            n = work.pop()
            if n in names:
                continue
            names.add(n)
            ty = types.get(n)
            if ty is None or ty.elements is None:
                out.append(f"{n}=opaque")
                continue
            body = ",".join(str(e) for e in ty.elements)
            out.append(f"{n}={'<' if ty.packed else ''}{body}")
            work += re.findall(r'%"([^"]+)"', body)
        return ";".join(sorted(out))

    def _path(self, k, ext):
        return os.path.join(_FNCACHE_DIR, k[:2], k + ext)

    def _read(self, path):
        import pickle
        try:
            with open(path, "rb") as fh:
                return pickle.load(fh)
        except Exception:                                     # noqa: BLE001 - missing or unreadable: made again
            return None

    def _write(self, path, obj):
        import pickle
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(obj, fh, protocol=4)
            os.replace(tmp, path)
        except OSError:
            pass

    def meta(self, f):
        return self._read(self._path(self._key1(f), ".m"))

    def save_meta(self, f, m):
        self._write(self._path(self._key1(f), ".m"), m)

    def sig(self, f, own_c, m, by_name, cconv):
        names = sorted(set((m or {}).get("calls", [])) | set((m or {}).get("addr", [])))
        flags = ",".join(f"{n}:{int(id(by_name[n]) in cconv)}" for n in names if n in by_name)
        return self.h.sha256(f"{self._key1(f)}|{int(own_c)}|{flags}".encode()).hexdigest()[:32]

    def _canon(self, lab):                                    # F<id>_rest -> \x01<name>\x02rest
        if lab.startswith("F"):
            j = lab.find("_")
            if j > 1 and lab[1:j].isdigit():
                n = self.id2name.get(int(lab[1:j]))
                if n is not None:
                    return "\x01" + n + "\x02" + lab[j + 1:]
        return lab

    def _uncanon(self, lab):
        if lab.startswith("\x01"):
            n, _, rest = lab[1:].partition("\x02")
            k = self.name2id.get(n)
            return None if k is None else f"F{k}_{rest}"
        return lab

    def load_code(self, f, sig):
        d = self._read(self._path(sig, ".c"))
        if d is None:
            return None
        a = Asm()
        a.b = bytearray(d["b"])
        try:
            a.labels = {self._uncanon(k): v for k, v in d["labels"].items()}
            a.fix = [(p, self._uncanon(l)) for p, l in d["fix"]]
        except Exception:                                     # noqa: BLE001
            return None
        if None in a.labels or any(l is None for _, l in a.fix):
            return None
        a.relocs = list(d["relocs"])
        if d["cfix"]:
            a.cfix = list(d["cfix"])
        return a

    def save_code(self, f, sig, a):
        self._write(self._path(sig, ".c"), {"b": bytes(a.b), "labels": {self._canon(k): v for k, v in a.labels.items()},
                                            "fix": [(p, self._canon(l)) for p, l in a.fix],
                                            "relocs": list(a.relocs), "cfix": list(getattr(a, "cfix", []))})


def _cpython():
    """running in Python itself, not converted to Apsi (anx_cc, apsi_native): worker processes and the function
    cache (pickle, hashlib) need it"""
    import sys
    return getattr(getattr(sys, "implementation", None), "name", None) == "cpython"


def _jobs(can_spawn=False):
    """worker processes for one module's functions: every processor (APSI_X64_JOBS), none inside a worker; without
    fork (Windows) only when the module can be made again from its C file"""
    if not _cpython():
        return 1                                              # converted to Apsi (anx_cc, apsi_native): one process
    try:
        import multiprocessing as mp
    except Exception:                                         # noqa: BLE001 - a program with no Python (apsi_native):
        return 1                                              # one process
    try:
        n = int(os.environ.get("APSI_X64_JOBS") or 0) or (os.cpu_count() or 1)
    except ValueError:
        n = 1
    if mp.current_process().daemon or ("fork" not in mp.get_all_start_methods() and not can_spawn):
        n = 1
    return max(1, min(n, 32))


_W = None                                                     # the forked workers' view of the module


def _compile_one(k):
    """one function: the passes and its machine code, assembled on its own (in a worker or here)"""
    module, f, bodies, win, labels, avx, cconv, c_code, opt, fma = _W[0], _W[1][k], *_W[2:]
    g = _optimized(module, f, bodies, win, labels, avx, cconv, c_code, opt)
    calls, addr = set(), set()
    for b in g.blocks:
        for i in b.instructions:
            c = getattr(i, "callee", None) if i.opname == "call" else None
            if c is not None and getattr(c, "blocks", None):
                calls.add(c.name)
            for o in ([v for v, _ in i.incomings] if i.opname == "phi" else i.operands):
                if _tn(o) == "Function" and getattr(o, "blocks", None):
                    addr.add(o.name)
    if id(f) in cconv:
        g.linkage = "external"
    sub = Asm()
    fg = FnGen(module, g, sub, win, labels, lab=f"F{id(f)}_", avx=avx, cconv=cconv, fma=fma)
    fg.c_code = c_code
    fg.gen()
    if sub.pending is not None:
        sub.flush()
    id2n = _W_NAMES                                           # labels by function name: a spawned worker's
                                                              # functions are other objects than the parent's
    def canon(lab):
        if lab.startswith("F"):
            j = lab.find("_")
            if j > 1 and lab[1:j].isdigit() and int(lab[1:j]) in id2n:
                return "\x01" + id2n[int(lab[1:j])] + "\x02" + lab[j + 1:]
        return lab
    return (bytes(sub.b), {canon(k): v for k, v in sub.labels.items()}, [(q, canon(l)) for q, l in sub.fix],
            sub.relocs, getattr(sub, "cfix", []), {"calls": sorted(calls), "addr": sorted(addr)})


def _prep(module, win, opt):
    """what every function's compilation shares: the module's functions, their labels, the inlinable bodies and the
    calling convention of each (fixed before any is compiled, so each compiles on its own): the C one for
    exported, variadic and address-taken functions and for internal ones that pass only numbers"""
    fns = [f for f in module.functions if f.blocks]
    labels = {id(f): f"F{id(f)}_@start" for f in fns}
    bodies = {}
    if opt:
        from .x64opt import convert, simplify

        class _Bodies(dict):                           # the module's own functions, converted when inlined
            def __init__(self, fs):
                super().__init__()
                self.fs = {id(f): f for f in fs if f.linkage in ("internal", "private")
                           and not getattr(getattr(f, "function_type", None), "var_arg", False)
                           and not _returns_twice(f)}             # (va_start and setjmp need their own frame)

            def __contains__(self, k):
                if k in self.fs and not dict.__contains__(self, k):
                    try:
                        b = convert(self.fs[k])
                        simplify(b)
                        self[k] = b
                    except Exception:                  # noqa: BLE001 - not inlined then
                        self.fs.pop(k)
                return dict.__contains__(self, k)
        bodies = _Bodies(fns)
    data_globals = [g for g in module.global_values if _tn(g) == "GlobalVariable" and not (
        g.name in ("apsi_err", "apsi_native_stack_floor") and g.initializer is None and
        getattr(g, "_anx_data", None) is None)]
    addr_taken = set()
    for gv in data_globals:                                   # functions whose address is in data: called from C
        for _, tgt, _ in getattr(gv, "_anx_relocs", []):
            if _tn(tgt) == "Function" and getattr(tgt, "blocks", None):
                addr_taken.add(id(tgt))
    called = set()
    for f in fns:                                             # (a called function counts too, as it always did:
        for b in f.blocks:                                    # the C convention between the module's functions)
            for i in b.instructions:
                ops = [v for v, _ in i.incomings] if i.opname == "phi" else list(i.operands)
                c = getattr(i, "callee", None) if i.opname == "call" else None
                for o in ops:
                    if _tn(o) == "Function" and getattr(o, "blocks", None):
                        (called if o is c else addr_taken).add(id(o))
                if c is not None and _tn(c) == "Function" and getattr(c, "blocks", None):
                    called.add(id(c))
    cconv = set(addr_taken) | called
    for f in fns:
        if getattr(getattr(f, "function_type", None), "var_arg", False) or f.linkage not in ("internal", "private") \
                or _regs_only(f, win):
            cconv.add(id(f))
    return fns, labels, bodies, data_globals, addr_taken, cconv


_W_NAMES = {}


def _winit(src, win, avx, fma, c_code, opt):
    """a spawned worker (no fork: Windows): the module made again from its C, then as in the parent"""
    global _W, _W_NAMES
    from ..anxc import compile_file
    m = compile_file(src["path"], target=src.get("target"), include_dirs=src.get("include_dirs", ()),
                     defines=src.get("defines"))
    fns, labels, bodies, _, _, cconv = _prep(m, win, opt)
    _W = (m, fns, bodies, win, labels, avx, cconv, c_code, opt, fma)
    _W_NAMES = {id(f): f.name for f in fns}


def compile_module(module, exported, fmt="elf", avx=False, fma=False, c_code=False, src=None):
    """bytes of an object file with the module's functions; `exported`: {function name: symbol} of the global
    symbols (the module's other functions are local). The functions are compiled side by side in worker
    processes (one per processor), in waves: the exported ones, then what they still call after inlining."""
    global _W, _W_NAMES
    if getattr(module, "anx_avx", False):                     # #pragma anx avx / avx1: the file is only run where
        avx, fma = True, getattr(module, "anx_fma", False)    # AVX2 and FMA / AVX are (the runtime checks first)
    win = fmt == "coff"
    asm = Asm()
    import os as _os
    opt = _os.environ.get("APSI_X64_OPT", "1") != "0"
    fns, labels, bodies, data_globals, addr_taken, cconv = _prep(module, win, opt)
    asm.names = {f"F{id(f)}_@start": f.name for f in fns}
    by_name = {f.name: f for f in fns}
    starts = {}
    order = [f for f in fns if f.linkage not in ("internal", "private")] if opt else list(fns)
    for f in fns:
        if id(f) in addr_taken and f not in order and opt:
            order.append(f)
    try:
        fc = _FnCache(fns, (fmt, avx, fma, c_code)) if (opt and c_code and _FNCACHE_DIR and _cpython()) else None
    except Exception:                                         # noqa: BLE001 - (a program with no Python, as
        fc = None                                             # apsi_native: no hashlib there) no cache
    idx = {id(f): k for k, f in enumerate(fns)}
    code = {}                                                 # id(f) -> (bytes, labels, fix, relocs, cfix)
    _W = (module, fns, bodies, win, labels, avx, cconv, c_code, opt, fma)
    _W_NAMES = {id(f): f.name for f in fns}
    name2id = {f.name: id(f) for f in fns}

    def uncanon(lab):
        if lab.startswith("\x01"):
            n, _, rest = lab[1:].partition("\x02")
            return f"F{name2id[n]}_{rest}"
        return lab
    jobs = _jobs(src is not None)
    pool = None
    seen = {id(f) for f in order}
    wave = list(order)
    try:
        while wave:
            todo, metas = [], {}
            for f in wave:
                hit = None
                if fc is not None:
                    m = fc.meta(f)
                    if m is not None:
                        hit = fc.load_code(f, fc.sig(f, id(f) in cconv, m, by_name, cconv))
                        if hit is not None:
                            code[id(f)] = hit
                            metas[id(f)] = m
                if hit is None:
                    todo.append(f)
            if todo:
                if jobs > 1 and len(todo) > 1 and pool is None and sum(
                        sum(len(b.instructions) for b in f.blocks) for f in todo) > 400:
                    import multiprocessing as mp
                    if "fork" in mp.get_all_start_methods() and os.environ.get("APSI_X64_SPAWN") != "1":
                        pool = mp.get_context("fork").Pool(jobs)
                    else:                                     # (each worker makes the module again from its C)
                        pool = mp.get_context("spawn").Pool(jobs, initializer=_winit,
                                                            initargs=(src, win, avx, fma, c_code, opt))
                big_first = sorted(todo, key=lambda f: -sum(len(b.instructions) for b in f.blocks))
                ks = [idx[id(f)] for f in big_first]
                res = pool.map(_compile_one, ks, chunksize=1) if pool is not None and len(ks) > 1 else \
                    [_compile_one(k) for k in ks]
                for f, r in zip(big_first, res):
                    a = Asm()
                    a.b, a.relocs = bytearray(r[0]), list(r[3])
                    a.labels = {uncanon(k): v for k, v in r[1].items()}
                    a.fix = [(q, uncanon(l)) for q, l in r[2]]
                    if r[4]:
                        a.cfix = list(r[4])
                    code[id(f)] = a
                    metas[id(f)] = r[5]
                    if fc is not None:
                        fc.save_meta(f, r[5])
                        fc.save_code(f, fc.sig(f, id(f) in cconv, r[5], by_name, cconv), a)
            nxt = []
            for f in wave:                                    # what they call after inlining: the next wave
                for nme in metas[id(f)]["calls"] + metas[id(f)]["addr"]:
                    c = by_name.get(nme)
                    if c is not None and id(c) not in seen:
                        seen.add(id(c))
                        order.append(c)
                        nxt.append(c)
            wave = nxt
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        _W = None
    for f in order:
        starts[f.name] = len(asm.b)
        sub = code[id(f)]
        sub.names = asm.names
        _merge_asm(asm, sub)
        while len(asm.b) % 16:
            asm.b.append(0xCC)
    asm.finish()
    syms = {sym: starts[n] for n, sym in exported.items()}
    if data_globals or any(f.linkage in ("internal", "private") and f.name in starts for f in fns):
        local_fns = {f.name: starts[f.name] for f in order if f.name in starts and f.name not in exported}
        if win:
            for pos, sym, kind in asm.relocs:
                if kind == "gotpc":
                    asm.b[pos - 2] = 0x8D                     # mov r,[rip+x] -> lea r,[rip+x]
            return _coff_full(bytes(asm.b), syms, local_fns, asm.relocs, _data_of(data_globals))
        return _elf_full(bytes(asm.b), syms, local_fns, asm.relocs, _data_of(data_globals))
    if win:
        for pos, sym, kind in asm.relocs:                   # COFF: data by address (static link), not the GOT
            if kind == "gotpc":
                asm.b[pos - 2] = 0x8D                         # mov r,[rip+x] -> lea r,[rip+x]
        return _coff(bytes(asm.b), syms, asm.relocs)
    return _elf(bytes(asm.b), syms, asm.relocs)


def has_fma():
    """fused multiply-add is used: asked for (APSI_X64_FMA=1; off by default, since a fused a*b+c rounds once and so
    prints different last digits than the same program run elsewhere) and this processor runs FMA3"""
    if os.environ.get("APSI_X64_FMA") != "1":
        return False
    return cpu_fma()


_CPU_FMA = []


def cpu_fma():
    """this processor (and its operating system) runs FMA3"""
    if _CPU_FMA:
        return _CPU_FMA[0]
    _CPU_FMA.append(_cpu_fma())
    return _CPU_FMA[0]


def _cpu_fma():
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
                for ln in fh:
                    if ln.startswith("flags"):
                        f = ln.split()
                        return "fma" in f and "avx" in f
        if os.name == "nt":
            import ctypes
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))   # AVX2 (FMA3 comes with it)
    except Exception:                                         # noqa: BLE001
        return False
    return False


def _cost(module, f, g, win, labels, avx, cconv):
    """an estimate of g's running time: the machine code of each block (bytes: spills and reloads show as
    longer code), 8 times more for each loop around it; None when it cannot be compiled"""
    from .x64opt import loop_depths
    depth = loop_depths(g)
    lk = g.linkage
    if id(f) in cconv:
        g.linkage = "external"
    try:
        fg = FnGen(module, g, Asm(), win, labels, lab=f"T{id(g)}_", avx=avx, cconv=cconv)
        fg.gen()
    except Exception:                                         # noqa: BLE001 - this version cannot be used
        return None
    finally:
        g.linkage = lk
    total = 0.0
    at = fg.block_at
    for n in range(len(at) - 1):
        off, b = at[n]
        total += (at[n + 1][0] - off) * 8.0 ** min(depth.get(b, 0), 5)
    return total


def _pick(module, f, g, bodies, win, labels, avx, cconv):
    """passes help one function and hurt another (their effects do not add up): with each optional pass that
    changed g left out in turn, the version with the cheapest estimated loops is kept (ties: all passes)"""
    from .x64opt import convert, loop_depths, optimize
    tried = sorted(x for x in getattr(g, "optional_done", ()) if x != "if_convert")   # (branchless choices are kept:
    # code size says nothing of the branches the processor cannot predict, as the nearest of k centres)
    if not tried or not any(loop_depths(g).values()):
        return g
    best, best_cost = g, _cost(module, f, g, win, labels, avx, cconv)
    if best_cost is None:
        return g
    for p in tried:
        try:
            h = optimize(convert(f), bodies, skip_extra={p})
        except Exception:                                     # noqa: BLE001
            continue
        c = _cost(module, f, h, win, labels, avx, cconv)
        if c is not None and c < best_cost * 0.97:            # (clearly cheaper only)
            best, best_cost = h, c
    return best


def _returns_twice(f):
    for b in f.blocks:
        for i in b.instructions:
            if i.opname == "call":
                c = getattr(i, "callee", None)
                if c is not None and "returns_twice" in getattr(c, "attributes", ()):
                    return True
    return False


def _regs_only(f, win):
    """every argument fits a register of the C convention and the result is a number (or nothing)"""
    t = f.function_type if hasattr(f, "function_type") else f.type.pointee
    rt = t.return_type
    if not (_tn(rt) == "VoidType" or _is_dbl(rt) or _scalar_int(rt)):
        return False
    ni = nf = 0
    for a in f.args:
        if _is_dbl(a.type):
            nf += 1
        elif _scalar_int(a.type):
            ni += 1
        else:
            return False
    return ni + nf <= 4 if win else (ni <= 6 and nf <= 8)


def _data_of(globals_):
    """[(name, bytes, align, writable, local, defined, relocs [(offset, symbol, addend)])]"""
    out = []
    for g in globals_:
        local = g.linkage in ("internal", "private")
        data = getattr(g, "_anx_data", None)
        if data is None:
            init = g.initializer
            if init is None:
                out.append((g.name, b"", 1, True, False, False, [], getattr(g, "_anx_tls", False)))   # elsewhere
                continue
            c = init.constant
            n = size_align(g.value_type)[0]
            if c is None or str(init) == "zeroinitializer":
                data = bytes(n)
            elif isinstance(c, (bytes, bytearray)):
                data = bytes(c)
            elif isinstance(c, int) and _is_int(g.value_type):
                data = (c & ((1 << (8 * n)) - 1)).to_bytes(n, "little")
            else:
                raise Unsupported(f"the initializer of {g.name}")
        rel = [(off, tgt.name, add) for off, tgt, add in getattr(g, "_anx_relocs", [])]
        out.append((g.name, bytes(data), max(getattr(g, "align", None) or 1, 1), not g.global_constant, local,
                    True, rel, getattr(g, "_anx_tls", False)))
    return out


def _elf_full(text, syms, local_fns, relocs, datas):
    """an ELF object with .text, .data, .rodata, their relocations and symbols (local functions too, so that data
    can point at them)"""
    secs = {".data": bytearray(), ".rodata": bytearray(), ".tdata": bytearray()}
    where = {}                                                # symbol -> (section, offset)
    drel = {".data": [], ".rodata": [], ".tdata": []}
    undefined = set()
    tls_names = set()
    for name, data, align, writable, local, defined, rel, tls in datas:
        if tls:
            tls_names.add(name)
        if not defined:
            undefined.add(name)
            continue
        if tls and rel:
            raise Unsupported(f"addresses in the thread-local {name}")
        sec = ".tdata" if tls else ".data" if writable or rel else ".rodata"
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
    # sections: 1 .text, 2 .rela.text, 3 .data, 4 .rela.data, 5 .rodata, 6 .rela.rodata, 7 .symtab, 8 .strtab,
    # 9 .shstrtab, 10 .note.GNU-stack
    secidx = {".text": 1, ".data": 3, ".rodata": 5, ".tdata": 11}
    symtab = bytearray(24)
    index = {}
    for sec in (".text", ".data", ".rodata"):
        symtab += struct.pack("<IBBHQQ", 0, 3, 0, secidx[sec], 0, 0)              # STT_SECTION, local
    for n, off in local_fns.items():                                              # local functions
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x02, 0, 1, off, 0)
    for n, (sec, off, local, size) in where.items():
        if local:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x06 if sec == ".tdata" else 0x01, 0, secidx[sec], off, size)
    nlocal = len(symtab) // 24
    for n, off in syms.items():
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x12, 0, 1, off, 0)            # GLOBAL FUNC
    for n, (sec, off, local, size) in where.items():
        if not local:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x16 if sec == ".tdata" else 0x11, 0, secidx[sec], off,
                                  size)                                                    # GLOBAL OBJECT / TLS
    refs = {s for _, s, _ in relocs} | {s for r in drel.values() for _, s, _ in r} | undefined
    for n in sorted(refs):
        if n not in index:
            index[n] = len(symtab) // 24
            symtab += struct.pack("<IBBHQQ", sname(n), 0x16 if n in tls_names else 0x10, 0, 0, 0, 0)   # undefined
    rtext = bytearray()
    for pos, sname_, kind in relocs:
        typ = {"call": 4, "gotpc": 9, "tpoff": 23, "pc32": 2}[kind]     # PLT32, GOTPCREL, TPOFF32, PC32
        add = 0 if kind == "tpoff" else -4
        if kind == "pc32":                                    # (its offset, written in the instruction)
            add += struct.unpack_from("<i", text, pos)[0]
        rtext += struct.pack("<QQq", pos, (index[sname_] << 32) | typ, add)
    rdata = {}
    for sec in (".data", ".rodata"):
        r = bytearray()
        for pos, sym, add in drel[sec]:
            r += struct.pack("<QQq", pos, (index[sym] << 32) | 1, add)            # R_X86_64_64
        rdata[sec] = r
    shstr = b"\0.text\0.rela.text\0.data\0.rela.data\0.rodata\0.rela.rodata\0.symtab\0.strtab\0.shstrtab\0" \
            b".note.GNU-stack\0.tdata\0"

    def nm(s):
        return shstr.index(s.encode() + b"\0")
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
    o_td = place(bytes(secs[".tdata"]), 16)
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
    sh += struct.pack("<IIQQQQIIQQ", nm(".tdata"), 1, 0x403, 0, o_td, len(secs[".tdata"]), 0, 0, 16, 0)
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 12, 9)
    out = bytearray(hdr)
    for start, data in parts:
        out.extend(b"\0" * (start - len(out)))
        out.extend(data)
    out.extend(b"\0" * (shoff - len(out)))
    out.extend(sh)
    return bytes(out)


def _elf(text, syms, relocs):
    names = sorted({s for _, s, _ in relocs})
    strtab = bytearray(b"\0")

    def sname(n):
        off = len(strtab)
        strtab.extend(n.encode() + b"\0")
        return off
    # symbols: null, section, globals (defined), undefined
    symtab = bytearray(24)
    symtab += struct.pack("<IBBHQQ", 0, 3, 0, 1, 0, 0)           # STT_SECTION for .text
    nlocal = 2
    index = {}
    for n, off in syms.items():
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x12, 0, 1, off, 0)   # GLOBAL FUNC in .text
    for n in names:
        if n in index:
            continue
        index[n] = len(symtab) // 24
        symtab += struct.pack("<IBBHQQ", sname(n), 0x10, 0, 0, 0, 0)      # GLOBAL NOTYPE undefined
    rela = bytearray()
    for pos, s, kind in relocs:
        typ = 4 if kind == "call" else 9                       # R_X86_64_PLT32, R_X86_64_GOTPCREL
        rela += struct.pack("<QQq", pos, (index[s] << 32) | typ, -4)
    shstr = b"\0.text\0.rela.text\0.symtab\0.strtab\0.shstrtab\0.note.GNU-stack\0"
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
    o_rela = place(bytes(rela), 8)
    o_sym = place(bytes(symtab), 8)
    o_str = place(bytes(strtab), 1)
    o_shs = place(shstr, 1)
    shoff = (pos + 7) // 8 * 8
    sh = bytearray(64)
    sh += struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, o_text, len(text), 0, 0, 16, 0)          # .text
    sh += struct.pack("<IIQQQQIIQQ", 7, 4, 0x40, 0, o_rela, len(rela), 3, 1, 8, 24)       # .rela.text
    sh += struct.pack("<IIQQQQIIQQ", 18, 2, 0, 0, o_sym, len(symtab), 4, nlocal, 8, 24)   # .symtab
    sh += struct.pack("<IIQQQQIIQQ", 26, 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)         # .strtab
    sh += struct.pack("<IIQQQQIIQQ", 34, 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)          # .shstrtab
    sh += struct.pack("<IIQQQQIIQQ", 44, 1, 0, 0, o_shs, 0, 0, 0, 1, 0)                   # .note.GNU-stack
    hdr = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    hdr += struct.pack("<HHIQQQIHHHHHH", 1, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, 7, 5)
    out = bytearray(hdr)
    for start, data in parts:
        out.extend(b"\0" * (start - len(out)))
        out.extend(data)
    out.extend(b"\0" * (shoff - len(out)))
    out.extend(sh)
    return bytes(out)


def _coff_full(text, syms, local_fns, relocs, datas):
    """a COFF object (Windows) with .text, .data, .rdata, their relocations and symbols. Thread-local variables
    are not written here yet (Windows keeps them through the TLS directory)"""
    secs = {".data": bytearray(), ".rdata": bytearray()}
    where = {}
    drel = {".data": [], ".rdata": []}
    undefined = []
    for name, data, align, writable, local, defined, rel, tls in datas:
        if tls:
            raise Unsupported(f"thread-local {name} in a Windows object (not yet)")
        if not defined:
            undefined.append(name)
            continue
        sec = ".data" if writable or rel else ".rdata"
        b = secs[sec]
        while len(b) % align:
            b.append(0)
        where[name] = (sec, len(b), local)
        for off, sym, add in rel:
            drel[sec].append((len(b) + off, sym, add))
        b.extend(data)
    for sec in drel:                                      # COFF has no addends: they go into the bytes
        for off, sym, add in drel[sec]:
            struct.pack_into("<q", secs[sec], off, add)
    strtab = bytearray()

    def sym_name(n):
        b = n.encode()
        if len(b) <= 8:
            return b.ljust(8, b"\0")
        off = len(strtab) + 4
        strtab.extend(b + b"\0")
        return struct.pack("<II", 0, off)
    secnum = {".text": 1, ".data": 2, ".rdata": 3}
    sizes = {".text": len(text), ".data": len(secs[".data"]), ".rdata": len(secs[".rdata"])}
    nrel = {".text": len(relocs), ".data": len(drel[".data"]), ".rdata": len(drel[".rdata"])}
    symbols = bytearray()
    index = {}
    for sec in (".text", ".data", ".rdata"):                  # section symbols with their auxiliary records
        symbols += sec.encode().ljust(8, b"\0") + struct.pack("<IhHBB", 0, secnum[sec], 0, 3, 1)
        symbols += struct.pack("<IHHIHB3x", sizes[sec], min(nrel[sec], 0xFFFF), 0, 0, 0, 0)

    def add(n, value, sec, typ, cls):
        index[n] = len(symbols) // 18
        return sym_name(n) + struct.pack("<IhHBB", value, sec, typ, cls, 0)
    for n, off in local_fns.items():
        symbols += add(n, off, 1, 0x20, 3)                     # static function
    for n, off in syms.items():
        symbols += add(n, off, 1, 0x20, 2)                     # external function
    for n, (sec, off, local) in where.items():
        symbols += add(n, off, secnum[sec], 0, 3 if local else 2)
    refs = [s_ for _, s_, _ in relocs] + [s_ for r in drel.values() for _, s_, _ in r] + undefined
    for n in refs:
        if n not in index:
            symbols += add(n, 0, 0, 0, 2)                      # undefined, external
    def ovfl(n):
        """more than 65,535 relocations (a large program in one object): COFF's IMAGE_SCN_LNK_NRELOC_OVFL - the
        count field says 0xFFFF and the first relocation holds the real count (+1, itself)"""
        return n > 0xFFFF
    rtext = bytearray()
    if ovfl(len(relocs)):
        rtext += struct.pack("<IIH", len(relocs) + 1, 0, 0)
    for pos, s_, kind in relocs:
        rtext += struct.pack("<IIH", pos, index[s_], 4)        # IMAGE_REL_AMD64_REL32
    rd = {}
    for sec in (".data", ".rdata"):
        r = bytearray()
        if ovfl(len(drel[sec])):
            r += struct.pack("<IIH", len(drel[sec]) + 1, 0, 0)
        for off, s_, _ in drel[sec]:
            r += struct.pack("<IIH", off, index[s_], 1)        # IMAGE_REL_AMD64_ADDR64
        rd[sec] = r
    pos = 20 + 40 * 3
    o_text = pos
    pos += len(text)
    o_rtext = pos
    pos += len(rtext)
    o_data = pos
    pos += len(secs[".data"])
    o_rdata_rel = pos
    pos += len(rd[".data"])
    o_rdata = pos
    pos += len(secs[".rdata"])
    o_rr = pos
    pos += len(rd[".rdata"])
    o_sym = pos
    hdr = struct.pack("<HHIIIHH", 0x8664, 3, 0, o_sym, len(symbols) // 18, 0, 0)
    def count(n):
        return 0xFFFF if ovfl(n) else n

    def fl(n, ch):
        return ch | (0x01000000 if ovfl(n) else 0)
    sh = b".text\0\0\0" + struct.pack("<IIIIIIHHI", 0, 0, len(text), o_text, o_rtext if relocs else 0, 0,
                                       count(len(relocs)), 0, fl(len(relocs), 0x60500020))   # code, align 16, exec, read
    sh += b".data\0\0\0" + struct.pack("<IIIIIIHHI", 0, 0, len(secs[".data"]), o_data,
                                        o_rdata_rel if drel[".data"] else 0, 0, count(len(drel[".data"])), 0,
                                        fl(len(drel[".data"]), 0xC0500040))         # data, align 16, read, write
    sh += b".rdata\0\0" + struct.pack("<IIIIIIHHI", 0, 0, len(secs[".rdata"]), o_rdata,
                                      o_rr if drel[".rdata"] else 0, 0, count(len(drel[".rdata"])), 0,
                                      fl(len(drel[".rdata"]), 0x40500040))          # data, align 16, read
    return hdr + sh + text + bytes(rtext) + bytes(secs[".data"]) + bytes(rd[".data"]) + bytes(secs[".rdata"]) + \
        bytes(rd[".rdata"]) + bytes(symbols) + struct.pack("<I", len(strtab) + 4) + bytes(strtab)


def _coff(text, syms, relocs):
    names = sorted({s for _, s, _ in relocs} | set(syms))
    strtab = bytearray()

    def sym_name(n):
        b = n.encode()
        if len(b) <= 8:
            return b.ljust(8, b"\0")
        off = len(strtab) + 4
        strtab.extend(b + b"\0")
        return struct.pack("<II", 0, off)
    symbols = bytearray()
    index = {}
    # .text section symbol (with its auxiliary record)
    symbols += b".text\0\0\0" + struct.pack("<IhHBB", 0, 1, 0, 3, 1)
    symbols += struct.pack("<IHHIHB3x", len(text), len(relocs), 0, 0, 0, 0)
    for n in names:
        index[n] = len(symbols) // 18
        if n in syms:
            symbols += sym_name(n) + struct.pack("<IhHBB", syms[n], 1, 0x20, 2, 0)   # function, external
        else:
            symbols += sym_name(n) + struct.pack("<IhHBB", 0, 0, 0, 2, 0)             # undefined, external
    rel = bytearray()
    for pos, s, kind in relocs:
        rel += struct.pack("<IIH", pos, index[s], 4)                                 # IMAGE_REL_AMD64_REL32
    o_text = 20 + 40
    o_rel = o_text + len(text)
    o_sym = o_rel + len(rel)
    hdr = struct.pack("<HHIIIHH", 0x8664, 1, 0, o_sym, len(symbols) // 18, 0, 0)
    sec = b".text\0\0\0" + struct.pack("<IIIIIIHHI", 0, 0, len(text), o_text, o_rel, 0, len(relocs), 0,
                                       0x60500020)                                  # code, align 16, exec, read
    return hdr + sec + text + bytes(rel) + bytes(symbols) + struct.pack("<I", len(strtab) + 4) + bytes(strtab)
