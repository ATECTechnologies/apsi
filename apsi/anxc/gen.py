"""ANX C: typed C (apsi/anxc/parse.py) to IR for ANX (apsi/native/x64.py, a64.py).

Conventions of the IR made here:
- every pointer is i8*; a load or store bitcasts it to the element's pointer type;
- scalar locals whose address is never taken are allocas of their own type (ANX's mem2reg makes them registers);
  everything else (aggregates, address-taken scalars) lives in byte arrays;
- a struct / union / array value is the address of its bytes; copies are loads and stores of 8 / 4 / 2 / 1 bytes;
- calls follow the C ABI of the function's convention (System V x86-64: structs up to 16 bytes in one or two
  eightbytes, larger ones through a hidden pointer; Windows x64: 1, 2, 4, 8-byte structs in a register, others by
  reference), so code from ANX C links with code from any C compiler.
"""
from .. import ir                  # (Apsi's own IR: apsi/ir)

from .lex import CError
from .parse import N, Obj, Init

I8, I16, I32, I64, I1 = ir.IntType(8), ir.IntType(16), ir.IntType(32), ir.IntType(64), ir.IntType(1)
F32, F64, VOID = ir.FloatType(), ir.DoubleType(), ir.VoidType()
P8 = I8.as_pointer()


def ity(ty):
    """the IR type of a scalar C type"""
    k = ty.kind
    if k == "ptr":
        return P8
    if k == "float":
        return F32
    if k in ("double", "ldouble"):
        return F64
    if k == "void":
        return VOID
    return ir.IntType(8 * ty.size)


class _SelfRef:
    """a global's own address inside its initializer (resolved once the global exists)"""
    def __init__(self, add):
        self.add = add
        self._anx_add = add
        self._anx_target = None


class Gen:
    def __init__(self, tgt, module_name="anxc"):
        self.tgt = tgt
        self.m = ir.Module(name=module_name)
        self.gvars = {}                                       # Obj -> ir.GlobalVariable / ir.Function
        self.fn = None
        self.b = None
        self.locals = {}
        self.brk = {}
        self.cont = {}
        self.labels = {}
        self.ret_slot = None
        self.sret = None
        self.cur = None
        self.counter = 0

    # ---- ABI
    def classify(self, ty, abi):
        """how a value of type ty is passed: ("direct", [ir types]) / ("indirect",) / ("ignore",)"""
        if ty.kind == "void":
            return ("ignore",)
        if ty.kind not in ("struct", "union", "array"):
            return ("direct", [ity(ty)])
        if abi == "ms":
            if ty.size in (1, 2, 4, 8):
                return ("direct", [ir.IntType(8 * ty.size)])
            return ("indirect",)
        if abi == "aapcs":                                   # AArch64: a homogeneous float aggregate in d / s
            leaves = []                                       # registers, else up to 16 bytes in x registers,

            def leaf(t):                                      # else by reference
                if t.kind in ("struct", "union"):
                    for (_, ft, _, _, _) in t.fields:
                        leaf(ft)
                elif t.kind == "array":
                    for _ in range(t.length or 0):
                        leaf(t.base)
                else:
                    leaves.append(t)
            leaf(ty)
            if 1 <= len(leaves) <= 4 and ty.kind != "union" and all(x.is_flt() and x.size == leaves[0].size
                                                                     for x in leaves) and \
                    ty.size == leaves[0].size * len(leaves):
                return ("direct", [F64 if leaves[0].size == 8 else F32] * len(leaves), "hfa")
            if ty.size > 16 or ty.size == 0:
                return ("indirect",)
            return ("direct", [ir.IntType(8 * min(8, ty.size - 8 * i)) for i in range((ty.size + 7) // 8)])
        if ty.size > 16 or ty.size == 0:
            return ("indirect",)
        classes = ["none", "none"]

        def walk(t, off):
            if t.kind in ("struct", "union"):
                for (_, ft, fo, _, _) in t.fields:
                    walk(ft, off + fo)
            elif t.kind == "array":
                for k in range(t.length or 0):
                    walk(t.base, off + k * t.base.size)
            else:
                i = off // 8
                c = "sse" if t.is_flt() else "int"
                if classes[i] == "none" or (classes[i] == "sse" and c == "int"):
                    classes[i] = c
        walk(ty, 0)
        parts = []
        for i in range((ty.size + 7) // 8):
            sz = min(8, ty.size - 8 * i)
            if classes[i] == "sse":
                parts.append(F64 if sz == 8 else F32)
            else:
                parts.append(ir.IntType(8 * sz))
        return ("direct", parts)

    def abi_of(self, ft):
        if self.tgt.arch == "aarch64":
            return "aapcs"
        if ft.abi == "ms_abi":
            return "ms"
        if ft.abi == "sysv_abi":
            return "sysv"
        return "ms" if self.tgt.win else "sysv"

    def fn_type(self, ft):
        abi = self.abi_of(ft)
        rc = self.classify(ft.ret, abi)
        params = []
        sret = False
        if rc[0] == "indirect":
            params.append(P8)
            ret = VOID
            sret = True
        elif rc[0] == "ignore":
            ret = VOID
        elif len(rc[1]) == 1:
            ret = rc[1][0]
        else:
            ret = ir.LiteralStructType(rc[1])
        for p in ft.params:
            c = self.classify(p, abi)
            if c[0] == "indirect":
                # System V memory class: the struct's words on the stack, as an [N x i64] argument (ANX's
                # convention for them; LLVM would want a byval pointer)
                params.append(ir.ArrayType(I64, (p.size + 7) // 8) if abi == "sysv" else P8)
            else:
                params.extend(c[1])
        return ir.FunctionType(ret, params, var_arg=ft.variadic), sret

    # ---- module
    def program(self, objs):
        for o in objs:                                       # (static ones only when used)
            if o.ty.kind != "func" and (not o.static or o.used or o.str_data is None and not o.static):
                self.global_var(o)
        for o in objs:
            if o.ty.kind == "func" and o.is_def and (not o.static or o.used):
                self.function(o)
        for f in list(self.m.functions):                      # a static one referenced but never defined
            if f.linkage == "internal" and not f.blocks:
                raise CError(f"static function {f.name} is used but not defined")
        return self.m

    def declare_fn(self, o):
        if o in self.gvars:
            return self.gvars[o]
        ft, sret = self.fn_type(o.ty)
        name = o.name
        existing = self.m.globals.get(name)
        if existing is not None:
            self.gvars[o] = existing
            return existing
        f = ir.Function(self.m, ft, name=name)
        f._anx_sret = sret
        f._anx_ctype = o.ty
        if o.static:
            f.linkage = "internal"
        if o.returns_twice:
            f.attributes.add("returns_twice")
        if o.noreturn:
            f.attributes.add("noreturn")
        if o.ty.abi == "sysv_abi" and self.tgt.win:
            f.calling_convention = "x86_64_sysvcc"
        if o.ty.abi == "ms_abi" and not self.tgt.win:
            f.calling_convention = "win64cc"
        self.gvars[o] = f
        return f

    def global_var(self, o):
        return self._global_var(o)

    def _global_var(self, o):
        if o in self.gvars:
            return self.gvars[o]
        size = max(o.ty.size, 1) if o.ty.complete else 1
        existing = self.m.globals.get(o.name)
        if existing is not None and not isinstance(existing, ir.Function):
            self.gvars[o] = existing
            return existing
        if o.extern and not o.is_def:
            g = ir.GlobalVariable(self.m, ir.ArrayType(I8, size), name=o.name)
            g.linkage = "external"
            g.align = max(o.align, 1)
            g._anx_tls = o.tls and not self.tgt.tls_emul
            g._anx_local = getattr(o, "rip", False)
            self.gvars[o] = g
            return g
        data = bytearray(size)
        relocs = []                                           # (offset, constant address)
        if o.str_data is not None:
            data[:len(o.str_data)] = o.str_data
        elif o.init is not None:
            self.gvars[o] = None                              # (a reference to itself while initialising)
            prev, self._self_obj = getattr(self, "_self_obj", None), o
            try:
                self.const_init(o.init, o.ty, data, 0, relocs)
            finally:
                self._self_obj = prev
        if relocs:                                            # { [k x i8], i8*, ... }: bytes and addresses
            parts, vals, pos = [], [], 0
            for off, ptr in sorted(relocs, key=lambda r: r[0]):
                if off > pos:
                    parts.append(ir.ArrayType(I8, off - pos))
                    vals.append(ir.Constant(ir.ArrayType(I8, off - pos), bytearray(data[pos:off])))
                parts.append(P8)
                vals.append(ptr)
                pos = off + 8
            if pos < size:
                parts.append(ir.ArrayType(I8, size - pos))
                vals.append(ir.Constant(ir.ArrayType(I8, size - pos), bytearray(data[pos:])))
            st = ir.LiteralStructType(parts, packed=True)
            g = ir.GlobalVariable(self.m, st, name=o.name)
            if any(isinstance(v, _SelfRef) for v in vals) or any(isinstance(r[1], _SelfRef) for r in relocs):
                def own(v):
                    if not isinstance(v, _SelfRef):
                        return v
                    q = g.bitcast(P8)
                    if v.add:
                        q = q.gep([ir.Constant(I64, v.add)])
                    q._anx_target, q._anx_add = g, v.add
                    return q
                vals = [own(v) for v in vals]
                relocs = [(off, own(ptr)) for off, ptr in relocs]
            g.initializer = ir.Constant(st, vals)
        else:
            g = ir.GlobalVariable(self.m, ir.ArrayType(I8, size), name=o.name)
            g.initializer = ir.Constant(ir.ArrayType(I8, size), bytearray(data) if any(data) else None)
        g.align = max(o.align, 1)
        if o.shared:
            g._anx_shared = True
        if o.static:
            g.linkage = "internal"
        if o.str_data is not None:
            g.global_constant = True
        # for ANX's object writer: the bytes and the addresses in them (target global / function, addend)
        g._anx_data = bytes(data)
        g._anx_tls = o.tls and not self.tgt.tls_emul
        g._anx_local = getattr(o, "rip", False)
        g._anx_relocs = [(off, ptr._anx_target, getattr(ptr, "_anx_add", 0)) for off, ptr in relocs]
        self.gvars[o] = g
        return g

    def const_init(self, init, ty, data, off, relocs):
        if init is None:
            return
        if init.expr is not None:
            e = init.expr
            if ty.kind in ("struct", "union") and e.op == "var":
                raise CError("a static struct initialised from a variable")
            self.const_scalar(e, ty, data, off, relocs)
            return
        if ty.kind == "array":
            for k, kid in enumerate(init.kids or []):
                self.const_init(kid, ty.base, data, off + k * ty.base.size, relocs)
            return
        for name, kid in (init.kids or {}).items():
            f = next(f for f in ty.fields if f[0] == name)
            if f[4] is not None:                              # a bit-field
                v = self.const_value(kid.expr) & ((1 << f[4]) - 1)
                cur = int.from_bytes(data[off + f[2]:off + f[2] + f[1].size], "little")
                cur |= v << f[3]
                data[off + f[2]:off + f[2] + f[1].size] = cur.to_bytes(f[1].size, "little")
                continue
            self.const_init(kid, f[1], data, off + f[2], relocs)

    def _gemm_kind(self, e):
        """the element size of an ANX matrix builtin: 8 double, 4 float; 40 / 36: the same with 512-bit vectors
        (140 / 136: one 512-bit vector of columns)"""
        try:
            v = int(self.const_value(e))
        except Exception:                                     # noqa: BLE001 - not a constant
            es = self.expr(e)
            if not isinstance(es, ir.Constant):
                raise CError("__builtin_anx_gemm*: the element code must be a constant (a ? b : c is not one)")
            v = es.constant
        return {8: "d", 4: "f", 40: "zd", 36: "zf", 140: "zd1", 136: "zf1", 340: "zdm1", 336: "zfm1",
                440: "zdm2", 436: "zfm2", 540: "zda", 536: "zfa", 640: "zdam1", 636: "zfam1", 740: "zdam2",
                736: "zfam2",
                308: "dm1", 304: "fm1", 408: "dm2", 404: "fm2", 508: "da", 504: "fa", 608: "dam1", 604: "fam1",
                708: "dam2", 704: "fam2", 808: "dt", 804: "ft", 908: "dtm1", 904: "ftm1", 1008: "dtm2",
                1004: "ftm2", 24: "sd", 20: "sf"}.get(v, "f")

    def const_value(self, e):
        from .parse import Parser
        if not hasattr(self, "_ev"):
            self._ev = Parser([], self.tgt)
        try:
            return self._ev.eval(e)
        except CError:
            raise CError(f"not a constant initializer ({e.op})") from None

    def const_scalar(self, e, ty, data, off, relocs):
        if ty.kind == "ptr" or (ty.is_int() and ty.size == 8 and e.op != "num"):
            p = self.const_ptr(e)
            if p is not None:
                relocs.append((off, p))
                return
        v = self.const_value(e)
        if ty.is_flt():
            import struct
            data[off:off + ty.size] = struct.pack("<f" if ty.kind == "float" else "<d", float(v))
        else:
            data[off:off + ty.size] = (int(v) & ((1 << (8 * ty.size)) - 1)).to_bytes(ty.size, "little")

    def const_ptr(self, e):
        """an address constant: &global, global array, function, string, + offset; or None for an integer"""
        add = 0
        while True:
            if e.op == "cast":
                e = e.a
            elif e.op in ("ptradd", "ptrsub") and e.b.op in ("num", "cast"):
                k = self.const_value(e.b) * e.val
                add += k if e.op == "ptradd" else -k
                e = e.a
            else:
                break
        if e.op == "num":
            return None                                       # an integer (0: a null pointer)
        base = None
        if e.op == "addr":
            x = e.a
            if x.op == "var":
                base = x.val
            elif x.op == "member" and x.a.op == "var":
                add += x.mem[2]
                base = x.a.val
            elif x.op == "deref" and x.a.op == "ptradd" and x.a.a.op == "addr" and x.a.a.a.op == "var":
                add += self.const_value(x.a.b) * x.a.val
                base = x.a.a.a.val
            else:
                raise CError(f"not an address constant ({x.op})")
        elif e.op == "var":
            base = e.val
        if base is None:
            raise CError(f"not a constant initializer ({e.op})")
        g = self.declare_fn(base) if base.ty.kind == "func" else self.global_var(base)
        if g is None:                                     # its own address (static T *p = &p): filled in once
            if getattr(self, "_self_obj", None) is not base:   # the global exists
                raise CError(f"{base.name} refers to itself while it is initialised")
            p = _SelfRef(add)
            return p
        p = g.bitcast(P8)
        if add:
            p = p.gep([ir.Constant(I64, add)])
        p._anx_target = g
        p._anx_add = add
        return p

    # ---- functions
    def function(self, o):
        f = self.declare_fn(o)
        self.fn = f
        self.cobj = o
        entry = f.append_basic_block("entry")            # (allocas only; the code starts in "start")
        self.ab = ir.IRBuilder(entry)
        self.b = ir.IRBuilder(f.append_basic_block("start"))
        self.locals = {}
        self.labels = {}
        self.brk, self.cont = {}, {}
        abi = self.abi_of(o.ty)
        rc = self.classify(o.ty.ret, abi)
        args = list(f.args)
        self.sret = None
        if rc[0] == "indirect":
            self.sret = args.pop(0)
        # locals: scalars that are never addressed get their own alloca (registers after mem2reg)
        addressed = set()
        self._find_addressed(o.body, addressed)
        for p in o.params + [x for x in (o.locals or [])]:
            self.make_local(p, p in addressed)
        for p in o.params:
            c = self.classify(p.ty, abi)
            if c[0] == "indirect" and abi == "sysv":
                v = args.pop(0)
                tmp = self.ab.alloca(v.type)
                self.b.store(v, tmp)
                self.copy(self.addr_of_local(p), self.b.bitcast(tmp, P8), p.ty.size)
            elif c[0] == "indirect":
                src = args.pop(0)
                self.copy(self.addr_of_local(p), src, p.ty.size)
            elif p.ty.kind in ("struct", "union"):
                dst = self.addr_of_local(p)
                off = 0
                for part in c[1]:
                    v = args.pop(0)
                    self.store_raw(v, self.ptr_add(dst, off), part)
                    off += 4 if part is F32 and len(c) > 2 else 8
            else:
                self.store_scalar(args.pop(0), p)
        self.ret_ty = o.ty.ret
        self.ret_class = rc
        self.stmt(o.body)
        if not self.b.block.is_terminated:
            if o.ty.ret.kind == "void" or self.sret is not None:
                self.b.ret_void()
            elif o.name == "main":
                self.b.ret(ir.Constant(f.function_type.return_type, 0))
            else:
                self.b.unreachable() if o.noreturn else self.b.ret(ir.Constant(f.function_type.return_type, None))
        self.ab.branch(f.blocks[1])
        # labels never placed / blocks without terminator
        for bb in f.blocks:
            if not bb.is_terminated:
                ir.IRBuilder(bb).unreachable()

    def _find_addressed(self, n, out):
        if n is None:
            return
        if isinstance(n, list):
            for x in n:
                self._find_addressed(x, out)
            return
        if isinstance(n, Init):
            self._find_addressed(n.expr, out)
            if isinstance(n.kids, dict):
                for x in n.kids.values():
                    self._find_addressed(x, out)
            elif n.kids:
                for x in n.kids:
                    self._find_addressed(x, out)
            return
        if not isinstance(n, N):
            return
        if n.op == "addr" and n.a is not None and n.a.op == "var" and isinstance(n.a.val, Obj):
            out.add(n.a.val)
        if n.op == "builtin" and n.val in ("__builtin_va_start", "__builtin_va_arg", "__builtin_va_copy"):
            for x in n.args or []:                            # (Windows: the char * va_list is written in place)
                if isinstance(x, N) and x.op == "var" and isinstance(x.val, Obj):
                    out.add(x.val)
        for x in (n.a, n.b, n.c, n.d, n.body, n.args, n.init):
            self._find_addressed(x, out)
        if n.op == "stmtexpr":
            self._find_addressed(n.body, out)

    def make_local(self, o, addressed):
        b = self.ab
        if o.ty.is_scalar() and not addressed:
            slot = b.alloca(ity(o.ty), name=_safe(o.name))
            self.locals[o] = ("scalar", slot)
        else:
            size = max(o.ty.size, 1)
            slot = b.alloca(ir.ArrayType(I8, size), name=_safe(o.name))
            slot.align = max(o.align, o.ty.align, 8 if size >= 8 else 1)
            self.locals[o] = ("mem", slot)

    def addr_of_local(self, o):
        kind, slot = self.locals[o]
        if kind == "scalar":
            raise CError(f"internal: address of a register local {o.name}")
        return self.b.bitcast(slot, P8)

    def store_scalar(self, v, o):
        kind, slot = self.locals[o]
        if kind == "scalar":
            self.b.store(v, slot)
        else:
            self.store_raw(v, self.b.bitcast(slot, P8), v.type)

    # ---- memory helpers
    def ptr_add(self, p, off):
        if isinstance(off, int):
            if off == 0:
                return p
            off = ir.Constant(I64, off)
        return self.b.gep(p, [off])

    def load_raw(self, p, t):
        return self.b.load(self.b.bitcast(p, t.as_pointer()))

    def store_raw(self, v, p, t):
        self.b.store(v, self.b.bitcast(p, t.as_pointer()))

    def copy(self, dst, src, size, wide=False):
        """wide: a vector (written and read whole): 16-byte moves (one wide store read by narrow loads, or the
        reverse, would wait for the store)"""
        if wide and size in (16, 32, 64) and self.tgt.arch == "x86_64":
            self._vintr(f"llvm.anx.vcopy.{size}", [dst, src])
            return
        off = 0
        for w in (8, 4, 2, 1):
            t = ir.IntType(8 * w)
            while size - off >= w:
                v = self.load_raw(self.ptr_add(src, off), t)
                self.store_raw(v, self.ptr_add(dst, off), t)
                off += w

    def zero(self, dst, size, wide=False):
        if wide and size in (16, 32, 64) and self.tgt.arch == "x86_64":
            self._vintr(f"llvm.anx.vzero.{size}", [dst])
            return
        off = 0
        for w in (8, 4, 2, 1):
            t = ir.IntType(8 * w)
            while size - off >= w:
                self.store_raw(ir.Constant(t, 0), self.ptr_add(dst, off), t)
                off += w

    def tmp_mem(self, ty):
        slot = self.ab.alloca(ir.ArrayType(I8, max(ty.size, 1)))
        slot.align = max(ty.align, 8)
        return self.b.bitcast(slot, P8)

    # ---- statements
    def new_block(self, name="b"):
        self.counter += 1
        return self.fn.append_basic_block(f"{name}{self.counter}")

    def branch(self, bb):
        if not self.b.block.is_terminated:
            self.b.branch(bb)

    def stmt(self, n):
        if n is None:
            return
        op = n.op
        if self.b.block.is_terminated and op not in ("label",):
            if op == "block" and not n.body:
                return
            self.b.position_at_end(self.new_block("dead"))
        if op == "block":
            for s in n.body or []:
                self.stmt(s)
        elif op == "expr":
            self.expr(n.a)
        elif op == "init":
            self.init_local(n.obj, n.init)
        elif op == "vla":
            cnt = self.int_cast(self.expr(n.a), I64, not n.a.ty.unsigned)
            p = self.b.alloca(I8, self.b.mul(cnt, ir.Constant(I64, max(n.val, 1))))
            p.align = 16
            self.store_scalar(p, n.obj)
        elif op == "if":
            then, els, end = self.new_block("then"), self.new_block("else") if n.c else None, self.new_block("endif")
            self.cond_branch(n.a, then, els or end)
            self.b.position_at_end(then)
            self.stmt(n.b)
            self.branch(end)
            if n.c:
                self.b.position_at_end(els)
                self.stmt(n.c)
                self.branch(end)
            self.b.position_at_end(end)
        elif op == "for":
            if n.a is not None:
                self.stmt(n.a)
            head, body, step, end = (self.new_block("for"), self.new_block("body"), self.new_block("step"),
                                     self.new_block("endfor"))
            self.branch(head)
            self.b.position_at_end(head)
            if n.b is not None:
                self.cond_branch(n.b, body, end)
            else:
                self.b.branch(body)
            self.b.position_at_end(body)
            self.brk[id(n)], self.cont[id(n)] = end, step
            self.stmt(n.body)
            self.branch(step)
            self.b.position_at_end(step)
            if n.c is not None:
                self.expr(n.c)
            self.branch(head)
            self.b.position_at_end(end)
        elif op == "do":
            body, cond, end = self.new_block("do"), self.new_block("docond"), self.new_block("enddo")
            self.branch(body)
            self.b.position_at_end(body)
            self.brk[id(n)], self.cont[id(n)] = end, cond
            self.stmt(n.body)
            self.branch(cond)
            self.b.position_at_end(cond)
            self.cond_branch(n.b, body, end)
            self.b.position_at_end(end)
        elif op == "switch":
            v = self.expr(n.a)
            end = self.new_block("endsw")
            self.brk[id(n)] = end
            blocks = {}
            for (lo, hi, lbl) in n.cases:
                blocks[id(lbl)] = self.new_block("case")
            dflt = self.new_block("default") if n.d is not None else end
            if n.d is not None:
                blocks[id(n.d)] = dflt
            self.labels_sw = getattr(self, "labels_sw", {})
            self.labels_sw.update(blocks)
            # a chain of compares (ANX has no switch instruction: small switches are fine this way)
            for (lo, hi, lbl) in n.cases:
                nxt = self.new_block("sw")
                t = v.type
                if lo == hi:
                    c = self.b.icmp_unsigned("==", v, ir.Constant(t, lo))
                else:
                    d = self.b.sub(v, ir.Constant(t, lo))
                    c = self.b.icmp_unsigned("<=", d, ir.Constant(t, hi - lo))
                self.b.cbranch(c, blocks[id(lbl)], nxt)
                self.b.position_at_end(nxt)
            self.b.branch(dflt)
            self.b.position_at_end(self.new_block("swbody"))
            self.stmt(n.body)
            self.branch(end)
            self.b.position_at_end(end)
        elif op == "label":
            if n.lbl is not None:
                bb = self.labels_sw[id(n.lbl)]
            else:
                bb = self.labels.get(n.name)
                if bb is None:
                    bb = self.labels[n.name] = self.new_block("L_" + n.name)
            self.branch(bb)
            self.b.position_at_end(bb)
            self.stmt(n.a)
        elif op == "goto":
            bb = self.labels.get(n.name)
            if bb is None:
                bb = self.labels[n.name] = self.new_block("L_" + n.name)
            self.b.branch(bb)
        elif op == "break":
            self.b.branch(self.brk[id(n.val)])
        elif op == "continue":
            self.b.branch(self.cont[id(n.val)])
        elif op == "return":
            self.do_return(n.a)
        else:
            raise CError(f"internal: statement {op}")

    def do_return(self, e):
        if e is None:
            if self.fn.function_type.return_type == VOID:
                self.b.ret_void()
            else:
                self.b.ret(ir.Constant(self.fn.function_type.return_type, None))
            return
        rt = self.ret_ty
        if rt.kind in ("struct", "union"):
            src = self.expr(e)
            if self.sret is not None:
                self.copy(self.sret, src, rt.size)
                self.b.ret_void()
                return
            parts = self.ret_class[1]
            if len(parts) == 1:
                self.b.ret(self.load_raw(src, parts[0]))
                return
            st = ir.Constant(self.fn.function_type.return_type, None)
            off = 0
            for k, part in enumerate(parts):
                st = self.b.insert_value(st, self.load_raw(self.ptr_add(src, off), part), k)
                off += 4 if part is F32 and len(self.ret_class) > 2 else 8
            self.b.ret(st)
            return
        v = self.expr(e)
        if rt.kind == "void":
            self.b.ret_void()
        else:
            self.b.ret(v)

    def init_local(self, o, init):
        p = self.addr_of_local(o) if self.locals[o][0] == "mem" else None
        if p is None:                                         # a register scalar
            self.store_scalar(self.expr(init.expr), o)
            return
        z = init.expr is None or o.ty.kind == "array"
        if z and self._every_field(init, o.ty):               # (every member given: no zeroing first; the
            z = False                                         # padding has no value to keep)
        if z:
            self.zero(p, o.ty.size, o.ty.is_vec())
        self.init_mem(init, o.ty, p, zeroed=z)

    @staticmethod
    def _every_field(init, ty):
        """init (in braces) gives every member of struct ty a value of its own (no bit-fields, no nested braces)"""
        if ty.kind != "struct" or init.expr is not None or not isinstance(init.kids, dict) or ty.is_vec():
            return False
        names = [f[0] for f in ty.fields]
        if not names or any(f[4] is not None or not f[0] for f in ty.fields):
            return False
        return all(n in init.kids and init.kids[n] is not None and init.kids[n].expr is not None for n in names)

    def init_mem(self, init, ty, p, zeroed=False):
        """zeroed: the memory is all zero already (a zero in the initializer is not stored again: a vector's
        `(v){0}` then stays one wide store)"""
        if init is None:
            return
        if init.expr is not None:
            if ty.kind in ("struct", "union"):
                self.copy(p, self.expr(init.expr), ty.size, ty.is_vec())
            else:
                v = self.expr(init.expr)
                if zeroed and isinstance(v, ir.Constant) and not isinstance(v.type, ir.PointerType) and \
                        isinstance(v.constant, (int, float)) and v.constant == 0 and \
                        not (isinstance(v.constant, float) and str(v.constant).startswith("-")):
                    return
                self.store_raw(v, p, ity(ty))
            return
        if ty.kind == "array":
            for k, kid in enumerate(init.kids or []):
                if kid is not None:
                    self.init_mem(kid, ty.base, self.ptr_add(p, k * ty.base.size), zeroed)
            return
        for name, kid in (init.kids or {}).items():
            f = next(f for f in ty.fields if f[0] == name)
            if f[4] is not None:
                self.store_bitfield(self.ptr_add(p, f[2]), f, self.expr(kid.expr))
            else:
                self.init_mem(kid, f[1], self.ptr_add(p, f[2]), zeroed)

    def cond_branch(self, e, t, f):
        if e.op == "logand":
            mid = self.new_block("and")
            self.cond_branch(e.a, mid, f)
            self.b.position_at_end(mid)
            self.cond_branch(e.b, t, f)
            return
        if e.op == "logor":
            mid = self.new_block("or")
            self.cond_branch(e.a, t, mid)
            self.b.position_at_end(mid)
            self.cond_branch(e.b, t, f)
            return
        if e.op == "not":
            self.cond_branch(e.a, f, t)
            return
        self.b.cbranch(self.truth(e), t, f)

    def truth(self, e):
        if e.op in ("eq", "ne", "lt", "le", "gt", "ge"):
            return self.compare(e)
        v = self.expr(e)
        if e.ty is not None and e.ty.is_cplx():
            return self.b.trunc(self.cconvert(v, e.ty, self.tgt.make("bool")), I1)
        if isinstance(v.type, ir.IntType):
            return self.b.icmp_unsigned("!=", v, ir.Constant(v.type, 0))
        if isinstance(v.type, (ir.DoubleType, ir.FloatType)):
            return self.b.fcmp_unordered("!=", v, ir.Constant(v.type, 0.0))
        return self.b.icmp_unsigned("!=", self.b.ptrtoint(v, I64), ir.Constant(I64, 0))

    # ---- expressions: scalars are IR values, aggregates are addresses
    # ---- thread-local variables on Windows: {TLS index (or -1), size, the initial bytes}; __anx_tls_addr
    # (anx_support.c) gives the calling thread's copy (TlsAlloc / TlsGetValue, filled from the initial bytes)
    def tls_helper(self):
        f = self.m.globals.get("__anx_tls_addr")
        if f is None:
            f = ir.Function(self.m, ir.FunctionType(P8, [P8]), name="__anx_tls_addr")
        return f

    def tls_desc(self, o, g):
        name = "__anx_tlsd_" + o.name
        d = self.m.globals.get(name)
        if d is not None:
            return d
        t = ir.ArrayType(I8, 24)
        d = ir.GlobalVariable(self.m, t, name=name)
        d.align = 8
        if not (o.extern and not o.is_def):
            import struct as _st
            data = _st.pack("<qq", -1, max(o.ty.size, 1)) + bytes(8)
            d.initializer = ir.Constant(t, bytearray(data))
            d._anx_data = data
            d._anx_relocs = [(16, g, 0)]
            if o.static:
                d.linkage = "internal"
        else:
            d.linkage = "external"
        d._anx_tls = False
        return d

    def lval(self, e):
        """the address (i8*) of an lvalue"""
        op = e.op
        if op == "var":
            o = e.val
            if o.local:
                return self.addr_of_local(o)
            g = self.declare_fn(o) if o.ty.kind == "func" else self.global_var(o)
            if getattr(o, "tls", False) and self.tgt.tls_emul:   # Windows, macOS: this thread's copy, on first use
                return self.b.call(self.tls_helper(), [self.b.bitcast(self.tls_desc(o, g), P8)])
            return self.b.bitcast(g, P8)
        if op == "deref":
            return self.expr(e.a)
        if op == "member":
            return self.ptr_add(self.lval(e.a) if e.a.op != "call" and e.a.op != "stmtexpr" and
                                e.a.op != "cond" and e.a.op != "assign" and e.a.op != "compound"
                                else self.expr(e.a), e.mem[2])
        if op == "compound":
            p = self.addr_of_local(e.obj)
            self.zero(p, e.ty.size, e.ty.is_vec())
            self.init_mem(e.init, e.ty, p, zeroed=True)
            return p
        if op == "tmpref":
            return self.tmpref_addr
        if op in ("call", "stmtexpr", "cond", "assign", "comma") and e.ty.kind in ("struct", "union"):
            return self.expr(e)
        raise CError(f"internal: lvalue {op}")

    def is_register_var(self, e):
        return e.op == "var" and e.val.local and self.locals[e.val][0] == "scalar"

    def load(self, e):
        """the value of an lvalue expression"""
        if e.ty.kind in ("struct", "union", "array"):
            return self.lval(e)
        if self.is_register_var(e):
            return self.b.load(self.locals[e.val][1])
        if e.op == "member" and e.mem[4] is not None:
            return self.load_bitfield(self.lval(e), e.mem)
        return self.load_raw(self.lval(e), ity(e.ty))

    def store(self, e, v):
        if e.ty.kind in ("struct", "union"):
            self.copy(self.lval(e), v, e.ty.size, e.ty.is_vec())
            return
        if self.is_register_var(e):
            self.b.store(v, self.locals[e.val][1])
            return
        if e.op == "member" and e.mem[4] is not None:
            self.store_bitfield(self.lval(e), e.mem, v)
            return
        self.store_raw(v, self.lval(e), ity(e.ty))

    def load_bitfield(self, p, f):
        t = ir.IntType(8 * f[1].size)
        w = self.load_raw(p, t)
        bits, off = f[4], f[3]
        if f[1].unsigned:
            w = self.b.lshr(w, ir.Constant(t, off))
            return self.b.and_(w, ir.Constant(t, (1 << bits) - 1))
        w = self.b.shl(w, ir.Constant(t, f[1].size * 8 - off - bits))
        return self.b.ashr(w, ir.Constant(t, f[1].size * 8 - bits))

    def store_bitfield(self, p, f, v):
        t = ir.IntType(8 * f[1].size)
        w = self.load_raw(p, t)
        mask = ((1 << f[4]) - 1) << f[3]
        v = self.b.and_(self.b.shl(self.int_cast(v, t, False), ir.Constant(t, f[3])), ir.Constant(t, mask))
        w = self.b.or_(self.b.and_(w, ir.Constant(t, ~mask & ((1 << (8 * f[1].size)) - 1))), v)
        self.store_raw(w, p, t)

    def int_cast(self, v, t, signed):
        if v.type == t:
            return v
        if isinstance(v.type, ir.PointerType):
            return self.b.ptrtoint(v, t)
        if v.type.width > t.width:
            return self.b.trunc(v, t)
        return self.b.sext(v, t) if signed else self.b.zext(v, t)

    def expr(self, e):
        m = getattr(self, "e_" + e.op, None)
        if m is None:
            raise CError(f"internal: expression {e.op}")
        return m(e)

    def e_num(self, e):
        t = ity(e.ty)
        if isinstance(t, (ir.DoubleType, ir.FloatType)):
            return ir.Constant(t, float(e.val))
        if isinstance(t, ir.PointerType):
            return self.b.inttoptr(ir.Constant(I64, int(e.val)), P8) if e.val else ir.Constant(P8, None)
        return ir.Constant(t, int(e.val) & ((1 << t.width) - 1))

    def e_var(self, e):
        return self.load(e)

    def e_deref(self, e):
        return self.load(e)

    def e_member(self, e):
        return self.load(e)

    def e_tmpref(self, e):
        return self.tmpref_value

    def e_compound(self, e):
        p = self.lval(e)
        if e.ty.kind in ("struct", "union", "array"):
            return p
        return self.load_raw(p, ity(e.ty))

    def e_addr(self, e):
        x = e.a
        if x.op == "var" and x.ty.kind == "func":
            return self.b.bitcast(self.declare_fn(x.val), P8)
        return self.lval(x)

    def e_assign(self, e):
        if e.ty.kind in ("struct", "union"):
            src = self.expr(e.b)
            dst = self.lval(e.a)
            self.copy(dst, src, e.ty.size, e.ty.is_vec())
            return dst
        v = self.expr(e.b)
        self.store(e.a, v)
        return v

    def e_opassign(self, e):
        if self.is_register_var(e.a):
            self.tmpref_value = self.b.load(self.locals[e.a.val][1])
            r = self.expr(e.c)
            r = self.convert(r, e.c.ty, e.ty)
            self.b.store(r, self.locals[e.a.val][1])
            return r
        p = self.lval(e.a)
        k_ = self._vkind(e.ty) if e.ty.is_vec() else None
        c = e.c
        if k_ is not None and c.ty is e.ty and c.a.op == "tmpref" and c.b.ty is e.ty and \
                c.op in self._VOPS[k_[0]] and not (k_ == "i64" and c.op == "mul"):
            # v op= w: straight into v (no temporary, no copy); v += x * y in one step (multiply, then add)
            b_ = c.b
            if k_[0] == "f" and c.op == "add" and b_.op == "mul" and b_.a.ty is e.ty and b_.b.ty is e.ty:
                x, y = self.expr(b_.a), self.expr(b_.b)
                self._vintr(f"llvm.anx.vmuladd.{k_}.{e.ty.size}", [p, x, y])
                return p
            self._vintr(f"llvm.anx.vop.{c.op}.{k_}.{e.ty.size}", [p, p, self.expr(b_)])
            return p
        if e.ty.is_cplx() or e.ty.is_vec():                   # (an aggregate: its address)
            self.tmpref_value = p
            r = self.convert(self.expr(e.c), e.c.ty, e.ty)
            self.copy(p, r, e.ty.size, e.ty.is_vec())
            return p
        bf = e.a.op == "member" and e.a.mem[4] is not None
        self.tmpref_value = self.load_bitfield(p, e.a.mem) if bf else self.load_raw(p, ity(e.ty))
        r = self.convert(self.expr(e.c), e.c.ty, e.ty)
        if bf:
            self.store_bitfield(p, e.a.mem, r)
        else:
            self.store_raw(r, p, ity(e.ty))
        return r

    def e_incdec(self, e):
        d, pre = e.val
        reg = self.is_register_var(e.a)
        p = None if reg else self.lval(e.a)
        bf = not reg and e.a.op == "member" and e.a.mem[4] is not None
        old = self.b.load(self.locals[e.a.val][1]) if reg else (self.load_bitfield(p, e.a.mem) if bf else
                                                                self.load_raw(p, ity(e.ty)))
        if e.ty.kind == "ptr":
            new = self.b.gep(old, [ir.Constant(I64, d * max(1, e.ty.base.size if e.ty.base.kind != "void" else 1))])
        elif e.ty.is_flt():
            new = self.b.fadd(old, ir.Constant(old.type, float(d)))
        else:
            nw = ("nsw",) if not e.ty.unsigned and old.type.width >= 32 and not bf else ()   # (int, long: overflow is UB)
            new = self.b.add(old, ir.Constant(old.type, d & ((1 << old.type.width) - 1)), flags=nw)
        if reg:
            self.b.store(new, self.locals[e.a.val][1])
        elif bf:
            self.store_bitfield(p, e.a.mem, new)
        else:
            self.store_raw(new, p, ity(e.ty))
        return new if pre else old

    def e_comma(self, e):
        self.expr(e.a)
        return self.expr(e.b)

    def e_cast(self, e):
        if e.ty.kind == "void":
            self.expr(e.a)
            return ir.Constant(I32, 0)
        return self.convert(self.expr(e.a), e.a.ty, e.ty)

    # ---- _Complex: values are addresses of {re, im} (like structs); arithmetic part by part
    def cparts(self, p, ty):
        t = ity(ty.base)
        return self.load_raw(p, t), self.load_raw(self.ptr_add(p, ty.base.size), t)

    def cmake(self, re, im, ty):
        p = self.tmp_mem(ty)
        t = ity(ty.base)
        self.store_raw(re, p, t)
        self.store_raw(im, self.ptr_add(p, ty.base.size), t)
        return p

    # ---- vectors (GCC's vector_size): aggregates, lane by lane
    def e_vaddr(self, e):
        return self.expr(e.a)

    def vlanes(self, ty):
        return ty.length, ity(ty.base), ty.base.size

    def _vkind(self, ty):
        """the lane kind ANX x64 has whole-vector instructions for (f32 f64 i32 i64), or None"""
        b = ty.base
        if ty.size not in (16, 32, 64) or self.tgt.arch != "x86_64":
            return None
        if b.is_flt():
            return {4: "f32", 8: "f64"}.get(b.size)
        if b.kind not in ("bool", "ptr") and not b.is_cplx() and b.size in (4, 8):
            return "i32" if b.size == 4 else "i64"
        return None

    def _vintr(self, name, args):
        f = self.m.globals.get(name) or ir.Function(self.m, ir.FunctionType(VOID, [a.type for a in args]), name=name)
        self.b.call(f, args)

    def vconvert(self, v, src, dst):
        n, t, sz = self.vlanes(dst)
        out = self.tmp_mem(dst)
        x = self.convert(v, src, dst.base)
        k_ = self._vkind(dst)
        if k_ is not None:                                    # one broadcast (ANX x64: vbroadcast / shuffles)
            self._vintr(f"llvm.anx.vsplat.{k_}.{dst.size}", [out, x])
            return out
        for k in range(n):
            self.store_raw(x, self.ptr_add(out, k * sz), t)
        return out

    _VOPS = {"f": ("add", "sub", "mul", "div"), "i": ("add", "sub", "band", "bor", "bxor")}

    def varith(self, op, a, b, ty):
        n, t, sz = self.vlanes(ty)
        out = self.tmp_mem(ty)
        k_ = self._vkind(ty)
        if k_ is not None and op in self._VOPS[k_[0]] and not (k_ == "i64" and op == "mul"):
            # the whole vector in one instruction per 16 / 32 bytes (lanes of a GCC vector, memory to memory)
            self._vintr(f"llvm.anx.vop.{op}.{k_}.{ty.size}", [out, a, b])
            return out
        for k in range(n):
            x = self.load_raw(self.ptr_add(a, k * sz), t)
            y = self.load_raw(self.ptr_add(b, k * sz), t)
            self.store_raw(self.arith(op, x, y, ty.base), self.ptr_add(out, k * sz), t)
        return out

    def cconvert(self, v, src, dst):
        if dst.is_cplx():
            if src.is_cplx():
                re, im = self.cparts(v, src)
                return self.cmake(self.convert(re, src.base, dst.base), self.convert(im, src.base, dst.base), dst)
            return self.cmake(self.convert(v, src, dst.base), ir.Constant(ity(dst.base), 0.0), dst)
        re, im = self.cparts(v, src)                          # complex to real: the real part (bool: either)
        if dst.kind == "bool":
            z = ir.Constant(re.type, 0.0)
            c = self.b.or_(self.b.fcmp_unordered("!=", re, z), self.b.fcmp_unordered("!=", im, z))
            return self.b.zext(c, I8)
        return self.convert(re, src.base, dst)

    def carith(self, op, a, b, ty):
        b_ = self.b
        ar, ai = self.cparts(a, ty)
        br, bi = self.cparts(b, ty)
        if op == "add":
            return self.cmake(b_.fadd(ar, br), b_.fadd(ai, bi), ty)
        if op == "sub":
            return self.cmake(b_.fsub(ar, br), b_.fsub(ai, bi), ty)
        if op == "mul":                                       # (ac - bd) + (ad + bc)i
            return self.cmake(b_.fsub(b_.fmul(ar, br), b_.fmul(ai, bi)),
                              b_.fadd(b_.fmul(ar, bi), b_.fmul(ai, br)), ty)
        if op == "div":                                       # Smith's algorithm (as libgcc's __divdc3)
            t = ar.type
            fabs = self.m.globals.get(f"llvm.fabs.f{t.width if hasattr(t, 'width') else 64}")
            name = "llvm.fabs.f64" if isinstance(t, ir.DoubleType) else "llvm.fabs.f32"
            fabs = self.m.globals.get(name) or ir.Function(self.m, ir.FunctionType(t, [t]), name=name)
            small_c = b_.fcmp_ordered("<", b_.call(fabs, [br]), b_.call(fabs, [bi]))
            out = self.tmp_mem(ty)
            l1, l2, end = self.new_block("cdiv_d"), self.new_block("cdiv_c"), self.new_block("cdiv_end")
            b_.cbranch(small_c, l1, l2)
            b_.position_at_end(l1)                            # |c| < |d|
            ratio = b_.fdiv(br, bi)
            den = b_.fadd(b_.fmul(br, ratio), bi)
            x = b_.fdiv(b_.fadd(b_.fmul(ar, ratio), ai), den)
            y = b_.fdiv(b_.fsub(b_.fmul(ai, ratio), ar), den)
            self.store_raw(x, out, t)
            self.store_raw(y, self.ptr_add(out, ty.base.size), t)
            b_.branch(end)
            b_.position_at_end(l2)
            ratio = b_.fdiv(bi, br)
            den = b_.fadd(b_.fmul(bi, ratio), br)
            x = b_.fdiv(b_.fadd(b_.fmul(ai, ratio), ar), den)
            y = b_.fdiv(b_.fsub(ai, b_.fmul(ar, ratio)), den)
            self.store_raw(x, out, t)
            self.store_raw(y, self.ptr_add(out, ty.base.size), t)
            b_.branch(end)
            b_.position_at_end(end)
            return out
        raise CError(f"operator {op} on complex numbers")

    def convert(self, v, src, dst):
        if dst.is_vec() and src is not dst and src.is_num():
            return self.vconvert(v, src, dst)
        if (dst.is_cplx() or src.is_cplx()) and dst is not src and dst.kind != "void" and \
                (src.is_num() or src.is_cplx()) and (dst.is_num() or dst.is_cplx()):
            return self.cconvert(v, src, dst)
        if dst.kind in ("struct", "union", "array"):
            return v
        t = ity(dst)
        if dst.kind == "bool":
            if isinstance(v.type, ir.PointerType):
                c = self.b.icmp_unsigned("!=", self.b.ptrtoint(v, I64), ir.Constant(I64, 0))
            elif isinstance(v.type, ir.IntType):
                c = self.b.icmp_unsigned("!=", v, ir.Constant(v.type, 0))
            else:
                c = self.b.fcmp_unordered("!=", v, ir.Constant(v.type, 0.0))
            return self.b.zext(c, I8)
        if v.type == t:
            return v
        if isinstance(t, ir.PointerType):
            if isinstance(v.type, ir.PointerType):
                return v
            return self.b.inttoptr(self.int_cast(v, I64, not src.unsigned), P8)
        if isinstance(t, ir.IntType):
            if isinstance(v.type, ir.PointerType):
                return self.int_cast(self.b.ptrtoint(v, I64), t, False)
            if isinstance(v.type, ir.IntType):
                return self.int_cast(v, t, not src.unsigned and src.kind != "bool")
            return self.b.fptoui(v, t) if dst.unsigned else self.b.fptosi(v, t)
        # to a float type
        if isinstance(v.type, ir.IntType):
            return self.b.uitofp(v, t) if (src.unsigned or src.kind == "bool") else self.b.sitofp(v, t)
        if isinstance(v.type, ir.FloatType) and isinstance(t, ir.DoubleType):
            return self.b.fpext(v, t)
        return self.b.fptrunc(v, t)

    def e_neg(self, e):
        v = self.expr(e.a)
        if e.ty.is_cplx():
            re, im = self.cparts(v, e.ty)
            return self.cmake(self.b.fneg(re), self.b.fneg(im), e.ty)
        if e.ty.is_flt():
            return self.b.fneg(v)
        return self.b.sub(ir.Constant(v.type, 0), v)

    def e_bitnot(self, e):
        v = self.expr(e.a)
        return self.b.xor(v, ir.Constant(v.type, (1 << v.type.width) - 1))

    def e_not(self, e):
        return self.b.zext(self.b.not_(self.truth(e.a)), I32)

    def arith(self, op, a, b, ty):
        if ty.is_vec():
            return self.varith(op, a, b, ty)
        if ty.is_cplx():
            return self.carith(op, a, b, ty)
        f = ty.is_flt()
        nw = ("nsw",) if not f and not getattr(ty, "unsigned", True) else ()   # (signed overflow is undefined)
        if op == "add":
            return self.b.fadd(a, b) if f else self.b.add(a, b, flags=nw)
        if op == "sub":
            return self.b.fsub(a, b) if f else self.b.sub(a, b, flags=nw)
        if op == "mul":
            return self.b.fmul(a, b) if f else self.b.mul(a, b, flags=nw)
        if op == "div":
            return self.b.fdiv(a, b) if f else (self.b.udiv(a, b) if ty.unsigned else self.b.sdiv(a, b))
        if op == "mod":
            return self.b.frem(a, b) if f else (self.b.urem(a, b) if ty.unsigned else self.b.srem(a, b))
        if op == "band":
            return self.b.and_(a, b)
        if op == "bor":
            return self.b.or_(a, b)
        if op == "bxor":
            return self.b.xor(a, b)
        if op == "shl":
            return self.b.shl(a, b)
        if op == "shr":
            return self.b.lshr(a, b) if ty.unsigned else self.b.ashr(a, b)
        raise CError(f"internal: {op}")

    def _bin(self, e):
        return self.arith(e.op, self.expr(e.a), self.expr(e.b), e.ty)

    e_add = e_sub = e_mul = e_div = e_mod = e_band = e_bor = e_bxor = e_shl = e_shr = _bin

    def e_ptradd(self, e):
        p, i = self.expr(e.a), self.expr(e.b)
        if e.val != 1:
            i = self.b.mul(i, ir.Constant(I64, e.val), flags=("nsw",))
        return self.b.gep(p, [i])

    def e_ptrsub(self, e):
        p, i = self.expr(e.a), self.expr(e.b)
        if e.val != 1:
            i = self.b.mul(i, ir.Constant(I64, e.val))
        return self.b.gep(p, [self.b.sub(ir.Constant(I64, 0), i)])

    def e_ptrdiff(self, e):
        a = self.b.ptrtoint(self.expr(e.a), I64)
        b = self.b.ptrtoint(self.expr(e.b), I64)
        d = self.b.sub(a, b)
        return self.b.sdiv(d, ir.Constant(I64, e.val)) if e.val != 1 else d

    def compare(self, e):
        a, b = self.expr(e.a), self.expr(e.b)
        op = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}[e.op]
        if e.a.ty.is_cplx():
            ar, ai = self.cparts(a, e.a.ty)
            br, bi = self.cparts(b, e.b.ty)
            if op == "==":
                return self.b.and_(self.b.fcmp_ordered("==", ar, br), self.b.fcmp_ordered("==", ai, bi))
            return self.b.or_(self.b.fcmp_unordered("!=", ar, br), self.b.fcmp_unordered("!=", ai, bi))
        if isinstance(a.type, (ir.DoubleType, ir.FloatType)):
            return self.b.fcmp_ordered(op, a, b) if op != "!=" else self.b.fcmp_unordered(op, a, b)
        if isinstance(a.type, ir.PointerType):
            a, b = self.b.ptrtoint(a, I64), self.b.ptrtoint(b, I64)
            return self.b.icmp_unsigned(op, a, b)
        if e.a.ty.unsigned:
            return self.b.icmp_unsigned(op, a, b)
        return self.b.icmp_signed(op, a, b)

    def _cmp(self, e):
        return self.b.zext(self.compare(e), I32)

    e_eq = e_ne = e_lt = e_le = e_gt = e_ge = _cmp

    def _logic(self, e):
        t, f, end = self.new_block("lt"), self.new_block("lf"), self.new_block("lend")
        self.cond_branch(e, t, f)
        self.b.position_at_end(t)
        self.b.branch(end)
        self.b.position_at_end(f)
        self.b.branch(end)
        self.b.position_at_end(end)
        phi = self.b.phi(I32)
        phi.add_incoming(ir.Constant(I32, 1), t)
        phi.add_incoming(ir.Constant(I32, 0), f)
        return phi

    e_logand = e_logor = _logic

    def e_cond(self, e):
        t, f, end = self.new_block("ct"), self.new_block("cf"), self.new_block("cend")
        self.cond_branch(e.a, t, f)
        self.b.position_at_end(t)
        a = self.expr(e.b) if e.ty.kind != "void" or True else None
        ta = self.b.block
        self.branch(end)
        self.b.position_at_end(f)
        b = self.expr(e.c)
        fb = self.b.block
        self.branch(end)
        self.b.position_at_end(end)
        if e.ty.kind == "void" or a is None or b is None or a.type != b.type:
            return ir.Constant(I32, 0)
        phi = self.b.phi(a.type)
        phi.add_incoming(a, ta)
        phi.add_incoming(b, fb)
        return phi

    def e_elvis(self, e):
        v = self.expr(e.a)
        t, f, end = self.new_block("et"), self.new_block("ef"), self.new_block("eend")
        cur = self.b.block
        nz = self.b.icmp_unsigned("!=", self.int_cast(v, I64, False) if not isinstance(v.type, ir.IntType)
                                  else v, ir.Constant(v.type if isinstance(v.type, ir.IntType) else I64, 0))
        self.b.cbranch(nz, end, f)
        self.b.position_at_end(f)
        b = self.expr(e.b)
        fb = self.b.block
        self.b.branch(end)
        self.b.position_at_end(end)
        phi = self.b.phi(v.type)
        phi.add_incoming(v, cur)
        phi.add_incoming(b, fb)
        del t
        return phi

    def e_stmtexpr(self, e):
        items = e.body.body
        for s in items[:-1]:
            self.stmt(s)
        if items and items[-1].op == "expr":
            return self.expr(items[-1].a)
        if items:
            self.stmt(items[-1])
        return ir.Constant(I32, 0)

    # ---- calls
    def e_call(self, e):
        ft = e.val
        abi = self.abi_of(ft)
        fe = e.a
        direct = None
        if fe.op == "addr" and fe.a.op == "var" and fe.a.ty.kind == "func":
            direct = self.declare_fn(fe.a.val)
        elif fe.op == "var" and fe.ty.kind == "func":
            direct = self.declare_fn(fe.val)
        if direct is not None and direct.name == "memcpy" and not direct.blocks and len(e.args) == 3 and \
                self.tgt.arch == "x86_64":                    # memcpy(d, s, 16 / 32 / 64): moved whole, no call
            n_ = self.expr(e.args[2])
            if isinstance(n_, ir.Constant) and n_.constant in (16, 32, 64):
                d_, s_ = self.expr(e.args[0]), self.expr(e.args[1])
                self._vintr(f"llvm.anx.vcopy.{n_.constant}", [self.b.bitcast(d_, P8), self.b.bitcast(s_, P8)])
                return d_
            args_pre = n_
        else:
            args_pre = None
        args = []
        rc = self.classify(ft.ret, abi)
        sret_mem = None
        if rc[0] == "indirect":
            sret_mem = self.tmp_mem(ft.ret)
            args.append(sret_mem)
        for k, a in enumerate(e.args):
            pt = ft.params[k] if k < len(ft.params) else a.ty
            v = args_pre if (k == 2 and args_pre is not None) else self.expr(a)
            if pt.kind in ("struct", "union"):
                c = self.classify(pt, abi)
                if c[0] == "indirect" and abi == "sysv":
                    at = ir.ArrayType(I64, (pt.size + 7) // 8)
                    cp = v
                    if pt.size % 8:                                      # (whole words read)
                        slot = self.ab.alloca(ir.ArrayType(I8, at.count * 8))
                        slot.align = 8
                        cp = self.b.bitcast(slot, P8)
                        self.zero(cp, (pt.size + 7) // 8 * 8)
                        self.copy(cp, v, pt.size)
                    args.append(self.b.load(self.b.bitcast(cp, at.as_pointer())))
                elif c[0] == "indirect":
                    cp = self.tmp_mem(pt)
                    self.copy(cp, v, pt.size)
                    args.append(cp)
                else:
                    off = 0
                    for part in c[1]:
                        args.append(self.load_raw(self.ptr_add(v, off), part))
                        off += 4 if part is F32 and len(c) > 2 else 8
            else:
                args.append(v)
        if direct is not None:
            callee = direct
        else:
            fty, _ = self.fn_type(ft)
            callee = self.b.bitcast(self.expr(fe), fty.as_pointer())
        r = self.b.call(callee, args)
        if sret_mem is not None and abi == "aapcs":
            r._anx_sret = True                              # (AArch64: the result's address in x8, not x0)
        if direct is None and ft.abi == "sysv_abi" and self.tgt.win:
            r.calling_convention = "x86_64_sysvcc"
        if ft.ret.kind == "void":
            return ir.Constant(I32, 0)
        if sret_mem is not None:
            return sret_mem
        if ft.ret.kind in ("struct", "union"):
            mem = self.tmp_mem(ft.ret)
            parts = rc[1]
            if len(parts) == 1:
                self.store_raw(r, mem, parts[0])
            else:
                off = 0
                for k, part in enumerate(parts):
                    self.store_raw(self.b.extract_value(r, k), self.ptr_add(mem, off), part)
                    off += 4 if part is F32 and len(rc) > 2 else 8
            return mem
        return r

    def va_arg(self, apn, ty):
        """the next variadic argument: its address, read as ty (an aggregate's value is its address)"""
        agg = ty.kind in ("struct", "union", "array")
        if self.tgt.os == "macos" and self.tgt.arch == "aarch64":   # Apple arm64: 8-byte slots on the stack
            slot = self.b.bitcast(self.lval(apn), P8.as_pointer())
            cur = self.b.load(slot)
            if not agg and ty.align == 16:
                cur = self.b.inttoptr(self.b.and_(self.b.add(self.b.ptrtoint(cur, I64), ir.Constant(I64, 15)),
                                                  ir.Constant(I64, -16)), P8)
            n = 8 if agg and ty.size > 16 else max(8, (ty.size + 7) // 8 * 8)
            self.b.store(self.b.gep(cur, [ir.Constant(I64, n)]), slot)
            addr = cur
            if agg and ty.size > 16:
                addr = self.load_raw(cur, P8)                    # (passed by reference)
            elif not agg and ty.kind == "float":
                return self.b.fptrunc(self.load_raw(addr, F64), F32)   # (a float travels as a double)
        elif self.tgt.win:
            slot = self.b.bitcast(self.lval(apn), P8.as_pointer())
            cur = self.b.load(slot)
            self.b.store(self.b.gep(cur, [ir.Constant(I64, 8)]), slot)
            addr = cur
            if agg and ty.size not in (1, 2, 4, 8):
                addr = self.load_raw(cur, P8)                    # (passed by reference)
        elif self.tgt.arch == "aarch64":
            addr = self.va_arg_aapcs(self.expr(apn), ty)
        else:
            ap = self.expr(apn)
            c = self.classify(ty, "sysv")
            if c[0] == "indirect" or (agg and len(c[1]) > 1):
                if c[0] != "indirect":
                    raise CError("va_arg of a 9- to 16-byte struct is not supported by ANX C yet")
                ov = self.load_raw(self.ptr_add(ap, 8), P8)
                n = (ty.size + 7) // 8 * 8
                self.store_raw(self.b.gep(ov, [ir.Constant(I64, n)]), self.ptr_add(ap, 8), P8)
                addr = ov
            else:
                fp = (c[1][0] in (F64, F32))
                at, limit, step = (4, 160, 16) if fp else (0, 40, 8)
                off = self.load_raw(self.ptr_add(ap, at), I32)
                inreg = self.b.icmp_unsigned("<=", off, ir.Constant(I32, limit))
                b_reg, b_mem, b_end = self.new_block("va_reg"), self.new_block("va_mem"), self.new_block("va_end")
                self.b.cbranch(inreg, b_reg, b_mem)
                self.b.position_at_end(b_reg)
                rsa = self.load_raw(self.ptr_add(ap, 16), P8)
                a1 = self.b.gep(rsa, [self.b.zext(off, I64)])
                self.store_raw(self.b.add(off, ir.Constant(I32, step)), self.ptr_add(ap, at), I32)
                self.b.branch(b_end)
                self.b.position_at_end(b_mem)
                ov = self.load_raw(self.ptr_add(ap, 8), P8)
                self.store_raw(self.b.gep(ov, [ir.Constant(I64, 8)]), self.ptr_add(ap, 8), P8)
                self.b.branch(b_end)
                self.b.position_at_end(b_end)
                addr = self.b.phi(P8)
                addr.add_incoming(a1, b_reg)
                addr.add_incoming(ov, b_mem)
        if agg:
            return addr
        return self.load_raw(addr, ity(ty))

    def va_ptr(self):
        """va_list is a plain pointer (Windows; Apple arm64)"""
        return self.tgt.win or (self.tgt.os == "macos" and self.tgt.arch == "aarch64")

    def va_arg_aapcs(self, ap, ty):
        """AArch64 (Linux): va_list {stack, gr_top, vr_top, gr_offs, vr_offs}; the argument's address"""
        c = self.classify(ty, "aapcs")
        indirect = c[0] == "indirect"
        hfa = len(c) > 2
        if hfa and len(c[1]) > 1:
            raise CError("va_arg of a struct of several floats is not supported by ANX C yet")
        fp = (not indirect) and c[1][0] in (F64, F32)
        words = 1 if indirect or fp else (ty.size + 7) // 8
        at, top, step = (28, 16, 16) if fp else (24, 8, 8 * words)
        off = self.load_raw(self.ptr_add(ap, at), I32)
        b_try, b_reg, b_mem, b_end = (self.new_block("va_try"), self.new_block("va_reg"), self.new_block("va_mem"),
                                      self.new_block("va_end"))
        self.b.cbranch(self.b.icmp_signed(">=", off, ir.Constant(I32, 0)), b_mem, b_try)
        self.b.position_at_end(b_try)
        nxt = self.b.add(off, ir.Constant(I32, step))
        self.store_raw(nxt, self.ptr_add(ap, at), I32)
        self.b.cbranch(self.b.icmp_signed("<=", nxt, ir.Constant(I32, 0)), b_reg, b_mem)
        self.b.position_at_end(b_reg)
        a_reg = self.b.gep(self.load_raw(self.ptr_add(ap, top), P8), [self.b.sext(off, I64)])
        self.b.branch(b_end)
        self.b.position_at_end(b_mem)
        st = self.load_raw(ap, P8)
        al = 16 if (not indirect and ty.align == 16) else 8
        if al == 16:
            st = self.b.inttoptr(self.b.and_(self.b.add(self.b.ptrtoint(st, I64), ir.Constant(I64, 15)),
                                             ir.Constant(I64, -16)), P8)
        n = 8 if indirect or fp else (ty.size + 7) // 8 * 8
        self.store_raw(self.b.gep(st, [ir.Constant(I64, n)]), ap, P8)
        self.b.branch(b_end)
        self.b.position_at_end(b_end)
        addr = self.b.phi(P8)
        addr.add_incoming(a_reg, b_reg)
        addr.add_incoming(st, b_mem)
        if indirect:
            addr = self.load_raw(addr, P8)
        return addr

    def atomic(self, name, a, e):
        """GCC's __atomic_* / __sync_* builtins as LLVM atomic instructions (sequentially consistent)"""
        if name in ("__atomic_thread_fence", "__sync_synchronize", "__atomic_signal_fence"):
            self.b.fence("seq_cst")
            return ir.Constant(I32, 0)
        p = self.expr(a[0])
        vt = a[0].ty.base if a[0].ty.kind == "ptr" else a[0].ty
        t = ity(vt)
        flt = not isinstance(t, ir.IntType)
        it = ir.IntType(8 * vt.size) if flt else t
        ptr = self.b.bitcast(p, it.as_pointer())

        def val(n):
            v = self.convert(self.expr(n), n.ty, vt)
            return self.b.bitcast(v, it) if flt else v

        def out(v):
            return self.b.bitcast(v, t) if flt else v
        if name in ("__atomic_load_n", "__atomic_load"):
            v = self.b.load_atomic(ptr, "seq_cst", max(vt.size, 1))
            if name == "__atomic_load":
                self.store_raw(v, self.expr(a[1]), it)
                return ir.Constant(I32, 0)
            return out(v)
        if name in ("__atomic_store_n", "__atomic_store", "__sync_lock_release"):
            v = ir.Constant(it, 0) if name == "__sync_lock_release" else \
                (self.load_raw(self.expr(a[1]), it) if name == "__atomic_store" else val(a[1]))
            self.b.store_atomic(v, ptr, "seq_cst", max(vt.size, 1))
            return ir.Constant(I32, 0)
        if name in ("__atomic_exchange_n", "__atomic_exchange", "__sync_lock_test_and_set"):
            v = self.load_raw(self.expr(a[1]), it) if name == "__atomic_exchange" else val(a[1])
            r = self.b.atomic_rmw("xchg", ptr, v, "seq_cst")
            if name == "__atomic_exchange":
                self.store_raw(r, self.expr(a[2]), it)
                return ir.Constant(I32, 0)
            return out(r)
        if "compare_exchange" in name or "compare_and_swap" in name:
            if name.startswith("__sync"):
                exp, new = val(a[1]), val(a[2])
            else:
                ep = self.expr(a[1])
                exp = self.load_raw(ep, it)
                new = self.load_raw(self.expr(a[2]), it) if name == "__atomic_compare_exchange" else val(a[2])
            r = self.b.cmpxchg(ptr, exp, new, "seq_cst", "seq_cst")
            old, ok = self.b.extract_value(r, 0), self.b.extract_value(r, 1)
            if name == "__sync_val_compare_and_swap":
                return out(old)
            if not name.startswith("__sync"):
                self.store_raw(old, ep, it)                   # (the value seen, as GCC writes it back)
            return self.b.zext(ok, I8)
        op = None
        for k in ("add", "sub", "and", "or", "xor"):
            if f"_{k}_fetch" in name or f"fetch_{k}" in name or f"_{k}_and_fetch" in name or f"fetch_and_{k}" in name:
                op = k
        if op is None or flt:
            raise CError(f"{name} is not supported by ANX C yet")
        v = val(a[1])
        if vt.kind == "ptr":
            raise CError(f"{name} on a pointer is not supported by ANX C yet")
        r = self.b.atomic_rmw(op, ptr, v, "seq_cst")
        if "fetch_" in name and not name.startswith("__atomic_fetch") and not name.startswith("__sync_fetch"):
            pass
        if name.endswith("_fetch") or "_and_fetch" in name:      # the new value
            return {"add": self.b.add, "sub": self.b.sub, "and": self.b.and_, "or": self.b.or_,
                    "xor": self.b.xor}[op](r, v)
        return r

    def e_builtin(self, e):
        name = e.val
        a = e.args
        intr = lambda nm, ret, ats: self.m.globals.get(nm) or ir.Function(self.m, ir.FunctionType(ret, ats), name=nm)
        if name in ("__builtin_unreachable", "__builtin_trap", "__builtin_abort"):
            if name != "__builtin_unreachable":
                f = self.m.globals.get("abort") or ir.Function(self.m, ir.FunctionType(VOID, []), name="abort")
                self.b.call(f, [])
            self.b.unreachable()
            self.b.position_at_end(self.new_block("after"))
            return ir.Constant(I32, 0)
        if name in ("__builtin_memcpy", "__builtin_memmove", "__builtin_memset"):
            cname = name[10:]
            sz = self.int_cast(self.expr(a[2]), I64, False)
            if cname == "memset":
                f = self.m.globals.get("memset") or ir.Function(self.m, ir.FunctionType(P8, [P8, I32, I64]),
                                                                  name="memset")
                return self.b.call(f, [self.expr(a[0]), self.int_cast(self.expr(a[1]), I32, True), sz])
            d_, s_ = self.expr(a[0]), self.expr(a[1])
            if cname == "memcpy" and isinstance(sz, ir.Constant) and sz.constant in (16, 32, 64) and \
                    self.tgt.arch == "x86_64":                # (a vector's bytes: moved whole, no call)
                self._vintr(f"llvm.anx.vcopy.{sz.constant}", [d_, s_])
                return d_
            f = self.m.globals.get(cname) or ir.Function(self.m, ir.FunctionType(P8, [P8, P8, I64]), name=cname)
            return self.b.call(f, [d_, s_, sz])
        if name in ("__builtin_clz", "__builtin_clzl", "__builtin_clzll", "__builtin_ctz", "__builtin_ctzl",
                    "__builtin_ctzll", "__builtin_popcount", "__builtin_popcountl", "__builtin_popcountll"):
            v = self.expr(a[0])
            w = v.type.width
            base = "ctlz" if "clz" in name else "cttz" if "ctz" in name else "ctpop"
            f = intr(f"llvm.{base}.i{w}", v.type, [v.type] + ([I1] if base != "ctpop" else []))
            r = self.b.call(f, [v] + ([ir.Constant(I1, 0)] if base != "ctpop" else []))
            return self.int_cast(r, I32, False)
        if name in ("__builtin_bswap16", "__builtin_bswap32", "__builtin_bswap64"):
            v = self.expr(a[0])
            f = intr(f"llvm.bswap.i{v.type.width}", v.type, [v.type])
            return self.b.call(f, [v])
        if name in ("__builtin_add_overflow", "__builtin_sub_overflow", "__builtin_mul_overflow"):
            x, y = self.expr(a[0]), self.expr(a[1])
            rt = a[2].ty.base
            t = ity(rt)
            x = self.convert(x, a[0].ty, rt)
            y = self.convert(y, a[1].ty, rt)
            op = name[10:13]
            s = "u" if rt.unsigned else "s"
            f = intr(f"llvm.{s}{op}.with.overflow.i{t.width}", ir.LiteralStructType([t, I1]), [t, t])
            r = self.b.call(f, [x, y])
            self.store_raw(self.b.extract_value(r, 0), self.expr(a[2]), t)
            return self.b.zext(self.b.extract_value(r, 1), I8)
        if name in ("__builtin_isnan", "__builtin_isinf", "__builtin_isfinite"):
            v = self.expr(a[0])
            if name == "__builtin_isnan":
                return self.b.zext(self.b.fcmp_unordered("uno", v, v), I32)
            f = intr(f"llvm.fabs.f{64 if isinstance(v.type, ir.DoubleType) else 32}", v.type, [v.type])
            av = self.b.call(f, [v])
            inf = ir.Constant(v.type, float("inf"))
            if name == "__builtin_isinf":
                return self.b.zext(self.b.fcmp_ordered("==", av, inf), I32)
            return self.b.zext(self.b.fcmp_ordered("<", av, inf), I32)
        if name in ("__builtin_huge_val", "__builtin_inf", "__builtin_infinity"):
            return ir.Constant(F64, float("inf"))
        if name == "__builtin_nan":
            return ir.Constant(F64, float("nan"))
        if name in ("__builtin_fabs", "__builtin_sqrt", "__builtin_rint", "__builtin_floor", "__builtin_ceil",
                    "__builtin_trunc"):
            v = self.convert(self.expr(a[0]), a[0].ty, e.ty)
            f = intr(f"llvm.{name[10:]}.f64", F64, [F64])
            return self.b.call(f, [v])
        if name in ("__builtin_fabsf", "__builtin_sqrtf", "__builtin_floorf", "__builtin_ceilf", "__builtin_truncf",
                    "__builtin_rintf"):
            v = self.convert(self.expr(a[0]), a[0].ty, e.ty)
            return self.b.call(intr(f"llvm.{name[10:-1]}.f32", F32, [F32]), [v])
        if name == "__builtin_fmaf":
            vs = [self.convert(self.expr(x), x.ty, e.ty) for x in a[:3]]
            return self.b.call(intr("llvm.fma.f32", F32, [F32, F32, F32]), vs)
        if name == "__builtin_fma":
            vs = [self.convert(self.expr(x), x.ty, e.ty) for x in a[:3]]
            return self.b.call(intr("llvm.fma.f64", F64, [F64, F64, F64]), vs)
        if name == "__builtin_va_start":
            # the backend fills the va_list (System V: gp/fp offsets, overflow and register save areas; Windows:
            # the address past the last named argument in the caller's home area)
            ap = self.lval(a[0]) if self.va_ptr() else self.expr(a[0])
            self.b.call(intr("llvm.va_start", VOID, [P8]), [ap])
            return ir.Constant(I32, 0)
        if name == "__builtin_va_end":
            return ir.Constant(I32, 0)
        if name == "__builtin_va_copy":
            if self.va_ptr():
                self.b.store(self.load_raw(self.lval(a[1]), P8), self.b.bitcast(self.lval(a[0]), P8.as_pointer()))
            else:
                self.copy(self.expr(a[0]), self.expr(a[1]), 32 if self.tgt.arch == "aarch64" else 24)
            return ir.Constant(I32, 0)
        if name == "__builtin_va_arg":
            return self.va_arg(a[0], e.ty)
        if name == "__builtin_frame_address":
            f = intr("llvm.frameaddress.p0i8", P8, [I32])
            return self.b.call(f, [ir.Constant(I32, 0)])
        if name == "__builtin_alloca":
            sz = self.int_cast(self.expr(a[0]), I64, False)
            return self.b.alloca(I8, sz)
        if name == "__builtin_anx_gemmd":                        # (ANX x64 with AVX: B in place, C written directly)
            kind = self._gemm_kind(a[0])
            f = intr(f"llvm.anx.gemmd.{kind}", VOID, [I64, P8, P8, I64, P8, I64, I64])
            self.b.call(f, [self.int_cast(self.expr(a[1]), I64, True), self.b.bitcast(self.expr(a[2]), P8),
                            self.b.bitcast(self.expr(a[3]), P8), self.int_cast(self.expr(a[4]), I64, True),
                            self.b.bitcast(self.expr(a[5]), P8), self.int_cast(self.expr(a[6]), I64, True),
                            self.int_cast(self.expr(a[7]), I64, True)])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_gemms":                        # (ANX x64 with AVX: the GEMM kernel reading B
            kind = self._gemm_kind(a[0])                         # straight from the matrix, ldb bytes a row)
            f = intr(f"llvm.anx.gemms.{kind}", VOID, [I64, P8, P8, I64, P8, P8])
            self.b.call(f, [self.int_cast(self.expr(a[1]), I64, True), self.b.bitcast(self.expr(a[2]), P8),
                            self.b.bitcast(self.expr(a[3]), P8), self.int_cast(self.expr(a[4]), I64, True),
                            self.b.bitcast(self.expr(a[5]), P8), self.b.bitcast(self.expr(a[6]), P8)])
            return ir.Constant(I32, 0)
        if name in ("__builtin_anx_gemmk", "__builtin_anx_vdot", "__builtin_anx_axpy", "__builtin_anx_dq8",
                    "__builtin_anx_dq8x4"):   # (ANX x64 with AVX:
                                                                                         # GEMM kernel, dot, axpy)
            kind = self._gemm_kind(a[0])
            f = intr(f"llvm.anx.{name[14:]}.{kind}", VOID, [I64, P8, P8, P8, P8])
            self.b.call(f, [self.int_cast(self.expr(a[1]), I64, True)] +
                        [self.b.bitcast(self.expr(x), P8) for x in a[2:6]])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_vbin":                         # (ANX x64 with AVX: r[i] = x[i] op y[i] over n,
            code = int(self.const_value(a[0]))                   # in 256-bit vectors; code: float32 + 2 op + 8 mode)
            f = intr(f"llvm.anx.vbin.{code}", VOID, [I64, P8, P8, P8])
            self.b.call(f, [self.int_cast(self.expr(a[1]), I64, True)] +
                        [self.b.bitcast(self.expr(x), P8) for x in a[2:5]])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_vun":                          # (ANX x64 with AVX2: r[i] = f(x[i]) over n
            code = int(self.const_value(a[0]))                   # float32s, 8 a step; code 1 + 2 f: exp tanh sigmoid)
            f = intr(f"llvm.anx.vun.{code}", VOID, [I64, P8, P8])
            self.b.call(f, [self.int_cast(self.expr(a[1]), I64, True)] +
                        [self.b.bitcast(self.expr(x), P8) for x in a[2:4]])
            return ir.Constant(I32, 0)
        if name in ("__builtin_anx_movsb", "__builtin_anx_stosb"):   # (ANX x64: rep movsb / rep stosb)
            k = name[-5:]
            f = intr(f"llvm.anx.{k}", VOID, [P8, I64, I64])
            second = self.b.ptrtoint(self.expr(a[1]), I64) if k == "movsb" else self.int_cast(self.expr(a[1]), I64, False)
            self.b.call(f, [self.b.bitcast(self.expr(a[0]), P8), second, self.int_cast(self.expr(a[2]), I64, False)])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_syscall":                      # (ANX x64, Linux: the kernel called directly,
            f = intr("llvm.anx.syscall", I64, [I64] * 7)         # number and up to six words; no C library)
            args = [self.int_cast(self.expr(x), I64, True) for x in a[:7]]
            args += [ir.Constant(I64, 0)] * (7 - len(args))
            return self.b.call(f, args)
        if name == "__builtin_anx_cpuid":                        # (ANX x64 only: cpuid into four words)
            f = intr("llvm.anx.cpuid", VOID, [I32, I32, P8])
            self.b.call(f, [self.int_cast(self.expr(a[0]), I32, False), self.int_cast(self.expr(a[1]), I32, False),
                            self.b.bitcast(self.expr(a[2]), P8)])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_sha256":                      # (ANX x64: SHA-256 blocks with the SHA extensions)
            f = intr("llvm.anx.sha256", VOID, [P8, P8, I64])
            self.b.call(f, [self.b.bitcast(self.expr(a[0]), P8), self.b.bitcast(self.expr(a[1]), P8),
                            self.int_cast(self.expr(a[2]), I64, True)])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_frame_slots":                 # an Apsi function's value slots: only this
            p = self.expr(a[0])                                 # function writes them; others (the GC through
            for _ in range(8):                                  # the frame) only read them, so loads of them
                if getattr(p, "opname", None) in ("bitcast", "getelementptr"):   # may be reused across calls
                    p = p.operands[0]
                else:
                    break
            if getattr(p, "opname", None) == "alloca":
                p._anx_frame = True
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_pause":                       # (ANX x64: the spin-wait hint)
            self.b.call(intr("llvm.anx.pause", VOID, []), [])
            return ir.Constant(I32, 0)
        if name == "__builtin_anx_readfs":                       # (ANX x64, Linux: a word at fs:[offset])
            f = intr("llvm.anx.readfs", I64, [I32])
            return self.b.call(f, [self.int_cast(self.expr(a[0]), I32, False)])
        if name == "__builtin_anx_readgs":                       # (ANX x64 only: a word at gs:[offset])
            f = intr("llvm.anx.readgs", I64, [I32])
            return self.b.call(f, [self.int_cast(self.expr(a[0]), I32, False)])
        if name == "__builtin_anx_xgetbv":
            f = intr("llvm.anx.xgetbv", I64, [I32])
            return self.b.call(f, [self.int_cast(self.expr(a[0]), I32, False)])
        if name in ("__builtin_creal", "__builtin_cimag", "__builtin_crealf", "__builtin_cimagf"):
            z = self.expr(a[0])
            if not a[0].ty.is_cplx():
                return self.convert(z, a[0].ty, e.ty) if "creal" in name else ir.Constant(ity(e.ty), 0.0)
            re, im = self.cparts(z, a[0].ty)
            return re if "creal" in name else im
        if name in ("__builtin_conj", "__builtin_conjf"):
            z = self.expr(a[0])
            re, im = self.cparts(z, a[0].ty)
            return self.cmake(re, self.b.fneg(im), a[0].ty)
        if name.startswith("__atomic_") or name.startswith("__sync_"):
            return self.atomic(name, a, e)
        if name == "__builtin_signbit":
            v = self.expr(a[0])
            w = 64 if isinstance(v.type, ir.DoubleType) else 32
            bits = self.b.bitcast(v, ir.IntType(w))
            return self.int_cast(self.b.lshr(bits, ir.Constant(ir.IntType(w), w - 1)), I32, False)
        if name == "__builtin_copysign":
            x = self.convert(self.expr(a[0]), a[0].ty, e.ty)
            y = self.convert(self.expr(a[1]), a[1].ty, e.ty)
            bx, by = self.b.bitcast(x, I64), self.b.bitcast(y, I64)
            sign = ir.Constant(I64, -(1 << 63))
            r = self.b.or_(self.b.and_(bx, ir.Constant(I64, (1 << 63) - 1)), self.b.and_(by, sign))
            return self.b.bitcast(r, F64)
        if name in ("__builtin_fmin", "__builtin_fmax"):
            f = self.m.globals.get(name[10:]) or ir.Function(self.m, ir.FunctionType(F64, [F64, F64]), name=name[10:])
            return self.b.call(f, [self.convert(self.expr(x), x.ty, e.ty) for x in a[:2]])
        if name in ("__builtin_parity", "__builtin_ffs", "__builtin_ffsll"):
            v = self.expr(a[0])
            w = v.type.width
            if name == "__builtin_parity":
                r = self.b.call(intr(f"llvm.ctpop.i{w}", v.type, [v.type]), [v])
                return self.int_cast(self.b.and_(r, ir.Constant(v.type, 1)), I32, False)
            tz = self.b.call(intr(f"llvm.cttz.i{w}", v.type, [v.type, I1]), [v, ir.Constant(I1, 0)])
            one = self.b.add(tz, ir.Constant(v.type, 1))
            z = self.b.icmp_unsigned("==", v, ir.Constant(v.type, 0))
            return self.int_cast(self.b.select(z, ir.Constant(v.type, 0), one), I32, False)
        raise CError(f"{name} is not supported by ANX C yet")


def _safe(name):
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)
