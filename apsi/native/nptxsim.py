"""A NPTX interpreter: runs kernels on the processor, one Python generator per thread, so the card's code can be
checked where there is no card (the tests: Apsi's own NPTX against the reference results). Slow (about a million
instructions a second): for small launches.

    sim = Sim(nptx_text)
    a = sim.alloc(4 * n); sim.write(a, bytes)
    sim.launch("kernel", grid=(g, 1, 1), block=(256, 1, 1), args=[a, n, 1.5], shared=0)
    sim.read(a, 4 * n)

Covers the instructions Apsi's kernels use (both ANX NPTX's and LLVM's): integer and float arithmetic, comparisons,
conversions, loads and stores in every state space (vectors too), atomics, shuffles, barriers, calls, bf16 tensor
core products (mma.sync m16n8k16), ldmatrix and cp.async. Threads of a warp meet at each warp-wide instruction;
a block's threads at bar.sync.
"""
import math
import re
import struct

GLOBAL_BASE = 0x1000_0000_0000
SHARED_BASE = 0x2000_0000_0000           # generic addresses of the shared window
LOCAL_BASE = 0x3000_0000_0000            # ... and of each thread's local frame (1 MB apart)
PARAM_BASE = 0x4000_0000_0000            # a kernel parameter's address (mov r, param; ld.param [r+k])
M64 = (1 << 64) - 1


class NPTXError(Exception):
    pass


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def f32_bits(x):
    try:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def bits_f32(b):
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def bits_f64(b):
    return struct.unpack("<d", struct.pack("<Q", b & M64))[0]


def bits_f16(b):
    return struct.unpack("<e", struct.pack("<H", b & 0xFFFF))[0]


def f16_bits(x):
    try:
        return struct.unpack("<H", struct.pack("<e", x))[0]
    except OverflowError:
        return 0x7C00 if x > 0 else 0xFC00


def bf16_bits(x):                                   # round to nearest even
    b = f32_bits(f32(x))
    if (b & 0x7F800000) == 0x7F800000 and b & 0x7FFFFF:
        return 0x7FC0
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def bits_bf16(b):
    return bits_f32((b & 0xFFFF) << 16)


def sx(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


# ------------------------------------------------------------------------------------------------- parsing
_TOK = re.compile(r"\s*(//[^\n]*|/\*.*?\*/|\"[^\"]*\"|[{}();,\[\]]|[^\s{}();,\[\]]+)", re.S)


class Func:
    def __init__(self, name, kernel):
        self.name, self.kernel = name, kernel
        self.params = []                  # [(name, type, size)]
        self.ret = []                     # return params
        self.code = []                    # [(guard, neg, op, operands)]
        self.labels = {}
        self.local_vars = {}              # name -> (size, align)
        self.local_size = 0
        self.param_sizes = {}
        self.shared_vars = {}


def _split_statements(text):
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return text


def parse(text):
    """{name: Func}, {global name: (space, size, align, init bytes or None)}"""
    text = _split_statements(text)
    funcs, globs = {}, {}
    i = 0
    n = len(text)
    # walk top level: directives up to ';' or function bodies in braces
    pos = 0
    while pos < n:
        m = re.compile(r"\s*").match(text, pos)
        pos = m.end()
        if pos >= n:
            break
        if text.startswith(".version", pos) or text.startswith(".target", pos) or \
                text.startswith(".address_size", pos):
            pos = text.index("\n", pos) + 1 if "\n" in text[pos:] else n
            continue
        # a declaration: up to ';' at depth 0, or a body '{...}'
        depth, j = 0, pos
        brace = None
        while j < n:
            ch = text[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "{" and depth == 0:
                brace = j
                break
            elif ch == ";" and depth == 0:
                break
            elif ch == "=" and depth == 0:               # an initialiser: up to the ';'
                k = text.index(";", j)
                j = k
                break
            j += 1
        head = text[pos:j].strip()
        if brace is not None:
            d, k = 0, brace
            while True:
                if text[k] == "{":
                    d += 1
                elif text[k] == "}":
                    d -= 1
                    if d == 0:
                        break
                k += 1
            body = text[brace + 1:k]
            pos = k + 1
            if ".entry" in head or ".func" in head:
                f = _parse_func(head, body)
                funcs[f.name] = f
            continue
        stmt = text[pos:j + 1]
        pos = j + 1
        if (".entry" in head or ".func" in head) and "(" in head:
            continue                                    # a prototype
        _parse_global(stmt, globs)
    return funcs, globs


def _parse_global(stmt, globs):
    s = stmt.strip().rstrip(";")
    if not s:
        return
    init = None
    if "=" in s:
        s, init_s = s.split("=", 1)
        nums = re.findall(r"-?\w+", init_s)
        init = nums
    toks = s.split()
    space = next((t for t in toks if t in (".global", ".shared", ".const", ".local")), None)
    if space is None:
        return
    al = 1
    if ".align" in toks:
        al = int(toks[toks.index(".align") + 1])
    ty = next((t for t in toks if re.fullmatch(r"\.(b|u|s|f)(8|16|32|64)", t)), ".b8")
    name_tok = toks[-1]
    m = re.match(r"([\w$.]+)(\[(\d*)\])?", name_tok)
    name = m.group(1)
    esz = int(ty[2:]) // 8
    count = int(m.group(3)) if m.group(3) else (0 if m.group(2) else 1)
    data = None
    if init is not None:
        buf = bytearray()
        for x in init:
            v = int(x, 0)
            buf += (v & ((1 << (8 * esz)) - 1)).to_bytes(esz, "little")
        data = bytes(buf)
    globs[name] = (space, count * esz, al, data, ".extern" in toks)


def _parse_func(head, body):
    kernel = ".entry" in head
    h = head
    ret = []
    if not kernel:
        m = re.search(r"\.func\s*(\(([^)]*)\))?\s*([\w$]+)\s*\(", h)
        name = m.group(3)
        if m.group(2):
            ret = [p.strip() for p in m.group(2).split(",") if p.strip()]
    else:
        m = re.search(r"\.entry\s+([\w$]+)\s*\(", h)
        name = m.group(1)
    f = Func(name, kernel)
    start = m.end() - 1                                 # (the parameter list: up to its own ')', before
    depth, end = 0, start                               # .maxntid and the like)
    for end in range(start, len(h)):
        if h[end] == "(":
            depth += 1
        elif h[end] == ")":
            depth -= 1
            if depth == 0:
                break
    inner = h[start + 1:end]
    for p in [p.strip() for p in inner.split(",") if p.strip()]:
        f.params.append(_param_decl(p))
    f.ret = [_param_decl(p) for p in ret]
    # statements of the body
    body = body.replace("\n", " ")
    stmts = []
    buf = ""
    depth = 0
    for ch in body:
        if ch in "{}" and not buf.strip():              # (a scope; braces inside a statement are a vector)
            stmts.append(ch)
            buf = ""
            continue
        if ch == ";":
            stmts.append(buf.strip())
            buf = ""
            continue
        buf += ch
        if ch == ":" and re.fullmatch(r"\s*[\w$]+:", buf):
            stmts.append(buf.strip())
            buf = ""
    if buf.strip():
        stmts.append(buf.strip())
    scope = 0
    for s in stmts:
        if not s:
            continue
        if s in ("{", "}"):
            continue
        if s.endswith(":") and re.fullmatch(r"[\w$]+:", s):
            f.labels[s[:-1]] = len(f.code)
            continue
        if s.startswith(".reg") or s.startswith(".pragma") or s.startswith(".maxntid") or \
                s.startswith(".minnctapersm") or s.startswith(".reqntid") or s.startswith(".maxnreg"):
            continue
        if s.startswith(".local") or s.startswith(".shared") or s.startswith(".param"):
            toks = s.split()
            al = int(toks[toks.index(".align") + 1]) if ".align" in toks else 8
            ty = next((t for t in toks if re.fullmatch(r"\.(b|u|s|f)(8|16|32|64)", t)), ".b64")
            m2 = re.match(r"([\w$]+)(\[(\d+)\])?", toks[-1])
            size = int(ty[2:]) // 8 * (int(m2.group(3)) if m2.group(3) else 1)
            if s.startswith(".local"):
                f.local_size = (f.local_size + al - 1) // al * al
                f.local_vars[m2.group(1)] = f.local_size
                f.local_size += size
            elif s.startswith(".param"):
                f.code.append((None, False, "param.decl", [m2.group(1), size]))
            else:                                       # (LLVM moves a kernel's own shared array into it)
                f.shared_vars[m2.group(1)] = (size, al)
            continue
        f.code.append(_parse_instr(s))
    f.code.append((None, False, "ret", []))
    return f


def _param_decl(p):
    toks = p.split()
    al = int(toks[toks.index(".align") + 1]) if ".align" in toks else 0
    ty = next((t for t in toks if re.fullmatch(r"\.(b|u|s|f)(8|16|32|64)", t)), ".b64")
    m = re.match(r"([\w$]+)(\[(\d+)\])?", toks[-1])
    size = int(ty[2:]) // 8 * (int(m.group(3)) if m.group(3) else 1)
    return (m.group(1), ty, size)


def _operands(s):
    out, buf, depth = [], "", 0
    for ch in s:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(buf.strip())
            buf = ""
        else:
            buf += ch
    if buf.strip():
        out.append(buf.strip())
    return out


def _parse_instr(s):
    guard, neg = None, False
    if s.startswith("@"):
        g, s = s.split(None, 1)
        neg = g.startswith("@!")
        guard = g[2:] if neg else g[1:]
    parts = s.split(None, 1)
    op = parts[0]
    ops = _operands(parts[1]) if len(parts) > 1 else []
    return (guard, neg, op, ops)


# ------------------------------------------------------------------------------------------------- running
class Sim:
    def __init__(self, text, global_bytes=64 << 20):
        self.funcs, self.globs = parse(text)
        self.mem = bytearray(global_bytes)
        self.top = 256
        self.sym = {}                                   # global variables: name -> address (global space)
        self.shared_syms = {}
        self.dyn_shared = None
        soff = 0
        for name, (space, size, al, data, ext) in self.globs.items():
            if space == ".shared":
                if ext:
                    self.dyn_shared = name
                    continue
                soff = (soff + al - 1) // al * al
                self.shared_syms[name] = soff
                soff += max(size, 1)
            else:
                a = self.alloc(max(size, 1), al)
                self.sym[name] = a
                if data:
                    self.write(a, data)
        for f in self.funcs.values():
            for name, (size, al) in f.shared_vars.items():
                soff = (soff + al - 1) // al * al
                self.shared_syms[name] = soff
                soff += max(size, 1)
        self.static_shared = soff
        self.executed = 0
        self.trace = None                              # [(space, bytes)] of one thread's stores, when a list
        self.trace_thread = 0

    # -- memory of the card
    def alloc(self, n, align=256):
        self.top = (self.top + align - 1) // align * align
        a = self.top
        self.top += n
        if self.top > len(self.mem):
            self.mem.extend(bytes(self.top - len(self.mem) + (1 << 20)))
        return GLOBAL_BASE + a

    def write(self, addr, data):
        o = addr - GLOBAL_BASE
        self.mem[o:o + len(data)] = data

    def read(self, addr, n):
        o = addr - GLOBAL_BASE
        return bytes(self.mem[o:o + n])

    # -- a launch
    def launch(self, name, grid, block, args, shared=0, max_instr=200_000_000):
        f = self.funcs.get(name)
        if f is None or not f.kernel:
            raise NPTXError(f"no kernel {name}")
        if len(args) != len(f.params):
            raise NPTXError(f"{name} takes {len(f.params)} arguments, {len(args)} given")
        pvals = {}
        for (pn, ty, size), v in zip(f.params, args):
            pvals[pn] = _param_bytes(ty, size, v)
        gx, gy, gz = (tuple(grid) + (1, 1))[:3]
        bx, by, bz = (tuple(block) + (1, 1))[:3]
        self.max_instr = max_instr
        for cz in range(gz):
            for cy in range(gy):
                for cx in range(gx):
                    self._block(f, pvals, (cx, cy, cz), (gx, gy, gz), (bx, by, bz), shared)

    def _block(self, f, pvals, cta, ncta, ntid, dyn):
        nthreads = ntid[0] * ntid[1] * ntid[2]
        smem = bytearray(self.static_shared + dyn + 16)
        dyn_base = (self.static_shared + 15) // 16 * 16
        threads = []
        for t in range(nthreads):
            tx = t % ntid[0]
            ty = (t // ntid[0]) % ntid[1]
            tz = t // (ntid[0] * ntid[1])
            th = _Thread(self, f, pvals, smem, dyn_base, (tx, ty, tz), ntid, cta, ncta, t)
            threads.append(th)
        gens = [th.run() for th in threads]
        waiting = [None] * nthreads                     # what a thread waits at: ("bar", id) or ("warp", ...)
        alive = [True] * nthreads
        pending = list(range(nthreads))
        while True:
            progressed = False
            for t in pending:
                try:
                    w = next(gens[t])
                    waiting[t] = w
                except StopIteration:
                    alive[t] = False
                    waiting[t] = None
                progressed = True
            pending = []
            if not any(alive):
                break
            # warp collectives whose members are all there
            done_any = False
            for w0 in range(0, nthreads, 32):
                lanes = [t for t in range(w0, min(w0 + 32, nthreads)) if alive[t] and waiting[t] and
                         waiting[t][0] == "warp"]
                if not lanes:
                    continue
                groups = {}
                for t in lanes:
                    groups.setdefault(waiting[t][1], []).append(t)
                for key, members in groups.items():
                    mask = waiting[members[0]][2]
                    need = [w0 + k for k in range(32) if (mask >> k) & 1 and w0 + k < nthreads and alive[w0 + k]]
                    if all(waiting[t] and waiting[t][0] == "warp" and waiting[t][1] == key for t in need):
                        _collective(self, [threads[t] for t in need], [waiting[t] for t in need])
                        for t in need:
                            waiting[t] = None
                            pending.append(t)
                        done_any = True
            if not done_any:
                live = [t for t in range(nthreads) if alive[t]]
                if live and all(waiting[t] and waiting[t][0] == "bar" for t in live):
                    for t in live:
                        waiting[t] = None
                        pending.append(t)
                    done_any = True
            if not done_any and not pending:
                states = {str(waiting[t][:2]) for t in range(nthreads) if alive[t]}
                raise NPTXError(f"the threads of a block wait for each other: {states}")


def _param_bytes(ty, size, v):
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).ljust(size, b"\0")
    if ty.startswith(".f"):
        return struct.pack("<f" if size == 4 else "<d", float(v))
    return (int(v) & ((1 << (8 * size)) - 1)).to_bytes(size, "little")


_TYPE_RE = re.compile(r"^(b|u|s|f)(8|16|32|64)$")


class _Thread:
    def __init__(self, sim, f, pvals, smem, dyn_base, tid, ntid, cta, ncta, flat_id):
        self.sim, self.f = sim, f
        self.pvals = pvals
        self.smem = smem
        self.dyn_base = dyn_base
        self.tid, self.ntid, self.cta, self.ncta = tid, ntid, cta, ncta
        self.lane = flat_id % 32
        self.flat = flat_id
        self.local = bytearray(1 << 16)
        self.local_top = 0
        blob, self.param_addr = bytearray(), {}
        for name, data in pvals.items():                # (the kernel's parameters, one after another)
            blob += bytes((-len(blob)) % 16)
            self.param_addr[name] = PARAM_BASE + len(blob)
            blob += data
        self.param_blob = blob

    # memory by address and space
    def _where(self, addr, space):
        if space == "global" or (space == "" and GLOBAL_BASE <= addr < SHARED_BASE):
            return self.sim.mem, addr - GLOBAL_BASE
        if space == "shared":
            return self.smem, addr
        if space == "" and SHARED_BASE <= addr < LOCAL_BASE:
            return self.smem, addr - SHARED_BASE
        if space == "local":
            return self.local, addr
        if space == "" and addr >= LOCAL_BASE:
            return self.local, addr - LOCAL_BASE
        if space == "param" or (space == "" and PARAM_BASE <= addr < PARAM_BASE + (1 << 32)):
            return self.param_blob, addr - PARAM_BASE
        if space == "const":
            return self.sim.mem, addr - GLOBAL_BASE
        raise NPTXError(f"an address {addr:#x} in no state space")

    def ld(self, addr, space, n):
        buf, o = self._where(addr, space)
        if self.sim.trace is not None and self.flat == self.sim.trace_thread and self.cta == (0, 0, 0) \
                and space != "local" and not (space == "" and addr >= LOCAL_BASE):
            self.sim.trace.append(("ld" + space, (addr, bytes(buf[o:o + n]))))
        if o < 0 or o + n > len(buf):
            raise NPTXError(f"a load out of bounds: {addr:#x} ({space or 'generic'}) in {self.f.name}")
        return bytes(buf[o:o + n])

    def st(self, addr, space, data):
        if self.sim.trace is not None and self.flat == self.sim.trace_thread and self.cta == (0, 0, 0):
            self.sim.trace.append((space, data))
        buf, o = self._where(addr, space)
        if o < 0 or o + len(data) > len(buf):
            raise NPTXError(f"a store out of bounds: {addr:#x} ({space or 'generic'}) in {self.f.name}")
        buf[o:o + len(data)] = data

    def run(self):
        yield from self.call(self.f, None, None)

    def call(self, f, argbytes, retnames):
        """run f; argbytes: {param name: bytes} for a .func"""
        regs = {}
        params = dict(self.pvals) if f.kernel else dict(argbytes)
        frame = self.local_top
        self.local_top = (self.local_top + f.local_size + 15) // 16 * 16
        local_vars = {k: frame + v for k, v in f.local_vars.items()}
        ret_store = {}
        code = f.code
        labels = f.labels
        pc = 0
        sim = self.sim
        call_params = {}
        while True:
            guard, neg, op, ops = code[pc]
            pc += 1
            sim.executed += 1
            if sim.executed > sim.max_instr:
                raise NPTXError("too many instructions (an endless loop?)")
            if guard is not None:
                g = regs.get(guard, False)
                if g == neg:
                    continue
            base = op.split(".", 1)[0]
            if base == "bra":
                pc = labels[ops[0]]
                continue
            if base == "ret" or base == "exit":
                self.local_top = frame
                if not f.kernel:
                    return ret_store
                return
            if base == "param" and op == "param.decl":
                call_params[ops[0]] = bytearray(ops[1])
                continue
            if base == "call":
                yield from self._do_call(op, ops, regs, call_params)
                continue
            if base == "bar" or op.startswith("barrier.sync"):
                yield ("bar", 0)
                continue
            if base in ("shfl", "mma", "ldmatrix", "activemask", "vote", "match", "redux"):
                res = yield ("warp", (id(code), pc), _warp_mask(self, op, ops, regs), op, ops, regs)
                continue
            try:
                _exec(self, op, ops, regs, params, local_vars, ret_store, call_params)
            except NPTXError:
                raise
            except Exception as e:
                raise NPTXError(f"{f.name}: {op} {', '.join(ops)}: {type(e).__name__}: {e}") from None

    def _do_call(self, op, ops, regs, call_params):
        # call.uni (retval0), name, (param0, param1);  or  call.uni name, (params);
        if ops[0].startswith("("):
            rets = [x.strip() for x in ops[0][1:-1].split(",") if x.strip()]
            name = ops[1]
            args = [x.strip() for x in ops[2][1:-1].split(",") if x.strip()] if len(ops) > 2 else []
        else:
            rets = []
            name = ops[0]
            args = [x.strip() for x in ops[1][1:-1].split(",") if x.strip()] if len(ops) > 1 else []
        f = self.sim.funcs.get(name)
        if f is None:
            raise NPTXError(f"no function {name}")
        argb = {}
        for (pn, ty, size), a in zip(f.params, args):
            argb[pn] = bytes(call_params[a])
        out = yield from self.call(f, argb, rets)
        for (pn, ty, size), r in zip(f.ret, rets):
            call_params[r] = bytearray(out.get(pn, bytes(size)))


def _warp_mask(th, op, ops, regs):
    if op.startswith("shfl.sync"):
        return _val(th, ops[-1], regs, "b32", None)
    return 0xFFFFFFFF


# ------------------------------------------------------------------------------------------------- operands
def _ty(op):
    """the last type suffix of an opcode (b32, f32, ...)"""
    for p in reversed(op.split(".")):
        if _TYPE_RE.match(p) or p in ("pred", "bf16", "f16", "bf16x2", "f16x2"):
            return p
    return None


def _types(op):
    return [p for p in op.split(".") if _TYPE_RE.match(p) or p in ("pred", "bf16", "f16", "bf16x2", "f16x2")]


_SPECIAL = {"%tid": "tid", "%ntid": "ntid", "%ctaid": "cta", "%nctaid": "ncta"}


def _val(th, s, regs, ty, params):
    """an operand's value as the instruction type ty sees it: int (unsigned bits) or float"""
    if s.startswith("%"):
        if s in regs:
            v = regs[s]
        elif "." in s and s.split(".")[0] in _SPECIAL:
            a, c = s.split(".")
            v = getattr(th, _SPECIAL[a])["xyz".index(c)]
        elif s == "%laneid":
            v = th.lane
        elif s == "%warpid":
            v = th.flat // 32
        elif s in ("%clock", "%clock64"):
            v = th.sim.executed
        elif s == "%lanemask_lt":
            v = (1 << th.lane) - 1
        else:
            v = 0                                          # (a register never written)
        return _as(v, ty)
    if s.startswith("0f"):
        b = int(s[2:], 16)
        return bits_f32(b) if ty and ty[0] == "f" else b
    if s.startswith("0d"):
        b = int(s[2:], 16)
        return bits_f64(b) if ty and ty[0] == "f" else b
    if s[0].isdigit() or s[0] == "-":
        v = int(s, 0)
        if ty and ty[0] == "f":
            return float(v)
        return v & M64
    # a symbol: a global's address
    sim = th.sim
    if s in sim.sym:
        return sim.sym[s]
    if s in sim.shared_syms:
        return sim.shared_syms[s]
    if s == sim.dyn_shared:
        return th.dyn_base
    if params is not None and s in params:
        return s
    raise NPTXError(f"an unknown operand {s}")


def _as(v, ty):
    """a register's content as type ty: floats are kept as Python floats for .f, ints as unsigned bits"""
    if ty is None:
        return v
    if ty[0] == "f" and ty not in ("f16x2",):
        if isinstance(v, float):
            return v
        w = int(ty[1:]) if ty[1:].isdigit() else 32
        if w == 32:
            return bits_f32(v)
        if w == 64:
            return bits_f64(v)
        if w == 16:
            return bits_f16(v)
    if isinstance(v, float):
        w = _bits_of(ty)
        return f32_bits(v) if w == 32 else f64_bits(v) if w == 64 else f16_bits(v) if w == 16 else int(v)
    if isinstance(v, bool):
        return int(v)
    return v


def _bits_of(ty):
    if ty in ("pred",):
        return 1
    if ty in ("bf16", "f16"):
        return 16
    if ty in ("bf16x2", "f16x2"):
        return 32
    return int(ty[1:])


def _set(regs, d, v, ty):
    if ty == "pred":
        regs[d] = bool(v)
        return
    if ty[0] == "f" and ty not in ("f16x2",):
        w = int(ty[1:])
        if w == 32:
            regs[d] = f32(v)
        elif w == 64:
            regs[d] = float(v)
        else:
            regs[d] = f16_bits(v)
        return
    w = _bits_of(ty)
    regs[d] = int(v) & ((1 << w) - 1)


def _addr(th, s, regs, local_vars, params):
    """[reg+off] / [sym+off] -> (kind, value)"""
    inner = s.strip()[1:-1].strip()
    off = 0
    m = re.match(r"(.+?)\s*\+\s*(-?\w+)$", inner)
    if m:
        inner, off = m.group(1).strip(), int(m.group(2), 0)
    if inner.startswith("%"):
        return ("a", (_val(th, inner, regs, "u64", None) + off) & M64)
    if params is not None and inner in params:
        return ("p", inner, off)
    if inner in local_vars:
        return ("a", local_vars[inner] + off)
    if inner.isdigit():
        return ("a", int(inner) + off)
    return ("a", _val(th, inner, regs, "u64", None) + off)


def _space_of(op):
    for sp in ("global", "shared", "local", "param", "const"):
        if f".{sp}" in op:
            return sp
    return ""


def _bytes_of(v, ty):
    w = _bits_of(ty) // 8 if ty not in ("u8", "s8", "b8") else 1
    if ty[0] == "f":
        if w == 4:
            return struct.pack("<f", v) if isinstance(v, float) else (v & 0xFFFFFFFF).to_bytes(4, "little")
        if w == 8:
            return struct.pack("<d", v) if isinstance(v, float) else (v & M64).to_bytes(8, "little")
        return (f16_bits(v) if isinstance(v, float) else v).to_bytes(2, "little")
    if isinstance(v, float):
        v = f32_bits(v) if w == 4 else f64_bits(v)
    return (int(v) & ((1 << (8 * w)) - 1)).to_bytes(w, "little")


def _from_bytes(b, ty):
    if ty[0] == "f":
        if len(b) == 4:
            return struct.unpack("<f", b)[0]
        if len(b) == 8:
            return struct.unpack("<d", b)[0]
        return struct.unpack("<e", b)[0]
    v = int.from_bytes(b, "little")
    if ty[0] == "s":
        v &= M64 if len(b) == 8 else v
        return sx(v, 8 * len(b)) & M64
    return v


def _vec(s):
    return [x.strip() for x in s.strip()[1:-1].split(",")]


# ------------------------------------------------------------------------------------------------- execution
def _rnd_int(x, mode):
    if math.isnan(x):
        return 0
    if math.isinf(x):
        return x
    if mode == "rni":
        return float(round(x))
    if mode == "rzi":
        return float(math.trunc(x))
    if mode == "rmi":
        return float(math.floor(x))
    if mode == "rpi":
        return float(math.ceil(x))
    return x


def _f2i(x, ty, mode):
    """a float to an int type, saturating as NPTX does (NaN -> 0)"""
    w = _bits_of(ty)
    if math.isnan(x):
        return 0
    if mode == "rni":
        r = round(x) if not math.isinf(x) else x
    elif mode == "rmi":
        r = math.floor(x) if not math.isinf(x) else x
    elif mode == "rpi":
        r = math.ceil(x) if not math.isinf(x) else x
    else:
        r = math.trunc(x) if not math.isinf(x) else x
    if ty[0] == "s":
        lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    else:
        lo, hi = 0, (1 << w) - 1
    if r < lo:
        r = lo
    elif r > hi:
        r = hi
    return int(r) & ((1 << w) - 1)


def _signed(v, ty):
    return sx(v, _bits_of(ty)) if ty[0] == "s" else v & ((1 << _bits_of(ty)) - 1)


def _fmin(a, b, nan=False):
    if math.isnan(a) or math.isnan(b):
        if nan:
            return math.nan
        return b if math.isnan(a) else a
    if a == b == 0:
        return a if math.copysign(1, a) < 0 else b
    return min(a, b)


def _fmax(a, b, nan=False):
    if math.isnan(a) or math.isnan(b):
        if nan:
            return math.nan
        return b if math.isnan(a) else a
    if a == b == 0:
        return a if math.copysign(1, a) > 0 else b
    return max(a, b)


def _fdiv(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a == 0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1, b)


def _fma(a, b, c):
    try:
        return math.fma(a, b, c)
    except (AttributeError, ValueError, OverflowError):
        from fractions import Fraction
        if any(math.isinf(x) or math.isnan(x) for x in (a, b, c)):
            return a * b + c
        return float(Fraction(a) * Fraction(b) + Fraction(c))


def _cmp(c, a, b, ty):
    if ty[0] == "f":
        un = math.isnan(a) or math.isnan(b)
        if c == "num":
            return not un
        if c == "nan":
            return un
        base = c.rstrip("u") if c.endswith("u") and c not in ("lu",) else c
        if c in ("equ", "neu", "ltu", "leu", "gtu", "geu"):
            base = c[:-1]
            if un:
                return True
        elif un:
            return False
        return {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[base]
    if ty[0] == "s":
        a, b = sx(a, _bits_of(ty)), sx(b, _bits_of(ty))
    else:
        m = (1 << _bits_of(ty)) - 1
        a, b = a & m, b & m
    return {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b, "lo": a < b,
            "ls": a <= b, "hi": a > b, "hs": a >= b}[c]


def _exec(th, op, ops, regs, params, local_vars, ret_store, call_params):
    parts = op.split(".")
    base = parts[0]
    ty = _ty(op)
    V = lambda s, t=ty: _val(th, s, regs, t, params)  # noqa: E731
    if base == "mov":
        d, s = ops
        if d.startswith("{"):                            # unpack: mov.b32 {a, b}, r
            total = _val(th, s, regs, "b" + str(_bits_of(ty)), params)
            ds = _vec(d)
            w = _bits_of(ty) // len(ds)
            for k, x in enumerate(ds):
                if x != "_":
                    regs[x] = (total >> (w * k)) & ((1 << w) - 1)
            return
        if s.startswith("{"):                            # pack
            ss = _vec(s)
            w = _bits_of(ty) // len(ss)
            total = 0
            for k, x in enumerate(ss):
                total |= (_val(th, x, regs, "b" + str(w), params) & ((1 << w) - 1)) << (w * k)
            regs[d] = total
            return
        if s in local_vars:
            regs[d] = local_vars[s]
            return
        if s in th.param_addr:
            regs[d] = th.param_addr[s]
            return
        v = V(s)
        if ty == "pred":
            regs[d] = bool(v)
            return
        _set(regs, d, v, ty)
        return
    if base in ("ld", "st"):
        return _ldst(th, op, parts, ops, regs, params, local_vars, ret_store, call_params)
    if base == "cvta":
        d, s = ops
        to = "to" in parts
        sp = parts[2] if to else parts[1]
        v = V(s, "u64") if s.startswith("%") else (local_vars[s] if s in local_vars else V(s, "u64"))
        bases = {"global": 0, "shared": SHARED_BASE, "local": LOCAL_BASE, "const": 0}
        regs[d] = (v - bases[sp]) if to else (v + bases[sp])
        return
    if base == "setp":
        c = parts[1]
        combine = parts[2] if parts[2] in ("and", "or", "xor") else None
        d = ops[0]
        dq = None
        if "|" in d:
            d, dq = d.split("|")
        a, b = V(ops[1]), V(ops[2])
        r = _cmp(c, a, b, ty)
        if combine:
            q = ops[3]
            qv = (not regs.get(q[1:], False)) if q.startswith("!") else regs.get(q, False)
            r = {"and": r and qv, "or": r or qv, "xor": r != qv}[combine]
        regs[d] = r
        if dq:
            regs[dq] = not r
        return
    if base == "selp":
        d, a, b, c = ops
        cv = (not regs.get(c[1:], False)) if c.startswith("!") else regs.get(c, False)
        _set(regs, d, V(a) if cv else V(b), ty)
        return
    if ty == "pred" and base in ("and", "or", "xor", "not"):
        def P(s):
            if s.startswith("!"):
                return not regs.get(s[1:], False)
            if s[0].isdigit():
                return bool(int(s))
            return regs.get(s, False)
        if base == "not":
            regs[ops[0]] = not P(ops[1])
        else:
            a, b = P(ops[1]), P(ops[2])
            regs[ops[0]] = {"and": a and b, "or": a or b, "xor": a != b}[base]
        return
    if base == "cvt":
        return _cvt(th, op, parts, ops, regs, params)
    if base in ("atom", "red"):
        return _atom(th, op, parts, ops, regs, params)
    if ty and ty[0] == "f" and ty not in ("f16x2", "bf16x2"):
        return _float_op(th, op, parts, base, ops, regs, params, ty)
    return _int_op(th, op, parts, base, ops, regs, params, ty)


def _float_op(th, op, parts, base, ops, regs, params, ty):
    V = lambda s: _val(th, s, regs, ty, params)  # noqa: E731
    d = ops[0]
    w = _bits_of(ty)
    rnd = (lambda x: f32(x)) if w == 32 else (lambda x: f16_bits(x)) if w == 16 else (lambda x: x)

    def put(x):
        if w == 16:
            regs[d] = f16_bits(x)
        elif w == 32:
            regs[d] = f32(x)
        else:
            regs[d] = float(x)
    ftz = "ftz" in parts
    if base in ("add", "sub", "mul"):
        a, b = V(ops[1]), V(ops[2])
        if w == 16:
            a, b = float(a), float(b)
        r = a + b if base == "add" else a - b if base == "sub" else a * b
        return put(r)
    if base == "div":
        return put(_fdiv(V(ops[1]), V(ops[2])))
    if base in ("fma", "mad"):
        return put(_fma(V(ops[1]), V(ops[2]), V(ops[3])))
    if base == "neg":
        return put(-V(ops[1]))
    if base == "abs":
        return put(abs(V(ops[1])))
    if base == "min":
        return put(_fmin(V(ops[1]), V(ops[2]), "NaN" in parts))
    if base == "max":
        return put(_fmax(V(ops[1]), V(ops[2]), "NaN" in parts))
    if base == "copysign":
        return put(math.copysign(V(ops[2]), V(ops[1])))
    x = V(ops[1]) if len(ops) > 1 else None
    if base == "sqrt":
        return put(math.sqrt(x) if x >= 0 else (math.nan if x == x else x))
    if base == "rsqrt":
        return put(1 / math.sqrt(x) if x > 0 else (math.inf if x == 0 else math.nan))
    if base == "rcp":
        return put(_fdiv(1.0, x))
    if base == "ex2":
        try:
            return put(2.0 ** x)
        except OverflowError:
            return put(math.inf)
    if base == "lg2":
        return put(math.log2(x) if x > 0 else (-math.inf if x == 0 else math.nan))
    if base == "sin":
        return put(math.sin(x) if math.isfinite(x) else math.nan)
    if base == "cos":
        return put(math.cos(x) if math.isfinite(x) else math.nan)
    if base == "tanh":
        return put(math.tanh(x))
    if base == "testp":
        raise NPTXError("testp")
    raise NPTXError(f"the float instruction {op}")


def _int_op(th, op, parts, base, ops, regs, params, ty):
    if ty is None:
        if base in ("membar", "fence", "trap", "nanosleep", "prefetch", "cp"):
            if base == "cp":
                return _cp_async(th, op, parts, ops, regs, params)
            if base == "trap":
                raise NPTXError(f"trap in {th.f.name}")
            return
        raise NPTXError(f"the instruction {op}")
    if base == "cp":
        return _cp_async(th, op, parts, ops, regs, params)
    w = _bits_of(ty)
    m = (1 << w) - 1
    V = lambda s, t=ty: _val(th, s, regs, t, params)  # noqa: E731
    d = ops[0]
    if base in ("atom", "red"):
        return _atom(th, op, parts, ops, regs, params)
    if base in ("add", "sub"):
        a, b = V(ops[1]), V(ops[2])
        r = a + b if base == "add" else a - b
        if "sat" in parts and ty == "s32":
            r = max(-(1 << 31), min((1 << 31) - 1, sx(a, 32) + (sx(b, 32) if base == "add" else -sx(b, 32))))
        regs[d] = r & m
        return
    if base in ("mul", "mad"):
        a, b = V(ops[1]), V(ops[2])
        mode = parts[1]
        if ty[0] == "s":
            a, b = sx(a, w), sx(b, w)
        else:
            a, b = a & m, b & m
        p = a * b
        if mode == "wide":
            r = p & ((1 << (2 * w)) - 1)
            if base == "mad":
                r = (r + V(ops[3], "b" + str(2 * w))) & ((1 << (2 * w)) - 1)
            regs[d] = r
            return
        if mode == "hi":
            r = (p >> w) & m
        else:
            r = p & m
        if base == "mad":
            r = (r + V(ops[3])) & m
        regs[d] = r
        return
    if base in ("div", "rem"):
        a, b = V(ops[1]), V(ops[2])
        if ty[0] == "s":
            a, b = sx(a, w), sx(b, w)
        else:
            a, b = a & m, b & m
        if b == 0:
            regs[d] = m if base == "div" else a & m
            return
        q = abs(a) // abs(b)
        if (a < 0) != (b < 0):
            q = -q
        r = q if base == "div" else a - q * b
        regs[d] = r & m
        return
    if base in ("and", "or", "xor"):
        a, b = V(ops[1]), V(ops[2])
        regs[d] = {"and": a & b, "or": a | b, "xor": a ^ b}[base] & m
        return
    if base == "not":
        regs[d] = ~V(ops[1]) & m
        return
    if base == "neg":
        regs[d] = (-V(ops[1])) & m
        return
    if base == "abs":
        regs[d] = abs(sx(V(ops[1]), w)) & m
        return
    if base in ("shl", "shr"):
        a = V(ops[1])
        s = V(ops[2], "u32") & 0xFFFFFFFF
        if base == "shl":
            regs[d] = (a << s) & m if s < w else 0
        elif ty[0] == "s":
            regs[d] = (sx(a, w) >> min(s, w - 1)) & m
        else:
            regs[d] = (a & m) >> s if s < w else 0
        return
    if base in ("min", "max"):
        a, b = V(ops[1]), V(ops[2])
        if ty[0] == "s":
            a, b = sx(a, w), sx(b, w)
        regs[d] = (min(a, b) if base == "min" else max(a, b)) & m
        return
    if base == "popc":
        regs[d] = bin(V(ops[1]) & m).count("1")
        return
    if base == "clz":
        v = V(ops[1]) & m
        regs[d] = w - v.bit_length()
        return
    if base == "brev":
        v = V(ops[1]) & m
        regs[d] = int(format(v, f"0{w}b")[::-1], 2)
        return
    if base == "bfe":
        a, pos, ln = V(ops[1]), V(ops[2], "u32") & 0xFF, V(ops[3], "u32") & 0xFF
        if ln == 0:
            regs[d] = 0
            return
        v = (a & m) >> pos if pos < w else 0
        v &= (1 << ln) - 1 if ln < w else m
        if ty[0] == "s" and ln > 0:
            sb = min(pos + ln - 1, w - 1)
            if (a >> sb) & 1:
                v |= m & ~((1 << ln) - 1)
        regs[d] = v & m
        return
    if base == "bfi":
        f_, b_, pos, ln = V(ops[1]), V(ops[2]), V(ops[3], "u32") & 0xFF, V(ops[4], "u32") & 0xFF
        mask = ((1 << ln) - 1) << pos if ln else 0
        regs[d] = ((b_ & ~mask) | ((f_ << pos) & mask)) & m
        return
    if base == "prmt":
        a, b, c = V(ops[1], "b32"), V(ops[2], "b32"), V(ops[3], "b32")
        bts = (a | (b << 32)).to_bytes(8, "little")
        r = 0
        for k in range(4):
            sel = (c >> (4 * k)) & 0xF
            byte = bts[sel & 7]
            if sel & 8:
                byte = 0xFF if byte & 0x80 else 0
            r |= byte << (8 * k)
        regs[d] = r
        return
    if base == "lop3":
        a, b, c, lut = V(ops[1]), V(ops[2]), V(ops[3]), V(ops[4])
        r = 0
        for k in range(w):
            idx = (((a >> k) & 1) << 2) | (((b >> k) & 1) << 1) | ((c >> k) & 1)
            r |= ((lut >> idx) & 1) << k
        regs[d] = r
        return
    if base == "shf":
        lo, hi, s = V(ops[1], "b32"), V(ops[2], "b32"), V(ops[3], "u32")
        s = min(s, 32) if "clamp" in parts else s & 31
        both = (hi << 32) | lo
        if "l" in parts:
            regs[d] = ((both << s) >> 32) & 0xFFFFFFFF
        else:
            regs[d] = (both >> s) & 0xFFFFFFFF
        return
    if base == "cvt":
        return _cvt(th, op, parts, ops, regs, params)
    raise NPTXError(f"the instruction {op}")


def _cvt(th, op, parts, ops, regs, params):
    ts = _types(op)
    dt, st = ts[0], ts[1]
    d, s = ops[0], ops[1]
    mode = next((p for p in parts[1:] if p in ("rn", "rz", "rm", "rp", "rni", "rzi", "rmi", "rpi")), None)
    if dt == "bf16x2" and st == "f32":                   # cvt.rn.bf16x2.f32 d, hi, lo
        hi, lo = _val(th, ops[1], regs, "f32", params), _val(th, ops[2], regs, "f32", params)
        regs[d] = (bf16_bits(hi) << 16) | bf16_bits(lo)
        return
    if st in ("bf16",):
        v = bits_bf16(_val(th, s, regs, "b16", params))
    elif st in ("f16",):
        v = bits_f16(_val(th, s, regs, "b16", params))
    else:
        v = _val(th, s, regs, st, params)
    if st[0] != "f" and st not in ("bf16",):
        v = _signed(v, st)
    if dt in ("bf16",):
        regs[d] = bf16_bits(v)
        return
    if dt == "f16":
        regs[d] = f16_bits(float(v))
        return
    if dt[0] == "f":
        if st[0] == "f" or st in ("bf16",):
            x = float(v)
            if mode in ("rni", "rzi", "rmi", "rpi"):
                x = _rnd_int(x, mode)
            if dt == "f32":
                regs[d] = f32(x)
            else:
                regs[d] = x
            return
        x = float(v) if abs(v) < (1 << 53) else float(v)
        regs[d] = f32(x) if dt == "f32" else x
        return
    if st[0] == "f" or st in ("bf16",):
        regs[d] = _f2i(float(v), dt, mode or "rzi")
        return
    w = _bits_of(dt)
    v = v & ((1 << w) - 1)
    if dt[0] == "s" and "sat" not in parts:
        pass
    regs[d] = v


def _ldst(th, op, parts, ops, regs, params, local_vars, ret_store, call_params):
    base = parts[0]
    sp = _space_of(op)
    ty = _ty(op)
    vec = next((int(p[1:]) for p in parts if p in ("v2", "v4", "v8")), 1)
    esz = 1 if ty in ("u8", "s8", "b8") else _bits_of(ty) // 8
    if base == "ld":
        d, a = ops
        ad = _addr(th, a, regs, local_vars, params if sp == "param" else None)
        if ad[0] == "p":
            src = params.get(ad[1]) if ad[1] in params else call_params.get(ad[1])
            if src is None:
                raise NPTXError(f"no parameter {ad[1]}")
            raw = bytes(src[ad[2]:ad[2] + esz * vec])
        elif sp == "param" and not (PARAM_BASE <= ad[1] < PARAM_BASE + (1 << 32)):
            raw = bytes(call_params[a.strip()[1:-1]][:esz * vec])
        else:
            raw = th.ld(ad[1], sp, esz * vec)
        ds = _vec(d) if d.startswith("{") else [d]
        for k, x in enumerate(ds):
            chunk = raw[k * esz:(k + 1) * esz]
            v = _from_bytes(chunk, ty)
            if ty in ("s8", "s16", "s32") and not x.startswith("%rd"):
                v &= 0xFFFFFFFF if esz < 8 else M64
            if ty[0] == "f":
                _set(regs, x, v, ty)
            else:
                regs[x] = v
        return
    a, s = ops
    inner = a.strip()[1:-1].strip()
    vals = _vec(s) if s.startswith("{") else [s]
    data = b"".join(_bytes_of(_val(th, x, regs, ty if ty not in ("u8", "s8", "b8") else "b16", params), ty)[:esz]
                    for x in vals)
    if sp == "param":
        name = inner.split("+")[0].strip()
        off = int(inner.split("+")[1]) if "+" in inner else 0
        if name in call_params:
            buf = call_params[name]
        else:
            buf = ret_store.setdefault(name, bytearray(16))
            if not isinstance(buf, bytearray):
                buf = ret_store[name] = bytearray(buf)
        if len(buf) < off + len(data):
            buf.extend(bytes(off + len(data) - len(buf)))
        buf[off:off + len(data)] = data
        return
    ad = _addr(th, a, regs, local_vars, None)
    th.st(ad[1], sp, data)


def _atom(th, op, parts, ops, regs, params):
    sp = _space_of(op)
    ty = _ty(op)
    red = parts[0] == "red"
    if red:
        a, v = ops
        d = None
    else:
        d, a, v = ops[0], ops[1], ops[2]
    kind = next(p for p in parts[1:] if p in ("add", "exch", "cas", "and", "or", "xor", "min", "max", "inc", "dec"))
    ad = _addr(th, a, regs, {}, None)[1]
    esz = _bits_of(ty) // 8
    old_b = th.ld(ad, sp, esz)
    old = _from_bytes(old_b, ty if ty[0] != "s" else "u" + ty[1:])
    x = _val(th, v, regs, ty, params)
    if ty[0] == "f":
        if kind == "add":
            new = f32(old + x) if esz == 4 else old + x
        elif kind == "exch":
            new = x
        elif kind in ("min", "max"):
            new = _fmin(old, x) if kind == "min" else _fmax(old, x)
        else:
            raise NPTXError(f"atom {kind} on floats")
    else:
        m = (1 << (8 * esz)) - 1
        if kind == "add":
            new = (old + x) & m
        elif kind == "exch":
            new = x & m
        elif kind == "cas":
            new = (_val(th, ops[3], regs, ty, params) & m) if old == (x & m) else old
        elif kind in ("and", "or", "xor"):
            new = {"and": old & x, "or": old | x, "xor": old ^ x}[kind] & m
        elif kind in ("min", "max"):
            a_, b_ = (sx(old, 8 * esz), sx(x, 8 * esz)) if ty[0] == "s" else (old, x & m)
            new = (min(a_, b_) if kind == "min" else max(a_, b_)) & m
        elif kind == "inc":
            new = 0 if old >= (x & m) else old + 1
        else:
            new = x & m if old == 0 or old > (x & m) else old - 1
    th.st(ad, sp, _bytes_of(new, ty))
    if d is not None:
        _set(regs, d, old, ty if ty[0] == "f" else "b" + str(8 * esz))


def _cp_async(th, op, parts, ops, regs, params):
    if "commit_group" in op or "wait_group" in op or "wait_all" in op:
        return
    # cp.async.cg.shared.global [dst], [src], 16, src_size;
    dst = _addr(th, ops[0], regs, {}, None)[1]
    src = _addr(th, ops[1], regs, {}, None)[1]
    n = int(ops[2])
    srcsize = _val(th, ops[3], regs, "u32", params) if len(ops) > 3 else n
    data = th.ld(src, "global", srcsize) if srcsize else b""
    th.st(dst, "shared", data + bytes(n - len(data)))


# ------------------------------------------------------------------------------------------------- the warp
def _collective(sim, threads, waits):
    op = waits[0][3]
    if op.startswith("shfl.sync"):
        parts = op.split(".")
        kind = parts[2]
        vals = {}
        for th, w in zip(threads, waits):
            _, _, _, _, ops, regs = w
            vals[th.lane] = _val(th, ops[1], regs, "b32", None)
        for th, w in zip(threads, waits):
            _, _, _, _, ops, regs = w
            d = ops[0]
            pd = None
            if "|" in d:
                d, pd = d.split("|")
            b = _val(th, ops[2], regs, "u32", None)
            c = _val(th, ops[3], regs, "u32", None)
            lane = th.lane
            seg_mask = (c >> 8) & 0x1F
            maxlane = ((lane & seg_mask) | (c & 0x1F & ~seg_mask))
            minlane = lane & seg_mask
            if kind == "bfly":
                j = lane ^ b
                ok = j <= maxlane
            elif kind == "down":
                j = lane + b
                ok = j <= maxlane
            elif kind == "up":
                j = lane - b
                ok = j >= minlane
            else:
                j = minlane | (b & ~seg_mask & 0x1F)
                ok = j <= maxlane
            if not ok or j not in vals:
                j = lane
            regs[d] = vals[j]
            if pd:
                regs[pd] = ok
        return
    if op.startswith("activemask"):
        m = sum(1 << th.lane for th in threads)
        for th, w in zip(threads, waits):
            w[5][w[4][0]] = m
        return
    if op.startswith("vote"):
        raise NPTXError("vote")
    if op.startswith("mma.sync"):
        return _mma(threads, waits, op)
    if op.startswith("ldmatrix"):
        return _ldmatrix(threads, waits, op)
    raise NPTXError(f"the warp instruction {op}")


def _mma(threads, waits, op):
    if "m16n8k16" not in op or ".bf16.bf16.f32" not in op and ".f16.f16.f32" not in op:
        raise NPTXError(f"the product {op}")
    conv = bits_bf16 if "bf16" in op else bits_f16
    A = [[0.0] * 16 for _ in range(16)]
    B = [[0.0] * 8 for _ in range(16)]
    Cm = [[0.0] * 8 for _ in range(16)]
    for th, w in zip(threads, waits):
        ops, regs = w[4], w[5]
        lane = th.lane
        g, t = lane >> 2, lane & 3
        a = [_val(th, x, regs, "b32", None) for x in _vec(ops[1])]
        b = [_val(th, x, regs, "b32", None) for x in _vec(ops[2])]
        c = [_val(th, x, regs, "f32", None) for x in _vec(ops[3])]
        if th.sim.trace is not None and th.flat == th.sim.trace_thread and th.cta == (0, 0, 0):
            th.sim.trace.append(("mma", (tuple(a), tuple(b), tuple(f32_bits(x) for x in c))))
        for k, (r, col) in enumerate(((g, t * 2), (g + 8, t * 2), (g, t * 2 + 8), (g + 8, t * 2 + 8))):
            A[r][col] = conv(a[k] & 0xFFFF)
            A[r][col + 1] = conv(a[k] >> 16)
        for k, kk in enumerate((t * 2, t * 2 + 8)):
            B[kk][g] = conv(b[k] & 0xFFFF)
            B[kk + 1][g] = conv(b[k] >> 16)
        Cm[g][t * 2], Cm[g][t * 2 + 1], Cm[g + 8][t * 2], Cm[g + 8][t * 2 + 1] = c
    D = [[0.0] * 8 for _ in range(16)]
    for r in range(16):
        for col in range(8):
            s = Cm[r][col]
            for k in range(16):
                s += A[r][k] * B[k][col]
            D[r][col] = f32(s)
    for th, w in zip(threads, waits):
        ops, regs = w[4], w[5]
        lane = th.lane
        g, t = lane >> 2, lane & 3
        ds = _vec(ops[0])
        for x, v in zip(ds, (D[g][t * 2], D[g][t * 2 + 1], D[g + 8][t * 2], D[g + 8][t * 2 + 1])):
            regs[x] = f32(v)


def _ldmatrix(threads, waits, op):
    nmat = 4 if ".x4" in op else 2 if ".x2" in op else 1
    trans = ".trans" in op
    rows = {}
    for th, w in zip(threads, waits):
        ops, regs = w[4], w[5]
        ad = _addr(th, ops[1], regs, {}, None)[1]
        rows[th.lane] = (th, ad)
    mats = []
    any_th = threads[0]
    sp = "shared"
    for i in range(nmat):
        m = []
        for r in range(8):
            th, ad = rows[i * 8 + r]
            raw = th.ld(ad, sp, 16)
            m.append([int.from_bytes(raw[2 * c:2 * c + 2], "little") for c in range(8)])
        mats.append(m)
    for th, w in zip(threads, waits):
        ops, regs = w[4], w[5]
        lane = th.lane
        r, c = lane >> 2, (lane & 3) * 2
        ds = _vec(ops[0])
        for i, x in enumerate(ds[:nmat]):
            m = mats[i]
            if trans:
                lo, hi = m[c][r], m[c + 1][r]
            else:
                lo, hi = m[r][c], m[r][c + 1]
            regs[x] = lo | (hi << 16)
    del any_th
