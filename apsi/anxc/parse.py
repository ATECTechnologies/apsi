"""ANX C: the parser. Tokens (apsi/anxc/lex.py) to typed declarations and function bodies (N nodes), in the
manner of a one-pass C compiler: every expression gets its C type while it is parsed, with the usual conversions
made explicit (casts), so the IR generator (apsi/anxc/gen.py) never guesses a type.

C11 without: _Generic, complex types, VLAs, K&R definitions; with the GNU extensions the runtime uses:
__attribute__ (sysv_abi, ms_abi, noreturn, unused, aligned, packed: read, the ABI ones kept), statement expressions
({ ... }), __builtin_* (gen.py), case ranges are not needed."""
from .ctype import CType, Target, layout, field
from .lex import CError, tokenize as _tokenize


def tokenize_text(s):
    return [x for x in _tokenize(s, "<asm>") if x[0] != "nl"]


class N:
    """an expression or statement node; op names below, ty its C type (expressions)"""
    __slots__ = ("op", "ty", "a", "b", "c", "d", "val", "tok", "args", "body", "name", "obj", "lbl", "cases",
                 "init", "mem")

    def __init__(self, op, ty=None, a=None, b=None, c=None, d=None, val=None, tok=None):
        self.op, self.ty, self.a, self.b, self.c, self.d, self.val, self.tok = op, ty, a, b, c, d, val, tok
        self.args = self.body = self.name = self.obj = self.lbl = self.cases = self.init = self.mem = None

    def __repr__(self):
        return f"N({self.op}, {self.ty!r})"


class Obj:
    """a variable or function"""
    __slots__ = ("name", "ty", "local", "static", "extern", "init", "is_def", "body", "params", "locals",
                 "inline", "noreturn", "returns_twice", "str_data", "used", "align", "va_obj", "tok", "tls", "rip",
                 "shared", "lazy")

    def __init__(self, name, ty, local=False):
        self.name, self.ty, self.local = name, ty, local
        self.static = self.extern = self.inline = self.noreturn = self.returns_twice = False
        self.tls = False
        self.rip = False
        self.shared = False                                  # (address_space(3): the card's shared memory)
        self.init = None
        self.is_def = False
        self.body = None
        self.params = None
        self.locals = None
        self.str_data = None
        self.used = False
        self.align = ty.align if ty is not None else 1
        self.va_obj = None
        self.tok = None
        self.lazy = None                                     # (a static function's body tokens, parsed when used)


class Init:
    """an initializer: expr (scalar), or children by index / member"""
    __slots__ = ("ty", "expr", "kids", "is_flex")

    def __init__(self, ty):
        self.ty, self.expr, self.kids, self.is_flex = ty, None, None, False


def parse_num(text, tgt):
    s = text.lower()
    if any(c in s for c in ".") or ("e" in s and not s.startswith("0x")) or (s.startswith("0x") and "p" in s):
        f = s.rstrip("fl")
        val = float.fromhex(f) if f.startswith("0x") else float(f)
        kind = "float" if s.endswith("f") else "double"
        return val, tgt.make(kind)
    body = s
    suf = ""
    while body and body[-1] in "ul":
        suf = body[-1] + suf
        body = body[:-1]
    if body.startswith("0x"):
        val, base = int(body, 16), 16
    elif body.startswith("0b"):
        val, base = int(body[2:], 2), 2
    elif len(body) > 1 and body.startswith("0"):
        val, base = int(body, 8), 8
    else:
        val, base = int(body), 10
    u = "u" in suf
    nl = suf.count("l")
    lsz = tgt.long_size
    if nl == 2:
        cands = ["llong"]
    elif nl == 1:
        cands = ["long", "llong"]
    else:
        cands = ["int", "long", "llong"]
    for k in cands:
        sz = 4 if k == "int" else (lsz if k == "long" else 8)
        lim_s = 1 << (sz * 8 - 1)
        if u:
            if val < (1 << (sz * 8)):
                return val, tgt.make(k, True)
        else:
            if val < lim_s:
                return val, tgt.make(k)
            if base != 10 and val < (1 << (sz * 8)):
                return val, tgt.make(k, True)
    return val & ((1 << 64) - 1), tgt.make("llong", True)


def const_eval_tokens(toks):
    """the value of an #if expression (integers; identifiers already replaced by 0)"""
    p = Parser(list(toks), Target())
    p.pp_mode = True
    e = p.conditional()
    return p.eval(e)


_ESC = {"n": 10, "t": 9, "r": 13, "0": 0, "a": 7, "b": 8, "f": 12, "v": 11, "\\": 92, "'": 39, '"': 34, "?": 63,
        "e": 27}


def unescape(s):
    """the bytes of a C string / character literal body"""
    out = bytearray()
    i = 0
    while i < len(s):
        c = s[i]
        if c != "\\":
            out += c.encode("utf-8")
            i += 1
            continue
        i += 1
        c = s[i]
        if c == "x":
            j = i + 1
            while j < len(s) and s[j] in "0123456789abcdefABCDEF":
                j += 1
            out.append(int(s[i + 1:j], 16) & 255)
            i = j
        elif c in "01234567":
            j = i
            while j < len(s) and j < i + 3 and s[j] in "01234567":
                j += 1
            out.append(int(s[i:j], 8) & 255)
            i = j
        elif c in "uU":
            n = 4 if c == "u" else 8
            out += chr(int(s[i + 1:i + 1 + n], 16)).encode("utf-8")
            i += 1 + n
        else:
            out.append(_ESC.get(c, ord(c)))
            i += 1
    return bytes(out)


class Parser:
    def __init__(self, toks, tgt):
        self.toks = toks
        self.pos = 0
        self.tgt = tgt
        self.scopes = [({}, {})]                             # (names, tags)
        self.declare("__int128_t", ("typedef", tgt.make("int128")))
        self.declare("__uint128_t", ("typedef", tgt.make("int128", True)))
        self.globals = []                                    # Obj in order
        self.fn = None                                       # the function being parsed
        self.pp_mode = False
        self.strings = 0
        self.brk = self.cont = None
        self.labels = None
        self.sw = None
        self.lazy_fns = []
        self.lazy_ok = True
        T = tgt
        self.t_void, self.t_bool, self.t_char = T.make("void"), T.make("bool", True), T.make("char", T.char_unsigned)
        self.t_int, self.t_uint, self.t_long = T.make("int"), T.make("int", True), T.make("long")
        self.t_ulong, self.t_llong, self.t_ullong = T.make("long", True), T.make("llong"), T.make("llong", True)
        self.t_double, self.t_float = T.make("double"), T.make("float")
        self.t_size = self.t_ullong if T.win else self.t_ulong
        self.t_ptrdiff = self.t_llong if T.win else self.t_long

    # ---- tokens
    def asm_stmt(self, t):
        """GCC extended asm. ANX C runs one kind: "cpuid" with its leaf in eax (and ecx), results in eax ebx ecx
        edx (the processor checks of zstd, libwebp, SDL, ...), as __builtin_anx_cpuid. Any other is an error."""
        start = self.pos
        self.next()
        while self.peek()[1] in ("volatile", "__volatile__", "__volatile", "inline", "goto"):
            self.next()
        self.expect("(")
        text = ""
        while self.peek()[0] == "str":
            text += self.next()[1][1:-1]
        groups, cur, depth = [[]], [], 0
        while True:
            x = self.next()
            if x[0] == "eof":
                self.err("unterminated asm statement", t)
            if x[1] == "(" and x[0] == "punct":
                depth += 1
            elif x[1] == ")" and x[0] == "punct":
                if depth == 0:
                    break
                depth -= 1
            elif x[1] == ":" and depth == 0 and x[0] == "punct":
                groups.append([])
                continue
            groups[-1].append(x)
        self.expect(";")
        body = " ".join(text.replace("\\n", " ").replace("\\t", " ").replace(";", " ; ").split()).strip()
        body = {".byte 0x0f, 0x01, 0xd0": "xgetbv", ".byte 0x0f,0x01,0xd0": "xgetbv", "rep ; nop": "pause",
                "rep nop": "pause", "bswapl %0": "bswap %0", "bswapq %0": "bswap %0"}.get(body, body)
        if body not in ("cpuid", "xgetbv", "bswap %0", "pause", ""):
            self.err("inline assembly is not supported by ANX C (only cpuid, xgetbv, bswap, pause and empty "
                     "barriers)", t)

        def operands(toks):
            out, k = [], 0
            while k < len(toks):
                if toks[k][0] != "str":
                    k += 1
                    continue
                cons = toks[k][1][1:-1]
                k += 1
                if k >= len(toks) or toks[k][1] != "(":
                    self.err("asm operand without (expression)", t)
                d, j = 0, k
                while j < len(toks):
                    if toks[j][1] == "(":
                        d += 1
                    elif toks[j][1] == ")":
                        d -= 1
                        if d == 0:
                            break
                    j += 1
                out.append((cons.lstrip("=+&"), toks[k:j + 1]))
                k = j + 1
            return out
        outs = operands(groups[1]) if len(groups) > 1 else []
        ins = operands(groups[2]) if len(groups) > 2 else []
        reg = {"a": 0, "b": 1, "c": 2, "d": 3}
        mk = lambda s_: [(k_, v_, t[2], t[3], frozenset(), True) for k_, v_, *_ in tokenize_text(s_)]  # noqa: E731
        new = None
        if body in ("", "pause"):                   # a compiler barrier (no code: ANX keeps memory order) / pause
            new = mk("__builtin_anx_pause();" if body == "pause" else ";")
        elif body == "xgetbv":
            ecx = next((e for c_, e in ins if c_ == "c"), None) or mk("0")
            new = mk("{ unsigned long long __anx_x = __builtin_anx_xgetbv(") + ecx + mk(");")
            for c_, e in outs:
                if c_ == "a":
                    new += e + mk("= (unsigned int)__anx_x;")
                elif c_ == "d":
                    new += e + mk("= (unsigned int)(__anx_x >> 32);")
            new += mk("}")
        elif body == "bswap %0":
            if not outs:
                self.err("bswap needs an output", t)
            o = outs[0][1]
            x = next((e for c_, e in ins if c_ in ("0", "r")), o)
            new = mk("{") + o + mk("= sizeof(") + o + mk(") == 8 ? __builtin_bswap64(") + x + \
                mk(") : __builtin_bswap32(") + x + mk("); }")
        if new is not None:
            self.toks[start:self.pos] = new
            self.pos = start
            return self.stmt()
        leaf = next((e for c_, e in ins if c_ == "a"), None)
        sub = next((e for c_, e in ins if c_ == "c"), None)
        if leaf is None:
            for c_, e in outs:                      # "+a"(x): the leaf comes in through the output
                if c_ == "a":
                    leaf = e
        if leaf is None or any(c_ not in reg for c_, _ in outs):
            self.err("cpuid needs its leaf in eax (\"a\") and results in a, b, c or d", t)
        new = mk("{ unsigned int __anx_r[4]; __builtin_anx_cpuid(") + leaf + mk(",") + \
            (sub if sub is not None else mk("0")) + mk(", __anx_r);")
        for c_, e in outs:
            new += e + mk(f"= __anx_r[{reg[c_]}];")
        new += mk("}")
        self.toks[start:self.pos] = new
        self.pos = start
        return self.stmt()

    def peek(self, k=0):
        return self.toks[self.pos + k] if self.pos + k < len(self.toks) else ("eof", "", "?", 0, frozenset(), True)

    def next(self):
        t = self.peek()
        self.pos += 1
        return t

    def at(self, s, k=0):
        t = self.peek(k)
        return t[1] == s and t[0] in ("punct", "id")

    def accept(self, s):
        if self.at(s):
            self.pos += 1
            return True
        return False

    def expect(self, s):
        t = self.next()
        if t[1] != s:
            raise CError(f"expected '{s}', found '{t[1]}'", t)
        return t

    def ident(self):
        t = self.next()
        if t[0] != "id":
            raise CError(f"expected a name, found '{t[1]}'", t)
        return t[1]

    def err(self, msg, t=None):
        raise CError(msg, t or self.peek())

    # ---- scopes
    def push(self):
        self.scopes.append(({}, {}))

    def pop(self):
        self.scopes.pop()

    def lookup(self, name):
        for names, _ in reversed(self.scopes):
            if name in names:
                return names[name]
        return None

    def lookup_tag(self, name, here=False):
        for names, tags in (reversed(self.scopes) if not here else [self.scopes[-1]]):
            if name in tags:
                return tags[name]
        return None

    def declare(self, name, what):
        self.scopes[-1][0][name] = what

    # ---- declarations
    _TYPE_WORDS = {"void", "_Bool", "char", "short", "int", "long", "float", "double", "signed", "unsigned",
                   "struct", "union", "enum", "typedef", "static", "extern", "inline", "const", "volatile",
                   "restrict", "register", "auto", "_Thread_local", "__thread", "_Noreturn", "_Alignas",
                   "__attribute__", "__restrict", "__restrict__", "__inline", "__inline__", "__extension__",
                   "_Atomic", "__declspec", "__cdecl", "__stdcall", "__int64", "__signed__", "__volatile__", "__int128", "_Complex", "__complex__",
                   "__const", "typeof", "__typeof__"}

    def is_typename(self, k=0):
        t = self.peek(k)
        if t[0] != "id":
            return False
        if t[1] in self._TYPE_WORDS:
            return True
        x = self.lookup(t[1])
        return isinstance(x, tuple) and x[0] == "typedef"

    def vector_attr(self, ty, attrs):
        vs = [a[1] for a in attrs if isinstance(a, tuple) and a[0] == "vector_size"]
        if not vs or not ty.is_num():
            return ty
        al = [a[1] for a in attrs if isinstance(a, tuple) and a[0] == "aligned"]
        return self.tgt.vector(ty, vs[0], al[0] if al else None)

    def attributes(self, attrs):
        while True:
            if self.accept("__attribute__"):
                self.expect("(")
                self.expect("(")
                depth = 0
                while True:
                    t = self.next()
                    if t[1] == "(":
                        depth += 1
                    elif t[1] == ")":
                        if depth == 0:
                            break
                        depth -= 1
                    elif t[0] == "id":
                        nm = t[1].strip("_")
                        attrs.add(nm)
                        if nm in ("aligned", "vector_size") and self.at("("):
                            self.next()
                            attrs.add((nm, self.eval(self.conditional())))
                            self.expect(")")
                self.expect(")")
            elif self.accept("__declspec"):
                self.expect("(")
                while not self.accept(")"):
                    attrs.add(self.next()[1])
            elif self.at("__cdecl") or self.at("__stdcall") or self.at("__extension__"):
                self.next()
            else:
                return

    def declspec(self, attrs=None):
        """-> (type, storage set); storage: typedef static extern inline thread noreturn"""
        attrs = attrs if attrs is not None else set()
        st = set()
        cnt = {}
        ty = None
        is_const = False
        while True:
            self.attributes(attrs)
            t = self.peek()
            if t[0] != "id":
                break
            w = t[1]
            if w in ("typedef", "static", "extern", "inline", "__inline", "__inline__", "_Thread_local", "__thread",
                     "_Noreturn", "register", "auto"):
                self.next()
                st.add({"__inline": "inline", "__inline__": "inline", "__thread": "thread",
                        "_Thread_local": "thread", "_Noreturn": "noreturn"}.get(w, w))
                continue
            if w in ("const", "__const"):
                self.next()
                is_const = True
                continue
            if w in ("volatile", "__volatile__", "restrict", "__restrict", "__restrict__", "_Atomic"):
                self.next()
                continue
            if w == "_Alignas":
                self.next()
                self.expect("(")
                if self.is_typename():
                    a = self.typename().align
                else:
                    a = self.eval(self.conditional())
                self.expect(")")
                attrs.add(("aligned", a))
                continue
            if w in ("struct", "union"):
                self.next()
                ty = self.struct_decl(w, attrs)
                continue
            if w == "enum":
                self.next()
                ty = self.enum_decl()
                continue
            if w in ("typeof", "__typeof__"):
                self.next()
                self.expect("(")
                ty = self.typename() if self.is_typename() else self.expr().ty
                self.expect(")")
                continue
            if w in ("void", "_Bool", "char", "short", "int", "long", "float", "double", "signed", "unsigned",
                     "__signed__", "__int64", "__int128", "_Complex", "__complex__"):
                self.next()
                w = {"__signed__": "signed", "__int64": "llong_", "__complex__": "_Complex"}.get(w, w)
                cnt[w] = cnt.get(w, 0) + 1
                continue
            if ty is None and not cnt:
                x = self.lookup(w)
                if isinstance(x, tuple) and x[0] == "typedef":
                    self.next()
                    ty = x[1]
                    continue
            break
        if cnt:
            u = "unsigned" in cnt
            if "void" in cnt:
                ty = self.t_void
            elif "_Bool" in cnt:
                ty = self.t_bool
            elif "char" in cnt:
                ty = self.tgt.make("char", u or ("signed" not in cnt and self.tgt.char_unsigned))
            elif "short" in cnt:
                ty = self.tgt.make("short", u)
            elif "_Complex" in cnt:
                ty = self.tgt.complex(self.t_float if "float" in cnt else self.tgt.make("double"))
            elif "float" in cnt:
                ty = self.t_float
            elif "double" in cnt:
                ty = self.tgt.make("double")
            elif "__int128" in cnt:
                ty = self.tgt.make("int128", u)
            elif cnt.get("long", 0) >= 2 or "llong_" in cnt:
                ty = self.tgt.make("llong", u)
            elif "long" in cnt:
                ty = self.tgt.make("long", u)
            else:
                ty = self.tgt.make("int", u)
        if ty is None:
            if st or is_const:
                ty = self.t_int                              # (static x = 0; implicit int)
            else:
                self.err(f"expected a type, found '{self.peek()[1]}'")
        if "noreturn" in attrs:
            st.add("noreturn")
        if "returns_twice" in attrs:
            st.add("returns_twice")
        if is_const:
            ty = _with_const(ty)
        return ty, st

    def struct_decl(self, kind, attrs):
        self.attributes(attrs)
        tag = None
        if self.peek()[0] == "id" and not self.at("{"):
            tag = self.ident()
        if tag and not self.at("{"):
            t = self.lookup_tag(tag)
            if t is None:
                t = CType(kind)
                t.tag = tag
                t.complete = False
                self.scopes[-1][1][tag] = t
            return t
        t = self.lookup_tag(tag, here=True) if tag else None
        if t is None or t.complete:
            t = CType(kind)
            t.tag = tag
            if tag:
                self.scopes[-1][1][tag] = t
        self.expect("{")
        members = []
        while not self.accept("}"):
            if self.accept(";"):
                continue
            mattrs = set()
            base, _ = self.declspec(mattrs)
            if self.accept(";"):                             # an anonymous struct / union
                members.append((None, base, None))
                continue
            while True:
                if self.at(":"):
                    self.next()
                    members.append((None, base, self.eval(self.conditional())))
                else:
                    mty, name = self.declarator(base)
                    bits = None
                    if self.accept(":"):
                        bits = self.eval(self.conditional())
                    self.attributes(mattrs)
                    members.append((name, mty, bits))
                if not self.accept(","):
                    break
            self.expect(";")
        self.attributes(attrs)
        layout(t, members, union=kind == "union")
        if "packed" in attrs:
            _pack(t, members)
        for a in attrs:
            if isinstance(a, tuple) and a[0] == "aligned":
                t.align = max(t.align, a[1])
                t.size = (t.size + t.align - 1) // t.align * t.align
        return t

    def enum_decl(self):
        attrs = set()
        self.attributes(attrs)
        tag = None
        if self.peek()[0] == "id" and not self.at("{"):
            tag = self.ident()
        t = self.tgt.make("enum")
        if tag and not self.at("{"):
            return self.lookup_tag(tag) or t
        self.expect("{")
        val = 0
        while not self.accept("}"):
            name = self.ident()
            if self.accept("="):
                val = self.eval(self.conditional())
            self.declare(name, ("enumconst", val))
            val += 1
            if not self.accept(","):
                self.expect("}")
                break
        if tag:
            self.scopes[-1][1][tag] = t
        return t

    def pointers(self, ty):
        while self.accept("*"):
            ty = self.tgt.ptr(ty)
            while self.peek()[1] in ("const", "volatile", "restrict", "__restrict", "__restrict__", "__const",
                                     "_Atomic"):
                self.next()
            self.attributes(set())
        return ty

    def declarator(self, ty, abstract=False):
        """-> (type, name or None)"""
        self.attributes(set())
        ty = self.pointers(ty)
        attrs = set()
        self.attributes(attrs)
        if self.at("(") and not self._looks_like_params():
            self.next()
            start = self.pos
            depth = 1
            while depth:                                      # skip the inner declarator, read the suffix first
                t = self.next()
                depth += t[1] == "("
                depth -= t[1] == ")"
            ty = self.type_suffix(ty)
            end = self.pos
            self.pos = start
            ty, name = self.declarator(ty, abstract)
            self.expect(")")
            self.pos = end
            return ty, name
        name = None
        if self.peek()[0] == "id" and not self.is_typename():
            name = self.ident()
        elif not abstract and self.peek()[0] == "id":
            name = self.ident()                               # (a typedef name reused as a variable)
        ty = self.type_suffix(ty)
        self.attributes(attrs)
        if ty.kind == "func":
            for a in attrs:
                if a in ("sysv_abi", "ms_abi"):
                    ty.abi = a
        ty = self.vector_attr(ty, attrs)
        return ty, name

    def _looks_like_params(self):
        k = self.pos + 1
        t = self.toks[k] if k < len(self.toks) else None
        if t is None:
            return False
        if t[1] == ")":
            return True
        save = self.pos
        self.pos = k
        r = self.is_typename()
        self.pos = save
        return r

    def type_suffix(self, ty):
        if self.accept("("):
            params = []
            variadic = False
            if self.at("void") and self.at(")", 1):
                self.next()
            self.push()                                     # (prototype scope: a later parameter may use an
            self._in_params = getattr(self, "_in_params", 0) + 1    # earlier one, as in `size_t n, char a[n]`)
            try:
                return self._param_list(ty, params, variadic)
            finally:
                self._in_params -= 1
                self.pop()
        if self.accept("["):
            return self._array_suffix(ty)
        return ty

    def _param_list(self, ty, params, variadic):
        if True:
            while not self.accept(")"):
                if self.accept("..."):
                    variadic = True
                    self.expect(")")
                    break
                pattrs = set()
                pt, _ = self.declspec(pattrs)
                pt, pname = self.declarator(pt, abstract=True)
                if pt.kind == "array":
                    pt = self.tgt.ptr(pt.base)
                elif pt.kind == "func":
                    pt = self.tgt.ptr(pt)
                params.append((pt, pname))
                if pname:
                    self.declare(pname, Obj(pname, pt, local=True))
                if not self.accept(","):
                    self.expect(")")
                    break
            ft = self.tgt.func(ty, [p[0] for p in params], variadic)
            ft.name = [p[1] for p in params]
            return ft

    def _array_suffix(self, ty):
        if True:
            while self.peek()[1] in ("static", "const", "restrict", "__restrict"):
                self.next()
            n = None
            vla = None
            if not self.at("]"):
                e = self.assign()
                try:
                    n = self.eval(e)
                except CError:
                    if getattr(self, "_in_params", 0):
                        pass                                  # (a parameter: becomes a pointer, size unused)
                    elif getattr(self, "fn", None) is None:
                        raise
                    else:
                        vla = e                               # a variable-length array (its size at run time)
            self.expect("]")
            inner = self.type_suffix(ty)
            t = self.tgt.array(inner, n)
            if vla is not None:
                t.vla = vla
            return t

    def typename(self):
        ty, _ = self.declspec()
        ty, _ = self.declarator(ty, abstract=True)
        return ty

    # ---- top level
    def static_assert(self):
        """_Static_assert(expr, "message"): checked here, no code"""
        if self.peek()[1] not in ("_Static_assert", "static_assert"):
            return False
        t = self.next()
        self.expect("(")
        ok = self.eval(self.assign())
        msg = ""
        if self.accept(","):
            msg = self.next()[1]
        self.expect(")")
        self.accept(";")
        if not ok:
            raise CError(f"static assertion failed: {msg}", t)
        return True

    def program(self):
        while self.peek()[0] != "eof":
            if self.accept(";") or self.static_assert():
                continue
            attrs = set()
            base, st = self.declspec(attrs)
            if self.accept(";"):
                continue
            first = True
            while True:
                dattrs = set(attrs)
                ty, name = self.declarator(base)
                self.attributes(dattrs)
                ty = self.vector_attr(ty, dattrs)
                if "typedef" in st:
                    self.declare(name, ("typedef", ty))
                    _name_anon(ty, name)
                elif ty.kind == "func":
                    fn = self.function(ty, name, st | {a for a in dattrs if isinstance(a, str)}, first)
                    if fn == "body":
                        break
                else:
                    self.global_var(ty, name, st, dattrs)
                first = False
                if not self.accept(","):
                    self.expect(";")
                    break
        self.lazy_bodies()
        for fn in self.lazy_fns:                             # (never named: no body, never written)
            if fn.lazy is not None:
                fn.is_def = False
        return self.globals

    def find_global(self, name):
        x = self.scopes[0][0].get(name)
        return x if isinstance(x, Obj) else None

    def function(self, ty, name, st, first):
        for a in st:
            if a in ("sysv_abi", "ms_abi"):
                ty.abi = a
        fn = self.find_global(name)
        if fn is None:
            fn = Obj(name, ty)
            self.globals.append(fn)
            self.declare(name, fn)
        else:
            if ty.abi is None:
                ty.abi = fn.ty.abi
            fn.ty = ty
        fn.static = fn.static or "static" in st
        fn.inline = fn.inline or "inline" in st
        fn.noreturn = fn.noreturn or "noreturn" in st
        fn.returns_twice = fn.returns_twice or "returns_twice" in st or name in ("setjmp", "_setjmp",
                                                                               "sigsetjmp", "__builtin_setjmp")
        fn.tok = self.peek()
        if not self.at("{"):
            return "decl"
        fn.is_def = True
        if fn.static and self.fn is None and not fn.used and self.lazy_ok and \
                not (st & {"used", "constructor", "destructor", "noinline", "weak"}):
            # a static function (the headers' inline helpers: hundreds, a few used) is parsed only if something
            # names it: its tokens are kept and parsed at the end of the file (program()), as here
            start, depth = self.pos, 0
            while True:
                t = self.next()
                if t[0] == "eof":
                    raise CError("'{' is not closed", fn.tok)
                if t[0] == "punct":
                    if t[1] == "{":
                        depth += 1
                    elif t[1] == "}":
                        depth -= 1
                        if depth == 0:
                            break
            fn.lazy = self.toks[start:self.pos]
            self.lazy_fns.append(fn)
            return "body"
        self.fn_body(fn, ty, name)
        return "body"

    def lazy_bodies(self):
        """the bodies of the static functions something names (names found in them can ask for more)"""
        k = 0
        while k < len(self.lazy_fns):
            fn = self.lazy_fns[k]
            k += 1
            if fn.lazy is None or not fn.used:
                continue
            toks, pos = self.toks, self.pos
            self.toks, self.pos = fn.lazy + [("eof", "", "?", 0, frozenset(), True)], 0
            fn.lazy = None
            self.fn_body(fn, fn.ty, fn.name)
            self.toks, self.pos = toks, pos
            k = 0                                            # (it may have named one passed over)

    def fn_body(self, fn, ty, name):
        self.fn = fn
        fn.locals = []
        self.labels = {}
        self.push()
        fn.params = []
        for pt, pn in zip(ty.params, ty.name or [None] * len(ty.params)):
            o = Obj(pn or f".p{len(fn.params)}", pt, local=True)
            fn.params.append(o)
            if pn:
                self.declare(pn, o)
        if ty.variadic:
            fn.va_obj = Obj(".va", self.tgt.array(self.t_char, 192), local=True)
            fn.locals.append(fn.va_obj)
        self.declare("__func__", self.string_obj(name.encode() + b"\0"))
        self.declare("__FUNCTION__", self.string_obj(name.encode() + b"\0"))
        fn.body = self.compound(new_scope=False)
        self.pop()
        self.fn = None

    def global_var(self, ty, name, st, attrs):
        o = self.find_global(name)
        if o is None:
            o = Obj(name, ty)
            self.globals.append(o)
            self.declare(name, o)
        elif o.ty.kind == "array" and o.ty.length is None:
            o.ty = ty
        o.static = o.static or "static" in st
        o.tls = o.tls or "thread" in st
        o.shared = o.shared or "address_space" in attrs
        o.extern = "extern" in st and not o.is_def
        if "anx_local" in attrs:                              # (defined in the same program: addressed from rip)
            o.rip = True
        for a in attrs:
            if isinstance(a, tuple) and a[0] == "aligned":
                o.align = max(o.align, a[1])
        if self.accept("="):
            o.init = self.initializer(o.ty)
            if o.ty.kind == "array" and o.ty.length is None:
                o.ty = self.tgt.array(o.ty.base, len(o.init.kids or []) if o.init.expr is None else 0)
            o.is_def = True
            o.extern = False
        elif "extern" not in st:
            o.is_def = True
        o.align = max(o.align, o.ty.align)

    def string_obj(self, data):
        o = Obj(f".str{self.strings}", self.tgt.array(self.t_char, len(data)))
        self.strings += 1
        o.static = True
        o.is_def = True
        o.str_data = data
        o.init = Init(o.ty)
        self.globals.append(o)
        return o

    # ---- initializers
    def initializer(self, ty):
        init = self._init(ty)
        return init

    def _init(self, ty):
        it = Init(ty)
        if ty.kind == "array":
            if self.peek()[0] == "str" and ty.base.size == 1:
                data = self.string_literal_bytes()
                n = ty.length if ty.length is not None else len(data) + 1
                kids = []
                for k in range(n):
                    c = Init(ty.base)
                    c.expr = self.num(data[k] if k < len(data) else 0, ty.base)
                    kids.append(c)
                it.kids = kids
                if ty.length is None:
                    it.ty = self.tgt.array(ty.base, n)
                return it
            if self.at("{") and self.peek(1)[0] == "str" and ty.base.size == 1 and self.at("}", 2):
                self.next()
                r = self._init(ty)
                self.expect("}")
                return r
            braced = self.accept("{")
            kids = {}
            k = 0
            mx = 0
            while not (braced and self.accept("}")):
                if braced and self.accept("["):
                    k = self.eval(self.conditional())
                    self.expect("]")
                    self.accept("=")
                if not braced and (ty.length is not None and k >= ty.length):
                    break
                kids[k] = self._init_elem(ty.base)
                k += 1
                mx = max(mx, k)
                if not self.accept(","):
                    if braced:
                        self.expect("}")
                    break
                if not braced and (ty.length is not None and k >= ty.length):
                    break
            n = ty.length if ty.length is not None else mx
            it.kids = [kids.get(i) for i in range(n)]
            if ty.length is None:
                it.ty = self.tgt.array(ty.base, n)
            return it
        if ty.kind in ("struct", "union"):
            if not self.at("{"):
                e = self.assign()
                it.expr = self.conv(e, ty)
                return it
            self.expect("{")
            kids = {}
            names = [f[0] for f in ty.fields if f[0] is not None]
            k = 0
            while not self.accept("}"):
                if self.accept("."):
                    nm = self.ident()
                    self.expect("=")
                    if nm not in names:
                        self.err(f"{ty!r} has no member {nm}")
                    k = names.index(nm)
                if k < len(names):
                    f = field(ty, names[k])
                    kids[names[k]] = self._init_elem(f[1])
                k += 1
                if ty.kind == "union" and not self.at(","):
                    pass
                if not self.accept(","):
                    self.expect("}")
                    break
            it.kids = kids
            return it
        if self.accept("{"):                                  # int x = {1};
            r = self._init(ty)
            self.accept(",")
            self.expect("}")
            return r
        it.expr = self.conv(self.assign(), ty)
        return it

    def _init_elem(self, ty):
        if ty.kind in ("struct", "union", "array") and not self.at("{") and not (ty.kind == "array" and
                                                                                self.peek()[0] == "str"):
            if ty.kind != "array":
                save = self.pos
                e = self.assign()
                if e.ty.kind == ty.kind and e.ty is ty:
                    it = Init(ty)
                    it.expr = e
                    return it
                self.pos = save
            return self._init_brace_elided(ty)
        return self._init(ty)

    def _init_brace_elided(self, ty):
        """{1, 2, 3} for struct {int a[2]; int b;}: members filled from the flat list"""
        it = Init(ty)
        if ty.kind == "array":
            kids = []
            for _ in range(ty.length or 0):
                kids.append(self._init_elem(ty.base))
                if not self.at(",") or self.at("}", 1):
                    break
                self.next()
            it.kids = kids + [None] * ((ty.length or 0) - len(kids))
            return it
        kids = {}
        names = [f[0] for f in ty.fields if f[0] is not None]
        for k, nm in enumerate(names):
            kids[nm] = self._init_elem(field(ty, nm)[1])
            if k + 1 == len(names) or not self.at(",") or self.at("}", 1) or self.at(".", 1):
                break
            self.next()
        it.kids = kids
        return it

    def string_literal_bytes(self):
        data = b""
        while self.peek()[0] == "str":
            s = self.next()[1]
            q = s.index('"')
            data += unescape(s[q + 1:-1])
        return data

    # ---- statements
    def compound(self, new_scope=True):
        self.expect("{")
        if new_scope:
            self.push()
        items = []
        while not self.accept("}"):
            if self.static_assert():
                continue
            if self.is_typename() and not self.at(":", 1):
                items.extend(self.local_decl())
            else:
                items.append(self.stmt())
        if new_scope:
            self.pop()
        n = N("block")
        n.body = items
        return n

    def local_decl(self):
        attrs = set()
        base, st = self.declspec(attrs)
        out = []
        if self.accept(";"):
            return out
        while True:
            ty, name = self.declarator(base)
            self.attributes(attrs)
            ty = self.vector_attr(ty, attrs)
            if "typedef" in st:
                self.declare(name, ("typedef", ty))
                _name_anon(ty, name)
            elif ty.kind == "func":
                g = self.find_global(name) or Obj(name, ty)
                if g not in self.globals:
                    self.globals.append(g)
                    self.scopes[0][0][name] = g
                self.declare(name, g)
            elif "static" in st or "extern" in st:
                o = Obj(f"{self.fn.name}.{name}.{len(self.globals)}" if "static" in st else name, ty)
                o.static = "static" in st
                o.extern = "extern" in st
                o.is_def = "extern" not in st
                o.tls = "thread" in st                     # (static _Thread_local: one per thread)
                o.shared = "address_space" in attrs
                for a in attrs:
                    if isinstance(a, tuple) and a[0] == "aligned":
                        o.align = max(o.align, a[1])
                self.declare(name, o)                    # (in scope in its own initializer: static T x = &x)
                if self.accept("="):
                    o.init = self.initializer(ty)
                    o.ty = o.init.ty if o.init.ty is not None else ty
                self.globals.append(o)
            elif ty.kind == "array" and getattr(ty, "vla", None) is not None:
                o = Obj(name, self.tgt.ptr(ty.base), local=True)        # the array's address, made at run time
                self.declare(name, o)
                self.fn.locals.append(o)
                n = N("vla", None)
                n.obj, n.a, n.val = o, ty.vla, ty.base.size
                out.append(n)
            else:
                o = Obj(name, ty, local=True)
                for a in attrs:
                    if isinstance(a, tuple) and a[0] == "aligned":
                        o.align = max(o.align, a[1])
                self.declare(name, o)
                self.fn.locals.append(o)
                if self.accept("="):
                    init = self.initializer(ty)
                    if ty.kind == "array" and ty.length is None:
                        o.ty = init.ty
                    n = N("init", o.ty)
                    n.obj, n.init = o, init
                    out.append(n)
            if not self.accept(","):
                self.expect(";")
                break
        return out

    def stmt(self):
        t = self.peek()
        w = t[1] if t[0] in ("id", "punct") else None
        if w == "{":
            return self.compound()
        if w == ";":
            self.next()
            return N("block")
        if w == "if":
            self.next()
            self.expect("(")
            c = self.cond_expr(self.expr())
            self.expect(")")
            a = self.stmt()
            b = self.stmt() if self.accept("else") else None
            return N("if", None, c, a, b, tok=t)
        if w == "while":
            self.next()
            self.expect("(")
            c = self.cond_expr(self.expr())
            self.expect(")")
            n = N("for", None, None, c, None, tok=t)
            n.body = self.loop_body(n)
            return n
        if w == "do":
            self.next()
            n = N("do", None, tok=t)
            n.body = self.loop_body(n)
            self.expect("while")
            self.expect("(")
            n.b = self.cond_expr(self.expr())
            self.expect(")")
            self.expect(";")
            return n
        if w == "for":
            self.next()
            self.expect("(")
            self.push()
            init = None
            if self.is_typename():
                init = N("block")
                init.body = self.local_decl()
            elif not self.accept(";"):
                init = N("expr", None, self.expr())
                self.expect(";")
            c = None
            if not self.accept(";"):
                c = self.cond_expr(self.expr())
                self.expect(";")
            inc = None
            if not self.accept(")"):
                inc = self.expr()
                self.expect(")")
            n = N("for", None, init, c, inc, tok=t)
            n.body = self.loop_body(n)
            self.pop()
            return n
        if w == "switch":
            self.next()
            self.expect("(")
            v = self.promote(self.expr())
            self.expect(")")
            n = N("switch", None, v, tok=t)
            n.cases = []
            n.d = None                                       # default label
            saved_sw, saved_brk = self.sw, self.brk
            self.sw, self.brk = n, n
            n.body = self.stmt()
            self.sw, self.brk = saved_sw, saved_brk
            return n
        if w == "case":
            self.next()
            v = self.eval(self.conditional())
            hi = v
            if self.accept("..."):
                hi = self.eval(self.conditional())
            self.expect(":")
            n = N("label", None, tok=t)
            n.lbl = object()
            self.sw.cases.append((v, hi, n.lbl))
            n.a = self.stmt() if not self.at("}") else N("block")
            return n
        if w == "default":
            self.next()
            self.expect(":")
            n = N("label", None, tok=t)
            n.lbl = object()
            self.sw.d = n.lbl
            n.a = self.stmt() if not self.at("}") else N("block")
            return n
        if w == "break":
            self.next()
            self.expect(";")
            if self.brk is None:
                self.err("break outside a loop or switch", t)
            return N("break", None, val=self.brk, tok=t)
        if w == "continue":
            self.next()
            self.expect(";")
            return N("continue", None, val=self.cont, tok=t)
        if w == "return":
            self.next()
            if self.accept(";"):
                return N("return", None, tok=t)
            e = self.expr()
            self.expect(";")
            rt = self.fn.ty.ret
            if rt.kind != "void":
                e = self.conv(e, rt)
            return N("return", None, e, tok=t)
        if w == "goto":
            self.next()
            name = self.ident()
            self.expect(";")
            n = N("goto", None, tok=t)
            n.name = name
            return n
        if t[0] == "id" and self.at(":", 1) and not self.is_typename():
            self.next()
            self.next()
            n = N("label", None, tok=t)
            n.name = t[1]
            n.a = self.stmt() if not self.at("}") else N("block")
            return n
        if w in ("__asm__", "asm", "__asm"):
            return self.asm_stmt(t)
        e = self.expr()
        self.expect(";")
        return N("expr", None, e, tok=t)

    def loop_body(self, n):
        saved = self.brk, self.cont
        self.brk = self.cont = n
        b = self.stmt()
        self.brk, self.cont = saved
        return b

    # ---- expressions
    def num(self, v, ty):
        return N("num", ty, val=v)

    def eval(self, e):
        """a constant expression's value (int, or float)"""
        op = e.op
        if op == "num":
            return e.val
        if op == "cast":
            v = self.eval(e.a)
            if e.ty.is_int():
                v = int(v)
                bits = e.ty.size * 8
                v &= (1 << bits) - 1
                if not e.ty.unsigned and e.ty.kind != "bool" and v >> (bits - 1):
                    v -= 1 << bits
                if e.ty.kind == "bool":
                    v = 1 if v else 0
            elif e.ty.is_flt():
                v = float(v)
            return v
        if op in ("neg", "not", "bitnot"):
            v = self.eval(e.a)
            return -v if op == "neg" else (0 if v else 1) if op == "not" else ~v
        if op == "cond":
            return self.eval(e.b) if self.eval(e.a) else self.eval(e.c)
        if op == "comma":
            return self.eval(e.b)
        if op in ("logand", "logor"):
            a = self.eval(e.a)
            if op == "logand":
                return 1 if a and self.eval(e.b) else 0
            return 1 if a or self.eval(e.b) else 0
        if op == "addr" or op == "var":
            self.err("not a constant", e.tok)
        if e.a is not None and e.b is not None:
            a, b = self.eval(e.a), self.eval(e.b)
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op == "div":
                if isinstance(a, float) or isinstance(b, float):
                    return a / b
                q = abs(a) // abs(b)
                return q if (a >= 0) == (b >= 0) else -q
            if op == "mod":
                return a - b * (abs(a) // abs(b) * (1 if (a >= 0) == (b >= 0) else -1))
            if op == "shl":
                return a << b
            if op == "shr":
                return a >> b
            if op == "band":
                return a & b
            if op == "bor":
                return a | b
            if op == "bxor":
                return a ^ b
            cmp = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}
            if op in cmp:
                return 1 if cmp[op] else 0
        self.err("not a constant expression", e.tok)

    def expr(self):
        e = self.assign()
        while self.at(","):
            self.next()
            b = self.assign()
            e = N("comma", b.ty, e, b)
        return e

    _ASSIGN = {"=": None, "+=": "add", "-=": "sub", "*=": "mul", "/=": "div", "%=": "mod", "<<=": "shl",
               ">>=": "shr", "&=": "band", "|=": "bor", "^=": "bxor"}

    def assign(self):
        lhs = self.conditional()
        t = self.peek()
        if t[0] == "punct" and t[1] in self._ASSIGN:
            self.next()
            rhs = self.assign()
            op = self._ASSIGN[t[1]]
            self.lvalue(lhs, t)
            if op is None:
                return N("assign", lhs.ty, lhs, self.conv(rhs, lhs.ty), tok=t)
            # a op= b: computed in the binary's type, stored converted (the lvalue is evaluated once: gen.py)
            n = N("opassign", lhs.ty, lhs, rhs, tok=t)
            n.val = op
            n.c = self.binary_typed(op, N("tmpref", lhs.ty), rhs, t)
            return n
        return lhs

    def lvalue(self, e, t):
        if e.op not in ("var", "deref", "member", "tmpref", "compound"):
            self.err("not assignable", t)

    def conditional(self):
        c = self.logor()
        if self.at("?"):
            t = self.next()
            if self.at(":"):                                  # a ?: b
                self.next()
                b = self.conditional()
                ty = self.common(c.ty, b.ty)
                n = N("elvis", ty, self.conv(c, ty), self.conv(b, ty), tok=t)
                return n
            a = self.expr()
            self.expect(":")
            b = self.conditional()
            a, b = self.decay(a), self.decay(b)
            if (a.ty.is_num() or a.ty.is_cplx()) and (b.ty.is_num() or b.ty.is_cplx()):
                ty = self.common(a.ty, b.ty)
                a, b = self.conv(a, ty), self.conv(b, ty)
            elif a.ty.kind == "ptr" and b.ty.kind != "ptr":
                b, ty = self.conv(b, a.ty), a.ty
            elif b.ty.kind == "ptr" and a.ty.kind != "ptr":
                a, ty = self.conv(a, b.ty), b.ty
            elif a.ty.kind == "ptr" and b.ty.kind == "ptr":
                ty = a.ty if a.ty.base.kind != "void" else b.ty
                a, b = self.conv(a, ty), self.conv(b, ty)
            else:
                ty = a.ty
            return N("cond", ty, self.cond_expr(c), a, b, tok=t)
        return c

    def logor(self):
        e = self.logand()
        while self.at("||"):
            t = self.next()
            e = N("logor", self.t_int, self.cond_expr(e), self.cond_expr(self.logand()), tok=t)
        return e

    def logand(self):
        e = self.bor()
        while self.at("&&"):
            t = self.next()
            e = N("logand", self.t_int, self.cond_expr(e), self.cond_expr(self.bor()), tok=t)
        return e

    def bor(self):
        e = self.bxor()
        while self.at("|"):
            t = self.next()
            e = self.binary_typed("bor", e, self.bxor(), t)
        return e

    def bxor(self):
        e = self.band()
        while self.at("^"):
            t = self.next()
            e = self.binary_typed("bxor", e, self.band(), t)
        return e

    def band(self):
        e = self.equality()
        while self.at("&"):
            t = self.next()
            e = self.binary_typed("band", e, self.equality(), t)
        return e

    def equality(self):
        e = self.relational()
        while self.at("==") or self.at("!="):
            t = self.next()
            e = self.compare("eq" if t[1] == "==" else "ne", e, self.relational(), t)
        return e

    def relational(self):
        e = self.shift()
        while self.peek()[1] in ("<", "<=", ">", ">=") and self.peek()[0] == "punct":
            t = self.next()
            e = self.compare({"<": "lt", "<=": "le", ">": "gt", ">=": "ge"}[t[1]], e, self.shift(), t)
        return e

    def shift(self):
        e = self.additive()
        while self.at("<<") or self.at(">>"):
            t = self.next()
            e = self.binary_typed("shl" if t[1] == "<<" else "shr", e, self.additive(), t)
        return e

    def additive(self):
        e = self.multiplicative()
        while self.at("+") or self.at("-"):
            t = self.next()
            e = self.binary_typed("add" if t[1] == "+" else "sub", e, self.multiplicative(), t)
        return e

    def multiplicative(self):
        e = self.cast()
        while self.peek()[1] in ("*", "/", "%") and self.peek()[0] == "punct":
            t = self.next()
            e = self.binary_typed({"*": "mul", "/": "div", "%": "mod"}[t[1]], e, self.cast(), t)
        return e

    def cast(self):
        if self.at("(") and self.is_typename(1):
            t = self.next()
            ty = self.typename()
            self.expect(")")
            if self.at("{"):                                  # a compound literal
                return self.postfix_ops(self.compound_literal(ty, t))
            e = self.cast()
            if ty.kind == "void":
                return N("cast", ty, e, tok=t)
            return self.conv(e, ty, explicit=True)
        return self.unary()

    def compound_literal(self, ty, t):
        init = self.initializer(ty)
        if init.ty is not None:
            ty = init.ty
        if self.fn is None:                                   # file scope: a static object
            o = Obj(f".cl{len(self.globals)}", ty)
            o.static = o.is_def = True
            o.init = init
            self.globals.append(o)
            return N("var", ty, tok=t, val=o)
        o = Obj(f".cl{len(self.fn.locals)}", ty, local=True)
        self.fn.locals.append(o)
        n = N("compound", ty, tok=t)
        n.obj, n.init = o, init
        return n

    def unary(self):
        t = self.peek()
        w = t[1] if t[0] == "punct" else None
        if w == "+":
            self.next()
            return self.promote(self.cast())
        if w == "-":
            self.next()
            e = self.promote(self.cast())
            if e.op == "num":
                return self.conv(self.num(-e.val, self.t_llong if e.ty.is_int() else e.ty), e.ty)
            return N("neg", e.ty, e, tok=t)
        if w == "!":
            self.next()
            return N("not", self.t_int, self.cond_expr(self.cast()), tok=t)
        if w == "~":
            self.next()
            e = self.promote(self.cast())
            return N("bitnot", e.ty, e, tok=t)
        if w == "*":
            self.next()
            e = self.decay(self.cast())
            if e.ty.kind != "ptr":
                self.err("cannot dereference a non-pointer", t)
            if e.ty.base.kind == "func":
                return e
            return N("deref", e.ty.base, e, tok=t)
        if w == "&":
            self.next()
            e = self.cast()
            if e.op == "deref":
                return self.conv(e.a, self.tgt.ptr(e.ty), explicit=True) if e.a.ty.base is not e.ty else e.a
            if e.op == "var" and e.ty.kind == "func":
                return N("addr", self.tgt.ptr(e.ty), e, tok=t)
            self.lvalue(e, t)
            return N("addr", self.tgt.ptr(e.ty), e, tok=t)
        if w in ("++", "--"):
            self.next()
            e = self.cast()
            return self.incdec(e, w, pre=True, t=t)
        if t[0] == "id" and t[1] in ("sizeof", "_Alignof", "__alignof__", "alignof"):
            self.next()
            if self.at("(") and self.is_typename(1):
                self.next()
                ty = self.typename()
                self.expect(")")
                if self.at("{"):
                    ty = self.compound_literal(ty, t).ty
            else:
                ty = self.unary().ty
            v = ty.size if t[1] == "sizeof" else ty.align
            return self.num(v, self.t_size)
        return self.postfix()

    def incdec(self, e, w, pre, t):
        self.lvalue(e, t)
        n = N("incdec", e.ty, e, tok=t)
        n.val = (1 if w == "++" else -1, pre)
        return n

    def postfix(self):
        return self.postfix_ops(self.primary())

    def postfix_ops(self, e):
        while True:
            t = self.peek()
            if t[1] == "[" and t[0] == "punct":
                self.next()
                i = self.expr()
                self.expect("]")
                if e.ty is not None and e.ty.is_vec():            # a vector's lane: through its address
                    e = N("vaddr", self.tgt.ptr(e.ty.base), e, tok=t)
                p = self.binary_typed("add", e, i, t)
                if p.ty.kind != "ptr":
                    self.err("subscript of a non-pointer", t)
                e = N("deref", p.ty.base, p, tok=t)
            elif t[1] == "(" and t[0] == "punct":
                self.next()
                e = self.call(e, t)
            elif t[1] in (".", "->") and t[0] == "punct":
                self.next()
                name = self.ident()
                if t[1] == "->":
                    e = self.decay(e)
                    if e.ty.kind != "ptr":
                        self.err("-> on a non-pointer", t)
                    e = N("deref", e.ty.base, e, tok=t)
                st = e.ty
                if st.kind not in ("struct", "union") or not st.complete:
                    self.err(f"member {name} of {st!r}", t)
                f = field(st, name)
                if f is None:
                    self.err(f"{st!r} has no member {name}", t)
                n = N("member", f[1], e, tok=t)
                n.mem = f
                e = n
            elif t[1] in ("++", "--") and t[0] == "punct":
                self.next()
                e = self.incdec(e, t[1], pre=False, t=t)
            else:
                return e

    def call(self, fe, t):
        args = []
        while not self.accept(")"):
            args.append(self.assign())
            if not self.accept(","):
                self.expect(")")
                break
        if fe.op == "builtin":
            return self.builtin_call(fe.val, args, t)
        fe = self.decay(fe)
        ft = fe.ty.base if fe.ty.kind == "ptr" else fe.ty
        if ft.kind != "func":
            self.err("calling something that is not a function", t)
        out = []
        for k, a in enumerate(args):
            if k < len(ft.params):
                out.append(self.conv(a, ft.params[k]))
            else:                                             # variadic: default promotions
                a = self.decay(a)
                if a.ty.is_int():
                    a = self.promote(a)
                elif a.ty.kind == "float":
                    a = self.conv(a, self.t_double)
                out.append(a)
        n = N("call", ft.ret, fe, tok=t)
        n.args = out
        n.val = ft
        return n

    _ATOMICS = {"__atomic_load_n", "__atomic_store_n", "__atomic_load", "__atomic_store", "__atomic_exchange_n",
                "__atomic_exchange", "__atomic_compare_exchange_n", "__atomic_compare_exchange", "__atomic_fetch_add",
                "__atomic_fetch_sub", "__atomic_fetch_and", "__atomic_fetch_or", "__atomic_fetch_xor",
                "__atomic_add_fetch", "__atomic_sub_fetch", "__atomic_and_fetch", "__atomic_or_fetch",
                "__atomic_xor_fetch", "__atomic_thread_fence", "__atomic_signal_fence", "__sync_synchronize",
                "__sync_fetch_and_add", "__sync_fetch_and_sub", "__sync_add_and_fetch", "__sync_sub_and_fetch",
                "__sync_bool_compare_and_swap", "__sync_val_compare_and_swap", "__sync_lock_test_and_set",
                "__sync_lock_release", "__sync_fetch_and_or", "__sync_fetch_and_and"}
    _BUILTINS = {"__builtin_anx_frame_slots", "__builtin_anx_syscall", "__builtin_anx_readfs", "__builtin_anx_movsb", "__builtin_anx_stosb", "__builtin_anx_cpuid", "__builtin_anx_gemmk", "__builtin_anx_gemms", "__builtin_anx_gemmd", "__builtin_anx_vdot", "__builtin_anx_axpy", "__builtin_anx_dq8", "__builtin_anx_dq8x4", "__builtin_anx_vbin", "__builtin_anx_vun", "__builtin_anx_xgetbv", "__builtin_anx_readgs", "__builtin_anx_pause", "__builtin_anx_sha256", "__builtin_creal", "__builtin_cimag", "__builtin_conj", "__builtin_crealf", "__builtin_cimagf",
                 "__builtin_conjf", "__builtin_expect", "__builtin_unreachable", "__builtin_trap", "__builtin_clz", "__builtin_clzl",
                 "__builtin_clzll", "__builtin_ctz", "__builtin_ctzl", "__builtin_ctzll", "__builtin_popcount",
                 "__builtin_popcountl", "__builtin_popcountll", "__builtin_bswap16", "__builtin_bswap32",
                 "__builtin_bswap64", "__builtin_add_overflow", "__builtin_sub_overflow", "__builtin_mul_overflow",
                 "__builtin_va_start", "__builtin_va_end", "__builtin_va_arg", "__builtin_va_copy",
                 "__builtin_memcpy", "__builtin_memset", "__builtin_memmove", "__builtin_alloca",
                 "__builtin_frame_address", "__builtin_isnan", "__builtin_isinf", "__builtin_huge_val",
                 "__builtin_inf", "__builtin_nan", "__builtin_fabs", "__builtin_sqrt", "__builtin_offsetof",
                 "__builtin_prefetch", "__builtin_assume_aligned", "__builtin_constant_p", "__builtin_abort",
                 "__builtin_copysign", "__builtin_signbit", "__builtin_parity", "__builtin_ffs",
                 "__builtin_ffsll", "__builtin_infinity", "__builtin_isfinite", "__builtin_fmin",
                 "__builtin_fmax", "__builtin_rint", "__builtin_floor", "__builtin_ceil", "__builtin_trunc",
                 "__builtin_fma", "__builtin_fabsf", "__builtin_sqrtf", "__builtin_floorf", "__builtin_ceilf",
                 "__builtin_truncf", "__builtin_rintf", "__builtin_fmaf"}

    def builtin_call(self, name, args, t):
        if name == "__builtin_expect":
            return args[0]
        if name == "__builtin_constant_p":
            return self.num(1 if args[0].op == "num" else 0, self.t_int)
        if name == "__builtin_assume_aligned":
            return args[0]
        if name == "__builtin_prefetch":
            return N("cast", self.t_void, self.num(0, self.t_int))
        ret = {"__builtin_clz": self.t_int, "__builtin_clzl": self.t_int, "__builtin_clzll": self.t_int,
               "__builtin_ctz": self.t_int, "__builtin_ctzl": self.t_int, "__builtin_ctzll": self.t_int,
               "__builtin_popcount": self.t_int, "__builtin_popcountl": self.t_int,
               "__builtin_popcountll": self.t_int, "__builtin_parity": self.t_int, "__builtin_ffs": self.t_int,
               "__builtin_ffsll": self.t_int,
               "__builtin_bswap16": self.tgt.make("short", True), "__builtin_bswap32": self.t_uint,
               "__builtin_bswap64": self.t_ullong, "__builtin_add_overflow": self.t_bool,
               "__builtin_sub_overflow": self.t_bool, "__builtin_mul_overflow": self.t_bool,
               "__builtin_isnan": self.t_int, "__builtin_isinf": self.t_int, "__builtin_isfinite": self.t_int,
               "__builtin_signbit": self.t_int,
               "__builtin_huge_val": self.t_double, "__builtin_inf": self.t_double, "__builtin_infinity":
               self.t_double, "__builtin_nan": self.t_double, "__builtin_fabs": self.t_double,
               "__builtin_sqrt": self.t_double, "__builtin_rint": self.t_double, "__builtin_floor": self.t_double,
               "__builtin_ceil": self.t_double, "__builtin_trunc": self.t_double, "__builtin_fma": self.t_double,
               "__builtin_fabsf": self.t_float, "__builtin_sqrtf": self.t_float, "__builtin_floorf": self.t_float,
               "__builtin_ceilf": self.t_float, "__builtin_truncf": self.t_float, "__builtin_rintf": self.t_float,
               "__builtin_fmaf": self.t_float,
               "__builtin_copysign": self.t_double, "__builtin_fmin":
               self.t_double, "__builtin_fmax": self.t_double,
               "__builtin_alloca": self.tgt.ptr(self.t_void), "__builtin_frame_address": self.tgt.ptr(self.t_void),
               "__builtin_memcpy": self.tgt.ptr(self.t_void), "__builtin_memset": self.tgt.ptr(self.t_void),
               "__builtin_memmove": self.tgt.ptr(self.t_void)}.get(name, self.t_void)
        if name == "__builtin_va_arg":
            ret = args[1].ty
        if name in ("__builtin_creal", "__builtin_cimag", "__builtin_crealf", "__builtin_cimagf"):
            z = self.decay(args[0])
            ret = z.ty.base if z.ty.is_cplx() else z.ty
        if name in ("__builtin_conj", "__builtin_conjf"):
            z = self.decay(args[0])
            ret = z.ty if z.ty.is_cplx() else self.tgt.complex(self.tgt.make("double"))
            if not z.ty.is_cplx():
                args = [self.conv(z, ret)]
        if name in ("__builtin_anx_xgetbv", "__builtin_anx_readgs", "__builtin_anx_readfs"):
            ret = self.t_ullong
        if name == "__builtin_anx_syscall":
            ret = self.t_llong
        if name in self._ATOMICS:
            if name in ("__atomic_thread_fence", "__sync_synchronize", "__atomic_signal_fence", "__atomic_store_n",
                        "__atomic_store", "__atomic_load", "__atomic_exchange"):
                ret = self.t_void
            elif "compare_exchange" in name or name == "__sync_bool_compare_and_swap":
                ret = self.t_bool
            else:
                ret = self.decay(args[0]).ty.base
        n = N("builtin", ret, tok=t)
        n.val = name
        n.args = [self.decay(a) if a.op != "typearg" else a for a in args]
        return n

    def primary(self):
        t = self.next()
        k, s = t[0], t[1]
        if s == "(" and k == "punct":
            if self.at("{"):                                  # ({ ... }): a statement expression
                body = self.compound()
                last = body.body[-1] if body.body else None
                ty = last.a.ty if last is not None and last.op == "expr" else self.t_void
                n = N("stmtexpr", ty, tok=t)
                n.body = body
                self.expect(")")
                return n
            e = self.expr()
            self.expect(")")
            return e
        if k == "num":
            v, ty = parse_num(s, self.tgt)
            return self.num(v, ty)
        if k == "chr" and s[0] in "LuU":                      # a wide character: its code point
            q = s.index("'")
            return self.num(ord(unescape(s[q + 1:-1]).decode("utf-8", "replace")[0]), self.t_int)
        if k == "chr":
            q = s.index("'")
            b = unescape(s[q + 1:-1])
            v = b[0] if len(b) == 1 else int.from_bytes(b[-4:], "big")
            if len(b) == 1 and v > 127 and not self.t_char.unsigned:
                v -= 256
            return self.num(v, self.t_int)
        if k == "str" and s[0] in "LuU" and not s.startswith("u8"):   # a wide string: UTF-16 (Windows, u) or UTF-32 units
            self.pos -= 1
            text = self.string_literal_bytes().decode("utf-8", "replace")
            wide = 2 if (s[0] == "u" or (s[0] == "L" and self.tgt.win)) else 4
            data = (text + "\0").encode("utf-16-le" if wide == 2 else "utf-32-le")
            if self.pp_mode:
                return self.num(0, self.t_int)
            o = self.string_obj(data)
            o.ty = self.tgt.array(self.tgt.make("short" if wide == 2 else "int", True), len(data) // wide)
            o.align = max(getattr(o, "align", 1) or 1, wide)   # (Windows refuses a wide string at an odd address: 998)
            return N("var", o.ty, tok=t, val=o)
        if k == "str":
            self.pos -= 1
            data = self.string_literal_bytes() + b"\0"
            if self.pp_mode:
                return self.num(0, self.t_int)
            o = self.string_obj(data)
            return N("var", o.ty, tok=t, val=o)
        if k == "id":
            if s in ("__builtin_va_arg",):
                self.expect("(")
                ap = self.assign()
                self.expect(",")
                ty = self.typename()
                self.expect(")")
                n = N("builtin", ty, tok=t)
                n.val = s
                n.args = [self.decay(ap)]
                return n
            if s == "__builtin_offsetof" or s == "offsetof":
                self.expect("(")
                ty = self.typename()
                self.expect(",")
                off = 0
                cur = ty
                while True:
                    nm = self.ident()
                    f = field(cur, nm)
                    off += f[2]
                    cur = f[1]
                    if self.accept("["):
                        i = self.eval(self.conditional())
                        self.expect("]")
                        off += i * cur.base.size
                        cur = cur.base
                    if not self.accept("."):
                        break
                self.expect(")")
                return self.num(off, self.t_size)
            if s in self._BUILTINS or s in self._ATOMICS:
                return N("builtin", None, val=s, tok=t)
            x = self.lookup(s)
            if x is None and s.startswith("__builtin_") and isinstance(self.lookup(s[10:]), Obj):
                x = self.lookup(s[10:])                       # __builtin_rint: the library's rint
            if x is None and s in ("__builtin_cpu_init", "__builtin_cpu_supports"):
                x = Obj("__anx_cpu_init" if s.endswith("init") else "__anx_cpu_supports",
                        self.tgt.func(self.t_int, [self.tgt.ptr(self.t_char)] if s.endswith("supports") else []))
            if x is None:
                if self.pp_mode:
                    return self.num(0, self.t_int)
                if self.at("("):                              # an undeclared function: int f()
                    if s not in getattr(self, "implicit", []):
                        self.implicit = getattr(self, "implicit", []) + [s]
                    o = Obj(s, self.tgt.func(self.t_int, [], True))
                    self.globals.append(o)
                    self.scopes[0][0][s] = o
                    return N("var", o.ty, tok=t, val=o)
                self.err(f"'{s}' is not declared", t)
            if isinstance(x, tuple):
                if x[0] == "enumconst":
                    return self.num(x[1], self.t_int)
                self.err(f"'{s}' is a type here", t)
            x.used = True
            return N("var", x.ty, tok=t, val=x)
        self.err(f"unexpected '{s}'", t)

    # ---- typing
    def decay(self, e):
        if e.ty is None:
            return e
        if e.ty.kind == "array":
            return N("addr", self.tgt.ptr(e.ty.base), e, tok=e.tok, val="decay")
        if e.ty.kind == "func":
            return N("addr", self.tgt.ptr(e.ty), e, tok=e.tok)
        return e

    def rank(self, ty):
        return {"bool": 0, "char": 1, "short": 2, "enum": 3, "int": 3, "long": 4 if ty.size == 8 else 3.5,
                "llong": 5, "int128": 6}[ty.kind]

    def promote(self, e):
        e = self.decay(e)
        if e.ty.is_int() and (e.ty.size < 4 or e.ty.kind in ("bool", "enum")):
            return self.conv(e, self.t_int)
        return e

    def common(self, a, b):
        if a.is_vec() or b.is_vec():                          # a vector with a scalar: the vector's type
            return a if a.is_vec() else b
        if a.is_cplx() or b.is_cplx():                        # complex with anything arithmetic: complex
            ra = a.base if a.is_cplx() else a
            rb = b.base if b.is_cplx() else b
            r = self.common(ra, rb)
            return self.tgt.complex(r if r.is_flt() else self.tgt.make("double"))
        if a.kind == "ptr":
            return a
        if b.kind == "ptr":
            return b
        if a.is_flt() or b.is_flt():
            return self.t_double if "double" in (a.kind, b.kind) or (a.kind != "float" and b.kind != "float") \
                else self.t_float
        if a.size < 4 or a.kind in ("bool", "enum"):
            a = self.t_int
        if b.size < 4 or b.kind in ("bool", "enum"):
            b = self.t_int
        if a.size != b.size:
            return a if a.size > b.size else b
        if a.unsigned:
            return a
        return b

    def conv(self, e, ty, explicit=False):
        e = self.decay(e) if ty.kind != "array" else e
        if e.ty is ty:
            return e
        if e.ty is not None and ty.is_vec() and e.ty is not ty and e.ty.is_num():
            return N("cast", ty, e, tok=e.tok)                # a scalar to every lane
        if e.ty is not None and (ty.is_cplx() or e.ty.is_cplx()) and ty.kind != "void" and \
                (e.ty.is_num() or e.ty.is_cplx()) and (ty.is_num() or ty.is_cplx()):
            return N("cast", ty, e, tok=e.tok)                # complex <-> real / complex of another precision
        if ty.kind in ("struct", "union", "array", "void"):
            return e
        if e.ty is not None and e.ty.kind == ty.kind and e.ty.size == ty.size and e.ty.unsigned == ty.unsigned \
                and ty.kind != "ptr":
            return e
        if e.op == "num" and ty.is_num():
            v = e.val
            if ty.is_int():
                v = int(v)
                bits = ty.size * 8
                if ty.kind == "bool":
                    v = 1 if e.val else 0
                else:
                    v &= (1 << bits) - 1
                    if not ty.unsigned and v >> (bits - 1):
                        v -= 1 << bits
            else:
                v = float(v)
            return self.num(v, ty)
        return N("cast", ty, e, tok=e.tok)

    def cond_expr(self, e):
        return self.decay(e)

    def binary_typed(self, op, a, b, t):
        a, b = self.decay(a), self.decay(b)
        if op in ("add", "sub") and (a.ty.kind == "ptr" or b.ty.kind == "ptr"):
            if op == "sub" and a.ty.kind == "ptr" and b.ty.kind == "ptr":
                n = N("ptrdiff", self.t_ptrdiff, a, b, tok=t)
                n.val = max(1, a.ty.base.size)
                return n
            if b.ty.kind == "ptr":
                a, b = b, a
            b = self.conv(self.promote(b), self.t_llong)
            n = N("ptradd" if op == "add" else "ptrsub", a.ty, a, b, tok=t)
            n.val = max(1, a.ty.base.size) if a.ty.base.kind != "void" else 1
            return n
        if op in ("shl", "shr"):
            a, b = self.promote(a), self.promote(b)
            if a.op == "num" and b.op == "num":
                return self.num(self.eval(N(op, a.ty, a, b)), a.ty)
            return N(op, a.ty, a, self.conv(b, a.ty), tok=t)
        ty = self.common(a.ty, b.ty)
        a, b = self.conv(a, ty), self.conv(b, ty)
        n = N(op, ty, a, b, tok=t)
        if a.op == "num" and b.op == "num" and op not in ("div", "mod") or (
                a.op == "num" and b.op == "num" and b.val != 0):
            v = self.eval(n)
            return self.conv(self.num(v if ty.is_flt() else int(v), self.t_llong if ty.is_int() else ty), ty)
        return n

    def compare(self, op, a, b, t):
        a, b = self.decay(a), self.decay(b)
        if a.ty.kind == "ptr" or b.ty.kind == "ptr":
            pt = a.ty if a.ty.kind == "ptr" else b.ty
            a, b = self.conv(a, pt), self.conv(b, pt)
            n = N(op, self.t_int, a, b, tok=t)
            n.val = True                                      # (unsigned compare)
            return n
        ty = self.common(a.ty, b.ty)
        a, b = self.conv(a, ty), self.conv(b, ty)
        n = N(op, self.t_int, a, b, tok=t)
        if a.op == "num" and b.op == "num":
            return self.num(self.eval(n), self.t_int)
        return n


def _name_anon(ty, name):
    """typedef struct { ... } Name: the struct is known as Name (apsi convert of C names its class so)"""
    if ty is not None and ty.kind in ("struct", "union") and ty.tag is None and ty.name is None:
        ty.name = name


def _with_const(ty):
    return ty                                                 # (const only matters for diagnostics)


def _pack(t, members):
    fields = []
    off = 0
    for name, ft, bits in members:
        fields.append((name, ft, off, None, None))
        off += ft.size
    t.fields, t.size, t.align = fields, off, 1
