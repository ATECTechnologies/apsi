"""C into Apsi: `apsi convert program.c`. ANX's own C front end (apsi/anxc) reads the file, with its headers and
macros, into typed trees; this writes them as Apsi.

What becomes what:
- functions with their types (`fn f(n: Int) -> Float`), `main` called at the end with its exit code
- int / long / char ... Int, float / double Float; unsigned arithmetic wraps as in C, integer division and % round
  toward zero (cdiv / cmod), narrowing casts wrap
- arrays and pointers that are indexed (a[i], *p, p[i], malloc / calloc of n items): lists; struct values: classes,
  copied where C copies them; a pointer to a struct: the object
- printf / puts / putchar: print with f-strings of the same format; <math.h>: Apsi's math; clock(): clock()
- for loops over a range: `for i in a..b`; the others: while loops

What it cannot say (goto, pointer arithmetic other than indexing, & of a plain variable, unions, function
pointers, setjmp, varargs functions of its own, fallthrough between switch cases with code) is refused with the
line and the reason; nothing is guessed.
"""
import os

from .anxc import predefined, INCLUDE
from .anxc.ctype import Target
from .anxc.lex import Preprocessor, CError
from .anxc.parse import Parser, N, Obj


class Unsupported(Exception):
    def __init__(self, what, line=None):
        super().__init__(what)
        self.what, self.line = what, line

    def __str__(self):
        return self.what + (f" (line {self.line})" if self.line else "")


_CMP = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}
_BIN = {"add": "+", "sub": "-", "mul": "*", "band": "&", "bor": "|", "shl": "<<", "shr": ">>"}  # (xor: bxor())
_PREC = {"or": 1, "and": 2, "not": 3, "cmp": 4, "|": 5, "^": 6, "&": 7, "<<": 8, ">>": 8, "+": 9, "-": 9,
         "*": 10, "/": 10, "//": 10, "%": 10, "unary": 11, "**": 12, "atom": 20}
_MATH = {"sqrt": "sqrt", "sin": "sin", "cos": "cos", "tan": "tan", "asin": "asin", "acos": "acos", "atan": "atan",
         "atan2": "atan2", "exp": "exp", "log": "log", "log10": "log10", "log2": "log2", "sinh": "sinh",
         "cosh": "cosh", "tanh": "tanh", "cbrt": "cbrt", "erf": "erf", "erfc": "erfc", "tgamma": "gamma",
         "lgamma": "lgamma", "hypot": None, "fabs": "abs", "fabsf": "abs", "sqrtf": "sqrt", "sinf": "sin",
         "cosf": "cos", "expf": "exp", "logf": "log"}
_HELPERS = {
    "cdiv": "# C's integer division: toward zero\nfn cdiv(a: Int, b: Int) -> Int:\n    let q = a // b\n"
            "    return q + 1 if q < 0 and q * b != a else q\n",
    "cmod": "# C's %: the sign of the dividend\nfn cmod(a: Int, b: Int) -> Int = a - b * cdiv(a, b)\n",
}


def _int(t):
    return t is not None and t.is_integer() if hasattr(t, "is_integer") else t is not None and t.kind in (
        "bool", "char", "short", "int", "long", "llong", "enum")


def _flt(t):
    return t is not None and t.kind in ("float", "double", "ldouble")


def _apsi_type(t):
    if t is None or t.kind == "void":
        return None
    if t.kind == "bool":
        return "Bool"
    if _int(t):
        return "Int"
    if _flt(t):
        return "Float"
    if t.kind == "ptr" and t.base is not None and t.base.kind == "char":
        return "Str"
    return None


class _Fn:
    def __init__(self, o):
        self.o = o
        self.names = {}         # id(Obj) -> Apsi name
        self.used = set()
        self.loops = []         # the step to write before `continue` in each loop (None: a for over a range)


class CToApsi:
    def __init__(self, path):
        self.path = path
        self.lines = []
        self.helpers = set()
        self.structs = {}       # tag -> CType
        self.fn = None
        self.notes = []
        self.globals = {}       # id(Obj) -> name

    # ---- names
    def name(self, o):
        if self.fn is not None and id(o) in self.fn.names:
            return self.fn.names[id(o)]
        if id(o) in self.globals:
            return self.globals[id(o)]
        return _safe(o.name)

    def declare(self, o):
        base = _safe(o.name)
        n, k = base, 2
        while n in self.fn.used or n in self.globals.values():
            n, k = f"{base}_{k}", k + 1
        self.fn.used.add(n)
        self.fn.names[id(o)] = n
        return n

    # ---- whole file
    def program(self, objs, src_path):
        src_real = os.path.realpath(src_path)
        out_fns, out_globals = [], []
        mine = [o for o in objs if _from(o) in (None, src_real)]
        for o in objs:
            t = o.ty
            if t is not None and t.kind == "struct" and _tag(t) and t.fields:
                self.structs.setdefault(_tag(t), t)
        for o in mine:
            if o.ty is None or o.str_data is not None:
                continue
            if o.ty.kind == "func":
                if o.is_def and o.body is not None:
                    out_fns.append(o)
                continue
            if o.extern and o.init is None:
                continue
            out_globals.append(o)
        # every struct type used by this file's own code (also through pointers and arrays)
        for o in out_fns + out_globals:
            self._collect_structs(o.ty)
            for lo in o.locals or []:
                self._collect_structs(lo.ty)
        body = []
        for tag, t in self.structs.items():
            body.append(self.struct_class(t))
        for o in out_globals:
            nm = _safe(o.name)
            self.globals[id(o)] = nm
        for o in out_globals:
            self.fn = None
            body.append(f"var {self.globals[id(o)]} = {self.init_value(o.ty, o.init)}")
        if out_globals:
            body.append("")
        main = None
        for o in out_fns:
            if o.name == "main":
                main = o
            body.append(self.function(o))
        if main is not None:
            body.append(self.call_main(main))
        head = [f"# Converted from {os.path.basename(src_path)} by `apsi convert` (C)."]
        if self.notes:
            head.append(f"# {len(self.notes)} place(s) need a look — see the NOTE comments below.")
        head.append("")
        for h in ("cdiv", "cmod"):
            if h in self.helpers:
                head.append(_HELPERS[h])
        return "\n".join(head + body).rstrip() + "\n"

    def _collect_structs(self, t, seen=None):
        seen = seen if seen is not None else set()
        if t is None or id(t) in seen:
            return
        seen.add(id(t))
        if t.kind == "struct":
            if not _tag(t):
                raise Unsupported("a struct without a name (give it a tag or a typedef)")
            self.structs.setdefault(_tag(t), t)
            for f in t.fields or []:
                self._collect_structs(f[1] if isinstance(f, tuple) else getattr(f, "ty", None), seen)
        for k in ("base", "ret"):
            self._collect_structs(getattr(t, k, None), seen)
        for p in t.params or []:
            self._collect_structs(p, seen)

    def struct_class(self, t):
        if t.kind == "union":
            raise Unsupported("unions")
        fs = [(f[0], f[1]) for f in t.fields or [] if f[0]]
        # every field a parameter with its C zero: S() is `struct S s = {0}`, S(1, 2) is `{1, 2}`
        simple = all(ft.kind not in ("array", "struct") for _, ft in fs)
        ps = "".join(f", {_safe(n)}={self.zero(ft)}" for n, ft in fs) if simple else ""
        lines = [f"class {_cls(_tag(t))}:", f"    fn __init__(self{ps}):"]
        for n, ft in fs:
            lines.append(f"        self.{_safe(n)} = {_safe(n) if simple else self.zero(ft)}")
        if not fs:
            lines.append("        pass")
        if simple:
            lines.append(f"    fn copy(self) = {_cls(_tag(t))}({', '.join('self.' + _safe(n) for n, _ in fs)})")
        else:
            lines.append("    fn copy(self):")
            lines.append(f"        var c = {_cls(_tag(t))}()")
            for n, ft in fs:
                lines.append(f"        c.{_safe(n)} = {self.copy_of('self.' + _safe(n), ft)}")
            lines.append("        return c")
        return "\n".join(lines) + "\n"

    def zero(self, t):
        if t.kind == "array":
            if t.length is None:
                raise Unsupported("an array of unknown length")
            inner = self.zero(t.base)
            if t.base.kind in ("array", "struct"):
                return f"[{inner} for _ in 0..{t.length}]"
            return f"[{inner}] * {t.length}"
        if t.kind == "struct":
            return f"{_cls(_tag(t))}()"
        if _flt(t):
            return "0.0"
        if t.kind == "bool":
            return "false"
        if t.kind == "ptr":
            return "none"
        return "0"

    def copy_of(self, expr, t):
        if t.kind == "struct":
            return f"{expr}.copy()"
        if t.kind == "array":
            if t.base.kind in ("array", "struct"):
                return f"[{self.copy_of('x', t.base)} for x in {expr}]"
            return f"list({expr})"
        return expr

    def init_value(self, t, init):
        if init is None:
            return self.zero(t)
        if t.kind == "array" and t.base is not None and t.base.kind == "char" and init.kids and \
                getattr(self, "_init_obj", None) is not None and id(self._init_obj) not in getattr(self, "char_lists", set()):
            cs = []
            for k in init.kids:
                v = _num(k.expr) if k is not None and k.expr is not None else 0
                if v == 0:
                    break
                cs.append(chr(v & 0xff))
            return _q("".join(cs))
        if init.expr is not None and not (t.kind == "array" and init.kids):
            if t.kind == "array" and init.expr.op == "var" and getattr(init.expr.val, "str_data", None) is not None:
                return self.str_lit(init.expr.val)
            v, _ = self.ex(init.expr)
            return self.copy_of(v, t) if t.kind == "struct" and init.expr.op in ("var", "deref", "member") else v
        if t.kind == "array":
            kids = init.kids or []
            n = t.length if t.length is not None else len(kids)
            vals = [self.init_value(t.base, kids[i] if i < len(kids) else None) for i in range(n)]
            if len(set(vals)) == 1 and t.base.kind not in ("array", "struct") and n > 4:
                return f"[{vals[0]}] * {n}"
            return "[" + ", ".join(vals) + "]"
        if t.kind == "struct":
            kids = init.kids or {}
            tmp = f"{_cls(_tag(t))}()"
            sets = []
            for fname, ft in [(f[0], f[1]) for f in t.fields or [] if f[0]]:
                k = kids.get(fname) if isinstance(kids, dict) else None
                if k is not None:
                    sets.append((fname, self.init_value(ft, k)))
            if not sets:
                return tmp
            return self._struct_literal(t, sets)
        return self.zero(t)

    def _struct_literal(self, t, sets):
        fields = [(f[0], f[1]) for f in t.fields or [] if f[0]]
        if all(ft.kind not in ("array", "struct") for _, ft in fields):    # the constructor takes the fields
            vals = dict(sets)
            given = [n for n, _ in fields if n in vals]
            last = max(i for i, (n, _) in enumerate(fields) if n in vals)
            return f"{_cls(_tag(t))}({', '.join(vals.get(n, self.zero(ft)) for n, ft in fields[:last + 1])})"
        # nested arrays or structs in it: a helper that sets the fields
        fn = f"_{_cls(_tag(t))}_with"
        if fn not in self.helpers:
            self.helpers.add(fn)
            fields = [(f[0], f[1]) for f in t.fields or [] if f[0]]
            args = ", ".join(_safe(n) for n, _ in fields)
            body = [f"fn {fn}({args}):", f"    var s = {_cls(_tag(t))}()"]
            body += [f"    s.{_safe(n)} = {_safe(n)}" for n, _ in fields]
            body.append("    return s")
            self.lines_extra = getattr(self, "lines_extra", [])
            self.lines_extra.append("\n".join(body) + "\n")
        vals = {n: v for n, v in sets}
        fields = [(f[0], f[1]) for f in t.fields or [] if f[0]]
        return f"{fn}({', '.join(vals.get(n, self.zero(ft)) for n, ft in fields)})"

    # ---- functions
    def function(self, o):
        self.fn = _Fn(o)
        params = []
        for p in o.params or []:
            nm = self.declare(p)
            at = _apsi_type(p.ty)
            params.append(f"{nm}: {at}" if at else nm)
        if o.ty.variadic:
            raise Unsupported(f"{o.name}: a function with ... arguments")
        rt = _apsi_type(o.ty.ret)
        head = f"fn {_safe(o.name)}({', '.join(params)})" + (f" -> {rt}" if rt else "") + ":"
        inits = {id(x.obj) for x in _walk(o.body) if x.op == "init"}
        self.char_lists = _char_lists(o)
        pre = ""
        for lo in o.locals or []:
            if id(lo) in inits or lo in (o.params or []) or lo.name.startswith(".") or lo is o.va_obj:
                continue
            nm = self.declare(lo)
            pre += f"    var {nm} = {self.zero(lo.ty)}\n"
        body = pre + self.block(o.body, 1)
        extra = getattr(self, "lines_extra", [])
        self.lines_extra = []
        text = "\n".join(extra) + ("\n" if extra else "") + head + "\n" + (body or "    pass\n")
        self.fn = None
        return text

    def call_main(self, o):
        if o.params and len(o.params) >= 2:
            return "exit(main(len(args()) + 1, [\"" + os.path.splitext(os.path.basename(self.path))[0] + "\"] + args()))"
        return "exit(main())"

    def block(self, n, d):
        out = []
        items = n.body if n.op == "block" else [n]
        for s in items or []:
            out.append(self.stmt(s, d))
        return "".join(out)

    def stmt(self, s, d):
        ind = "    " * d
        try:
            return self._stmt(s, d, ind)
        except Unsupported as e:
            if e.line is None and isinstance(s.tok, tuple) and len(s.tok) > 3:
                e.line = s.tok[3]
            raise

    def _stmt(self, s, d, ind):
        op = s.op
        if op == "block":
            return self.block(s, d) or ""
        if op == "init":
            o = s.obj
            nm = self.declare(o)
            kw = "let" if o.ty is not None and o.ty.is_const and o.ty.kind not in ("array", "struct") else "var"
            if s.init is None:
                return f"{ind}{kw} {nm} = {self.zero(o.ty)}\n"
            self._init_obj = o
            try:
                v = self.init_value(o.ty, s.init)
            finally:
                self._init_obj = None
            return f"{ind}{kw} {nm} = {v}\n"
        if op == "expr":
            if s.a is None:
                return ""
            e = self.expr_stmt(s.a)
            return "".join(ind + x + "\n" for x in e.split("\n")) if e else ""
        if op == "return":
            if s.a is None:
                return f"{ind}return\n"
            v, _ = self.ex(s.a)
            return f"{ind}return {self.copy_of(v, s.a.ty) if s.a.ty is not None and s.a.ty.kind == 'struct' else v}\n"
        if op == "if":
            out = f"{ind}if {self.cond(s.a)}:\n" + (self.block(s.b, d + 1) or f"{ind}    pass\n")
            e = s.c
            while e is not None and e.op == "if":
                out += f"{ind}elif {self.cond(e.a)}:\n" + (self.block(e.b, d + 1) or f"{ind}    pass\n")
                e = e.c
            if e is not None:
                body = self.block(e, d + 1)
                if body.strip():
                    out += f"{ind}else:\n" + body
            return out
        if op == "for":
            return self.for_loop(s, d, ind)
        if op == "do":
            if _has(s.body if s.body is not None else s.a, "continue"):
                raise Unsupported("continue inside do ... while")
            self.fn.loops.append(None)
            body = self.block(s.body if s.body is not None else s.a, d + 1)
            self.fn.loops.pop()
            cond_n = s.b if s.body is not None else s.c
            return f"{ind}while true:\n{body}{ind}    if not ({self.cond(cond_n)}):\n{ind}        break\n"
        if op == "break":
            return f"{ind}break\n"
        if op == "continue":
            step = self.fn.loops[-1] if self.fn.loops else None
            return (f"{ind}{step}\n" if step else "") + f"{ind}continue\n"
        if op == "switch":
            return self.switch(s, d, ind)
        if op in ("goto", "label"):
            raise Unsupported("goto and labels")
        raise Unsupported(f"the statement '{op}'")

    def for_loop(self, s, d, ind):
        init, cond, step, body = s.a, s.b, s.c, s.body if s.body is not None else s.d
        rng = self.as_range(init, cond, step, body)
        out = ""
        if rng is not None:
            var, lo, hi = rng
            self.fn.loops.append(None)
            b = self.block(body, d + 1) if body is not None else ""
            self.fn.loops.pop()
            return f"{ind}for {var} in {lo}..{hi}:\n" + (b or f"{ind}    pass\n")
        if init is not None:
            out += self.block(init, d) if init.op == "block" else self.stmt(init, d)
        stp = self.expr_stmt(step) if step is not None else None
        self.fn.loops.append(stp)
        b = self.block(body, d + 1) if body is not None else ""
        self.fn.loops.pop()
        c = self.cond(cond) if cond is not None else "true"
        out += f"{ind}while {c}:\n" + b + (f"{ind}    {stp}\n" if stp else "")
        if not b and not stp:
            out += f"{ind}    pass\n"
        return out

    def as_range(self, init, cond, step, body):
        """for (int i = a; i < b; i++) with i and b not changed in the body: (name, a, b)"""
        if init is None or cond is None or step is None:
            return None
        decl = init.body[0] if init.op == "block" and init.body and len(init.body) == 1 else init
        if decl.op != "init" or decl.init is None or decl.init.expr is None or not _int(decl.obj.ty):
            return None
        o = decl.obj
        if step.op != "incdec" or step.val[0] != 1 or step.a.op != "var" or step.a.val is not o:
            return None
        if cond.op not in ("lt", "le") or cond.a.op != "var" or cond.a.val is not o:
            return None
        if _assigns(body, o) or _addr_taken(body, o):
            return None
        hi = cond.b
        for v in _vars(hi):
            if _assigns(body, v):
                return None
        if _has_call(hi):
            return None
        lo_s, _ = self.ex(decl.init.expr)
        nm = self.declare(o)
        hi_s, hp = self.ex(hi)
        if cond.op == "le":
            hi_s = f"{self.paren(hi_s, hp, _PREC['+'])} + 1"
        return nm, lo_s, hi_s

    def switch(self, s, d, ind):
        vals = {}
        for v, hi, lbl in s.cases or []:
            vals.setdefault(id(lbl), []).append((v, hi))
        dflt = id(s.d) if s.d is not None else None
        body = s.body
        items = body.body if body is not None and body.op == "block" else ([body] if body is not None else [])
        groups, cur = [], None
        for it in items:
            labels = []
            while it is not None and it.op == "label" and (id(it.lbl) in vals or id(it.lbl) == dflt):
                labels.append(id(it.lbl))
                it = it.a
            if labels:
                if cur is not None and cur["stmts"] and not _ends(cur["stmts"][-1], s):
                    raise Unsupported("a switch case that falls through into the next one")
                if cur is None or cur["stmts"]:
                    cur = {"labels": [], "stmts": []}
                    groups.append(cur)
                cur["labels"] += labels
            if it is None or cur is None:
                continue
            if it.op == "block" and not it.body:
                continue
            cur["stmts"].append(it)
        x, xp = self.ex(s.a)
        tmp = self.declare_tmp("sw")
        out = f"{ind}let {tmp} = {x}\n"
        branches, default_text = [], None
        for g in groups:
            stmts = list(g["stmts"])
            if stmts and stmts[-1].op == "break" and stmts[-1].val is s:
                stmts.pop()
            for st in stmts:
                if any(b.op == "break" and b.val is s for b in _walk(st)):
                    raise Unsupported("break out of a switch from inside an if or a block")
            text = "".join(self.stmt(st, d + 1) for st in stmts) or f"{ind}    pass\n"
            conds = []
            for lb in g["labels"]:
                for v, hi in vals.get(lb, []):
                    conds.append(f"{tmp} == {v}" if v == hi else f"{tmp} >= {v} and {tmp} <= {hi}")
            if dflt in g["labels"]:
                if conds:                                  # default shares its code with cases: it is the else
                    default_text = text
                    continue
                default_text = text
                continue
            branches.append((" or ".join(conds), text))
        first = True
        for c, text in branches:
            out += f"{ind}{'if' if first else 'elif'} {c}:\n{text}"
            first = False
        if default_text is not None:
            out += (f"{ind}else:\n" if not first else f"{ind}if true:\n") + default_text
        return out

    def declare_tmp(self, base):
        k = 1
        while f"_{base}{k}" in self.fn.used:
            k += 1
        self.fn.used.add(f"_{base}{k}")
        return f"_{base}{k}"

    # ---- expressions
    def expr_stmt(self, n):
        op = n.op
        if op == "assign":
            t, _ = self.lval(n.a)
            v, _ = self.ex(n.b)
            if n.a.ty is not None and n.a.ty.kind == "struct":
                v = self.copy_of(v, n.a.ty)
            return f"{t} = {v}"
        if op == "opassign":
            t, tp = self.lval(n.a)
            old = getattr(self, "_tmpref", None)
            self._tmpref = (t, tp)                      # n.c is `tmp op b`, tmp being the target
            try:
                v, vp = self.ex(n.c)
            finally:
                self._tmpref = old
            sym = {"add": "+", "sub": "-", "mul": "*", "band": "&", "bor": "|", "shl": "<<",
                   "shr": ">>"}.get(n.val)
            c = n.c
            if sym and c.op == n.val and c.a.op == "tmpref" and not (c.ty is not None and c.ty.unsigned and _int(c.ty)
                                                                     and n.val in ("add", "sub", "mul", "shl")):
                lt = n.a.ty
                if not (lt is not None and _int(lt) and c.ty is not None and _int(c.ty) and lt.size < c.ty.size):
                    b, bp = self.ex(c.b)
                    return f"{t} {sym}= {b}"
            lt, ct = n.a.ty, c.ty
            if lt is not None and ct is not None and _int(lt) and _int(ct) and lt.kind != "bool" and \
                    (lt.size < ct.size or lt.size == ct.size and lt.unsigned != ct.unsigned):
                v = self._wrap_to(v, vp, lt)                   # C converts the result back to the target's type
            elif lt is not None and _int(lt) and ct is not None and _flt(ct):
                v = self._wrap_to(f"int({v})", _PREC["atom"], lt) if lt.size < 8 or lt.unsigned else f"int({v})"
            return f"{t} = {v}"
        if op == "incdec":
            t, _ = self.lval(n.a)
            k = n.val[0]
            ty = n.a.ty
            if ty is not None and ty.kind == "ptr":
                raise Unsupported("pointer ++ / --")
            sign = "+" if k > 0 else "-"
            if ty is not None and ty.unsigned and _int(ty):
                return f"{t} = ({t} {sign} {abs(k)}) & {_mask(ty)}"
            if ty is not None and _int(ty) and ty.kind != "bool" and ty.size < 4:
                h = 1 << (ty.size * 8 - 1)
                return f"{t} = (({t} {sign} {abs(k)} + {h}) & {(h << 1) - 1}) - {h}"
            return f"{t} {sign}= {abs(k)}"
        if op == "comma":
            return self.expr_stmt(n.a) + "\n" + "    " * 0 + self.expr_stmt(n.b)
        if op == "call":
            s, _ = self.call(n, stmt=True)
            return s
        if op == "cast" and (n.ty is None or n.ty.kind == "void"):
            return self.expr_stmt(n.a)
        v, _ = self.ex(n)
        return v

    def lval(self, n):
        if n.op == "var":
            return self.name(n.val), _PREC["atom"]
        if n.op in ("deref", "member"):
            return self.ex(n)
        if n.op == "tmpref":
            raise Unsupported("an assignment inside an expression")
        raise Unsupported(f"assignment to '{n.op}'")

    def cond(self, n):
        """n as an Apsi condition"""
        if n.op in _CMP or n.op in ("logand", "logor", "not"):
            s, _ = self.ex_bool(n)
            return s
        s, p = self.ex(n)
        if n.ty is not None and n.ty.kind == "ptr":
            return f"{s} != none"
        if n.ty is not None and n.ty.kind == "bool":
            return s
        return f"{self.paren(s, p, _PREC['cmp'] + 1)} != 0"

    def ex_bool(self, n):
        op = n.op
        if op in ("eq", "ne") and n.a.op == "mod" and _is_zero(n.b) and not (n.a.ty is not None and n.a.ty.unsigned):
            x, xp = self.ex(n.a.a)
            y, yp = self.ex(n.a.b)
            return f"{self.paren(x, xp, _PREC['%'])} % {self.paren(y, yp, _PREC['%'] + 1)} {_CMP[op]} 0", _PREC["cmp"]
        if op in _CMP:
            a, ap = self.ex(n.a)
            b, bp = self.ex(n.b)
            if n.a.ty is not None and n.a.ty.kind == "ptr":
                if n.b.op == "num" and n.b.val == 0 or n.b.op == "cast" and n.b.a.op == "num" and n.b.a.val == 0:
                    return (f"{a} {'==' if op == 'eq' else '!='} none" if op in ("eq", "ne") else _unsup("pointer order")), _PREC["cmp"]
            return f"{self.paren(a, ap, _PREC['cmp'] + 1)} {_CMP[op]} {self.paren(b, bp, _PREC['cmp'] + 1)}", _PREC["cmp"]
        if op == "logand":
            return f"{self.paren(self.cond(n.a), _cp(n.a, self), _PREC['and'])} and " \
                   f"{self.paren(self.cond(n.b), _cp(n.b, self), _PREC['and'] + 1)}", _PREC["and"]
        if op == "logor":
            return f"{self.paren(self.cond(n.a), _cp(n.a, self), _PREC['or'])} or " \
                   f"{self.paren(self.cond(n.b), _cp(n.b, self), _PREC['or'] + 1)}", _PREC["or"]
        if op == "not":
            return f"not {self.paren(self.cond(n.a), _cp(n.a, self), _PREC['not'])}", _PREC["not"]
        return self.cond(n), _PREC["cmp"]

    def paren(self, s, p, need):
        return s if p >= need else f"({s})"

    def ex(self, n):
        """(Apsi expression, precedence) for a C expression used as a value"""
        op = n.op
        t = n.ty
        if op == "num":
            v = n.val
            if isinstance(v, float):
                r = repr(v)
                return (r if r not in ("inf", "nan") else ("inf" if v > 0 else "-inf") if r == "inf" else "nan"), \
                    _PREC["atom"] if not r.startswith("-") else _PREC["unary"]
            if t is not None and t.kind == "bool":
                return ("true" if v else "false"), _PREC["atom"]
            return str(v), _PREC["atom"] if v >= 0 else _PREC["unary"]
        if op == "var":
            o = n.val
            if isinstance(o, Obj) and o.str_data is not None:
                return self.str_lit(o), _PREC["atom"]
            if isinstance(o, Obj) and o.ty is not None and o.ty.kind == "func":
                raise Unsupported("a function used as a value (function pointers)")
            return self.name(o), _PREC["atom"]
        if op in _CMP or op in ("logand", "logor", "not"):
            s, _ = self.ex_bool(n)
            return f"(1 if {s} else 0)", _PREC["atom"]
        if op == "bxor":                                   # (in Apsi `^` is a power)
            a, _ = self.ex(n.a)
            b, _ = self.ex(n.b)
            return f"bxor({a}, {b})", _PREC["atom"]
        if op in _BIN:
            a, ap = self.ex(n.a)
            b, bp = self.ex(n.b)
            sym = _BIN[op]
            pr = _PREC[sym]
            s = f"{self.paren(a, ap, pr)} {sym} {self.paren(b, bp, pr + 1)}"
            if t is not None and t.unsigned and _int(t) and op in ("add", "sub", "mul", "shl"):
                return f"({s}) & {_mask(t)}", _PREC["&"]
            if t is not None and not t.unsigned and _int(t) and op == "shl" and t.size == 4:
                return s, pr
            return s, pr
        if op == "div":
            a, ap = self.ex(n.a)
            b, bp = self.ex(n.b)
            if _flt(t):
                return f"{self.paren(a, ap, _PREC['/'])} / {self.paren(b, bp, _PREC['/'] + 1)}", _PREC["/"]
            if t is not None and t.unsigned:
                return f"{self.paren(a, ap, _PREC['//'])} // {self.paren(b, bp, _PREC['//'] + 1)}", _PREC["//"]
            k = _num(n.b)
            if k is not None and k > 0 and n.a.op in ("var", "member", "deref"):   # (a plain value: no helper call)
                return f"{a} // {k} if {a} >= 0 else -(-{a} // {k})", 0
            self.helpers.add("cdiv")
            return f"cdiv({a}, {b})", _PREC["atom"]
        if op == "mod":
            a, ap = self.ex(n.a)
            b, bp = self.ex(n.b)
            if t is not None and t.unsigned:
                return f"{self.paren(a, ap, _PREC['%'])} % {self.paren(b, bp, _PREC['%'] + 1)}", _PREC["%"]
            k = _num(n.b)
            if k is not None and k > 0 and n.a.op in ("var", "member", "deref"):
                return f"{a} % {k} if {a} >= 0 else -(-{a} % {k})", 0
            self.helpers.update(("cdiv", "cmod"))
            return f"cmod({a}, {b})", _PREC["atom"]
        if op == "neg":
            a, ap = self.ex(n.a)
            s = f"-{self.paren(a, ap, _PREC['unary'])}"
            if t is not None and t.unsigned and _int(t):
                return f"({s}) & {_mask(t)}", _PREC["&"]
            return s, _PREC["unary"]
        if op == "bitnot":
            a, ap = self.ex(n.a)
            s = f"~{self.paren(a, ap, _PREC['unary'])}"
            if t is not None and t.unsigned and _int(t):
                return f"({s}) & {_mask(t)}", _PREC["&"]
            return s, _PREC["unary"]
        if op == "cast":
            return self.cast(n)
        if op == "cond":
            c = self.cond(n.a)
            a, ap = self.ex(n.b)
            b, bp = self.ex(n.c)
            return f"{self.paren(a, ap, 2)} if {c} else {self.paren(b, bp, 1)}", 0
        if op == "call":
            return self.call(n)
        if op == "member":
            base = n.a
            if base.op == "deref":
                o, op_ = self.ex(base.a)
            else:
                o, op_ = self.ex(base)
            return f"{self.paren(o, op_, _PREC['atom'])}.{_safe(n.mem[0])}", _PREC["atom"]
        if op == "deref":
            p = n.a
            if p.op == "ptradd":
                arr, ap = self.ex(p.a)
                i, _ = self.ex(p.b)
                item = f"{self.paren(arr, ap, _PREC['atom'])}[{i}]"
                if self.is_text(p.a):
                    return f"ord({item})", _PREC["atom"]
                return item, _PREC["atom"]
            if p.ty is not None and p.ty.base is not None and p.ty.base.kind == "struct":
                return self.ex(p)
            arr, ap = self.ex(p)
            if self.is_text(p):
                return f"ord({self.paren(arr, ap, _PREC['atom'])}[0])", _PREC["atom"]
            return f"{self.paren(arr, ap, _PREC['atom'])}[0]", _PREC["atom"]
        if op == "addr":
            a = n.a
            if n.val == "decay":                       # an array as a pointer to its first item: the list
                return self.ex(a)
            if a.op == "var" and a.val.ty is not None and a.val.ty.kind == "func":
                return self.name(a.val), _PREC["atom"]
            if a.ty is not None and a.ty.kind == "struct":
                return self.ex(a)                      # &s: the object itself
            if a.op == "deref" and a.a.op == "ptradd" and _is_zero(a.a.b):
                return self.ex(a.a.a)
            if a.op == "deref" and a.a.op != "ptradd":
                return self.ex(a.a)
            raise Unsupported("& of a variable that is not a struct or an array (pointers to single values)")
        if op == "ptradd":
            if _is_zero(n.b):
                return self.ex(n.a)
            raise Unsupported("pointer arithmetic other than indexing (p + i)")
        if op == "assign" and n.a.op == "var":            # c = f() inside a condition: Apsi's :=
            v, _ = self.ex(n.b)
            return f"({self.name(n.a.val)} := {v})", _PREC["atom"]
        if op == "assign" or op == "opassign" or op == "incdec":
            raise Unsupported("an assignment or ++ / -- inside an expression")
        if op == "comma":
            raise Unsupported("the comma operator inside an expression")
        if op == "builtin":
            raise Unsupported(f"the builtin {n.val}")
        if op == "tmpref":
            if getattr(self, "_tmpref", None) is not None:
                return self._tmpref
            raise Unsupported("an assignment inside an expression")
        raise Unsupported(f"the expression '{op}'")

    def _wrap_to(self, s, p, t):
        """the value s as the C integer type t (wraps around)"""
        if t.unsigned:
            return f"{self.paren(s, p, _PREC['atom'])} & {_mask(t)}"
        bits = t.size * 8
        h = 1 << (bits - 1)
        return f"(({self.paren(s, p, _PREC['+'])} + {h}) & {(1 << bits) - 1}) - {h}"

    def is_text(self, n):
        """a char pointer or array that is an Apsi Str here (not a list of numbers)"""
        while n.op in ("cast", "addr") and n.a is not None:
            n = n.a
        t = n.ty
        if t is None or t.kind not in ("ptr", "array") or t.base is None or t.base.kind != "char":
            return False
        if n.op == "var" and isinstance(n.val, Obj):
            return n.val.str_data is not None or id(n.val) not in getattr(self, "char_lists", set())
        return True

    def cast(self, n):
        a = n.a
        t, f = n.ty, a.ty
        if t is not None and t.kind == "ptr" and a.op == "call" and _callee(a) in ("malloc", "calloc", "realloc"):
            return self.alloc(a, t)
        s, p = self.ex(a)
        if t is None or t.kind == "void":
            return s, p
        if t.kind == "ptr":
            if f is not None and f.kind == "ptr" or f is not None and f.kind == "array":
                return s, p
            if a.op == "num" and a.val == 0:
                return "none", _PREC["atom"]
            raise Unsupported("a number used as a pointer")
        if t.kind == "bool":
            return f"{self.cond(a)}", _PREC["cmp"]
        if _flt(t):
            if f is not None and _flt(f):
                return s, p
            if a.op == "num":
                return repr(float(a.val)), _PREC["atom"]
            return f"float({s})", _PREC["atom"]
        if _int(t):
            if f is not None and _flt(f):
                s = f"int({s})"
                p = _PREC["atom"]
            if a.op == "num":
                v = a.val
                if isinstance(v, int):
                    return str(_wrap_const(v, t)), _PREC["atom"] if _wrap_const(v, t) >= 0 else _PREC["unary"]
            if a.op == "call" and _callee(a) in ("strlen",):
                return s, p                                # (a length: it fits)
            if f is not None and _int(f) and (f.size > t.size or f.size == t.size and f.unsigned != t.unsigned) \
                    or f is not None and _flt(f):
                if t.size < 8 or t.unsigned:
                    bits = t.size * 8
                    if t.unsigned:
                        return f"{self.paren(s, p, _PREC['&'])} & {_mask(t)}", _PREC["&"]
                    if not (f is not None and _int(f) and not f.unsigned and f.size <= t.size):
                        h = 1 << (bits - 1)
                        return f"(({self.paren(s, p, _PREC['+'])} + {h}) & {(1 << bits) - 1}) - {h}", _PREC["-"]
            return s, p
        raise Unsupported(f"a cast to {t!r}")

    def alloc(self, call, t):
        name = _callee(call)
        args = call.args or []
        base = t.base
        if base is None or base.kind == "void":
            raise Unsupported("malloc without a pointer type")
        size = base.size or 1
        if name == "calloc":
            cnt, _ = self.ex(args[0])
            each = _num(args[1])
            if each is not None and each != size:
                cnt = f"{cnt} * {each} // {size}"
        elif name == "malloc":
            total = args[0]
            cnt = self.count_of(total, size)
        else:
            raise Unsupported("realloc")
        c = cnt if cnt.replace("_", "").isalnum() else f"({cnt})"
        return f"[{self.zero(base)}] * {c}" if base.kind != "struct" else \
            f"[{self.zero(base)} for _ in 0..{c}]", _PREC["atom"]

    def count_of(self, e, size):
        """malloc(n * sizeof(T)): n"""
        if e.op == "cast":
            return self.count_of(e.a, size)
        factors = []

        def flat(x):
            while x.op == "cast":
                x = x.a
            if x.op == "mul":
                flat(x.a)
                flat(x.b)
            else:
                factors.append(x)
        flat(e)
        if len(factors) > 2:                              # sizeof(T) * n * m: n * m (a count, never wrapped)
            for k, f in enumerate(factors):
                if _num(f) == size:
                    rest = factors[:k] + factors[k + 1:]
                    parts = [self.paren(*self.ex(f2), _PREC["*"]) for f2 in rest]
                    return " * ".join(parts)
        if e.op == "mul":
            if _num(e.b) == size:
                return self.ex(e.a)[0]
            if _num(e.a) == size:
                return self.ex(e.b)[0]
        v = _num(e)
        if v is not None and v % size == 0:
            return str(v // size)
        s, p = self.ex(e)
        return f"{self.paren(s, p, _PREC['//'])} // {size}"

    def call(self, n, stmt=False):
        name = _callee(n)
        args = n.args or []
        if name is None:
            raise Unsupported("a call through a function pointer")
        if name == "printf":
            return self.printf(args, stmt), _PREC["atom"]
        if name == "fprintf":
            stream = args[0]
            sname = stream.val.name if stream.op == "var" else ""
            return self.printf(args[1:], stmt, err=sname in ("stderr", "__stderrp", "__acrt_iob_func")), _PREC["atom"]
        if name == "puts":
            a, _ = self.ex(args[0])
            return f"print({a})", _PREC["atom"]
        if name == "putchar":
            a, _ = self.ex(args[0])
            return f"print(chr({a}), end=\"\")", _PREC["atom"]
        if name in ("free",):
            return ("" if stmt else "none"), _PREC["atom"]
        if name == "clock":
            return "int(clock() / 1s * 1000000)", _PREC["atom"]
        if name in ("exit", "abort"):
            a = self.ex(args[0])[0] if args else "1"
            return f"exit({a})", _PREC["atom"]
        if name in ("abs", "labs", "llabs") or name in _MATH and _MATH[name]:
            a, _ = self.ex(args[0])
            return f"{_MATH.get(name, 'abs') or 'abs'}({a})", _PREC["atom"]
        if name in ("pow", "powf"):
            a, ap = self.ex(args[0])
            b, bp = self.ex(args[1])
            return f"{self.paren(a, ap, _PREC['**'] + 1)} ** {self.paren(b, bp, _PREC['**'])}", _PREC["**"]
        if name in ("floor", "ceil", "round", "trunc", "floorf", "ceilf"):
            a, _ = self.ex(args[0])
            f = name.rstrip("f") if name.endswith("f") and name not in ("floor",) else name
            f = {"floor": "floor", "ceil": "ceil", "round": "round", "trunc": "int"}.get(f, f)
            return f"float({f}({a}))", _PREC["atom"]
        if name == "fmod":
            a, ap = self.ex(args[0])
            b, bp = self.ex(args[1])
            return f"({a}) - ({b}) * float(int(({a}) / ({b})))", _PREC["-"]
        if name in ("fmin", "fmax"):
            a, _ = self.ex(args[0])
            b, _ = self.ex(args[1])
            return f"{name[1:]}({a}, {b})", _PREC["atom"]
        if name == "hypot":
            a, _ = self.ex(args[0])
            b, _ = self.ex(args[1])
            return f"sqrt({a} * {a} + {b} * {b})", _PREC["atom"]
        if name == "strlen":
            a, _ = self.ex(args[0])
            return f"len({a})", _PREC["atom"]
        if name == "strcmp":
            a, _ = self.ex(args[0])
            b, _ = self.ex(args[1])
            return f"((1 if {a} > {b} else 0) - (1 if {a} < {b} else 0))", _PREC["atom"]
        if name in ("atoi", "atol", "atoll"):
            a, _ = self.ex(args[0])
            return f"int({a})", _PREC["atom"]
        if name in ("atof", "strtod"):
            a, _ = self.ex(args[0])
            return f"float({a})", _PREC["atom"]
        if name in ("rand", "srand", "time"):
            raise Unsupported(f"{name}() (C's random numbers and clock differ; use random / clock in Apsi)")
        target = n.a.a.val if n.a.op == "addr" else n.a.val
        if isinstance(target, Obj) and not target.is_def and target.body is None and name not in self._own:
            raise Unsupported(f"the C library function {name}()")
        params = target.ty.params if isinstance(target, Obj) and target.ty is not None else None
        out = []
        for i, a in enumerate(args):
            s, _ = self.ex(a)
            if a.ty is not None and a.ty.kind == "struct":
                s = self.copy_of(s, a.ty)              # C passes structs by value
            out.append(s)
        return f"{_safe(name)}({', '.join(out)})", _PREC["atom"]

    def str_lit(self, o):
        d = o.str_data
        if isinstance(d, (bytes, bytearray)):
            b = bytes(d).rstrip(b"\0") if bytes(d).endswith(b"\0") else bytes(d)
            s = b.decode("utf-8", "replace")
        else:
            s = str(d).rstrip("\0")
        return _q(s)

    def printf(self, args, stmt, err=False):
        f = args[0]
        while f.op in ("cast", "addr") and f.a is not None:
            f = f.a
        if f.op != "var" or getattr(f.val, "str_data", None) is None:
            raise Unsupported("printf with a format that is not a string literal")
        fmt = self.str_lit(f.val)
        text = _unq(fmt)
        rest = args[1:]
        parts, k, i = [], 0, 0
        while i < len(text):
            c = text[i]
            if c != "%":
                parts.append(("lit", c))
                i += 1
                continue
            j = i + 1
            flags = ""
            while j < len(text) and text[j] in "-+ #0":
                flags += text[j]
                j += 1
            width = ""
            while j < len(text) and text[j].isdigit():
                width += text[j]
                j += 1
            if j < len(text) and text[j] == "*":
                raise Unsupported("printf with * widths")
            prec = None
            if j < len(text) and text[j] == ".":
                j += 1
                prec = ""
                while j < len(text) and text[j].isdigit():
                    prec += text[j]
                    j += 1
                prec = prec or "0"
            while j < len(text) and text[j] in "hlLqjzt":
                j += 1
            if j >= len(text):
                raise Unsupported("printf format ends inside a %")
            conv = text[j]
            i = j + 1
            if conv == "%":
                parts.append(("lit", "%"))
                continue
            if k >= len(rest):
                raise Unsupported("printf with fewer arguments than its format")
            a = rest[k]
            k += 1
            v, vp = self.ex(a)
            left = "-" in flags
            if conv == "s":
                spec = ((("<" if left else ">") + width) if width else "") + (("." + prec) if prec is not None else "")
                lit = a
                while lit.op in ("cast", "addr") and lit.a is not None:
                    lit = lit.a
                if not spec and lit.op == "var" and getattr(lit.val, "str_data", None) is not None:
                    for ch in _unq(self.str_lit(lit.val)):     # a string literal: part of the text
                        parts.append(("lit", ch))
                    continue
                parts.append(("val", v, spec))
            elif conv == "c":
                spec = (("<" if left else ">") + width) if width else ""
                parts.append(("val", f"chr({v})", spec))
            elif conv in "diuxXo":
                t = {"i": "d", "u": "d"}.get(conv, conv)
                spec = ("<" if left else "") + ("+" if "+" in flags else " " if " " in flags else "") + \
                    ("#" if "#" in flags else "") + ("0" if "0" in flags and not left and prec is None else "") + width + t
                if prec is not None and conv in "diu":     # %.3d: at least that many digits
                    spec = ("<" if left else "") + width
                    parts.append(("val", f"str({v}).zfill({prec})" if True else v, spec))
                    continue
                parts.append(("val", v, "" if spec == "d" else spec))
            elif conv in "feEgGaA":
                if conv in "aA":
                    raise Unsupported("printf %a")
                spec = ("<" if left else "") + ("+" if "+" in flags else " " if " " in flags else "") + \
                    ("#" if "#" in flags else "") + ("0" if "0" in flags and not left else "") + width + \
                    "." + (prec if prec is not None else "6") + conv
                parts.append(("val", v, spec))
            elif conv == "p":
                raise Unsupported("printf %p")
            else:
                raise Unsupported(f"printf %{conv}")
        pre = []
        for i, p in enumerate(parts):
            if p[0] == "val" and ('"' in p[1] or "'" in p[1] or "\\" in p[1]):
                tmp = self.declare_tmp("p") if self.fn is not None else f"_p{i}"
                pre.append(f"let {tmp} = {p[1]}")
                parts[i] = ("val", tmp, p[2])
        nl = text.endswith("\n")
        body = _fstring(_drop_last_newline(parts) if nl else parts)
        args = "" if body == '""' and nl else body
        tail = (", " if args else "") + ("" if nl else 'end=""') + (", file=stderr" if err else "")
        if not nl and not args:
            tail = tail.lstrip(", ")
        call = f"print({args}{tail if (tail.strip(', ') or args) else ''})".replace("(, ", "(")
        return "\n".join(pre + [call])


def _drop_last_newline(parts):
    out = list(parts)
    if out and out[-1][0] == "lit" and out[-1][1] == "\n":
        out.pop()
    return out


def _fstring(parts):
    has_val = any(p[0] == "val" for p in parts)
    out = []
    for p in parts:
        if p[0] == "lit":
            c = p[1]
            if has_val and c in "{}":
                c = c * 2
            out.append(_esc(c))
        else:
            e = p[1]
            if '"' in e:
                e = e.replace('"', "'")
            out.append("{" + e + (":" + p[2] if p[2] else "") + "}")
    return ("f" if has_val else "") + '"' + "".join(out) + '"'


def _esc(c):
    return {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}.get(c, c if c.isprintable() else
                                                                             f"\\u{ord(c):04x}")


def _q(s):
    return '"' + "".join(_esc(c) for c in s) + '"'


def _unq(s):
    import ast
    return ast.literal_eval(s)


def _safe(name):
    kw = {"fn", "let", "var", "in", "and", "or", "not", "none", "true", "false", "class", "struct", "match", "use",
          "import", "from", "as", "pass", "def", "yield", "lambda", "global", "del", "is", "with", "try", "except",
          "raise", "finally", "print", "len", "list", "str", "int", "float", "range", "type", "end", "args", "exit",
          "clock", "max", "min", "abs", "sum", "map", "filter", "id", "input", "open", "cdiv", "cmod", "sqrt",
          "self"}
    n = name.replace(".", "_")
    return n + "_" if n in kw else n


def _cls(tag):
    return "".join(w[:1].upper() + w[1:] for w in tag.replace(".", "_").split("_")) or "S"


def _tag(t):
    return t.tag or t.name


def _mask(t):
    return hex((1 << (t.size * 8)) - 1)


def _wrap_const(v, t):
    bits = t.size * 8
    v &= (1 << bits) - 1
    if not t.unsigned and t.kind != "bool" and v >= 1 << (bits - 1):
        v -= 1 << bits
    return v


def _num(n):
    while n is not None and n.op == "cast":
        n = n.a
    return n.val if n is not None and n.op == "num" and isinstance(n.val, int) else None


def _is_zero(n):
    return _num(n) == 0


def _callee(n):
    f = n.a
    if f is not None and f.op == "addr":
        f = f.a
    if f is not None and f.op == "var" and isinstance(f.val, Obj) and f.val.ty is not None and f.val.ty.kind == "func":
        return f.val.name
    return None


def _walk(n):
    if not isinstance(n, N):
        return
    yield n
    for k in ("a", "b", "c", "d"):
        v = getattr(n, k)
        if isinstance(v, N):
            yield from _walk(v)
    for k in ("args", "body"):
        v = getattr(n, k)
        if isinstance(v, list):
            for x in v:
                yield from _walk(x)
        elif isinstance(v, N):
            yield from _walk(v)
    if n.init is not None:
        yield from _walk_init(n.init)


def _walk_init(i):
    if i.expr is not None:
        yield from _walk(i.expr)
    kids = i.kids
    for k in (kids.values() if isinstance(kids, dict) else kids or []):
        if k is not None:
            yield from _walk_init(k)


def _char_lists(fn):
    """char arrays and pointers of the function that are written item by item or come from malloc: lists of codes"""
    out = set()
    for x in _walk(fn.body):
        if x.op in ("assign", "opassign", "incdec") and x.a is not None and x.a.op == "deref":
            base = x.a.a.a if x.a.a.op == "ptradd" else x.a.a
            while base.op in ("cast", "addr") and base.a is not None:
                base = base.a
            if base.op == "var" and isinstance(base.val, Obj):
                out.add(id(base.val))
        if x.op == "init" and x.obj is not None and x.obj.ty is not None and x.obj.ty.kind == "ptr" and \
                x.init is not None and x.init.expr is not None and x.init.expr.op == "cast" and \
                x.init.expr.a.op == "call" and _callee(x.init.expr.a) in ("malloc", "calloc"):
            out.add(id(x.obj))
        if x.op == "init" and x.obj is not None and x.obj.ty is not None and x.obj.ty.kind == "array" and \
                (x.init is None or not x.init.kids):
            out.add(id(x.obj))
    for lo in fn.locals or []:
        if lo.ty is not None and lo.ty.kind == "array" and lo.ty.base is not None and lo.ty.base.kind == "char" and \
                not any(y.op == "init" and y.obj is lo for y in _walk(fn.body)):
            out.add(id(lo))
    return out


def _ends(st, sw):
    """the statement leaves the case: break (of this switch), return, continue"""
    while st.op == "block" and st.body:
        st = st.body[-1]
    return st.op == "return" or st.op == "continue" or st.op == "break" and st.val is sw or \
        st.op == "expr" and st.a is not None and st.a.op == "call" and _callee(st.a) in ("exit", "abort")


def _has(n, op):
    return any(x.op == op for x in _walk(n))


def _has_call(n):
    return _has(n, "call")


def _vars(n):
    return [x.val for x in _walk(n) if x.op == "var" and isinstance(x.val, Obj)]


def _assigns(n, o):
    for x in _walk(n):
        if x.op in ("assign", "opassign", "incdec") and x.a is not None and x.a.op == "var" and x.a.val is o:
            return True
    return False


def _addr_taken(n, o):
    return any(x.op == "addr" and x.a is not None and x.a.op == "var" and x.a.val is o for x in _walk(n))


def _cp(n, conv):
    return _PREC["cmp"] if n.op in _CMP else _PREC["and"] if n.op == "logand" else _PREC["or"] if n.op == "logor" \
        else _PREC["not"]


def _unsup(what):
    raise Unsupported(what)


def _from(o):
    tok = getattr(o, "tok", None)
    f = tok[2] if isinstance(tok, tuple) and len(tok) > 2 else None
    return os.path.realpath(f) if isinstance(f, str) else None


def convert_c(path, include_dirs=(), defines=None):
    """C source file -> Apsi source text; raises Unsupported (with the line) for what it cannot say"""
    tgt = Target()
    d = predefined(tgt)
    d.update(defines or {})
    pp = Preprocessor([INCLUDE] + list(include_dirs), d)
    toks = pp.run(path)
    p = Parser(toks, tgt)
    objs = p.program()
    conv = CToApsi(path)
    conv._own = {o.name for o in objs if o.ty is not None and o.ty.kind == "func" and o.is_def}
    from .convert_tune import tune
    return tune(conv.program(objs, path))
