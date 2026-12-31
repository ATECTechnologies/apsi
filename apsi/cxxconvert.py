"""C++ into Apsi: `apsi convert program.cpp`. A tokenizer and a recursive-descent parser of the C++ most programs
are written in, written straight out as Apsi.

What becomes what:
- functions with their types, overloads by number of arguments; `main` called at the end with its exit code
- int / long / size_t ... Int (integer / and % toward zero, as C++), float / double Float, bool, char, std::string
- std::vector (any nesting): lists (push_back, pop_back, back, front, size, empty, clear, resize, insert at the end,
  v[i], v.at(i)); std::map / unordered_map: dicts (m[k], count, find != end, erase, size); std::pair: lists
- structs and classes: classes with their fields, constructors (with initializer lists) and methods; `this->`
- references (`int& x`) to plain values a function changes: given back and assigned at the call
- for (init; cond; step) over a range: `for i in a..b`, the others while loops; range-for; while; do-while;
  switch with break; ternaries; ++ / -- / += ...; static_cast and C casts; auto
- std::cout / std::cerr with << (std::endl, "\\n", std::setprecision ignored with a note), std::cin >>, printf
- <cmath>, std::min / max / abs / swap / sort / reverse / accumulate / to_string / stoi / stod

What it cannot say (templates of its own, pointers and new / delete, operator overloading, inheritance, lambdas
that capture by reference, exceptions of its own types, goto) is refused with the line and the reason; nothing
is guessed. Code that must stay C++ can be called through the bridge instead: cload("lib.cpp") builds it with the
system C++ compiler and calls its extern "C" functions (`apsi run`).
"""
import os
import re


class CxxError(Exception):
    def __init__(self, what, line=None):
        super().__init__(what)
        self.what, self.line = what, line

    def __str__(self):
        return self.what + (f" (line {self.line})" if self.line else "")


HELPERS = {
    "cdiv": "# C++'s integer division: toward zero\n@native\nfn cdiv(a: Int, b: Int) -> Int:\n    let q = a // b\n"
            "    return q + 1 if q < 0 and q * b != a else q\n",
    "cmod": "# C++'s %: the sign of the dividend\n@native\nfn cmod(a: Int, b: Int) -> Int = a - b * cdiv(a, b)\n",
    "xdiv": "# C++'s /: whole numbers toward zero, others exactly\n"
            "fn xdiv(a, b) = cdiv(a, b) if isinstance(a, int) and isinstance(b, int) else a / b\n",
    "fmtnum": "# a number as std::cout writes it (6 significant digits)\nfn fmtnum(x):\n"
              "    if isinstance(x, float):\n        let s = f\"{x:.6g}\"\n        return s\n"
              "    if isinstance(x, bool):\n        return \"1\" if x else \"0\"\n    return str(x)\n",
}
_NEEDS = {"cmod": ["cdiv"], "xdiv": ["cdiv"]}
_INT_T = {"int", "long", "short", "unsigned", "size_t", "int64_t", "int32_t", "uint64_t", "uint32_t", "char",
          "long long", "unsigned int", "unsigned long", "ptrdiff_t", "uint8_t", "int8_t", "int16_t", "uint16_t"}
_FLT_T = {"float", "double", "long double"}
_MATH = {"sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "exp", "log", "log10", "log2", "sinh",
         "cosh", "tanh", "floor", "ceil", "fabs", "pow", "hypot", "cbrt", "round", "trunc", "fmod", "abs", "erf"}
_TOKS = re.compile(r"""
    (?P<ws>\s+|//[^\n]*|/\*.*?\*/)|
    (?P<pp>\#[^\n]*)|
    (?P<str>"(?:\\.|[^"\\])*")|
    (?P<chr>'(?:\\.|[^'\\])')|
    (?P<num>0[xX][0-9a-fA-F]+[uUlL]*|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlLuU]*)|
    (?P<id>[A-Za-z_]\w*)|
    (?P<op>::|<<=|>>=|->|\+\+|--|<<|>>|<=|>=|==|!=|&&|\|\||\+=|-=|\*=|/=|%=|&=|\|=|\^=|[-+*/%<>=!&|^~?:;,.(){}\[\]])
""", re.X | re.S)
_RESERVED = {"fn", "let", "var", "in", "is", "not", "and", "or", "true", "false", "none", "match", "case", "class",
             "struct", "use", "import", "from", "as", "return", "if", "else", "elif", "while", "for", "break",
             "continue", "pass", "try", "except", "finally", "raise", "with", "yield", "await", "async", "test", "del",
             "global", "nonlocal", "lambda", "enum", "type", "e", "pi", "inf", "nan", "print", "input", "range",
             "len", "list", "dict", "set", "str", "int", "float", "bool", "sum", "max", "min", "abs", "tensor"}


def _id(n):
    return n + "_" if n in _RESERVED else n


class Tok:
    __slots__ = ("k", "v", "line")

    def __init__(self, k, v, line):
        self.k, self.v, self.line = k, v, line

    def __repr__(self):
        return f"{self.k}:{self.v}"


def tokenize(text):
    out, i, line = [], 0, 1
    while i < len(text):
        m = _TOKS.match(text, i)
        if not m:
            raise CxxError(f"cannot read {text[i:i + 20]!r}", line)
        k = m.lastgroup
        v = m.group(k)
        if k not in ("ws", "pp"):
            out.append(Tok(k, v, line))
        line += v.count("\n")
        i = m.end()
    out.append(Tok("eof", "", line))
    return out


class Type:
    """kind: int float bool str char void vec map pair struct auto; of: element types"""
    def __init__(self, kind, of=(), name=None, ref=False, const=False):
        self.kind, self.of, self.name, self.ref, self.const = kind, list(of), name, ref, const

    def __repr__(self):
        return f"{self.kind}{self.of if self.of else ''}"


class Conv:
    def __init__(self, text, name):
        self.t = tokenize(text)
        self.p = 0
        self.name = name
        self.helpers = set()
        self.notes = []
        self.structs = {}            # name -> {"fields": [(name, Type)], "methods": set()}
        self.funcs = {}              # name -> [(params, ret, outs)]
        self.out = []
        self.ctx = None
        self.nonneg = set()

    # ---------------------------------------------------------------- tokens
    def peek(self, k=0):
        return self.t[min(self.p + k, len(self.t) - 1)]

    def next(self):
        t = self.t[self.p]
        self.p += 1
        return t

    def at(self, v, k=0):
        return self.peek(k).v == v

    def accept(self, v):
        if self.at(v):
            self.p += 1
            return True
        return False

    def expect(self, v):
        t = self.next()
        if t.v != v:
            raise CxxError(f"expected {v!r}, found {t.v!r}", t.line)
        return t

    def need(self, h):
        self.helpers.add(h)
        for x in _NEEDS.get(h, []):
            self.need(x)

    # ---------------------------------------------------------------- types
    def is_type_start(self, k=0):
        t = self.peek(k)
        if t.k != "id":
            return False
        v = t.v
        if v in ("const", "static", "constexpr", "unsigned", "signed", "long", "short", "auto", "std", "inline"):
            return True
        if v in _INT_T or v in _FLT_T or v in ("bool", "void", "string", "vector", "map", "unordered_map", "pair",
                                               "size_t", "array"):
            return True
        if v in self.structs and self.peek(k + 1).k == "id":
            return True
        return False

    def parse_type(self):
        const = False
        while self.peek().v in ("const", "static", "constexpr", "inline", "mutable", "volatile"):
            const = const or self.peek().v in ("const", "constexpr")
            self.next()
        if self.at("std") and self.at("::", 1):
            self.p += 2
        words = []
        while self.peek().v in ("unsigned", "signed", "long", "short", "int", "char", "double", "float"):
            words.append(self.next().v)
        if words:
            name = " ".join(words)
            kind = "float" if any(w in ("double", "float") for w in words) else "char" if words == ["char"] else "int"
            ty = Type(kind)
        else:
            t = self.next()
            v = t.v
            if v in ("bool",):
                ty = Type("bool")
            elif v == "void":
                ty = Type("void")
            elif v == "auto":
                ty = Type("auto")
            elif v in ("string",):
                ty = Type("str")
            elif v in _INT_T:
                ty = Type("int")
            elif v in ("vector", "array"):
                self.expect("<")
                inner = self.parse_type()
                if v == "array":
                    self.expect(",")
                    self.next()
                self._close_angle()
                ty = Type("vec", [inner])
            elif v in ("map", "unordered_map"):
                self.expect("<")
                k = self.parse_type()
                self.expect(",")
                val = self.parse_type()
                self._close_angle()
                ty = Type("map", [k, val])
            elif v == "pair":
                self.expect("<")
                a = self.parse_type()
                self.expect(",")
                b = self.parse_type()
                self._close_angle()
                ty = Type("pair", [a, b])
            elif v in self.structs:
                ty = Type("struct", name=v)
            else:
                raise CxxError(f"the type {v!r} is not converted", t.line)
        while self.peek().v == "const":
            self.next()
            const = True
        if self.accept("&"):
            ty.ref = True
        elif self.at("*"):
            raise CxxError("pointers are not converted (a reference or a vector says the same in Apsi)",
                           self.peek().line)
        ty.const = const
        return ty

    def _close_angle(self):
        if self.at(">>"):                                   # vector<vector<int>>
            self.t[self.p] = Tok("op", ">", self.peek().line)
            self.t.insert(self.p, Tok("op", ">", self.peek().line))
        self.expect(">")

    # ---------------------------------------------------------------- the file
    def run(self):
        self._prescan()
        body = []
        while self.peek().k != "eof":
            t = self.peek()
            if t.v == "using":
                while not self.accept(";"):
                    self.next()
                continue
            if t.v in ("struct", "class"):
                body += self.struct()
                continue
            if t.v == "template":
                raise CxxError("templates of its own are not converted", t.line)
            if t.v == "namespace":
                raise CxxError("namespaces of its own are not converted", t.line)
            if t.v == "typedef":
                raise CxxError("typedef is not converted (use the type itself)", t.line)
            if self.is_type_start():
                body += self.top_decl()
                continue
            raise CxxError(f"unexpected {t.v!r} at the top of the file", t.line)
        head = [f"# Converted from {self.name} by `apsi convert` (C++)."] + [f"# note: {n}" for n in self.notes]
        hs = [HELPERS[h] for h in ("cdiv", "cmod", "xdiv", "fmtnum") if h in self.helpers]
        tail = []
        if "main" in self.funcs:
            tail = ["", "let __code = main()", "if __code != 0 and __code != none:", "    exit(__code)"]
        return "\n".join(head) + "\n" + ("\n".join(hs) + "\n" if hs else "") + "\n".join(body + tail) + "\n"

    def _prescan(self):
        """the structs and functions of the file (their names and which reference parameters they change)"""
        i = 0
        t = self.t
        while i < len(t):
            if t[i].v in ("struct", "class") and t[i + 1].k == "id":
                self.structs.setdefault(t[i + 1].v, {"fields": [], "methods": set()})
            i += 1

    def struct(self):
        self.next()
        name = self.next().v
        if self.at(":"):
            raise CxxError("inheritance is not converted", self.peek().line)
        if self.accept(";"):
            return []
        self.expect("{")
        info = self.structs[name]
        fields, methods, ctors = [], [], []
        while not self.accept("}"):
            if self.peek().v in ("public", "private", "protected"):
                self.next()
                self.expect(":")
                continue
            if self.at(name) and self.at("(", 1):           # a constructor
                self.next()
                ctors.append(self.function_rest(name, Type("void"), member_of=name, ctor=True))
                continue
            if self.at("~"):
                raise CxxError("destructors are not converted", self.peek().line)
            if self.peek().v == "operator" or (self.is_type_start() and self.peek(1).v == "operator"):
                raise CxxError("operator overloading is not converted", self.peek().line)
            ty = self.parse_type()
            nm = self.next()
            if self.at("("):
                info["methods"].add(nm.v)
                methods.append(self.function_rest(nm.v, ty, member_of=name))
                continue
            names = [(nm.v, self._init_after_decl(ty))]
            while self.accept(","):
                n2 = self.next().v
                names.append((n2, self._init_after_decl(ty)))
            self.expect(";")
            for n2, init in names:
                fields.append((n2, ty, init))
                info["fields"].append((n2, ty))
        self.accept(";")
        out = [f"class {name}:"]
        params = ", ".join(f"{_id(f)}={d}" for f, ty, d in [(f, ty, init or self.default(ty)) for f, ty, init in fields])
        if ctors:
            if len(ctors) > 1:
                ctors.sort(key=lambda c: -len(c[1]))
            out += ctors[0][0]
        else:
            out.append(f"    fn __init__(self{', ' + params if params else ''}):")
            for f, ty, init in fields:
                out.append(f"        self.{_id(f)} = {_id(f)}")
            if not fields:
                out.append("        pass")
        for m in methods:
            out += m[0]
        out.append("")
        return out

    def default(self, ty):
        return {"int": "0", "float": "0.0", "bool": "false", "str": '""', "char": '"\\0"', "vec": "[]",
                "map": "{}", "pair": "[none, none]"}.get(ty.kind, f"{ty.name}()" if ty.kind == "struct" else "none")

    def _init_after_decl(self, ty):
        if self.accept("="):
            return self.expr_text()
        if self.at("{"):
            return self.braced(ty)
        return None

    def top_decl(self):
        ty = self.parse_type()
        nm = self.next()
        if self.at("("):
            lines, _params = self.function_rest(nm.v, ty)
            return lines
        out = []
        self.p -= 1
        out += self.var_decl(ty, "")
        return out

    # ---------------------------------------------------------------- functions
    def function_rest(self, name, ret, member_of=None, ctor=False):
        self.expect("(")
        params = []
        while not self.accept(")"):
            if self.at("void") and self.at(")", 1):
                self.next()
                continue
            ty = self.parse_type()
            pn = self.next().v
            dflt = None
            if self.accept("="):
                dflt = self.expr_text()
            params.append((pn, ty, dflt))
            self.accept(",")
        while self.peek().v in ("const", "override", "noexcept", "final"):
            self.next()
        inits = []
        if ctor and self.accept(":"):
            while True:
                f = self.next().v
                if self.accept("("):
                    v = self.expr_text() if not self.at(")") else None
                    self.expect(")")
                else:
                    self.expect("{")
                    v = self.expr_text() if not self.at("}") else None
                    self.expect("}")
                inits.append((f, v))
                if not self.accept(","):
                    break
        if self.accept(";"):
            return [], params                             # a declaration: the definition comes later
        scope = {p: ty for p, ty, _d in params}
        self.ctx = {"member_of": member_of, "ret": ret, "refs": [p for p, ty, _ in params if ty.ref and
                                                                  ty.kind in ("int", "float", "bool", "str", "char")]}
        if member_of:
            for f, fty in self.structs[member_of]["fields"]:
                scope.setdefault(f, fty)
        body = self.block(scope, 2 if member_of else 1)
        refs = [r for r in self.ctx["refs"] if self._assigns(body, r)]
        pad = "    " * (1 if member_of else 0)
        ps = []
        ann = {"int": ": Int", "float": ": Float", "bool": ": Bool", "str": ": Str"}   # (typed: native code)
        for pn, ty, d in params:
            a = ann.get(ty.kind, "")
            ps.append(_id(pn) + a + (f"={d}" if d else "") if pn not in refs else _id(pn) + "__in" + a + (f"={d}" if d else ""))
        if ctor:
            head = f"{pad}fn __init__(self{', ' if ps else ''}{', '.join(ps)}):"
            pre = []
            fields = self.structs[member_of]["fields"]
            given = {f: v for f, v in inits}
            for f, fty in fields:
                pre.append(f"{pad}    self.{_id(f)} = {self._xlate(given[f], scope) if given.get(f) else self.default(fty)}")
            body = pre + body
        else:
            rt = {"int": " -> Int", "float": " -> Float", "bool": " -> Bool", "str": " -> Str"}.get(ret.kind, "") \
                if not refs and name != "main" else ""
            head = f"{pad}fn {_id(name)}({'self, ' if member_of else ''}{', '.join(ps)}){rt}:"
        pre = [f"{pad}    var {_id(r)} = {_id(r)}__in" for r in refs]
        lines = [head] + pre + (body or [f"{pad}    pass"])
        if not member_of and not ctor and name != "main" and self._numeric(params, ret, refs, body):
            lines.insert(0, f"{pad}@native")                 # numbers and tensors only: machine code
        if refs:                                         # (the references it changes go back to the caller)
            lines.append(f"{pad}    " + self._ret_refs(None, refs))
            if ret.kind != "void":
                raise CxxError(f"{name}: a function that returns a value and changes its reference arguments is "
                               f"not converted", self.peek().line)
        self.funcs.setdefault(name, []).append({"params": params, "ret": ret, "refs": refs,
                                                "member_of": member_of})
        lines.append("")
        self.ctx = None
        return lines, params

    def _numeric(self, params, ret, refs, body):
        """a function of numbers, flags and number vectors with a loop in it, and no text, output, maps or
        objects: it is marked @native (the native compiler gives every variable a machine type)"""
        num = ("int", "float", "bool")
        if refs or ret.kind not in num + ("void",):
            return False
        for _p, ty, _d in params:
            if ty.kind in num:
                continue
            if ty.kind == "vec" and ty.of and ty.of[0].kind in num:
                continue
            return False
        text = "\n".join(body)
        if not re.search(r"^\s*(for|while) ", text, re.M):
            return False
        if re.search(r"[\"']|write_out|print\(|fmtnum|\{|\.append\(|\.pop\(|\.get\(|\bstr\(|\bsorted\(|\.sort\(", text):
            return False
        for st in self.structs:
            if re.search(rf"\b{re.escape(st)}\(", text):
                return False
        return True

    def _ret_refs(self, val, refs):
        vals = [_id(r) for r in refs]
        return "return " + (vals[0] if len(vals) == 1 else "[" + ", ".join(vals) + "]")

    def _assigns(self, body, name):
        pat = re.compile(rf"^\s*{re.escape(_id(name))}\s*(\[[^\]]*\])?\s*(=|\+=|-=|\*=|/=)(?!=)")
        return any(pat.match(ln) for ln in body)

    # ---------------------------------------------------------------- statements
    def block(self, scope, ind):
        self.expect("{")
        out = []
        local = dict(scope)
        while not self.accept("}"):
            out += self.statement(local, ind)
        return out

    def body_of(self, scope, ind):
        if self.at("{"):
            b = self.block(scope, ind)
        else:
            b = self.statement(dict(scope), ind)
        return b or ["    " * ind + "pass"]

    def statement(self, scope, ind):
        pad = "    " * ind
        t = self.peek()
        v = t.v
        if v == ";":
            self.next()
            return []
        if v == "{":
            return self.block(scope, ind)
        if v == "return":
            self.next()
            if self.accept(";"):
                refs = self.ctx["refs"] if self.ctx else []
                return [pad + (self._ret_refs(None, refs) if refs else "return none")]
            e = self.expr(scope)
            self.expect(";")
            return [f"{pad}return {e}"]
        if v == "if":
            self.next()
            self.expect("(")
            c = self.expr(scope)
            self.expect(")")
            out = [f"{pad}if {c}:"] + self.body_of(scope, ind + 1)
            while self.at("else"):
                self.next()
                if self.at("if"):
                    self.next()
                    self.expect("(")
                    c = self.expr(scope)
                    self.expect(")")
                    out += [f"{pad}elif {c}:"] + self.body_of(scope, ind + 1)
                else:
                    out += [f"{pad}else:"] + self.body_of(scope, ind + 1)
                    break
            return out
        if v == "while":
            self.next()
            self.expect("(")
            c = self.expr(scope)
            self.expect(")")
            return [f"{pad}while {c}:"] + self.body_of(scope, ind + 1)
        if v == "do":
            self.next()
            body = self.body_of(scope, ind + 1)
            self.expect("while")
            self.expect("(")
            c = self.expr(scope)
            self.expect(")")
            self.expect(";")
            return [f"{pad}while true:"] + body + [f"{pad}    if not ({c}):", f"{pad}        break"]
        if v == "for":
            return self.for_stmt(scope, ind)
        if v == "break":
            self.next()
            self.expect(";")
            return [f"{pad}break"]
        if v == "continue":
            self.next()
            self.expect(";")
            return [f"{pad}continue"]
        if v == "switch":
            return self.switch(scope, ind)
        if v in ("goto", "throw", "try", "new", "delete"):
            raise CxxError(f"{v} is not converted", t.line)
        if self.is_type_start() and not (self.peek(1).v in ("::",) and self.peek(2).v in ("cout", "cerr", "cin", "endl", "sort", "swap", "max", "min", "reverse", "abs", "sqrt", "pow", "to_string", "accumulate", "stoi", "stod", "getline", "printf")):
            ty = self.parse_type()
            return self.var_decl(ty, pad, scope)
        out = self.expr_statement(scope, pad)
        self.expect(";")
        return out

    def var_decl(self, ty, pad, scope=None):
        scope = scope if scope is not None else {}
        out = []
        while True:
            nm = self.next().v
            if self.at("["):                              # int a[10];  a C array: a list
                self.next()
                n = self.expr(scope)
                self.expect("]")
                el = ty
                ty2 = Type("vec", [el])
                init = f"[{self.default(el)}] * ({n})"
                if self.accept("="):
                    init = self.braced(ty2)
                scope[nm] = ty2
                out.append(f"{pad}var {_id(nm)} = {init}")
            else:
                init = None
                if self.accept("="):
                    init = self.braced(ty) if self.at("{") else self.expr(scope)
                elif self.at("{"):
                    init = self.braced(ty)
                elif self.at("("):
                    self.next()
                    args = []
                    while not self.accept(")"):
                        args.append(self.expr(scope))
                        self.accept(",")
                    init = self.construct(ty, args)
                kind = ty
                if ty.kind == "auto":
                    kind = self.last_type or Type("auto")
                if ty.kind == "float" and init is not None:
                    init = self._as_float(init)
                if ty.kind == "vec" and init is not None and init.startswith("[") and self._fixed_size(nm):
                    init = self._tensor(ty, init)
                scope[nm] = kind
                out.append(f"{pad}{'let' if ty.const else 'var'} {_id(nm)} = {init if init is not None else self.default(ty)}")
            if not self.accept(","):
                break
        self.expect(";")
        return out

    def _as_float(self, v):
        """an expression made a Float, as C++ converts it on assignment to a double"""
        if re.match(r"^-?\d+$", v):
            return v + ".0"
        if re.match(r"^-?(\d+\.\d*|\d*\.\d+)([eE][+-]?\d+)?$", v) or re.match(r"^-?\d+[eE][+-]?\d+$", v):
            return v
        if self.last_type is not None and self.last_type.kind == "float":
            return v
        return f"float({v})"

    def _fixed_size(self, nm):
        """a vector that is only indexed and sized after it is made (no push_back, resize, reassignment or
        passing it on): it becomes a tensor, one block of machine numbers the native compiler works on directly"""
        depth, k = 0, self.p
        toks = self.t
        while k < len(toks) and toks[k].k != "eof":
            v = toks[k].v
            if v == "{":
                depth += 1
            elif v == "}":
                depth -= 1
                if depth < 0:
                    return True
            elif v == nm and toks[k].k == "id":
                nx = toks[k + 1].v
                if nx == "[":
                    pass
                elif nx == "." and toks[k + 2].v in ("size", "empty") and toks[k + 3].v == "(":
                    pass
                else:
                    return False
            k += 1
        return True

    def _tensor(self, ty, init):
        el = ty.of[0].kind if ty.of else None
        dt = {"int": "int", "char": None, "float": "", "bool": "bool"}.get(el)
        if dt is None:
            return init
        m = re.match(r"^\[(.*)\] \* \((.*)\)$", init)
        if not m:
            return init
        fill, n = m.group(1), m.group(2)
        d = f", dtype={dt}" if dt else ""
        if fill in ("0", "0.0", "false"):
            return f"zeros({n}{d})"
        if fill == "true":
            return f"ones({n}{d})"
        if dt == "":
            return f"zeros({n}) + {self._as_float(fill)}"
        return init

    def construct(self, ty, args):
        if ty.kind == "vec":
            if not args:
                return "[]"
            fill = args[1] if len(args) > 1 else self.default(ty.of[0])
            if ty.of[0].kind in ("vec", "map", "struct"):
                return f"[{fill} for __i in range({args[0]})]"
            return f"[{fill}] * ({args[0]})"
        if ty.kind == "struct":
            return f"{ty.name}({', '.join(args)})"
        if ty.kind == "str" and len(args) == 2:
            return f"({args[1]}) * ({args[0]})"
        return args[0] if args else self.default(ty)

    def braced(self, ty):
        self.expect("{")
        items = []
        el = ty.of[0] if ty.kind == "vec" and ty.of else Type("auto")
        while not self.accept("}"):
            if self.at("{"):
                items.append(self.braced(el))
            else:
                items.append(self.expr({}))
            self.accept(",")
        if ty.kind == "struct":
            return f"{ty.name}({', '.join(items)})"
        if ty.kind == "map":
            return "{" + ", ".join(f"{i[1:-1].split(', ', 1)[0]}: {i[1:-1].split(', ', 1)[1]}" for i in items) + "}"
        if ty.kind in ("int", "float", "bool", "str", "char", "auto") and len(items) == 1:
            return items[0]
        return "[" + ", ".join(items) + "]"

    def for_stmt(self, scope, ind):
        pad = "    " * ind
        self.next()
        self.expect("(")
        local = dict(scope)
        # range-for: for (T x : v)
        save = self.p
        if self.is_type_start():
            ty = self.parse_type()
            nm = self.next().v
            if self.accept(":"):
                seq = self.expr(local)
                self.expect(")")
                local[nm] = self.elem_type
                body = self.body_of(local, ind + 1)
                if ty.ref and not ty.const and any(re.match(rf"^\s*{re.escape(_id(nm))}\s*(=|\+=|-=|\*=|/=)(?!=)", b)
                                                   for b in body):
                    raise CxxError("a range-for that changes its elements through a reference is not converted "
                                   "(use an index)", self.peek().line)
                return [f"{pad}for {_id(nm)} in {seq}:"] + body
            self.p = save
        init = []
        var = None
        start = None
        if self.is_type_start():
            ty = self.parse_type()
            nm = self.next().v
            self.expect("=")
            start = self.expr(local)
            local[nm] = ty
            var = nm
            self.expect(";")
            init_line = f"{pad}var {_id(nm)} = {start}"
        elif self.accept(";"):
            init_line = None
        else:
            init = self.expr_statement(local, pad)
            self.expect(";")
            init_line = None
        if var and re.match(r"^\d+$", start or "") and self._counts_up(var):
            self.nonneg.add(_id(var))                    # (0, 1, 2, ...: % and / by a positive constant are plain)
        cond = None if self.at(";") else self.expr(local)
        cond_raw = self._last_cmp
        self.expect(";")
        step_save = self.p
        depth = 0
        while not (self.at(")") and depth == 0):
            if self.at("("):
                depth += 1
            if self.at(")"):
                depth -= 1
            self.next()
        step_tokens = self.t[step_save:self.p]
        self.expect(")")
        body = self.body_of(local, ind + 1)
        if var:
            self.nonneg.discard(_id(var))
        st = "".join(t.v for t in step_tokens)
        if var and cond_raw and cond_raw[0] == _id(var) and st in (f"{var}++", f"++{var}", f"{var}+=1") and \
                not any(re.match(rf"^\s*{re.escape(_id(var))}\s*(=|\+=|-=)(?!=)", b) for b in body) and \
                not any(re.search(r"^\s*continue\b", b) for b in body if False):
            op, hi = cond_raw[1], cond_raw[2]
            if op in ("<", "<="):
                end = hi if op == "<" else f"{hi} + 1"
                return [f"{pad}for {_id(var)} in range({start}, {end}):"] + body
        if var and cond_raw and cond_raw[0] == _id(var) and st in (f"{var}--", f"--{var}", f"{var}-=1") and \
                not any(re.match(rf"^\s*{re.escape(_id(var))}\s*(=|\+=|-=)(?!=)", b) for b in body):
            op, lo = cond_raw[1], cond_raw[2]
            if op in (">", ">="):
                end = lo if op == ">=" else f"{lo} + 1"
                return [f"{pad}for {_id(var)} in range({start}, ({end}) - 1, -1):"] + body
        # the general for: a while loop, the step after the body (and before each continue)
        self.t[step_save:step_save] = []
        step_lines = self._step_lines(step_tokens, local, pad + "    ")
        body2 = []
        for b in body:
            m = re.match(r"^(\s*)continue$", b)
            if m:
                body2 += [m.group(1) + s.strip() for s in step_lines] + [b]
            else:
                body2.append(b)
        out = ([init_line] if init_line else []) + init + [f"{pad}while {cond if cond else 'true'}:"] + body2 + step_lines
        return out

    def _counts_up(self, var):
        """for (T v = 0; ...; v++) with v not assigned in the body: v never goes below its start"""
        j, depth = self.p, 0
        while j < len(self.t) and not (self.t[j].v == ")" and depth == 0):
            depth += self.t[j].v == "("
            depth -= self.t[j].v == ")" and depth > 0
            j += 1
        step = "".join(t.v for t in self.t[self.p:j])
        tail = step.split(";")[-1] if ";" in step else ""
        if tail not in (f"{var}++", f"++{var}", f"{var}+=1"):
            return False
        k, depth, start = j + 1, 0, j + 1
        if k < len(self.t) and self.t[k].v == "{":
            depth = 0
            while k < len(self.t):
                depth += self.t[k].v == "{"
                depth -= self.t[k].v == "}"
                if self.t[k].v == var and k + 1 < len(self.t) and self.t[k + 1].v in ("=", "+=", "-=", "*=", "/=", "--", "++"):
                    return False
                if depth == 0:
                    break
                k += 1
        else:
            while k < len(self.t) and self.t[k].v != ";":
                if self.t[k].v == var and self.t[k + 1].v in ("=", "+=", "-=", "*=", "/=", "--", "++"):
                    return False
                k += 1
        return True

    def _step_lines(self, toks, scope, pad):
        if not toks:
            return []
        save_t, save_p = self.t, self.p
        self.t, self.p = toks + [Tok("op", ";", toks[-1].line), Tok("eof", "", toks[-1].line)], 0
        out = []
        while True:
            out += self.expr_statement(scope, pad, comma=False)
            if not self.accept(","):
                break
        self.t, self.p = save_t, save_p
        return out

    def switch(self, scope, ind):
        pad = "    " * ind
        self.next()
        self.expect("(")
        x = self.expr(scope)
        self.expect(")")
        self.expect("{")
        tmp = f"__sw{self.p}"
        out = [f"{pad}let {tmp} = {x}"]
        first = True
        pending = []
        cur = None
        while not self.accept("}"):
            if self.at("case") or self.at("default"):
                labels = []
                is_default = False
                while self.at("case") or self.at("default"):
                    if self.accept("default"):
                        is_default = True
                    else:
                        self.next()
                        labels.append(self.expr(scope))
                    self.expect(":")
                body = []
                while not (self.at("case") or self.at("default") or self.at("}")):
                    body += self.statement(dict(scope), ind + 1)
                ends = body and body[-1].strip() in ("break",) or (body and body[-1].strip().startswith(("return", "exit")))
                if body and body[-1].strip() == "break":
                    body = body[:-1]
                if not ends and (self.at("case") or self.at("default")):
                    raise CxxError("a case that falls through into the next one is not converted", self.peek().line)
                cond = "true" if is_default else " or ".join(f"{tmp} == {l}" for l in labels)
                if is_default and labels:
                    cond = "true"
                kw = "if" if first else ("else" if is_default else "elif")
                out.append(f"{pad}{kw}{'' if kw == 'else' else ' ' + cond}:")
                out += body or [f"{pad}    pass"]
                first = False
            else:
                raise CxxError("a statement before the first case", self.peek().line)
        return out

    def expr_statement(self, scope, pad, comma=True):
        t = self.peek()
        # std::cout << ... ;
        if (t.v == "std" and self.peek(2).v in ("cout", "cerr")) or t.v in ("cout", "cerr"):
            return self.cout(scope, pad)
        if (t.v == "std" and self.peek(2).v == "cin") or t.v == "cin":
            return self.cin(scope, pad)
        # ++x / x++ / x op= e / x = e / a call
        if t.v in ("++", "--"):
            self.next()
            target = self.postfix(scope)
            return [f"{pad}{target} {'+' if t.v == '++' else '-'}= 1"]
        save = self.p
        target = self.postfix(scope)
        target_t = self.last_type
        tt = self.peek()
        if tt.v in ("++", "--") and not re.match(r"^(.*)\.get\(", target):
            self.next()
            return [f"{pad}{target} {'+' if tt.v == '++' else '-'}= 1"]
        mg = re.match(r"^(.*)\.get\((.*), ([^,]*)\)$", target)
        if mg and tt.v in ("=", "+=", "-=", "*="):            # a map entry set (made when missing)
            self.next()
            val = self.expr(scope)
            if tt.v == "=":
                return [f"{pad}{mg.group(1)}[{mg.group(2)}] = {val}"]
            return [f"{pad}{mg.group(1)}[{mg.group(2)}] = {target} {tt.v[0]} {val}"]
        if mg and tt.v in ("++", "--"):
            self.next()
            return [f"{pad}{mg.group(1)}[{mg.group(2)}] = {target} {'+' if tt.v == '++' else '-'} 1"]
        if tt.v in ("=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="):
            self.next()
            val = self.braced(self.last_type or Type("auto")) if self.at("{") else self.expr(scope)
            if tt.v == "/=" and self._int_like(target, scope) and self._last_int:
                self.need("cdiv")
                return [f"{pad}{target} = cdiv({target}, {val})"]
            if tt.v == "/=":
                self.need("xdiv")
                return [f"{pad}{target} = xdiv({target}, {val})"]
            if tt.v == "%=":
                self.need("cmod")
                return [f"{pad}{target} = cmod({target}, {val})"]
            op = {"&=": "band", "|=": "bor", "^=": "bxor", "<<=": "shl", ">>=": "shr"}.get(tt.v)
            if op:
                return [f"{pad}{target} = {op}({target}, {val})"]
            if tt.v == "=" and self._is_ref_call_target(target):
                return [f"{pad}{target} = {val}"]
            if tt.v == "=" and target_t is not None and target_t.kind == "float":
                val = self._as_float(val)
            return [f"{pad}{target} {tt.v} {val}"]
        if target.startswith("__REFCALL__"):
            return [pad + target[len("__REFCALL__"):]]
        if tt.v in (";", ","):
            return [f"{pad}{target}"]
        self.p = save
        e = self.expr(scope)
        return [f"{pad}{e}"]

    def _is_ref_call_target(self, t):
        return False

    def _int_like(self, target, scope):
        ty = scope.get(target)
        return ty is not None and ty.kind in ("int", "char")

    def cout(self, scope, pad):
        if self.accept("std"):
            self.expect("::")
        stream = self.next().v
        parts, end = [], ""
        while self.accept("<<"):
            if (self.at("std") and self.peek(2).v == "endl") or self.at("endl"):
                if self.accept("std"):
                    self.expect("::")
                self.next()
                parts.append(("nl", None))
                continue
            if (self.at("std") and self.peek(2).v in ("setprecision", "setw", "fixed", "boolalpha")) or \
                    self.peek().v in ("setprecision", "setw", "fixed", "boolalpha"):
                if self.accept("std"):
                    self.expect("::")
                self.next()
                if self.accept("("):
                    self.expr(scope)
                    self.expect(")")
                if "stream manipulators" not in " ".join(self.notes):
                    self.notes.append("stream manipulators (setprecision, setw, fixed) are not followed")
                continue
            e = self.shift_operand(scope)
            parts.append(("x", e, self.last_type))
        self.expect(";") if False else None
        # put the pieces together: text pieces as they are, numbers as cout writes them
        segs, lines = [], []
        for p in parts:
            if p[0] == "nl":
                segs.append('"\\n"')
            else:
                ty = p[2]
                if ty is not None and ty.kind in ("str", "char"):
                    segs.append(p[1])
                elif ty is not None and ty.kind == "int":
                    segs.append(f"str({p[1]})")
                else:
                    self.need("fmtnum")
                    segs.append(f"fmtnum({p[1]})")
        txt = " + ".join(segs) if segs else '""'
        fn_ = "write_out" if stream == "cout" else "write_err"
        return [f"{pad}{fn_}({txt})"]

    def cin(self, scope, pad):
        if self.accept("std"):
            self.expect("::")
        self.next()
        out = []
        while self.accept(">>"):
            target = self.postfix(scope)
            ty = scope.get(target)
            conv = {"int": "int", "float": "float", "bool": "bool"}.get(ty.kind if ty else "", "str")
            out.append(f"{pad}{target} = {conv}(__word())")
        if out and "__word" not in self.helpers:
            self.helpers.add("__word")
            HELPERS["__word"] = ("# the next word of the input (as cin >> reads)\nvar __words = []\nfn __word():\n"
                                 "    global __words\n    while len(__words) == 0:\n        __words = input().split()\n"
                                 "    let w = __words[0]\n    __words = __words[1:]\n    return w\n")
        return out

    # ---------------------------------------------------------------- expressions
    last_type = None
    elem_type = None
    _last_cmp = None
    _last_int = False

    def expr_text(self):
        return self.expr({})

    def expr(self, scope):
        self._sc = scope
        self._last_cmp = None
        return self.ternary()

    def ternary(self):
        c = self.lor()
        if self.accept("?"):
            a = self.ternary()
            self.expect(":")
            b = self.ternary()
            return f"({a} if {c} else {b})"
        return c

    def lor(self):
        e = self.land()
        while self.accept("||"):
            e = f"({e} or {self.land()})"
            self.last_type = Type("bool")
        return e

    def land(self):
        e = self.bor()
        while self.accept("&&"):
            e = f"({e} and {self.bor()})"
            self.last_type = Type("bool")
        return e

    def bor(self):
        e = self.bxor()
        while self.at("|") and not self.at("||"):
            self.next()
            e = f"bor({e}, {self.bxor()})"
        return e

    def bxor(self):
        e = self.band_()
        while self.accept("^"):
            e = f"bxor({e}, {self.band_()})"
        return e

    def band_(self):
        e = self.eq()
        while self.at("&") and not self.at("&&"):
            self.next()
            e = f"band({e}, {self.eq()})"
        return e

    def eq(self):
        e = self.rel()
        while self.peek().v in ("==", "!="):
            op = self.next().v
            r = self.rel()
            m = re.match(r"^cmod\((\w+|\([^()]*\)), (\w+|\([^()]*\))\)$", e)
            if m and r == "0":                       # x % n == 0: the sign rule does not matter
                e = f"(({m.group(1)} % {m.group(2)}) {op} 0)"
            else:
                e = f"({e} {op} {r})"
            self.last_type = Type("bool")
        return e

    def rel(self):
        e = self.shift()
        while self.peek().v in ("<", ">", "<=", ">="):
            op = self.next().v
            r = self.shift()
            self._last_cmp = (e, op, r)
            e = f"({e} {op} {r})"
            self.last_type = Type("bool")
        return e

    def shift(self):
        e = self.add()
        while self.peek().v in ("<<", ">>") and not self._in_stream():
            op = self.next().v
            e = f"{'shl' if op == '<<' else 'shr'}({e}, {self.add()})"
        return e

    def _in_stream(self):
        return False

    def shift_operand(self, scope):
        self._sc = scope
        return self.add()

    def add(self):
        e = self.mul()
        while self.peek().v in ("+", "-"):
            lt = self.last_type
            op = self.next().v
            r = self.mul()
            rt = self.last_type
            if lt and rt and lt.kind == "char" and rt.kind == "int":
                e = f"chr(ord({e}) {op} {r})"
                self.last_type = Type("char")
                continue
            e = f"({e} {op} {r})"
            self.last_type = _join(lt, rt)
        return e

    def mul(self):
        e = self.unary()
        while self.peek().v in ("*", "/", "%"):
            lt = self.last_type
            op = self.next().v
            r = self.unary()
            rt = self.last_type
            ints = lt is not None and rt is not None and lt.kind in ("int", "char") and rt.kind in ("int", "char")
            floats = (lt is not None and lt.kind == "float") or (rt is not None and rt.kind == "float")
            if op == "*":
                e = f"({e} * {r})"
            elif op in ("/", "%") and ints and e in self.nonneg and re.match(r"^[1-9]\d*$", r):
                e = f"({e} {'//' if op == '/' else '%'} {r})"     # (a counter that never goes below 0)
            elif op == "/":
                if ints and re.match(r"^\w+$", e) and re.match(r"^[1-9]\d*$", r):
                    e = f"({e} // {r} if {e} >= 0 else -(-{e} // {r}))"    # toward zero, with no call
                elif ints:
                    self.need("cdiv")
                    e = f"cdiv({e}, {r})"
                elif floats:
                    e = f"({e} / {r})"
                else:
                    self.need("xdiv")
                    e = f"xdiv({e}, {r})"
            else:
                self.need("cmod")
                e = f"cmod({e}, {r})" if not floats else f"fmod_({e}, {r})"
            self.last_type = _join(lt, rt)
            self._last_int = ints
        return e

    def unary(self):
        t = self.peek()
        if t.v == "-":
            self.next()
            e = self.unary()
            return f"(-{e})"
        if t.v == "+":
            self.next()
            return self.unary()
        if t.v == "!":
            self.next()
            e = self.unary()
            self.last_type = Type("bool")
            return f"(not {e})"
        if t.v == "~":
            self.next()
            return f"bnot({self.unary()})"
        if t.v in ("++", "--"):
            raise CxxError("++ / -- inside an expression is not converted (a statement of its own is)", t.line)
        if t.v == "(" and self._cast_ahead():
            self.next()
            ty = self.parse_type()
            self.expect(")")
            e = self.unary()
            return self.cast(ty, e)
        if t.v == "sizeof":
            raise CxxError("sizeof is not converted", t.line)
        if t.v == "&":
            raise CxxError("& (an address) is not converted", t.line)
        if t.v == "*":
            raise CxxError("* (through a pointer) is not converted", t.line)
        return self.postfix(self._sc)

    def _cast_ahead(self):
        save = self.p
        self.p += 1
        ok = self.is_type_start()
        if ok:
            try:
                self.parse_type()
                ok = self.at(")")
            except CxxError:
                ok = False
        self.p = save
        return ok

    def cast(self, ty, e):
        self.last_type = ty
        if ty.kind == "int":
            return f"int({e})"
        if ty.kind == "float":
            return f"float({e})"
        if ty.kind == "bool":
            return f"bool({e})"
        if ty.kind == "char":
            return f"chr({e})"
        return e

    def postfix(self, scope):
        self._sc = scope
        e = self.primary()
        while True:
            t = self.peek()
            if t.v == "[":
                self.next()
                cont = self.last_type
                i = self.expr(self._sc)
                self._sc = scope
                self.expect("]")
                if cont is not None and cont.kind == "map":     # (m[k] reads a missing key as its default)
                    d = self.default(cont.of[1]) if len(cont.of) > 1 else "none"
                    e = f"{e}.get({i}, {d})"
                else:
                    e = f"{e}[{i}]"
                self.last_type = cont.of[-1] if cont is not None and cont.kind in ("vec", "map") and cont.of else \
                    Type("char") if cont is not None and cont.kind == "str" else None
            elif t.v in (".", "->"):
                self.next()
                m = self.next().v
                obj_t = self.last_type
                if self.at("("):
                    self.next()
                    args = []
                    while not self.accept(")"):
                        args.append(self.expr(self._sc))
                        self._sc = scope
                        self.accept(",")
                    e = self.method(e, obj_t, m, args, t.line)
                else:
                    e = self.member(e, obj_t, m)
            elif t.v == "(" and isinstance(e, str) and re.match(r"^[A-Za-z_]\w*$", e):
                self.next()
                args = []
                while not self.accept(")"):
                    args.append(self.expr(self._sc))
                    self._sc = scope
                    self.accept(",")
                e = self.call(e, args, t.line)
            else:
                return e

    def member(self, e, obj_t, m):
        if obj_t is not None and obj_t.kind == "pair":
            self.last_type = obj_t.of[0 if m == "first" else 1] if obj_t.of else None
            return f"{e}[{0 if m == 'first' else 1}]"
        if obj_t is not None and obj_t.kind == "struct":
            for f, fty in self.structs.get(obj_t.name, {}).get("fields", []):
                if f == m:
                    self.last_type = fty
        else:
            self.last_type = None
        return f"{e}.{_id(m)}"

    def method(self, e, ty, m, args, line):
        k = ty.kind if ty is not None else None
        if m in ("size", "length") and not args:
            self.last_type = Type("int")
            return f"len({e})"
        if m == "empty":
            self.last_type = Type("bool")
            return f"(len({e}) == 0)"
        if m == "push_back" or m == "emplace_back":
            return f"__REFCALL__{e}.append({', '.join(args)})" if False else f"{e}.append({args[0]})"
        if m == "pop_back":
            return f"{e}.pop()"
        if m == "back":
            self.last_type = ty.of[0] if ty is not None and ty.of else None
            return f"{e}[len({e}) - 1]"
        if m == "front":
            self.last_type = ty.of[0] if ty is not None and ty.of else None
            return f"{e}[0]"
        if m == "clear":
            return f"{e}.clear()"
        if m == "at":
            self.last_type = ty.of[-1] if ty is not None and ty.of else None
            return f"{e}[{args[0]}]"
        if m == "resize":
            fill = args[1] if len(args) > 1 else self.default(ty.of[0]) if ty is not None and ty.of else "0"
            return f"{e}.extend([{fill}] * max(0, ({args[0]}) - len({e})))"
        if m == "substr":
            self.last_type = Type("str")
            return f"{e}[{args[0]}:]" if len(args) == 1 else f"{e}[{args[0]}:({args[0]}) + ({args[1]})]"
        if m == "count" and k == "map":
            self.last_type = Type("int")
            return f"(1 if {args[0]} in {e} else 0)"
        if m == "erase" and k == "map":
            return f"{e}.pop({args[0]}, none)"
        if m == "find" and k == "str":
            self.last_type = Type("int")
            return f"{e}.find({args[0]})"
        if m in ("begin", "end"):
            return f"__{m}({e})"
        if ty is not None and ty.kind == "struct":
            return f"{e}.{_id(m)}({', '.join(args)})"
        if ty is None:
            return f"{e}.{_id(m)}({', '.join(args)})"
        raise CxxError(f".{m}() on a {k} is not converted", line)

    def call(self, name, args, line):
        # std:: functions arrive as their plain names (primary drops std::)
        if name in self.structs:
            self.last_type = Type("struct", name=name)
            return f"{name}({', '.join(args)})"
        if name in ("max", "min"):
            return f"{name}({', '.join(args)})"
        if name == "swap":
            return f"__SWAP__({args[0]}, {args[1]})"
        if name in ("sort", "reverse") and len(args) == 2 and args[0].startswith("__begin(") and args[1].startswith("__end("):
            v = args[0][len("__begin("):-1]
            return f"{v}.sort()" if name == "sort" else f"{v}.reverse()"
        if name == "accumulate" and len(args) == 3:
            v = args[0][len("__begin("):-1]
            return f"({args[2]} + sum({v}))"
        if name == "to_string":
            self.last_type = Type("str")
            return f"str({args[0]})"
        if name in ("stoi", "stol", "stoll"):
            self.last_type = Type("int")
            return f"int({args[0]})"
        if name in ("stod", "stof"):
            self.last_type = Type("float")
            return f"float({args[0]})"
        if name == "printf":
            return self.printf(args, line)
        if name in _MATH:
            self.last_type = Type("float") if name not in ("abs",) else self.last_type
            f = {"fabs": "abs", "pow": "pow", "fmod": "fmod_"}.get(name, name)
            if f == "fmod_":
                self.need("cmod")
            return f"{f}({', '.join(args)})"
        if name == "exit":
            return f"exit({args[0] if args else 0})"
        fs = self.funcs.get(name) or []
        if fs:
            f = fs[0]
            self.last_type = f["ret"]
            refs = f["refs"]
            if refs:
                targets = [args[[p for p, _t, _d in f["params"]].index(r)] for r in refs]
                call = f"{_id(name)}({', '.join(args)})"
                if len(targets) == 1:
                    return f"__REFCALL__{targets[0]} = {call}"
                return f"__REFCALL__[{', '.join(targets)}] = {call}"
        else:
            self.last_type = None
        return f"{_id(name)}({', '.join(args)})"

    def printf(self, args, line):
        fmt = args[0]
        if not (fmt.startswith('"') and fmt.endswith('"')):
            raise CxxError("printf with a format that is not a literal is not converted", line)
        body = fmt[1:-1]
        out, k, i = "", 1, 0
        while i < len(body):
            c = body[i]
            if c == "%" and i + 1 < len(body):
                m = re.match(r"%([-+ 0#]*\d*(?:\.\d+)?)(l{0,2}|z|h)?([diuxXfFeEgGsc%])", body[i:])
                if not m:
                    raise CxxError(f"printf format {body[i:i + 6]!r} is not converted", line)
                spec, conv = m.group(1), m.group(3)
                if conv == "%":
                    out += "%"
                else:
                    a = args[k]
                    k += 1
                    py = {"d": "d", "i": "d", "u": "d", "x": "x", "X": "X", "f": "f", "F": "f", "e": "e", "E": "E",
                          "g": "g", "G": "G", "s": "", "c": ""}[conv]
                    if conv in "fFeEgG" and "." not in spec:
                        spec += ".6"
                    out += "{" + a + (":" + spec + py if spec or py else "") + "}"
                i += m.end()
            elif c == "{" or c == "}":
                out += c * 2
                i += 1
            else:
                out += c
                i += 1
        return f"write_out(f\"{out}\")"

    def primary(self):
        t = self.next()
        if t.k == "num":
            v = t.v
            if v.lower().startswith("0x"):
                self.last_type = Type("int")
                return str(int(re.sub(r"[uUlL]+$", "", v), 16))
            v2 = re.sub(r"[fFlLuU]+$", "", v)
            self.last_type = Type("float") if any(c in v2 for c in ".eE") else Type("int")
            if v2.endswith("."):
                v2 += "0"
            if v2.startswith("."):
                v2 = "0" + v2
            return v2
        if t.k == "str":
            s = t.v
            while self.peek().k == "str":                    # "a" "b": one string
                s = s[:-1] + self.next().v[1:]
            self.last_type = Type("str")
            return s
        if t.k == "chr":
            self.last_type = Type("char")
            body = t.v[1:-1]
            return '"' + ("\\\"" if body == '"' else body) + '"'
        if t.v == "(":
            e = self.ternary()
            self.expect(")")
            return f"({e})"
        if t.v == "{":
            items = []
            while not self.accept("}"):
                items.append(self.ternary())
                self.accept(",")
            self.last_type = Type("vec")
            return "[" + ", ".join(items) + "]"
        if t.k == "id":
            v = t.v
            if v == "std" and self.at("::"):
                self.next()
                return self.primary()
            if v in ("true", "false"):
                self.last_type = Type("bool")
                return v
            if v in ("nullptr", "NULL"):
                return "none"
            if v == "this":
                if self.accept("->"):
                    m = self.next().v
                    self.last_type = self._field_type(m)
                    return f"self.{_id(m)}"
                return "self"
            if v in ("static_cast", "int_cast"):
                self.expect("<")
                ty = self.parse_type()
                self._close_angle()
                self.expect("(")
                e = self.ternary()
                self.expect(")")
                return self.cast(ty, e)
            if v in ("string", "vector", "map", "unordered_map", "pair") and (self.at("(") or self.at("<")):
                self.p -= 1
                ty = self.parse_type()
                if not self.at("("):
                    raise CxxError(f"{v} here is not converted", t.line)
                self.next()
                args = []
                while not self.accept(")"):
                    args.append(self.ternary())
                    self.accept(",")
                return self.construct(ty, args)
            sc = getattr(self, "_sc", {}) or {}
            if v in sc:
                self.last_type = sc[v]
                if self.ctx and self.ctx.get("member_of") and v in dict(self.structs[self.ctx["member_of"]]["fields"]) \
                        and not self._is_local(v):
                    return f"self.{_id(v)}"
                return _id(v)
            if self.ctx and self.ctx.get("member_of") and v in self.structs[self.ctx["member_of"]]["methods"] and self.at("("):
                self.last_type = None
                return f"self.{_id(v)}"
            self.last_type = None
            return v if self.at("(") else _id(v)          # (a call: call() names it)
        raise CxxError(f"unexpected {t.v!r}", t.line)

    def _field_type(self, m):
        if self.ctx and self.ctx.get("member_of"):
            return dict(self.structs[self.ctx["member_of"]]["fields"]).get(m)
        return None

    def _is_local(self, v):
        return False

    def _xlate(self, text, scope):
        return text


def _join(a, b):
    if a is None or b is None:
        return a or b
    if "float" in (a.kind, b.kind):
        return Type("float")
    if a.kind == "str" or b.kind == "str":
        return Type("str")
    return a


def _post(lines):
    """the pieces the expression writer leaves for the statement level: swaps, reference calls, iterators"""
    out = []
    for ln in lines:
        m = re.match(r"^(\s*)__SWAP__\((.*)\)$", ln)
        if m:
            a, b = _split2(m.group(2))
            out.append(f"{m.group(1)}let __t = {a}")
            out.append(f"{m.group(1)}{a} = {b}")
            out.append(f"{m.group(1)}{b} = __t")
            continue
        ln = ln.replace("__REFCALL__", "")
        if "__begin(" in ln or "__end(" in ln:
            raise CxxError("iterators (begin() / end()) are not converted except in sort, reverse and accumulate")
        out.append(ln)
    return out


def _split2(s):
    depth = 0
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == "," and depth == 0:
            return s[:i].strip(), s[i + 1:].strip()
    raise CxxError("swap needs two arguments")


def convert_cxx(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    c = Conv(text, os.path.basename(path))
    src = c.run()
    lines = _post(src.splitlines())
    if "__word" in c.helpers:
        lines.insert(1, HELPERS["__word"])
    if "fmod_(" in "\n".join(lines):
        lines.insert(1, "fn fmod_(a, b) = a - b * float(int(a / b))")
    return "\n".join(lines) + "\n"
