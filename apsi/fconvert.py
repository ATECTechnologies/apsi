"""Fortran into Apsi: `apsi convert solver.f90` (free form; `.f` / `.for` / `.f77`: fixed form).

What becomes what:
- program, subroutines, functions (with `result(...)`), modules and `contains`: functions of the file; module
  variables are the program's globals
- integer / real / double precision / real(8) / logical / character / complex: Int, Float, Bool, Str, complex;
  `parameter` constants: `let`; implicit typing (i-n Int, others Float) when there is no `implicit none`
- arrays (any rank, 1-based): tensors indexed from 0 (`a(i, j)` -> `a[i - 1, j - 1]`), sections (`a(2:n)`),
  whole-array arithmetic as it is; integer arrays keep integers
- do / do while / exit / cycle, if / else if / else, single-line if, select case (values, ranges, lists, default)
- integer division and mod as Fortran (toward zero), `**`, `//` (joining text), the comparison and logical
  operators, about forty intrinsics (sqrt, abs, mod, modulo, min, max, sum, size, sign, nint, matmul, ...)
- subroutine arguments a subroutine changes (intent(out) / inout, or assigned in it): given back and assigned at
  the call; arrays are shared, as Fortran passes them
- print * / write(*, *) / read(*, *); formats are not followed (list-directed output instead, with a note)

What it cannot say (goto, common blocks, equivalence, pointers, derived types, entry, alternate returns, I/O
units other than the screen) is refused with the line and the reason; nothing is guessed.
"""
import os
import re


class FortranError(Exception):
    def __init__(self, what, line=None):
        super().__init__(what)
        self.what, self.line = what, line

    def __str__(self):
        return self.what + (f" (line {self.line})" if self.line else "")


HELPERS = {
    "cdiv": "# Fortran's integer division: toward zero\nfn cdiv(a: Int, b: Int) -> Int:\n    let q = a // b\n"
            "    return q + 1 if q < 0 and q * b != a else q\n",
    "fdiv": "# Fortran's /: whole numbers divide toward zero, others exactly\n"
            "fn fdiv(a, b) = quot(a, b) if isinstance(a, int) and isinstance(b, int) else a / b\n",
    "fmod": "# Fortran's mod: the sign of the dividend\n"
            "fn fmod(a, b) = rem(a, b)\n",
    "trunc": "fn trunc(x) = floor(x) if x >= 0 else ceil(x)\n",
    "fsign": "# Fortran's sign(a, b): |a| with the sign of b\nfn fsign(a, b) = abs(a) if b >= 0 else -abs(a)\n",
    "nint": "# Fortran's nint: the nearest whole number, halves away from zero\n"
            "fn nint(x) -> Int = int(floor(x + 0.5)) if x >= 0 else -int(floor(-x + 0.5))\n",
    "fint": "fn fint(x) -> Int = int(trunc(x))\n",
}
_NEEDS = {"fdiv": [], "fmod": [], "fint": ["trunc"]}

_INTR = {"sqrt": "sqrt", "exp": "exp", "log": "log", "log10": "log10", "sin": "sin", "cos": "cos", "tan": "tan",
         "asin": "asin", "acos": "acos", "atan": "atan", "atan2": "atan2", "sinh": "sinh", "cosh": "cosh",
         "tanh": "tanh", "abs": "abs", "iabs": "abs", "dabs": "abs", "dsqrt": "sqrt", "dexp": "exp", "dlog": "log",
         "dsin": "sin", "dcos": "cos", "floor": "floor", "ceiling": "ceil", "real": "float", "dble": "float",
         "float": "float", "sngl": "float", "dot_product": "dot", "transpose": "transpose", "len": "len",
         "trim": "str.rstrip", "adjustl": "str.lstrip", "maxval": "max", "minval": "min", "sum": "sum",
         "product": "prod", "huge": None, "epsilon": None}

_KW_END = re.compile(r"^end\s*(program|subroutine|function|module|do|if|select|where|interface|block)?\b")


def _logical_lines(text, fixed):
    """(line number, statement) with comments gone and continuations joined"""
    out, buf, start = [], "", 0
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.rstrip("\n").expandtabs(6 if fixed else 4)
        if fixed:
            if line[:1] in ("c", "C", "*", "!"):
                continue
            body = line[6:72] if len(line) > 6 else ""
            cont = len(line) > 5 and line[5] not in (" ", "0")
            if cont and out:
                ln, prev = out.pop()
                out.append((ln, prev + " " + _strip_comment(body).strip()))
                continue
            line = (line[:6] if len(line) >= 6 else line) + body
        s = _strip_comment(line).strip()
        if not s:
            if buf:
                continue
            continue
        if buf:
            s = s[1:].lstrip() if s.startswith("&") else s
            buf += " " + s
        else:
            buf, start = s, n
        if buf.endswith("&") and not fixed:
            buf = buf[:-1].rstrip()
            continue
        for part in _split_semicolons(buf):
            if part.strip():
                out.append((start, part.strip()))
        buf = ""
    if buf:
        out.append((start, buf))
    return out


def _strip_comment(s):
    q = None
    for i, c in enumerate(s):
        if q:
            if c == q:
                q = None
        elif c in "'\"":
            q = c
        elif c == "!":
            return s[:i]
    return s


def _split_semicolons(s):
    parts, q, cur = [], None, ""
    for c in s:
        if q:
            cur += c
            if c == q:
                q = None
        elif c in "'\"":
            q = c
            cur += c
        elif c == ";":
            parts.append(cur)
            cur = ""
        else:
            cur += c
    parts.append(cur)
    return parts


_TOK = re.compile(r"""\s*(?:
    (?P<str>'(?:[^']|'')*'|"(?:[^"]|"")*")|
    (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?(?:_\w+)?)|
    (?P<dot>\.(?:eq|ne|lt|le|gt|ge|and|or|not|eqv|neqv|true|false)\.)|
    (?P<name>[A-Za-z_]\w*)|
    (?P<op>\*\*|//|==|/=|<=|>=|=>|::|[-+*/(),:<>=%])
)""", re.X | re.I)


def _tokens(s, line):
    out, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        m = _TOK.match(s, i)
        if not m or m.end() == i:
            raise FortranError(f"cannot read {s[i:i + 20]!r}", line)
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
        i = m.end()
    return out


class Converter:
    def __init__(self, text, fixed, name):
        self.lines = _logical_lines(text, fixed)
        self.name = name
        self.helpers = set()
        self.notes = []
        self.out = []
        self.globals = {}               # module and program variables: name -> (type, rank)
        self._lb_vars = set()
        self.lbs = {}                   # array name -> the lower bound of each dimension (Apsi text; "1" default)
        self.procs = {}                 # name -> info (kind, args, outs, result)

    # ---------------------------------------------------------------- expressions
    def need(self, h):
        self.helpers.add(h)
        for x in _NEEDS.get(h, []):
            self.need(x)

    def expr(self, s, scope, line):
        toks = _tokens(s, line)
        self._t, self._i, self._sc, self._ln = toks, 0, scope, line
        e = self._or()
        if self._i != len(self._t):
            raise FortranError(f"cannot read the expression {s!r}", line)
        return e

    def _peek(self, k=0):
        j = self._i + k
        return self._t[j] if j < len(self._t) else (None, None)

    def _take(self):
        t = self._t[self._i]
        self._i += 1
        return t

    def _isop(self, *ops):
        k, v = self._peek()
        return v is not None and (v.lower() in ops) and k in ("op", "dot")

    def _or(self):
        e = self._and()
        while self._isop(".or.", ".eqv.", ".neqv."):
            op = self._take()[1].lower()
            r = self._and()
            e = f"({e} or {r})" if op == ".or." else f"({e} == {r})" if op == ".eqv." else f"({e} != {r})"
        return e

    def _and(self):
        e = self._not()
        while self._isop(".and."):
            self._take()
            e = f"({e} and {self._not()})"
        return e

    def _not(self):
        if self._isop(".not."):
            self._take()
            return f"(not {self._not()})"
        return self._cmp()

    _CMPS = {".eq.": "==", ".ne.": "!=", ".lt.": "<", ".le.": "<=", ".gt.": ">", ".ge.": ">=", "==": "==",
             "/=": "!=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}

    def _cmp(self):
        e = self._concat()
        k, v = self._peek()
        if v is not None and v.lower() in self._CMPS:
            self._take()
            return f"({e} {self._CMPS[v.lower()]} {self._concat()})"
        return e

    def _concat(self):
        e = self._add()
        while self._isop("//"):
            self._take()
            e = f"({e} + {self._add()})"
        return e

    def _add(self):
        if self._isop("-", "+"):
            op = self._take()[1]
            e = f"({op}{self._mul()})" if op == "-" else self._mul()
        else:
            e = self._mul()
        while self._isop("+", "-"):
            op = self._take()[1]
            e = f"({e} {op} {self._mul()})"
        return e

    def _mul(self):
        e = self._pow()
        while self._isop("*", "/"):
            op = self._take()[1]
            r = self._pow()
            if op == "*":
                e = f"({e} * {r})"
            elif self._is_int(e) and self._is_int(r):
                e = f"quot({e}, {r})"                      # whole numbers: toward zero, one instruction
            elif self._is_real(e) or self._is_real(r):
                e = f"({e} / {r})"
            else:
                self.need("fdiv")
                e = f"fdiv({e}, {r})"
        return e

    def _pow(self):
        b = self._unary_atom()
        if self._isop("**"):
            self._take()
            return f"({b} ** {self._pow_rhs()})"
        return b

    def _pow_rhs(self):
        if self._isop("-", "+"):
            op = self._take()[1]
            return f"({op}{self._pow()})"
        return self._pow()

    def _unary_atom(self):
        if self._isop("-"):
            self._take()
            return f"(-{self._pow()})"
        return self._atom()

    def _atom(self):
        k, v = self._take() if self._i < len(self._t) else (None, None)
        if k is None:
            raise FortranError("an expression ends too early", self._ln)
        if k == "num":
            return _number(v)
        if k == "str":
            q = v[0]
            body = v[1:-1].replace(q + q, q)
            return '"' + body.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if k == "dot":
            lv = v.lower()
            if lv in (".true.", ".false."):
                return "true" if lv == ".true." else "false"
            raise FortranError(f"unexpected {v}", self._ln)
        if v == "(":
            e = self._or()
            if self._isop(","):                           # (re, im): a complex constant
                self._take()
                im = self._or()
                self._expect(")")
                return f"complex({e}, {im})"
            self._expect(")")
            return f"({e})"
        if k == "name":
            name = v.lower()
            e = None
            if self._isop("("):
                self._take()
                args = self._args()
                e = self._call_or_index(name, args)
            else:
                e = _ident(name)
            while self._isop("%"):
                self._take()
                kk, vv = self._take()
                e = f"{e}.{vv.lower()}"
            return e
        raise FortranError(f"unexpected {v!r}", self._ln)

    def _expect(self, v):
        k, got = self._take() if self._i < len(self._t) else (None, None)
        if got != v:
            raise FortranError(f"expected {v!r}", self._ln)

    def _args(self):
        """the arguments in (...): each ('expr', text) | ('slice', lo, hi, step) | ('kw', name, text)"""
        args = []
        if self._isop(")"):
            self._take()
            return args
        while True:
            if self._peek()[0] == "name" and self._peek(1)[1] == "=" and self._peek(2)[1] != "=":
                kname = self._take()[1].lower()
                self._take()
                args.append(("kw", kname, self._or()))
            elif self._isop(":") or self._is_slice_ahead():
                lo = None if self._isop(":") else self._or()
                self._expect(":")
                hi = None if self._isop(",", ")", ":") else self._or()
                st = None
                if self._isop(":"):
                    self._take()
                    st = self._or()
                args.append(("slice", lo, hi, st))
            else:
                args.append(("expr", self._or()))
            if self._isop(","):
                self._take()
                continue
            self._expect(")")
            return args

    def _is_slice_ahead(self):
        depth, j = 0, self._i
        while j < len(self._t):
            v = self._t[j][1]
            if v == "(":
                depth += 1
            elif v == ")":
                if depth == 0:
                    return False
                depth -= 1
            elif v == "," and depth == 0:
                return False
            elif v == ":" and depth == 0:
                return True
            j += 1
        return False

    _INT_FNS = {"quot", "rem", "fint", "nint", "len", "size", "int", "ord", "abs", "min", "max"}

    def _names_of(self, e):
        e = re.sub(r"\d+\.\d*(e[+-]?\d+)?|\.\d+(e[+-]?\d+)?|\d+e[+-]?\d+", " 1.0 ", e)
        return re.findall(r"[A-Za-z_]\w*(?=\s*[\[(]?)", e), e

    def _is_int(self, e):
        """the Apsi text e is surely a whole number: integer variables and literals, + - * quot rem"""
        names, e2 = self._names_of(e)
        if "1.0" in e2 or "/" in e2.replace("//", "") or "**" in e2 or '"' in e2:
            return False
        for nm in names:
            if nm in self._INT_FNS:
                if nm in ("abs", "min", "max"):
                    continue
                continue
            info = (self._sc or {}).get(nm) or self.globals.get(nm) or (self._sc or {}).get(nm.rstrip("_"))
            if not info or info[0] != "integer":
                return False
        return True

    def _is_real(self, e):
        names, e2 = self._names_of(e)
        if re.search(r"\b1\.0\b", e2) or "float(" in e:
            return True
        for nm in names:
            info = (self._sc or {}).get(nm) or self.globals.get(nm)
            if info and info[0] == "real":
                return True
        return False

    def _call_or_index(self, name, args):
        info = self._sc.get(name) or self.globals.get(name)
        if info and info[1] > 0:                             # an array: from its lower bound (1) to from 0
            idx = []
            lbs = self.lbs.get(name) or []
            for k, a in enumerate(args):
                lb = lbs[k] if k < len(lbs) else "1"
                if a[0] == "expr":
                    idx.append(_minus_lb(a[1], lb))
                elif a[0] == "slice":
                    lo = _minus_lb(a[1], lb) if a[1] is not None else ""
                    hi = (a[2] if lb == "1" else _minus_lb(f"({a[2]} + 1)", lb)) if a[2] is not None else ""
                    idx.append(f"{lo}:{hi}" + (f":{a[3]}" if a[3] is not None else ""))
                else:
                    raise FortranError(f"{name}(...) has a keyword in an index", self._ln)
            return f"{_ident(name)}[{', '.join(idx)}]"
        if info and info[0] == "character" and len(args) == 1 and args[0][0] == "slice":
            a = args[0]                                      # s(i:j): a substring
            lo = _minus1(a[1]) if a[1] is not None else ""
            return f"{_ident(name)}[{lo}:{a[2] if a[2] is not None else ''}]"
        plain = [a[1] if a[0] == "expr" else None for a in args]
        if any(p is None for p in plain) and name not in ("size", "sum", "maxval", "minval", "product"):
            kws = [a for a in args if a[0] == "kw"]
            if kws and name in self.procs:
                return f"{_ident(name)}({', '.join(a[1] if a[0] == 'expr' else f'{a[1]}={a[2]}' for a in args)})"
            raise FortranError(f"{name}(...): sections or keywords in a call are not converted", self._ln)
        return self._intrinsic(name, args, plain)

    def _intrinsic(self, name, args, plain):
        kw = {a[1]: a[2] for a in args if a[0] == "kw"}
        pos = [p for p in plain if p is not None]
        if name in self.procs:
            return f"{_ident(name)}({', '.join(pos)})"
        if name == "mod":
            return f"rem({pos[0]}, {pos[1]})"           # Fortran's mod: the sign of the dividend
        if name == "modulo":
            return f"({pos[0]} % {pos[1]})"
        if name in ("min", "max", "amin1", "amax1", "dmin1", "dmax1", "min0", "max0"):
            f = "min" if "min" in name else "max"
            return f"{f}({', '.join(pos)})"
        if name == "sign" or name == "dsign" or name == "isign":
            self.need("fsign")
            return f"fsign({pos[0]}, {pos[1]})"
        if name in ("int", "ifix", "idint", "int8") and self._is_int(pos[0]):
            return pos[0]                                  # (a whole number already)
        if name in ("int", "ifix", "idint"):
            self.need("fint")
            return f"fint({pos[0]})"
        if name in ("nint", "idnint"):
            self.need("nint")
            return f"nint({pos[0]})"
        if name == "size":
            if len(pos) > 1 or "dim" in kw:
                d = pos[1] if len(pos) > 1 else kw["dim"]
                return f"shape({pos[0]})[{_minus1(d)}]"
            return f"len(reshape({pos[0]}, -1))"
        if name in ("sum", "product", "maxval", "minval") and ("dim" in kw or len(pos) > 1):
            d = pos[1] if len(pos) > 1 else kw["dim"]
            f = {"sum": "sum", "product": "prod", "maxval": "max", "minval": "min"}[name]
            return f"{f}({pos[0]}, axis={_minus1(d)})"
        if name == "matmul":
            return f"({pos[0]} @ {pos[1]})"
        if name == "merge":
            return f"({pos[0]} if {pos[2]} else {pos[1]})"
        if name == "huge":
            return "1.7976931348623157e308"
        if name == "epsilon":
            return "2.220446049250313e-16"
        if name == "abs" or name in _INTR:
            f = _INTR.get(name, name)
            if f == "str.rstrip":
                return f"{pos[0]}.rstrip()"
            if f == "str.lstrip":
                return f"{pos[0]}.lstrip()"
            return f"{f}({', '.join(pos)})"
        if name == "cmplx":
            return f"complex({pos[0]}, {pos[1] if len(pos) > 1 else '0.0'})"
        if name in ("char", "achar"):
            return f"chr({pos[0]})"
        if name in ("ichar", "iachar"):
            return f"ord({pos[0]})"
        if name == "allocated":
            return f"({pos[0]} != none and len({pos[0]}) > 0)"
        if name == "present":
            return f"({pos[0]} != none)"
        return f"{_ident(name)}({', '.join(pos)})"                 # a procedure defined later in the file

    # ---------------------------------------------------------------- the file
    def run(self):
        self._scan_procs()
        body = []
        i = 0
        main = []
        while i < len(self.lines):
            ln, s = self.lines[i]
            low = s.lower()
            if re.match(r"^module\s+(?!procedure)\w+", low):
                i = self._module(i, body)
            elif re.match(r"^program\s+\w+", low):
                i = self._program(i, main)
            elif _proc_head(low):
                i = self._procedure(i, body, {})
            else:
                main_lines = []                              # (statements outside any unit: a main program)
                while i < len(self.lines) and not _proc_head(self.lines[i][1].lower()) and \
                        not re.match(r"^(module|program)\s+\w+", self.lines[i][1].lower()):
                    main_lines.append(self.lines[i])
                    i += 1
                if any(not re.match(r"^end\b", x[1].lower()) for x in main_lines):
                    self._body(main_lines, main, {}, 0, top=True)
        head = [f"# Converted from {self.name} by `apsi convert` (Fortran)."]
        if self.notes:
            head += [f"# note: {n}" for n in self.notes]
        helpers = [HELPERS[h] for h in ("trunc", "cdiv", "fdiv", "fmod", "fsign", "nint", "fint") if h in self.helpers]
        return "\n".join(head) + "\n" + ("\n".join(helpers) + "\n" if helpers else "") + "\n".join(body + main) + "\n"

    def _scan_procs(self):
        """every procedure's arguments and what it changes, before any is written (calls come before bodies)"""
        i = 0
        while i < len(self.lines):
            ln, s = self.lines[i]
            h = _proc_head(s.lower())
            if not h:
                i += 1
                continue
            kind, name, args, result = h
            j, depth, decls, assigned = i + 1, 0, {}, set()
            while j < len(self.lines):
                t = self.lines[j][1].lower()
                if _proc_head(t):
                    depth += 1
                elif re.match(r"^end\s*(subroutine|function)?\s*\w*$", t) and not re.match(r"^end\s*(do|if|select|module|program|where|interface|type)\b", t):
                    if depth == 0:
                        break
                    depth -= 1
                if depth == 0:
                    d = _decl(t)
                    if d:
                        for nm, _rank, _init, _dims in d[2]:
                            decls[nm] = d[1]
                    m = re.match(r"^(\w+)\s*(\(.*\))?\s*=(?!=)", t)
                    if m and not t.startswith(("if", "do ")):
                        assigned.add(m.group(1))
                    for m2 in re.finditer(r"\bread\s*\(.*?\)\s*(.*)$", t):
                        for v in m2.group(1).split(","):
                            assigned.add(v.strip().split("(")[0])
                j += 1
            outs = []
            if kind == "subroutine":
                for a in args:
                    intent = decls.get(a, set())
                    if "intent(out)" in intent or "intent(inout)" in intent or \
                            (a in assigned and "intent(in)" not in intent):
                        outs.append(a)
            self.procs[name] = {"kind": kind, "args": args, "outs": outs, "result": result, "assigned": assigned}
            i = j + 1

    def _module(self, i, out):
        ln, s = self.lines[i]
        out.append(f"# module {s.split()[1].lower()}")
        i += 1
        while i < len(self.lines):
            ln, s = self.lines[i]
            low = s.lower()
            if re.match(r"^end\s*module\b", low) or low == "end":
                return i + 1
            if low == "contains" or low.startswith(("implicit", "use ", "private", "public", "save")):
                i += 1
                continue
            if _proc_head(low):
                i = self._procedure(i, out, {})
                continue
            d = _decl(low, s)
            if d:
                self._declare(d, out, self.globals, 0, ln)
                i += 1
                continue
            raise FortranError(f"in a module: {s!r} is not converted", ln)
        return i

    def _program(self, i, out):
        i += 1
        lines = []
        depth = 0
        while i < len(self.lines):
            ln, s = self.lines[i]
            low = s.lower()
            if low == "contains":
                i += 1
                while i < len(self.lines) and not re.match(r"^end\s*program\b|^end$", self.lines[i][1].lower()):
                    if _proc_head(self.lines[i][1].lower()):
                        pre = []
                        i = self._procedure(i, pre, {})
                        out[0:0] = pre
                    else:
                        i += 1
                break
            if re.match(r"^end\s*program\b", low) or (low == "end" and depth == 0):
                break
            lines.append((ln, s))
            i += 1
        self._body(lines, out, self.globals, 0, top=True)
        return i + 1

    def _procedure(self, i, out, outer):
        ln, s = self.lines[i]
        kind, name, args, result = _proc_head(s.lower())
        info = self.procs.get(name) or {"outs": [], "args": args, "result": result}
        j, depth, lines = i + 1, 0, []
        while j < len(self.lines):
            t = self.lines[j][1].lower()
            if _proc_head(t):
                depth += 1
            elif re.match(r"^end\s*(subroutine|function)?\s*\w*$", t) and not re.match(r"^end\s*(do|if|select|module|program|where|interface|type)\b", t):
                if depth == 0:
                    break
                depth -= 1
            lines.append(self.lines[j])
            j += 1
        pt = _proc_type(s.lower()) if kind == "function" else None
        if pt:
            rn = result or name
            declared = any((_decl(x[1].lower()) or (None, None, []))[2] and
                           any(nm == rn for nm, *_r in _decl(x[1].lower())[2]) for x in lines)
            if not declared:
                k = 0
                while k < len(lines) and re.match(r"^(use|implicit)\b", lines[k][1].lower()):
                    k += 1
                lines.insert(k, (ln, f"{pt} :: {rn}"))
        scope = {}
        saved_lbs, saved_lbv = dict(self.lbs), set(self._lb_vars)
        self._lb_vars = set()
        res = (result or name) if kind == "function" else None
        self._cur = {"kind": kind, "name": name, "outs": info["outs"], "result": res}
        inner = []
        changed = set(info.get("assigned", ())) & set(args)        # (Apsi's parameters are constants)
        for a in args:
            if a in changed:
                inner.append(f"    var {_ident(a)} = {_ident(a)}__in")
        self._body(lines, inner, scope, 1, params=set(args))
        ann = {"integer": "Int", "real": "Float", "logical": "Bool"}          # (typed: native machine code)

        def _ann(n):
            t = scope.get(n)
            return f": {ann[t[0]]}" if t and t[1] == 0 and t[0] in ann else ""
        sig = [((_ident(a) + "__in") if a in changed else _ident(a)) + _ann(a) for a in args]
        rt = ""
        if kind == "function":
            t = scope.get(res)
            rt = f" -> {ann[t[0]]}" if t and t[1] == 0 and t[0] in ann else ""
        out.append(f"fn {_ident(name)}({', '.join(sig)}){rt}:")
        writes_globals = sorted(g for g in self.globals if any(
            re.match(rf"^\s*{re.escape(_ident(g))}\s*(\[.*\])?\s*=(?!=)", x) for x in inner))
        if writes_globals:
            out.append("    global " + ", ".join(_ident(g) for g in writes_globals))
        out += inner
        out.append("    " + self._return_value())
        out.append("")
        self._cur = None
        self.lbs, self._lb_vars = saved_lbs, saved_lbv
        return j + 1

    def _return_value(self):
        c = self._cur
        if c["kind"] == "function":
            return f"return {_ident(c['result'])}"
        if c["outs"]:
            vals = ", ".join(_ident(o) for o in c["outs"])
            return f"return {vals}" if len(c["outs"]) == 1 else f"return [{vals}]"
        return "return none"

    # ---------------------------------------------------------------- statements
    def _declare(self, d, out, scope, ind, ln, params=()):
        typ, attrs, names = d
        pad = "    " * ind
        for nm, rank, init, dims in names:
            dims = dims or _dim_attr(attrs)
            r = len(dims) if dims else rank
            scope[nm] = (typ, r)
            if nm in params:
                if dims:
                    self._extent(nm, dims, scope, ln, out, pad, only_bounds=True)
                continue                                 # (an argument: its value comes from the call)
            value = None
            if init is not None:
                value = self.expr(init, scope, ln) if not init.startswith("[") and not init.startswith("(/") \
                    else self._array_ctor(init, scope, ln)
            elif dims and not any(dd in (":", "*") for dd in dims):
                sizes = ", ".join(self._extent(nm, dims, scope, ln, out, pad))
                if typ == "integer":
                    value = f"zeros({sizes}, dtype=int)"
                elif typ == "logical":
                    value = f"zeros({sizes}, dtype=bool)"
                else:
                    value = f"zeros({sizes})"
            elif dims and typ in ("integer", "real", "logical") and len(dims) == 1:
                # (allocatable: allocate() makes it; until then an empty tensor, so the variable has one type)
                value = {"integer": "zeros(0, dtype=int)", "logical": "zeros(0, dtype=bool)"}.get(typ, "zeros(0)")
            elif dims:
                value = "none"                           # (allocatable: allocate() makes it)
            else:
                value = {"integer": "0", "real": "0.0", "logical": "false", "character": '""',
                         "complex": "complex(0.0, 0.0)"}.get(typ, "0.0")
            kw = "let" if "parameter" in attrs else "var"
            out.append(f"{pad}{kw} {_ident(nm)} = {value}")

    def _extent(self, nm, dims, scope, ln, out, pad, only_bounds=False):
        """the size of each dimension (lo:hi has hi - lo + 1 items); the lower bounds are kept for indexing"""
        sizes, lbs = [], []
        for dd in dims:
            dd = dd.strip()
            if ":" in dd:
                lo, hi = (x.strip() for x in dd.split(":", 1))
                lo_e = self.expr(lo, scope, ln) if lo else "1"
                if not re.match(r"^-?\d+$", lo_e):
                    k = len(lbs)
                    lb_name = f"{_ident(nm)}__lb{k}"
                    if not only_bounds:
                        out.append(f"{pad}var {lb_name} = {lo_e}" if lb_name not in self._lb_vars
                                   else f"{pad}{lb_name} = {lo_e}")
                    else:
                        out.append(f"{pad}let {lb_name} = {lo_e}")
                    self._lb_vars.add(lb_name)
                    lo_e = lb_name
                lbs.append(lo_e)
                if hi and hi != "*":
                    hi_e = self.expr(hi, scope, ln)
                    sizes.append(hi_e if lo_e == "1" else f"({hi_e}) - ({lo_e}) + 1" if lo_e != "0" else f"({hi_e}) + 1")
                else:
                    sizes.append(None)
            else:
                lbs.append("1")
                sizes.append(self.expr(dd, scope, ln) if dd not in ("*",) else None)
        if any(lb != "1" for lb in lbs):
            self.lbs[nm] = lbs
        else:
            self.lbs.pop(nm, None)
        return sizes

    def _array_ctor(self, init, scope, ln):
        inner = init[2:-2] if init.startswith("(/") else init[1:-1]
        items = [self.expr(x, scope, ln) for x in _split_top(inner)]
        return f"tensor([{', '.join(items)}])"

    def _body(self, lines, out, scope, ind, params=(), top=False):
        implicit = True
        for ln, s in lines:
            if s.lower().startswith("implicit none"):
                implicit = False
        self._implicit = implicit
        stack = []                                       # the open blocks: ("do"|"if"|"select", label, ...)
        pad = lambda: "    " * (ind + len(stack))        # noqa: E731
        k = 0
        while k < len(lines):
            ln, s = lines[k]
            k += 1
            low = s.lower()
            m = re.match(r"^(\d+)\s+(.*)$", s)               # a statement label
            label = None
            if m:
                label, s = m.group(1), m.group(2)
                low = s.lower()
            if label and stack and stack[-1][0] == "do" and stack[-1][1] == label:
                if low not in ("continue", "end do", "enddo"):
                    self._simple(s, out, scope, pad(), ln)
                stack.pop()
                while stack and stack[-1][0] == "do" and stack[-1][1] == label:
                    stack.pop()                          # (several loops ending on one label)
                continue
            if low.startswith(("implicit", "use ", "save", "external", "intrinsic", "private", "public")) or low == "contains":
                continue
            if re.match(r"^format\s*\(", low):
                continue
            d = _decl(low, s)
            if d:
                self._declare(d, out, scope, ind + len(stack), ln, params)
                continue
            if re.match(r"^(goto|go\s+to)\b", low):
                raise FortranError("goto is not converted (write the loop or the if it stands for)", ln)
            if re.match(r"^(common|equivalence|entry|pointer|data)\b", low):
                raise FortranError(f"{low.split()[0]} is not converted", ln)
            if re.match(r"^type\s*(::|,|\s+\w)", low) and not low.startswith("type("):
                raise FortranError("derived types are not converted yet", ln)
            m = re.match(r"^do\s+(\d+)\s*,?\s*(\w+)\s*=\s*(.+)$", low) or None
            if m:                                        # do 10 i = 1, n (ends at the label)
                self._do(m.group(2), s[s.lower().index("=") + 1:], out, scope, pad(), ln)
                stack.append(("do", m.group(1)))
                continue
            m = re.match(r"^(?:(\w+)\s*:\s*)?do\s+(\w+)\s*=\s*(.+)$", low)
            if m and not re.match(r"^do\s+while\b", low):
                self._do(m.group(2), s[s.lower().index("=") + 1:], out, scope, pad(), ln)
                stack.append(("do", None))
                continue
            m = re.match(r"^(?:(\w+)\s*:\s*)?do\s+while\s*\((.*)\)\s*$", s, re.I)
            if m:
                out.append(f"{pad()}while {self.expr(m.group(2), scope, ln)}:")
                stack.append(("do", None))
                continue
            if re.match(r"^(?:(\w+)\s*:\s*)?do$", low):
                out.append(f"{pad()}while true:")
                stack.append(("do", None))
                continue
            if re.match(r"^end\s*do\b", low) or low == "enddo":
                if not stack or stack[-1][0] != "do":
                    raise FortranError("end do without a do", ln)
                self._close(stack, out, pad)
                continue
            m = re.match(r"^(?:\w+\s*:\s*)?if\s*\((.*)\)\s*then$", s, re.I)
            if m:
                out.append(f"{pad()}if {self.expr(m.group(1), scope, ln)}:")
                stack.append(("if", None))
                continue
            m = re.match(r"^else\s*if\s*\((.*)\)\s*then$", s, re.I)
            if m:
                self._close_body(stack, out, pad)
                out.append(f"{'    ' * (ind + len(stack) - 1)}elif {self.expr(m.group(1), scope, ln)}:")
                continue
            if low == "else":
                self._close_body(stack, out, pad)
                out.append(f"{'    ' * (ind + len(stack) - 1)}else:")
                continue
            if re.match(r"^end\s*if\b", low) or low == "endif":
                self._close(stack, out, pad)
                continue
            m = re.match(r"^if\s*\(", low)
            if m:                                        # if (c) statement
                cond, rest = _paren_split(s[s.index("(") :])
                out.append(f"{pad()}if {self.expr(cond, scope, ln)}:")
                self._simple(rest.strip(), out, scope, pad() + "    ", ln)
                continue
            m = re.match(r"^(?:\w+\s*:\s*)?select\s+case\s*\((.*)\)$", s, re.I)
            if m:
                tmp = f"__case{len(out)}"
                out.append(f"{pad()}let {tmp} = {self.expr(m.group(1), scope, ln)}")
                stack.append(("select", tmp, 0))
                continue
            m = re.match(r"^case\s*(\((.*)\)|default)\s*$", s, re.I)
            if m:
                if stack and stack[-1][0] == "case":              # (the case before ends here)
                    self._close_body(stack, out, pad)
                    stack.pop()
                if not stack or stack[-1][0] != "select":
                    raise FortranError("case outside select case", ln)
                _, tmp, nth = stack[-1]
                base = "    " * (ind + len(stack) - 1)
                if m.group(1).lower() == "default":
                    out.append(f"{base}{'else' if nth else 'if true'}:")
                else:
                    conds = []
                    for item in _split_top(m.group(2)):
                        if ":" in item:
                            lo, hi = item.split(":", 1)
                            c = []
                            if lo.strip():
                                c.append(f"{tmp} >= {self.expr(lo, scope, ln)}")
                            if hi.strip():
                                c.append(f"{tmp} <= {self.expr(hi, scope, ln)}")
                            conds.append("(" + " and ".join(c) + ")")
                        else:
                            conds.append(f"{tmp} == {self.expr(item, scope, ln)}")
                    out.append(f"{base}{'elif' if nth else 'if'} {' or '.join(conds)}:")
                stack[-1] = ("select", tmp, nth + 1)
                stack.append(("case", None))
                continue
            if re.match(r"^end\s*select\b", low):
                if stack and stack[-1][0] == "case":
                    self._close(stack, out, pad)
                self._close(stack, out, pad)
                continue
            self._simple(s, out, scope, pad(), ln)
        if stack:
            raise FortranError(f"a {stack[-1][0]} is not closed", lines[-1][0] if lines else None)

    def _close_body(self, stack, out, pad):
        if out and out[-1].rstrip().endswith(":"):
            out.append(pad() + "pass")

    def _close(self, stack, out, pad):
        self._close_body(stack, out, pad)
        if stack:
            stack.pop()

    def _do(self, var, rng, out, scope, pad, ln):
        parts = [self.expr(x, scope, ln) for x in _split_top(rng)]
        v = _ident(var.lower())
        if var.lower() not in scope and var.lower() not in self.globals:
            scope[var.lower()] = ("integer", 0)
        if len(parts) == 2:
            out.append(f"{pad}for {v} in range({parts[0]}, {parts[1]} + 1):")
        else:
            st = parts[2]
            neg = st.startswith("(-") or st.startswith("-")
            stop = f"{parts[1]} - 1" if neg else f"{parts[1]} + 1"
            if not re.match(r"^\(?-?\d+\)?$", st):
                stop = f"{parts[1]} + (1 if {st} > 0 else -1)"
            out.append(f"{pad}for {v} in range({parts[0]}, {stop}, {st}):")

    def _simple(self, s, out, scope, pad, ln):
        low = s.lower().strip()
        if low in ("exit",) or low.startswith("exit "):
            out.append(f"{pad}break")
            return
        if low in ("cycle",) or low.startswith("cycle "):
            out.append(f"{pad}continue")
            return
        if low == "continue":
            out.append(f"{pad}pass")
            return
        if low == "return":
            if getattr(self, "_cur", None):
                out.append(pad + self._return_value())
            else:
                out.append(f"{pad}exit(0)")
            return
        m = re.match(r"^stop\b\s*(.*)$", s, re.I)
        if m:
            arg = m.group(1).strip()
            if arg and not arg.isdigit():
                out.append(f"{pad}print({self.expr(arg, scope, ln)})")
            out.append(f"{pad}exit({arg if arg.isdigit() else 0})")
            return
        m = re.match(r"^print\s*(\*|'[^']*'|\"[^\"]*\"|\d+)\s*(?:,\s*(.*))?$", s, re.I)
        if m or re.match(r"^write\s*\(", low):
            if m:
                fmt, items = m.group(1), m.group(2) or ""
            else:
                ctl, items = _paren_split(s[s.index("(") :])
                parts = [p.strip().lower() for p in _split_top(ctl)]
                if parts[0] not in ("*", "6", "unit=*", "unit=6"):
                    raise FortranError(f"write to unit {parts[0]} is not converted (only the screen)", ln)
                fmt = parts[1] if len(parts) > 1 else "*"
            if fmt.strip() != "*" and "format: list-directed" not in " ".join(self.notes):
                self.notes.append("format: list-directed output instead of the formats of print / write")
            vals = [self._item(x, scope, ln) for x in _split_top(items)] if items.strip() else []
            out.append(f"{pad}print({', '.join(vals)})")
            return
        if re.match(r"^read\s*(\(|\*)", low):
            if low.startswith("read("):
                ctl, items = _paren_split(s[s.index("(") :])
            else:
                items = s.split(",", 1)[1] if "," in s else ""
            for v in _split_top(items):
                v = v.strip().lower()
                t = (scope.get(v) or self.globals.get(v) or (self._implicit_type(v), 0))[0]
                conv = {"integer": "int", "real": "float", "logical": "bool"}.get(t, "str")
                out.append(f"{pad}{_ident(v)} = {conv}(input().strip())")
            return
        m = re.match(r"^call\s+(\w+)\s*(\((.*)\))?\s*$", s, re.I)
        if m:
            name = m.group(1).lower()
            raw = _split_top(m.group(3)) if m.group(3) and m.group(3).strip() else []
            args = [self.expr(a, scope, ln) for a in raw]
            info = self.procs.get(name)
            call = f"{_ident(name)}({', '.join(args)})"
            if info and info["outs"]:
                targets = []
                for o in info["outs"]:
                    k = info["args"].index(o)
                    if k >= len(args):
                        raise FortranError(f"call {name}: too few arguments", ln)
                    if not re.match(r"^[A-Za-z_]\w*(\[.*\])?$", args[k]):
                        raise FortranError(f"call {name}: argument {k + 1} is changed by {name} but is not a "
                                           f"variable", ln)
                    targets.append(args[k])
                if len(targets) == 1:
                    out.append(f"{pad}{targets[0]} = {call}")
                else:
                    tmp = f"__out{len(out)}"
                    out.append(f"{pad}let {tmp} = {call}")
                    for q, t in enumerate(targets):
                        out.append(f"{pad}{t} = {tmp}[{q}]")
            else:
                out.append(f"{pad}{call}")
            return
        m = re.match(r"^allocate\s*\((.*)\)$", s, re.I)
        if m:
            for item in _split_top(m.group(1)):
                if "=" in item:
                    continue                             # (stat=)
                nm = item[: item.index("(")].strip().lower()
                dims = _split_top(item[item.index("(") + 1: item.rindex(")")])
                sizes = ", ".join(self._extent(nm, dims, scope, ln, out, pad))
                t = (scope.get(nm) or self.globals.get(nm) or ("real", 0))[0]
                dt = ', dtype=int' if t == "integer" else ', dtype=bool' if t == "logical" else ""
                out.append(f"{pad}{_ident(nm)} = zeros({sizes}{dt})")
            return
        m = re.match(r"^deallocate\s*\((.*)\)$", s, re.I)
        if m:
            for item in _split_top(m.group(1)):
                out.append(f"{pad}{_ident(item.strip().lower())} = none")
            return
        # an assignment
        eq = _top_level_eq(s)
        if eq is None:
            raise FortranError(f"{s!r} is not converted", ln)
        lhs, rhs = s[:eq].strip(), s[eq + 1:].strip()
        m = re.match(r"^(\w+)", lhs)
        if m is None:
            raise FortranError(f"{s!r} is not converted", ln)
        name = m.group(1).lower()
        if name not in scope and name not in self.globals:
            if not self._implicit:
                raise FortranError(f"'{name}' is not declared (implicit none)", ln)
            scope[name] = (self._implicit_type(name), 0)
        target = self.expr(lhs, scope, ln)
        value = self._array_ctor(rhs, scope, ln) if rhs.startswith("(/") or rhs.startswith("[") \
            else self.expr(rhs, scope, ln)
        info = scope.get(name) or self.globals.get(name)
        if info and info[1] > 0 and "[" not in target and not re.match(r"^[A-Za-z_]", rhs.split("(")[0]) \
                and "tensor(" not in value:
            out.append(f"{pad}{target}[{', '.join([':'] * info[1])}] = {value}")    # an array set to one value
            return
        if info and info[0] == "real" and info[1] == 0 and "[" not in target:
            value = f"float({value})"                    # (a whole number into a real: a real)
        elif info and info[0] == "integer" and info[1] == 0 and re.search(r"[.]\d|\d[.]|float\(|sqrt|exp|log", value):
            self.need("fint")
            value = f"fint({value})"                     # (a real value into an integer: truncated)
        out.append(f"{pad}{target} = {value}")

    def _item(self, x, scope, ln):
        return self.expr(x, scope, ln)

    def _implicit_type(self, name):
        return "integer" if name[:1] in "ijklmn" else "real"


# ---------------------------------------------------------------- small parsers
def _proc_head(low):
    m = re.match(r"^(?:(?:pure|elemental|recursive|module)\s+)*(?:((?:integer|real|logical|complex)(?:\s*\(\s*[\w=]+\s*\)|\s*\*\s*\d+)?|double\s+precision|"
                 r"character(?:\s*\([^)]*\))?)\s+)?(?:(?:pure|elemental|recursive)\s+)*(subroutine|function)\s+(\w+)\s*"
                 r"(?:\(([^)]*)\))?\s*(?:result\s*\(\s*(\w+)\s*\))?\s*$", low)
    if not m:
        return None
    args = [a.strip() for a in (m.group(4) or "").split(",") if a.strip()]
    return m.group(2), m.group(3), args, m.group(5)


def _proc_type(low):
    """the type written before `function` (integer function f(x)): a declaration line for its result"""
    m = re.match(r"^(?:(?:pure|elemental|recursive|module)\s+)*((?:integer|real|logical|complex)(?:\s*\(\s*[\w=]+\s*\)|\s*\*\s*\d+)?"
                 r"|double\s+precision|character(?:\s*\([^)]*\))?)\s+(?:(?:pure|elemental|recursive)\s+)*function\b", low)
    return m.group(1) if m else None


_TYPES = r"(integer|real|double\s+precision|logical|character|complex|double\s+complex)"


def _decl(low, orig=None):
    """(type, attributes, [(name, rank, init, dims)]) of a declaration, or None"""
    m = re.match(r"^" + _TYPES + r"\s*(\*\s*\d+|\([^()]*(?:\([^()]*\)[^()]*)*\))?\s*(.*)$", low)
    if not m or low.startswith(("function", "subroutine")) or _proc_head(low):
        return None
    typ = m.group(1).replace("double precision", "real").replace("double complex", "complex")
    typ = re.sub(r"\s+", " ", typ)
    rest = m.group(3)
    attrs = set()
    if "::" in rest:
        head, rest = rest.split("::", 1)
        for a in _split_top(head):
            a = a.strip()
            if a:
                attrs.add(re.sub(r"\s+", "", a))
    elif rest.startswith(","):
        return None
    src = orig[len(orig) - len(rest):] if orig is not None and len(orig) >= len(rest) else rest
    names = []
    for item in _split_top(rest if orig is None else src):
        item = item.strip()
        if not item:
            continue
        init = None
        if "=" in item and "=>" not in item:
            item, init = item.split("=", 1)
            item, init = item.strip(), init.strip()
        mm = re.match(r"^(\w+)\s*(?:\((.*)\))?\s*(?:\*\s*\d+)?$", item)
        if not mm:
            return None
        dims = [d.strip() for d in _split_top(mm.group(2))] if mm.group(2) else []
        names.append((mm.group(1).lower(), len(dims), init, dims))
    return typ, attrs, names


def _dim_attr(attrs):
    for a in attrs:
        if a.startswith("dimension("):
            return [d.strip() for d in _split_top(a[len("dimension("):-1])]
    return []


def _split_top(s):
    parts, depth, cur, q = [], 0, "", None
    for c in s or "":
        if q:
            cur += c
            if c == q:
                q = None
            continue
        if c in "'\"":
            q = c
        elif c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif c == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        cur += c
    if cur.strip() or parts:
        parts.append(cur)
    return [p.strip() for p in parts]


def _paren_split(s):
    """'(a, b) rest' -> ('a, b', 'rest')"""
    depth, q = 0, None
    for i, c in enumerate(s):
        if q:
            if c == q:
                q = None
            continue
        if c in "'\"":
            q = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return s[1:i], s[i + 1:]
    raise FortranError(f"unbalanced parentheses in {s!r}")


def _top_level_eq(s):
    depth, q = 0, None
    for i, c in enumerate(s):
        if q:
            if c == q:
                q = None
            continue
        if c in "'\"":
            q = c
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "=" and depth == 0 and s[i + 1:i + 2] != "=" and s[i - 1:i] not in ("/", "<", ">", "="):
            return i
    return None


def _number(v):
    v = re.sub(r"_\w+$", "", v)
    if re.search(r"[dD]", v):
        v = re.sub(r"[dD]", "e", v)
    if v.startswith("."):
        v = "0" + v
    if v.endswith("."):
        v += "0"
    if re.match(r"^\d+\.(?=e)", v):
        v = v.replace(".e", ".0e")
    return v


_RESERVED = {"fn", "let", "var", "in", "is", "not", "and", "or", "true", "false", "none", "match", "case", "class",
             "struct", "use", "import", "from", "as", "return", "if", "else", "elif", "while", "for", "break",
             "continue", "pass", "try", "except", "finally", "raise", "with", "yield", "await", "async", "test",
             "del", "global", "nonlocal", "lambda", "enum", "type", "e", "pi", "inf", "nan", "len", "print", "input",
             "sum", "max", "min", "abs", "range", "list", "dict", "set", "str", "int", "float", "bool", "zeros",
             "tensor", "shape"}


def _ident(n):
    return n + "_" if n in _RESERVED else n


def _minus_lb(e, lb):
    """a Fortran index from the lower bound lb to an index from 0"""
    if lb == "1":
        return _minus1(e)
    if lb == "0":
        return e
    m = re.match(r"^-?\d+$", lb)
    if m and re.match(r"^\(?(-?\d+)\)?$", e):
        return str(int(re.match(r"^\(?(-?\d+)\)?$", e).group(1)) - int(lb))
    return f"{e} - {lb}" if m and int(lb) > 0 else f"{e} - ({lb})"


def _minus1(e):
    m = re.match(r"^\(?(\d+)\)?$", e)
    if m:
        return str(int(m.group(1)) - 1)
    m = re.match(r"^\((.*) \+ 1\)$", e)
    if m:
        return m.group(1)
    return f"{e} - 1"


def convert_fortran(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    fixed = os.path.splitext(path)[1].lower() in (".f", ".for", ".f77", ".ftn")
    from .convert_tune import tune
    return tune(Converter(text, fixed, os.path.basename(path)).run())
