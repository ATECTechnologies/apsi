"""Warnings: code that runs but very likely does not do what was meant.

The checker (checker.py) stops a program that cannot work; this pass finds what works but is probably wrong, and
`apsi check`, `apsi run --warn`, the editor (LSP) and `apsi check --json` show it. Every warning has a code, so one
kind can be turned off (`# apsi: allow W103` on the line or at the top of the file, or APSI_ALLOW=W103,W107):

    W101  code after return / raise / break / continue never runs
    W102  a function with a declared result type can reach its end without returning (it then returns none)
    W103  a while loop whose condition can never change: none of its names is assigned in the loop
    W104  an operation on literals that always fails ("a" + 1, "a" * "b", x / 0)
    W105  (Python-mode files) a list, dict or set as a default value: one object shared by every call (Apsi makes
          a new one for each call, so Apsi files are fine)
    W106  the result of a text method (s.strip(), s.upper(), ...) or of sorted() / reversed() is thrown away
    W107  `x is 1` / `x is "a"`: is compares identity; == compares values
    W108  a key written twice in one dict literal: the first value is lost
    W109  a name assigned to itself (x = x)
    W111  an `except` that catches every error and does nothing (pass): errors disappear without a trace
"""
import os
import re

from . import ast as A
from .errors import ApsiError


class LintWarning(ApsiError):
    kind = "warning"

    def __init__(self, code, msg, line, col):
        super().__init__(f"{msg} [{code}]", line, col)
        self.code = code


_TEXT_METHODS = {"strip", "lstrip", "rstrip", "upper", "lower", "title", "capitalize", "casefold", "swapcase",
                 "zfill", "ljust", "rjust", "center", "removeprefix", "removesuffix", "expandtabs"}
_READ_ONLY = {"print", "len", "str", "int", "float", "bool", "repr", "abs", "round", "format", "min", "max", "sum",
              "sorted", "list", "tuple", "set", "type", "isinstance", "hash", "id", "range", "enumerate", "zip",
              "any", "all", "sqrt", "exp", "log", "sin", "cos"}
_NO_ARG = {"upper", "lower", "title", "capitalize", "casefold", "swapcase"}
_ENDS = (A.Return, A.Raise, A.Break, A.Continue)
_QUIET = (A.Declare, A.Pass)


def _walk(n):
    """Every AST node under n (n included)."""
    stack = [n]
    while stack:
        x = stack.pop()
        if isinstance(x, A.AST):
            yield x
            for f in x._fields:
                stack.append(getattr(x, f, None))
        elif isinstance(x, (list, tuple)):
            stack.extend(x)


def _assigned(body):
    """Names a block may change (assignments, loop targets, del, calls that may change anything are not names)."""
    out = set()
    for x in _walk(body):
        if isinstance(x, (A.Let,)):
            for t in _walk(x.targets):
                if isinstance(t, A.Name):
                    out.add(t.id)
                elif isinstance(t, str):
                    out.add(t)
        elif isinstance(x, (A.Assign, A.AugAssign)):
            for t in _walk([x.target] + list(getattr(x, "more", None) or [])):
                if isinstance(t, A.Name):
                    out.add(t.id)
        elif isinstance(x, A.For):
            for t in _walk(x.targets):
                if isinstance(t, A.Name):
                    out.add(t.id)
                elif isinstance(t, str):
                    out.add(t)
        elif isinstance(x, A.NamedExpr):
            out.add(x.name if isinstance(x.name, str) else getattr(x.name, "id", ""))
        elif isinstance(x, A.Global):
            out.update(x.names)
        elif isinstance(x, A.Del):
            for t in _walk(x.targets):
                if isinstance(t, A.Name):
                    out.add(t.id)
    return out


def _always_ends(body):
    """True when a block cannot reach its end (it returns or raises on every path)."""
    for s in body or []:
        if isinstance(s, (A.Return, A.Raise)):
            return True
        if isinstance(s, A.If):
            if s.else_body and all(_always_ends(b) for _c, b in s.branches) and _always_ends(s.else_body):
                return True
        if isinstance(s, A.While):
            c = s.cond
            if isinstance(c, A.Bool) and c.value and not any(isinstance(x, A.Break) for x in _loop_breaks(s.body)):
                return True
        if isinstance(s, A.Try):
            if _always_ends(s.final_body):
                return True
            if _always_ends(s.body) and all(_always_ends(h[2]) for h in s.handlers or []):
                return True
        if isinstance(s, A.Match):
            if any(isinstance(p, tuple) and p[0] == "wild" and g is None for p, g, _b in s.cases) and \
                    all(_always_ends(b) for _p, _g, b in s.cases):
                return True
        if isinstance(s, A.With) and _always_ends(s.body):
            return True
        if isinstance(s, A.ExprStmt) and isinstance(s.expr, A.Call) and isinstance(s.expr.func, A.Name) and \
                s.expr.func.id in ("exit", "quit", "abort"):
            return True
    return False


def _loop_breaks(body):
    """break statements of this loop (not of loops inside it, not of nested functions)."""
    stack = list(body or [])
    while stack:
        x = stack.pop()
        if isinstance(x, A.Break):
            yield x
        elif isinstance(x, (A.While, A.For, A.FnDef, A.Lambda, A.ClassDef, A.StructDef)):
            continue
        elif isinstance(x, A.AST):
            for f in x._fields:
                v = getattr(x, f, None)
                if isinstance(v, (A.AST, list, tuple)):
                    stack.append(v)
        elif isinstance(x, (list, tuple)):
            stack.extend(x)


def _lit_kind(e):
    if isinstance(e, (A.Str, A.FStr)):
        return "Str"
    if isinstance(e, A.Num) and not e.unit:
        return "Float" if isinstance(e.value, float) else "Int"
    if isinstance(e, A.Bool):
        return "Bool"
    if isinstance(e, A.NoneLit):
        return "None"
    if isinstance(e, A.ListLit):
        return "List"
    return None


class Linter:
    def __init__(self, source=""):
        self.out = []
        self.allow = set(filter(None, os.environ.get("APSI_ALLOW", "").replace(" ", "").split(",")))
        lines = source.splitlines()
        self.line_allow = {}
        for i, ln in enumerate(lines, 1):
            m = re.search(r"#\s*apsi:\s*allow\s+([A-Z0-9, ]+)", ln)
            if m:
                codes = {c.strip() for c in m.group(1).split(",") if c.strip()}
                if ln.lstrip().startswith("#") and i <= 5 and not any(x.strip() for x in lines[:i - 1]
                                                                       if not x.lstrip().startswith("#")):
                    self.allow |= codes                          # at the top of the file: the whole file
                else:
                    self.line_allow.setdefault(i, set()).update(codes)

    in_try = 0

    def warn(self, code, node, msg):
        if code == "W104" and self.in_try:
            return
        line, col = getattr(node, "line", 0) or 0, getattr(node, "col", 0) or 0
        if code in self.allow or code in self.line_allow.get(line, ()):
            return
        self.out.append(LintWarning(code, msg, line, col))

    # -------------------------------------------------------------- blocks
    def block(self, body, fn=None):
        ended = None
        for s in body or []:
            if ended is not None and not isinstance(s, _QUIET):
                what = type(ended).__name__.lower()
                self.warn("W101", s, f"this line never runs: the {what} on line {ended.line} leaves the block first")
                ended = False                                  # one warning per block
            self.stmt(s, fn)
            if ended is None and isinstance(s, _ENDS):
                ended = s

    def stmt(self, s, fn):
        if isinstance(s, A.FnDef):
            self.function(s)
            return
        if isinstance(s, A.StructDef):
            for m in s.methods or []:
                self.function(m)
            return
        if isinstance(s, A.ClassDef):
            self.block(s.body, None)
            return
        if isinstance(s, A.If):
            for c, b in s.branches:
                self.expr(c)
                self.block(b, fn)
            self.block(s.else_body, fn)
            return
        if isinstance(s, A.While):
            self.expr(s.cond)
            self.loop_never_changes(s)
            self.block(s.body, fn)
            self.block(s.else_body, fn)
            return
        if isinstance(s, A.For):
            self.expr(s.iter)
            self.block(s.body, fn)
            self.block(s.else_body, fn)
            return
        if isinstance(s, A.Try):
            self.in_try += 1                                   # an error made on purpose, to be caught
            try:
                self.block(s.body, fn)
            finally:
                self.in_try -= 1
            for h in s.handlers or []:
                kinds, _name, body = h[0], h[1], h[2]
                if not kinds and all(isinstance(x, _QUIET) for x in body or []):
                    self.warn("W111", body[0] if body else s, "every error is caught here and dropped; name the "
                              "kinds you expect (except ValueError:) or at least print the error")
                self.block(body, fn)
            self.block(s.else_body, fn)
            self.block(s.final_body, fn)
            return
        if isinstance(s, A.With):
            for e, _t in s.items:
                self.expr(e)
            self.block(s.body, fn)
            return
        if isinstance(s, A.Match):
            self.expr(s.subject)
            for _p, g, b in s.cases:
                if g is not None:
                    self.expr(g)
                self.block(b, fn)
            return
        if isinstance(s, A.Test):
            self.block(s.body, fn)
            return
        if isinstance(s, A.ExprStmt):
            self.discarded(s.expr)
            self.expr(s.expr)
            return
        if isinstance(s, A.Assign):
            if isinstance(s.target, A.Name) and isinstance(s.value, A.Name) and s.target.id == s.value.id \
                    and not s.more:
                self.warn("W109", s, f"'{s.target.id}' is assigned to itself; this changes nothing")
            self.expr(s.value)
            return
        for f in s._fields:
            v = getattr(s, f, None)
            if isinstance(v, A.AST):
                self.expr(v)

    def function(self, s):
        for p in s.params or []:
            d = p.default
            if self.pymode and isinstance(d, (A.ListLit, A.DictLit, A.SetLit)):
                kind = {A.ListLit: "list", A.DictLit: "dict", A.SetLit: "set"}[type(d)]
                self.warn("W105", d, f"the default {kind} of '{p.name}' is made once and shared by every call of "
                          f"{s.name}(); changes made in one call are seen in the next. Write {p.name}=none and "
                          f"make the {kind} in the body")
            if d is not None:
                self.expr(d)
        if s.is_expr:
            self.expr(s.body)
            return
        self.block(s.body, s)
        r = s.ret
        returns_value = r is not None and not (isinstance(r, A.TName) and r.name in ("None", "none", "Never",
                                                                                      "NoReturn", "Any"))
        is_gen = any(isinstance(x, (A.Yield, A.YieldExpr)) for x in _walk(s.body))
        if returns_value and not is_gen and not s.is_async and not _always_ends(s.body):
            last = s.body[-1] if s.body else s
            tn = r.name if isinstance(r, A.TName) else "a value"
            self.warn("W102", last, f"{s.name}() is declared to return {tn} but can reach its end without a return "
                      f"(it then returns none); add a return for the remaining case")

    def loop_never_changes(self, s):
        c = s.cond
        names, impure = set(), False
        for x in _walk(c):
            if isinstance(x, A.Name):
                names.add(x.id)
            elif isinstance(x, (A.Call, A.Attr, A.Index, A.Await, A.YieldExpr, A.NamedExpr)):
                impure = True
        if impure or not names:
            return
        body = s.body or []
        if any(isinstance(x, (A.Return, A.Raise, A.Yield, A.YieldExpr)) for x in _walk(body)) or \
                any(True for _ in _loop_breaks(body)):
            return
        if names & _assigned(body):
            return
        for x in _walk(body):                              # q.pop(), q[i] = …, f(q): the value may change
            if isinstance(x, A.Call):
                if isinstance(x.func, A.Attr) and isinstance(x.func.obj, A.Name) and x.func.obj.id in names:
                    return
                if any(isinstance(a, A.Name) and a.id in names for a in x.args or []) and not (
                        isinstance(x.func, A.Name) and x.func.id in _READ_ONLY):
                    return
            if isinstance(x, (A.Assign, A.AugAssign)) and isinstance(x.target, (A.Index, A.Attr)) and \
                    any(isinstance(n, A.Name) and n.id in names for n in _walk(x.target)):
                return
        if names & getattr(self, "global_names", set()) and any(isinstance(x, A.Call) for x in _walk(body)):
            return                                         # a function called in the loop may change it (global)
        shown = ", ".join(sorted(names))
        self.warn("W103", s, f"this loop never ends: its condition uses {shown}, which the loop does not change "
                  f"(and it has no break, return or raise)")

    def discarded(self, e):
        if not isinstance(e, A.Call):
            return
        f = e.func
        if isinstance(f, A.Attr) and f.name in _TEXT_METHODS and isinstance(f.obj, (A.Name, A.Str, A.Attr, A.Index)) \
                and not (f.name in _NO_ARG and (e.args or e.kwargs)):     # win.title("…") is a window's method
            self.warn("W106", e, f"the result of .{f.name}() is thrown away: text never changes in place; write "
                      f"s = s.{f.name}(...)")
        elif isinstance(f, A.Name) and f.id in ("sorted", "reversed") and e.args:
            alt = "xs.sort()" if f.id == "sorted" else "xs.reverse()"
            self.warn("W106", e, f"{f.id}() makes a new sequence and it is thrown away here; to change the list "
                      f"itself write {alt}")

    def compare(self, x, op, a, b):
        if op in ("is", "is not") and (_lit_kind(b) in ("Int", "Float", "Str") or
                                       _lit_kind(a) in ("Int", "Float", "Str")):
            self.warn("W107", x, f"'{op}' with a number or text compares identity, not value; write "
                      f"{'==' if op == 'is' else '!='}")

    def expr(self, e):
        for x in _walk(e):
            if isinstance(x, A.Binary) and x.op in ("is", "is not", "==", "!="):
                self.compare(x, x.op, x.left, x.right)
            elif isinstance(x, A.Binary):
                lk, rk = _lit_kind(x.left), _lit_kind(x.right)
                if x.op in ("/", "//", "%") and isinstance(x.right, A.Num) and not x.right.unit and \
                        x.right.value == 0 and lk in ("Int", "Float"):      # (a tensor / 0 gives inf)
                    self.warn("W104", x, f"'{x.op} 0' always fails with ZeroDivisionError")
                elif lk and rk and lk != rk:
                    bad = (x.op == "+" and ("Str" in (lk, rk)) and {lk, rk} != {"Str"}) or \
                          (x.op in ("-", "/", "*", "//", "**") and "Str" in (lk, rk) and
                           not (x.op == "*" and {lk, rk} == {"Str", "Int"})) or \
                          ("None" in (lk, rk) and x.op in ("+", "-", "*", "/", "//", "%", "**"))
                    if bad:
                        self.warn("W104", x, f"{lk} {x.op} {rk} always fails with TypeError" +
                                  ("; to join text and a number write str(x) or an f-string"
                                   if x.op == "+" and "Str" in (lk, rk) else ""))
                elif lk == rk == "Str" and x.op in ("-", "*", "/", "//", "**"):
                    self.warn("W104", x, f"Str {x.op} Str always fails with TypeError")
            elif isinstance(x, A.Chain):
                for op, a, b in zip(x.ops, x.operands, x.operands[1:]):
                    self.compare(x, op, a, b)
            elif isinstance(x, A.DictLit):
                seen = {}
                for pair in x.pairs or []:
                    k = pair[0] if isinstance(pair, (list, tuple)) else None
                    if isinstance(k, (A.Str, A.Num)) and not getattr(k, "unit", None):
                        key = (type(k).__name__, k.value)
                        if key in seen:
                            self.warn("W108", k, f"the key {k.value!r} is written twice in this dict; the value "
                                      f"on line {seen[key]} is lost")
                        else:
                            seen[key] = k.line


def lint(prog, source=""):
    """Warnings for a parsed program, in source order."""
    from .checker import is_python_mode
    L = Linter(source)
    L.pymode = is_python_mode(prog)
    L.global_names = set()
    for x in _walk(prog.body):
        if isinstance(x, A.Global):
            L.global_names.update(x.names)
    L.block(prog.body, None)
    L.out.sort(key=lambda w: (w.line or 0, w.col or 0))
    return L.out


def lint_source(source):
    from .parser import parse
    return lint(parse(source), source)
