"""Rewrites that let ordinary list-style code reach the native compiler.

Python programmers write matrices as lists of lists:

    var c = [[0.0 for j in 0..n] for i in 0..n]
    for i in 0..n:
        for k in 0..n:
            c[i][j] += a[i][k] * b[k][j]

Lists hold separate boxed objects and cannot be compiled to machine code, so before 2.4.4 such a function quietly
ran on the bytecode engine (about 500× slower). Now:

* list (and nested-list) arguments made only of numbers are passed to native code as tensors, and the results
  are written back into the caller's lists, so the caller sees the same lists change as before;
* lists filled with one float constant — `[[0.0 for j in 0..m] for i in 0..n]`, `[0.0 for i in 0..n]`,
  `[0.0] * n`, `[[1.5] * m for i in 0..n]` — become `zeros` / `full` tensors inside the native function.

Indexing (`c[i][j]`, `c[i][j] += …`), `len()` and loops behave the same on both. The rewrite happens only on the
copy of the function that is compiled; the bytecode version keeps the original code.
"""
import copy
import os

import numpy as np

from .. import ast as A


def _const(e):
    if isinstance(e, A.Num) and e.unit is None:
        return e.value
    if isinstance(e, A.Unary) and e.op == "-" and isinstance(e.operand, A.Num) and e.operand.unit is None:
        return -e.operand.value
    if isinstance(e, A.Bool):
        return bool(e.value)
    return None


def _length(it):
    """Number of items of `a..b`, `a..=b`, `range(n)`, `range(a, b)` as an expression (None if unknown)."""
    def num(v, node):
        return A.Num(v, str(v), None, line=node.line, col=node.col)

    def minus(b, a):
        if _const(a) == 0:
            return b
        return A.Binary("-", b, a, line=b.line, col=b.col)
    if isinstance(it, A.Range):
        n = minus(it.end, it.start)
        return A.Binary("+", n, num(1, it), line=it.line, col=it.col) if it.inclusive else n
    if isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and not it.kwargs:
        if len(it.args) == 1:
            return it.args[0]
        if len(it.args) == 2:
            return minus(it.args[1], it.args[0])
    return None


def _uses(node, names):
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, A.Name) and n.id in names:
            return True
        for f in getattr(n, "_fields", ()):
            v = getattr(n, f, None)
            if isinstance(v, A.AST):
                stack.append(v)
            elif isinstance(v, (list, tuple)):
                stack.extend(x for x in v if isinstance(x, A.AST))
    return False


def _filled(e):
    """(shape expressions, value) when `e` builds a list filled with one constant, else None."""
    if isinstance(e, A.ListComp) and not e.more and e.cond is None:
        n = _length(e.iter)
        if n is None or _uses(e.elem, set(e.targets)):
            return None
        c = _const(e.elem)
        if isinstance(c, float):                    # only float fills: full() makes float tensors
            return [n], c
        inner = _filled(e.elem)
        if inner is not None:
            return [n] + inner[0], inner[1]
        return None
    if isinstance(e, A.Binary) and e.op == "*":
        for lst, n in ((e.left, e.right), (e.right, e.left)):
            if isinstance(lst, A.ListLit) and len(lst.items) == 1:
                c = _const(lst.items[0])
                if isinstance(c, float):
                    return [n], c
    return None


def _make(shape, value, node):
    kw = dict(line=node.line, col=node.col)
    if isinstance(value, float) and value == 0.0:
        return A.Call(A.Name("zeros", **kw), list(shape), [], **kw)
    v = A.Num(float(value), repr(float(value)), None, **kw) if isinstance(value, float) else \
        A.Num(value, str(value), None, **kw) if not isinstance(value, bool) else A.Bool(value, **kw)
    return A.Call(A.Name("full", **kw), [A.TupleLit(list(shape), **kw), v], [], **kw)


def _rewrite(node):
    if isinstance(node, (A.ListComp, A.Binary)):
        f = _filled(node)
        if f is not None:
            return _make(f[0], f[1], node)
    for name in getattr(node, "_fields", ()):
        v = getattr(node, name, None)
        if isinstance(v, A.AST):
            setattr(node, name, _rewrite(v))
        elif isinstance(v, list):
            setattr(node, name, [_rewrite(x) if isinstance(x, A.AST) else
                                 [(_rewrite(y) if isinstance(y, A.AST) else y) for y in x] if isinstance(x, list) else x
                                 for x in v])
    return node


def _surely_float(e):
    """True when Python's rules make `e` a float whatever the (number) values of its names: a float literal,
    a true division, float(...), or + - * % // ** with a float on one side."""
    if isinstance(e, A.Num) and e.unit is None:
        return isinstance(e.value, float)
    if isinstance(e, A.Unary) and e.op in ("-", "+"):
        return _surely_float(e.operand)
    if isinstance(e, A.Binary):
        if e.op == "/":
            return True
        if e.op in ("+", "-", "*", "%", "//", "**"):
            return _surely_float(e.left) or _surely_float(e.right)
        return False
    if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.id == "float" and len(e.args) == 1:
        return True
    if isinstance(e, A.IfExpr):
        return _surely_float(e.a) and _surely_float(e.b)
    return False


def _surely_int(e, ints):
    """True when `e` is an Int whatever the values of its names, given `ints`: names that hold Ints (loop
    variables of range(), names bound to Int literals)"""
    if isinstance(e, A.Num) and e.unit is None:
        return isinstance(e.value, int) and not isinstance(e.value, bool)
    if isinstance(e, A.Name):
        return e.id in ints
    if isinstance(e, A.Unary) and e.op in ("-", "+"):
        return _surely_int(e.operand, ints)
    if isinstance(e, A.Binary) and e.op in ("+", "-", "*", "//", "%"):
        return _surely_int(e.left, ints) and _surely_int(e.right, ints)
    if isinstance(e, A.Call) and isinstance(e.func, A.Name) and e.func.id == "len" and len(e.args) == 1:
        return True
    if isinstance(e, A.IfExpr):
        return _surely_int(e.a, ints) and _surely_int(e.b, ints)
    return False


def _int_names(body):
    """names that only ever hold Ints: range() loop variables and names bound only to Int literals / to Int
    expressions of such names (a fixed point)"""
    binds = {}
    for n in _walk_all(body):
        if isinstance(n, A.For):
            for t in n.targets:
                if isinstance(t, str):
                    rng = isinstance(n.iter, A.Call) and isinstance(n.iter.func, A.Name) and n.iter.func.id == "range" \
                        or isinstance(n.iter, A.Range)
                    binds.setdefault(t, []).append("range" if rng and len(n.targets) == 1 else None)
        elif isinstance(n, A.Let):
            for t in n.targets:
                if isinstance(t, str):
                    binds.setdefault(t, []).append(n.value if len(n.targets) == 1 else None)
        elif isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if isinstance(t, A.Name):
                    v = n.value if isinstance(n, A.Assign) else A.Binary(n.op, A.Name(t.id), n.value)
                    binds.setdefault(t.id, []).append(v if isinstance(n, A.Assign) or
                                                      n.op in ("+", "-", "*", "//", "%") else None)
    ints = set(binds)
    changed = True
    while changed:
        changed = False
        for k in list(ints):
            if not all(v == "range" or (v is not None and v != "range" and _surely_int(v, ints)) for v in binds[k]):
                ints.discard(k)
                changed = True
    return ints


def _has(node, kinds):
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, kinds):
            return True
        for f in getattr(n, "_fields", ()):
            v = getattr(n, f, None)
            if isinstance(v, A.AST):
                stack.append(v)
            elif isinstance(v, (list, tuple)):
                stack.extend(x for x in v if isinstance(x, A.AST))
    return False


def _rename(node, old, new):
    if isinstance(node, A.Name) and node.id == old:
        node.id = new
    for f in getattr(node, "_fields", ()):
        v = getattr(node, f, None)
        if isinstance(v, A.AST):
            _rename(v, old, new)
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, A.AST):
                    _rename(x, old, new)
    return node


def _root(t):
    while isinstance(t, A.Index):
        t = t.obj
    return t.id if isinstance(t, A.Name) else None


def _bare(e, name):
    """`name` appears in e other than indexed (name[i]) or given to len / sum / min / max"""
    ok = set()
    for n in _walk_all(e):
        if isinstance(n, A.Index) and isinstance(n.obj, A.Name):
            ok.add(id(n.obj))
        elif isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id in ("len", "sum", "min", "max"):
            ok.update(id(a) for a in n.args)
    return any(isinstance(n, A.Name) and n.id == name and id(n) not in ok for n in _walk_all(e))


def _stores_ok(body, name, ints=None):
    """Every plain store into list `name` (`name[i] = v`) puts a float there (an Int with `ints`: the names
    holding Ints), so a tensor holds exactly what the list would; and the name is never bound again to something
    else, or given a method call (append ...)."""
    for n in _walk_all(body):
        if isinstance(n, (A.Return, A.Yield)) and n.value is not None and _bare(n.value, name):
            return False                                # (given back: a list, not a tensor)
        if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id == name and n.name != "sort":
            return False                                # (xs.sort(): sorted in place by the native code)
        if isinstance(n, A.Assign):
            for t in [n.target] + list(n.more or []):
                if isinstance(t, A.Index) and _root(t) == name and \
                        not (_surely_int(n.value, ints) if ints is not None else _surely_float(n.value)):
                    return False
                if isinstance(t, A.Name) and t.id == name:
                    return False
        elif isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in ("len", "sum", "min", "max")) \
                and any(isinstance(a, A.Name) and a.id == name for a in n.args):
            return False                                # another function might store an Int into it
        elif isinstance(n, A.Let) and name in [x for x in n.targets if isinstance(x, str)] and n.value is not None \
                and not isinstance(n.value, A.ListComp):
            return False
    return True


def _walk_all(nodes):
    def flat(v):
        if isinstance(v, A.AST):
            yield v
        elif isinstance(v, (list, tuple)):
            for x in v:
                yield from flat(x)
    stack = list(flat(nodes))
    while stack:
        n = stack.pop()
        yield n
        for f in getattr(n, "_fields", ()):
            stack.extend(flat(getattr(n, f, None)))


_LC = [0]


def _comp_fill(st, body):
    """`let xs = [E(i) for i in range(n)]` (E surely a float) as `let xs = zeros(n)` and a loop that fills it."""
    if not (isinstance(st, A.Let) and len(st.targets) == 1 and isinstance(st.targets[0], str)):
        return None
    e = st.value
    if not (isinstance(e, A.ListComp) and not e.more and e.cond is None and len(e.targets) == 1
            and isinstance(e.targets[0], str)):
        return None
    it = e.iter
    if isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and len(it.args) == 1 \
            and not it.kwargs:
        n = it.args[0]
    elif isinstance(it, A.Range) and _const(it.start) == 0 and not it.inclusive:
        n = it.end
    else:
        return None
    ints = None
    if _has(e.elem, (A.ListComp, A.Lambda, A.GenExp, A.DictComp, A.SetComp, A.NamedExpr, A.YieldExpr, A.Await)):
        return None
    if not _surely_float(e.elem):
        ints = _int_names(body) | {e.targets[0]}
        if not _surely_int(e.elem, ints):
            return None
    name = st.targets[0]
    if not _stores_ok(body, name, ints):
        return None
    _LC[0] += 1
    iv = f"__lc{_LC[0]}"
    kw = dict(line=st.line, col=st.col)
    elem = _rename(copy.deepcopy(e.elem), e.targets[0], iv)
    dt = [] if ints is None else [("dtype", A.Str("i64", **kw))]
    let = A.Let([name], st.type, A.Call(A.Name("zeros", **kw), [n], dt, **kw), st.mutable, **kw)
    fill = A.For([iv], A.Call(A.Name("range", **kw), [n], [], **kw),
                 [A.Assign(A.Index(A.Name(name, **kw), A.Name(iv, **kw), **kw), elem, None, **kw)],
                 None, None, None, None, **kw)
    return [let, fill]


def _appends(stmts, name, out):
    """the `name.append(E)` statements of a loop body (inside ifs, not inner loops), or None when `name` is used
    there any other way"""
    for st in stmts:
        if isinstance(st, A.ExprStmt) and isinstance(st.expr, A.Call) and isinstance(st.expr.func, A.Attr) and \
                isinstance(st.expr.func.obj, A.Name) and st.expr.func.obj.id == name:
            if st.expr.func.name != "append" or len(st.expr.args) != 1 or st.expr.kwargs or \
                    any(isinstance(x, A.Name) and x.id == name for x in _walk_all(st.expr.args)):
                return None
            out.append(st)
        elif isinstance(st, A.If):
            for c, b in st.branches:
                if any(isinstance(x, A.Name) and x.id == name for x in _walk_all(c)) or _appends(b, name, out) is None:
                    return None
            if st.else_body and _appends(st.else_body, name, out) is None:
                return None
        elif any(isinstance(x, A.Name) and x.id == name for x in _walk_all(st)):
            return None
    return out


def _replace_appends(stmts, ids, buf, cnt, kw):
    """xs.append(E) -> buf[cnt] = E; cnt += 1 (in these statements and their ifs)"""
    out = []
    for st in stmts:
        if id(st) in ids:
            out.append(A.Assign(A.Index(A.Name(buf, **kw), A.Name(cnt, **kw), **kw), st.expr.args[0], None, **kw))
            out.append(A.AugAssign(A.Name(cnt, **kw), "+", A.Num(1, "1", None, **kw), **kw))
            continue
        if isinstance(st, A.If):
            st.branches = [(c, _replace_appends(b, ids, buf, cnt, kw)) for c, b in st.branches]
            if st.else_body:
                st.else_body = _replace_appends(st.else_body, ids, buf, cnt, kw)
        out.append(st)
    return out


def _append_fill(stmts, k, body):
    """`var xs = []` then `for i in range(...)` whose body only appends to xs (under ifs too): a tensor as large as
    the loop, filled from the front, and xs its filled part (`buf[0:count]`). Floats or Ints only, as decided by
    the appended expressions; xs then only read (or set to the same type) later."""
    st = stmts[k]
    if not (isinstance(st, A.Let) and len(st.targets) == 1 and isinstance(st.targets[0], str) and
            isinstance(st.value, A.ListLit) and not st.value.items and st.type is None) or k + 1 >= len(stmts):
        return None
    loop = stmts[k + 1]
    name = st.targets[0]
    if not (isinstance(loop, A.For) and len(loop.targets) == 1 and isinstance(loop.targets[0], str) and
            not loop.else_body and not loop.parallel and not loop.is_async):
        return None
    it = loop.iter
    if isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and not it.kwargs and \
            len(it.args) in (1, 2):
        lo, hi = (None, it.args[0]) if len(it.args) == 1 else (it.args[0], it.args[1])
    elif isinstance(it, A.Range) and not it.inclusive:
        lo, hi = it.start, it.end
    else:
        return None
    if _has(loop.body, (A.Break, A.Continue, A.Return, A.Yield, A.YieldExpr, A.Try, A.Lambda, A.FnDef, A.For,
                        A.While)):
        return None
    apps = _appends(loop.body, name, [])
    if not apps:
        return None
    vals = [a.expr.args[0] for a in apps]
    ints = None
    if not all(_surely_float(v) for v in vals):
        ints = _int_names(body)
        if not all(_surely_int(v, ints) for v in vals):
            return None
    rest = stmts[k + 2:]
    if not _stores_ok(rest, name, ints):
        return None
    _LC[0] += 1
    buf, cnt = f"__ab{_LC[0]}", f"__ak{_LC[0]}"
    kw = dict(line=st.line, col=st.col)
    size = hi if lo is None else A.Binary("-", copy.deepcopy(hi), copy.deepcopy(lo), **kw)
    size = A.Call(A.Name("max", **kw), [size, A.Num(0, "0", None, **kw)], [], **kw)
    dt = [] if ints is None else [("dtype", A.Str("i64", **kw))]
    loop.body = _replace_appends(loop.body, {id(a) for a in apps}, buf, cnt, kw)
    return [A.Let([buf], None, A.Call(A.Name("zeros", **kw), [size], dt, **kw), True, **kw),
            A.Let([cnt], None, A.Num(0, "0", None, **kw), True, **kw),
            loop,
            A.Let([name], None, A.Index(A.Name(buf, **kw), A.Slice(A.Num(0, "0", None, **kw), A.Name(cnt, **kw),
                                                                     None, **kw), **kw), st.mutable, **kw)]


def _blocks(stmts, body):
    out = []
    k = 0
    while k < len(stmts):
        st = stmts[k]
        r = _append_fill(stmts, k, body)
        if r is not None:
            out.extend(r)
            k += 2
            continue
        k += 1
        r = _comp_fill(st, body)
        if r is not None:
            out.extend(r)
            continue
        if isinstance(st, A.If):
            st.branches = [(c, _blocks(b, body)) for c, b in st.branches]
            if st.else_body:
                st.else_body = _blocks(st.else_body, body)
        elif isinstance(st, (A.While, A.For)):
            st.body = _blocks(st.body, body)
        out.append(st)
    return out


# ------------------------------------------------------------------------------------- loops with an `else`
def _mark_breaks(stmts, flag, kw):
    """this loop's own `break`s (not those of loops or functions inside it) also set flag"""
    out = []
    for st in stmts:
        if isinstance(st, A.Break):
            out.append(A.Assign(A.Name(flag, **kw), A.Bool(True, **kw), None, **kw))
            out.append(st)
            continue
        if isinstance(st, A.If):
            st.branches = [(c, _mark_breaks(b, flag, kw)) for c, b in st.branches]
            if st.else_body:
                st.else_body = _mark_breaks(st.else_body, flag, kw)
        elif isinstance(st, A.Try):
            st.body = _mark_breaks(st.body, flag, kw)
            st.handlers = [(k, n, _mark_breaks(b, flag, kw)) for k, n, b in st.handlers]
            if st.else_body:
                st.else_body = _mark_breaks(st.else_body, flag, kw)
            if st.final_body:
                st.final_body = _mark_breaks(st.final_body, flag, kw)
        elif isinstance(st, A.With):
            st.body = _mark_breaks(st.body, flag, kw)
        elif isinstance(st, A.Match):
            st.cases = [(p, g, _mark_breaks(b, flag, kw)) for p, g, b in st.cases]
        out.append(st)
    return out


def _loop_else(stmts, counter):
    """`for` / `while` ... `else`: the else part runs when the loop ends without `break`. The machine-code
    compiler has no such loop, so it gets `var no_break = true`, the loop (each `break` clears the flag first)
    and `if no_break: <else part>`: the same steps in the same order."""
    out = []
    for st in stmts:
        if isinstance(st, A.If):
            st.branches = [(c, _loop_else(b, counter)) for c, b in st.branches]
            if st.else_body:
                st.else_body = _loop_else(st.else_body, counter)
        elif isinstance(st, A.Try):
            st.body = _loop_else(st.body, counter)
            st.handlers = [(k, n, _loop_else(b, counter)) for k, n, b in st.handlers]
            if st.else_body:
                st.else_body = _loop_else(st.else_body, counter)
            if st.final_body:
                st.final_body = _loop_else(st.final_body, counter)
        elif isinstance(st, A.With):
            st.body = _loop_else(st.body, counter)
        elif isinstance(st, A.Match):
            st.cases = [(p, g, _loop_else(b, counter)) for p, g, b in st.cases]
        elif isinstance(st, (A.For, A.While)):
            st.body = _loop_else(st.body, counter)
            if st.else_body:
                counter[0] += 1
                kw = {"line": st.line, "col": st.col}
                flag = f"__broke_{counter[0]}"
                els = _loop_else(st.else_body, counter)
                st.else_body = None
                st.body = _mark_breaks(st.body, flag, kw)
                out.append(A.Let([flag], None, A.Bool(False, **kw), True, **kw))
                out.append(st)
                out.append(A.If([(A.Unary("not", A.Name(flag, **kw), **kw), els)], None, **kw))
                continue
        out.append(st)
    return out


def lower(fndef):
    """A rewritten copy of a function definition for the native compiler (the original is left untouched)."""
    try:
        fd = copy.deepcopy(fndef)
        if isinstance(fd.body, list):
            fd.body = _loop_else(fd.body, [0])
            fd.body = _blocks(fd.body, fd.body)
        return _rewrite(fd)
    except Exception:                                   # noqa: BLE001 - never block a call because of this
        return fndef


# ------------------------------------------------------------------------------------------- list arguments
def as_array(v):
    """A tensor for a list (or nested lists) made only of numbers with a rectangular shape, else None."""
    if not isinstance(v, list) or not v:
        return None
    try:
        a = np.array(v)
    except (ValueError, TypeError):
        return None
    if a.dtype == object or a.dtype.kind not in "fiub" or a.ndim > 8:
        return None
    if a.dtype.kind == "b":
        return a
    if a.dtype.kind in "iu":
        if any(isinstance(x, float) for x in _leaves(v)):
            a = a.astype(np.float64)
        else:
            a = a.astype(np.int64)
    else:
        a = a.astype(np.float64)
    return a


def _leaves(v):
    stack = [v]
    while stack:
        x = stack.pop()
        if isinstance(x, list):
            stack.extend(x)
        else:
            yield x


def write_back(lst, arr):
    """Copy a tensor's values back into the nested list it was made from (the caller's list changes in place)."""
    if arr.ndim == 1:
        conv = float if arr.dtype.kind == "f" else (bool if arr.dtype.kind == "b" else int)
        for i, x in enumerate(arr.tolist()):
            if lst[i] != x or type(lst[i]) is not type(x):
                lst[i] = conv(x)
        return
    for i in range(arr.shape[0]):
        write_back(lst[i], arr[i])


# ------------------------------------------------------------------------------------------- automatic parallel loops
_PAR_CALLS = {"sqrt", "abs", "min", "max", "len", "float", "int", "range", "exp", "log", "sin", "cos", "tan", "floor",
              "ceil", "atan2", "hypot", "pow"}


def _names_in(node):
    return [n for n in _walk_all(node) if isinstance(n, A.Name)]


def _declared(body):
    out = set()
    for n in _walk_all(body):
        if isinstance(n, A.Let):
            out.update(t for t in n.targets if isinstance(t, str))
        elif isinstance(n, A.For):
            out.update(t for t in n.targets if isinstance(t, str))
        elif isinstance(n, (A.ListComp, A.SetComp, A.DictComp, A.GenExp)):
            out.update(t for t in n.targets if isinstance(t, str))
    return out


def _par_ok(loop, ints, made_here):
    """the loop's iterations are independent: each one sets only its own locals, items [i] of arrays the function
    made, and adds to Int totals it never reads, so running them on several threads gives the same results (Int
    additions in any order, and the same items)"""
    if loop.parallel or loop.else_body or loop.is_async or len(loop.targets) != 1 or \
            not isinstance(loop.targets[0], str):
        return False
    it = loop.iter
    if not (isinstance(it, A.Call) and isinstance(it.func, A.Name) and it.func.id == "range" and not it.kwargs
            and 1 <= len(it.args) <= 2 or isinstance(it, A.Range) and not it.inclusive):
        return False
    iv = loop.targets[0]
    body = loop.body
    # (a loop without an inner loop too: apsi_parallel runs the first chunks on this thread and wakes the others
    # only when work is left after 30 us, so a short loop costs no thread wake-up)
    if not any(isinstance(n, (A.For, A.While)) for n in _walk_all(body)) and os.environ.get("APSI_PAR_FLAT") == "0":
        return False
    for n in _walk_all(body):
        if isinstance(n, (A.Return, A.Yield, A.YieldExpr, A.Try, A.Raise, A.FnDef, A.Lambda, A.Await, A.Global,
                          A.With, A.Assert)):
            return False
        if isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in _PAR_CALLS):
            return False
    # break / continue only inside inner loops
    def loose(stmts, inner):
        for st in stmts:
            if isinstance(st, (A.Break, A.Continue)) and not inner:
                return True
            if isinstance(st, (A.For, A.While)):
                if loose(st.body, True):
                    return True
            elif isinstance(st, A.If):
                if any(loose(b, inner) for _, b in st.branches) or (st.else_body and loose(st.else_body, inner)):
                    return True
        return False
    if loose(body, False):
        return False
    local = _declared(body)
    totals = {}
    for n in _walk_all(body):
        if isinstance(n, (A.Assign, A.AugAssign)):
            ts = [n.target] + list(getattr(n, "more", None) or [])
            flat = []
            for t in ts:
                flat.extend(t.items if isinstance(t, A.TupleLit) else [t])
            for t in flat:
                if isinstance(t, A.Name):
                    if t.id in local and t.id != iv:
                        continue
                    if isinstance(n, A.AugAssign) and n.op in ("+", "-") and t.id in ints and t.id != iv:
                        totals[t.id] = totals.get(t.id, 0) + 1
                        continue
                    return False
                if isinstance(t, A.Index) and isinstance(t.obj, A.Name) and isinstance(t.index, A.Name) and \
                        t.index.id == iv and t.obj.id in made_here and t.obj.id not in local:
                    arr = t.obj.id
                    # every use of the array in the loop: its item [i]
                    for m in _walk_all(body):
                        if isinstance(m, A.Index) and isinstance(m.obj, A.Name) and m.obj.id == arr and \
                                not (isinstance(m.index, A.Name) and m.index.id == iv):
                            return False
                    uses = [m for m in _names_in(body) if m.id == arr]
                    idx = [m for m in _walk_all(body) if isinstance(m, A.Index) and isinstance(m.obj, A.Name)
                           and m.obj.id == arr]
                    if len(uses) != len(idx):
                        return False
                    continue
                return False
    for name, k in totals.items():                   # a total is never read inside the loop
        if sum(1 for m in _names_in(body) if m.id == name) != k:
            return False
    return True


def auto_parallel(fd):
    """marks the outermost loops whose iterations are independent (_par_ok) as `parallel for`; True when any"""
    if not isinstance(fd.body, list):
        return False
    ints = _int_names(fd.body)
    made_here = set()                                 # arrays the function makes itself (no other name for them)
    for n in _walk_all(fd.body):
        if isinstance(n, A.Let) and len(n.targets) == 1 and isinstance(n.targets[0], str) and \
                isinstance(n.value, (A.ListComp, A.Call, A.Binary, A.ListLit)):
            v = n.value
            fresh = isinstance(v, A.ListComp) or isinstance(v, A.ListLit) or \
                isinstance(v, A.Call) and isinstance(v.func, A.Name) and v.func.id in ("zeros", "ones", "full") or \
                isinstance(v, A.Binary) and v.op == "*" and isinstance(v.left, A.ListLit)
            if fresh:
                made_here.add(n.targets[0])
    for n in _walk_all(fd.body):                      # (bound again to something else: not certain)
        if isinstance(n, A.Assign):
            for t in [n.target] + list(n.more or []):
                for x in (t.items if isinstance(t, A.TupleLit) else [t]):
                    if isinstance(x, A.Name):
                        made_here.discard(x.id)
    done = [False]

    def visit(stmts):                                 # (loops not inside another loop: one dispatch per call)
        for st in stmts:
            if isinstance(st, A.For) and _par_ok(st, ints, made_here):
                st.parallel = True
                done[0] = True
                continue
            if isinstance(st, A.If):
                for _, b in st.branches:
                    visit(b)
                if st.else_body:
                    visit(st.else_body)
    visit(fd.body)
    return done[0]
