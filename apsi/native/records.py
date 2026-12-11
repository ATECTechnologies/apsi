"""Struct values inside machine code: scalar replacement.

A function that makes a struct (`let p = P(a, b)`) and only reads or sets its fields (`p.x`, `p.x = v`) and
calls its plain methods (`p.norm2()`, whose body reads `self.field` only) never needs the object itself: each
field becomes a local variable (`p__x`), and each method a function of the fields (`__P_norm2(x, y)`). The
rewritten copy is what the native compiler sees; the original definition is left untouched, and the ordinary
body still runs when the machine code cannot (other argument types, errors).
"""

import copy

from .. import ast as A


def _children(n):
    for f in getattr(n, "_fields", ()):
        v = getattr(n, f, None)
        if isinstance(v, A.AST):
            yield v
        elif isinstance(v, (list, tuple)):
            for x in v:
                if isinstance(x, A.AST):
                    yield x
                elif isinstance(x, (list, tuple)):
                    for y in x:
                        if isinstance(y, A.AST):
                            yield y
                        elif isinstance(y, (list, tuple)):
                            for z in y:
                                if isinstance(z, A.AST):
                                    yield z


def _walk(nodes, parent=None):
    """(node, parent) pairs"""
    stack = [(n, parent) for n in (nodes if isinstance(nodes, list) else [nodes])]
    while stack:
        n, p = stack.pop()
        yield n, p
        for c in _children(n):
            stack.append((c, n))


def _const_default(e):
    if isinstance(e, A.Num) and e.unit is None:
        return True
    if isinstance(e, A.Unary) and e.op == "-":
        return _const_default(e.operand)
    return isinstance(e, A.Bool)


def _plain_method(m, fields):
    """a method whose body uses `self` only to read fields (and takes plain parameters)"""
    if m.decorators or m.is_async or m.shape_params or not m.params or m.params[0].name != "self":
        return False
    for p in m.params[1:]:
        if p.star or p.default is not None:
            return False
    body = m.body if isinstance(m.body, list) else [m.body]
    for n, par in _walk(body):
        if isinstance(n, A.Name) and n.id == "self":
            if not (isinstance(par, A.Attr) and par.obj is n and par.name in fields):
                return False
        if isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if isinstance(t, A.Attr) and isinstance(t.obj, A.Name) and t.obj.id == "self":
                    return False
        if isinstance(n, (A.FnDef, A.Lambda)):
            return False
    return True


def structs_of(prog_body):
    """{name: StructDef} of the program's top-level structs"""
    return {s.name: s for s in prog_body if isinstance(s, A.StructDef)}


def scalarize(fd, structs):
    """(rewritten copy of fd, {name: FnDef of a method as a function of the fields}); (fd, {}) when no struct
    value qualifies"""
    if not structs or not isinstance(fd.body, list):
        return fd, {}
    params = {p.name for p in fd.params}
    lets, binds = {}, {}
    for n, _ in _walk(fd.body):
        if isinstance(n, A.Let):
            for t in n.targets:
                if isinstance(t, str):
                    binds[t] = binds.get(t, 0) + 1
            if len(n.targets) == 1 and isinstance(n.targets[0], str) and isinstance(n.value, A.Call) and \
                    isinstance(n.value.func, A.Name) and n.value.func.id in structs and n.type is None:
                lets[n.targets[0]] = n
        elif isinstance(n, (A.Assign, A.AugAssign)):
            for t in [n.target] + list(getattr(n, "more", None) or []):
                if isinstance(t, A.Name):
                    binds[t.id] = binds.get(t.id, 0) + 2
        elif isinstance(n, A.For):
            for t in n.targets:
                if isinstance(t, str):
                    binds[t] = binds.get(t, 0) + 2
    cands = {}
    for name, let in lets.items():
        sd = structs[let.value.func.id]
        if binds.get(name) != 1 or name in params or let.value.func.id in binds or let.value.func.id in params:
            continue
        fields = [f.name for f in sd.fields]
        if any(f.default is not None and not _const_default(f.default) for f in sd.fields):
            continue
        call = let.value
        if len(call.args) > len(fields) or any(k not in fields for k, _ in call.kwargs) or \
                any(isinstance(a, A.Starred) for a in call.args) if hasattr(A, "Starred") else False:
            continue
        given = set(fields[:len(call.args)]) | {k for k, _ in call.kwargs}
        if any(f.name not in given and f.default is None for f in sd.fields):
            continue
        methods = {m.name: m for m in sd.methods if _plain_method(m, set(fields))}
        ok = True
        for n, par in _walk(fd.body):
            if isinstance(n, A.Name) and n.id == name:
                if isinstance(par, A.Attr) and par.obj is n and (par.name in fields or par.name in methods):
                    continue
                ok = False
                break
        if not ok:
            continue
        # a method name only as a call's function; a field never called
        for n, par in _walk(fd.body):
            if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id == name:
                called = isinstance(par, A.Call) and par.func is n
                if (n.name in methods) != called or (n.name in fields and n.name in methods):
                    ok = False
                    break
        if ok:
            cands[name] = (sd, fields, methods, let)
    if not cands:
        return fd, {}
    new = copy.deepcopy(fd)
    extra = {}
    for name, (sd, fields, methods, _) in cands.items():
        for m in methods.values():
            fn = f"__{sd.name}_{m.name}"
            if fn not in extra:
                extra[fn] = _method_fn(m, fields, fn)
    _rewrite_block(new.body, cands, structs)
    return new, extra


def _method_fn(m, fields, fname):
    mm = copy.deepcopy(m)

    def hook(n):
        if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id == "self":
            return A.Name(f"__self_{n.name}", line=n.line, col=n.col)
        return None
    body = _tx(mm.body, hook)
    params = [A.Param(f"__self_{f}", None, None, None) for f in fields] + list(mm.params[1:])
    return A.FnDef(fname, None, params, mm.ret, body, mm.is_expr, [], False, line=m.line, col=m.col)


def _tx(v, hook, expand=None):
    """a rebuilt copy of v (an AST node, list or tuple): hook(node) may give a replacement node; expand(stmt) may
    give a list of statements in place of one statement of a list"""
    if isinstance(v, A.AST):
        r = hook(v)
        if r is not None:
            return r
        for f in v._fields:
            setattr(v, f, _tx(getattr(v, f, None), hook, expand))
        return v
    if isinstance(v, list):
        out = []
        for x in v:
            e = expand(x) if expand is not None and isinstance(x, A.AST) else None
            if e is not None:
                out.extend(_tx(y, hook, expand) for y in e)
            else:
                out.append(_tx(x, hook, expand))
        return out
    if isinstance(v, tuple):
        return tuple(_tx(x, hook, expand) for x in v)
    return v


def _rewrite_block(stmts, cands, structs):
    def hook(n):
        if isinstance(n, A.Call) and isinstance(n.func, A.Attr) and isinstance(n.func.obj, A.Name) and \
                n.func.obj.id in cands and n.func.name in cands[n.func.obj.id][2]:
            name = n.func.obj.id
            sd, fields, _, _ = cands[name]
            args = [A.Name(f"{name}__{f}", line=n.line, col=n.col) for f in fields] + \
                [_tx(a, hook) for a in n.args]
            return A.Call(A.Name(f"__{sd.name}_{n.func.name}", line=n.line, col=n.col), args, [],
                          line=n.line, col=n.col)
        if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id in cands:
            return A.Name(f"{n.obj.id}__{n.name}", line=n.line, col=n.col)
        return None

    def expand(st):
        if not (isinstance(st, A.Let) and len(st.targets) == 1 and st.targets[0] in cands and
                isinstance(st.value, A.Call)):
            return None
        name = st.targets[0]
        sd, fields, _, _ = cands[name]
        call = st.value
        vals = list(zip(fields, call.args)) + list(call.kwargs)
        given = {f for f, _ in vals}
        for f in sd.fields:
            if f.name not in given:
                vals.append((f.name, copy.deepcopy(f.default)))
        return [A.Let([f"{name}__{f}"], None, v, True, line=st.line, col=st.col) for f, v in vals]
    stmts[:] = _tx(stmts, hook, expand)
