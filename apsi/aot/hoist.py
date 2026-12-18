"""Top-level loops as functions: a script's loops run at native speed.

Code at the top of a program works on module variables, which live boxed in the module's table: a loop there runs
tens of times slower than the same loop in a function, whose variables are machine words. A top-level `for` or
`while` whose variables no function reads or writes becomes a function of the module variables it uses, called in
its place; the ones it changes are given back and assigned. What the program does is the same: the same values,
the same order, the same errors at the same lines.
"""
from .. import ast as A

_NO = (A.Return, A.Yield, A.YieldExpr, A.Await, A.Global, A.FnDef, A.Lambda, A.ClassDef, A.StructDef, A.NamedExpr,
       A.Del, A.Use, A.Import, A.Evolve, A.Deriv, A.Declare, A.Test)


def _walk(node):
    """every node under node (lists, tuples and AST fields), node first"""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (list, tuple)):
            stack.extend(reversed(n))
            continue
        if not isinstance(n, A.AST):
            continue
        yield n
        for f in n._fields:
            v = getattr(n, f, None)
            if isinstance(v, (list, tuple, A.AST)):
                stack.append(v)


def _names(node):
    return {n.id for n in _walk(node) if isinstance(n, A.Name)}


def _targets(t, out):
    if isinstance(t, str):
        out.add(t)
    elif isinstance(t, A.Name):
        out.add(t.id)
    elif isinstance(t, (A.TupleLit, A.ListLit)):
        for x in t.items:
            _targets(x, out)


def _written(node):
    """the plain names a loop assigns (not its own `let` / `var`, which live inside it)"""
    w, local = set(), set()
    for n in _walk(node):
        if isinstance(n, A.Assign):
            _targets(n.target, w)
            for m in n.more or []:
                _targets(m, w)
        elif isinstance(n, A.AugAssign):
            _targets(n.target, w)
        elif isinstance(n, A.Let):
            for t in n.targets if isinstance(n.targets, list) else [n.targets]:
                _targets(t, local)
        elif isinstance(n, A.For):
            for t in n.targets if isinstance(n.targets, list) else [n.targets]:
                _targets(t, local)
    return w, local


def hoist_loops(prog):
    """rewrite prog.body in place; returns how many loops became functions"""
    if not isinstance(prog, A.Program):
        return 0
    in_fns = set()
    for st in prog.body:                      # names any function, method or lambda can see
        for n in _walk(st):
            if isinstance(n, (A.FnDef, A.Lambda, A.ClassDef, A.StructDef)):
                in_fns |= _names(n.body if not isinstance(n, A.StructDef) else n.methods)
    declared, out, k = set(), [], 0
    for st in prog.body:
        if isinstance(st, A.Let):
            for t in st.targets if isinstance(st.targets, list) else [st.targets]:
                _targets(t, declared)
        ok = isinstance(st, (A.For, A.While)) and not getattr(st, "is_async", False) and \
            not getattr(st, "parallel", False) and not any(isinstance(n, _NO) for n in _walk(st))
        if ok:
            written, local = _written(st)
            written -= local
            used = (_names(st) & declared) - local
            if not written <= declared or written & in_fns or not used:
                ok = False
        if not ok:
            out.append(st)
            continue
        k += 1
        params = sorted(used | written)
        name = f"__toplevel_loop_{k}"
        line, col = st.line, st.col
        back = sorted(written)
        body = [st]
        if len(back) == 1:                        # (one value: given back as it is, so the function stays native)
            body.append(A.Return(A.Name(back[0], line=line, col=col), line=line, col=col))
        elif back:
            body.append(A.Return(A.ListLit([A.Name(w, line=line, col=col) for w in back], line=line, col=col),
                                 line=line, col=col))
        fn = A.FnDef(name, None, [A.Param(p, None, None, None, line=line, col=col) for p in params], None, body,
                     False, [], False, line=line, col=col)
        call = A.Call(A.Name(name, line=line, col=col), [A.Name(p, line=line, col=col) for p in params], [],
                      line=line, col=col)
        out.append(fn)
        if len(back) == 1:
            out.append(A.Assign(A.Name(back[0], line=line, col=col), call, None, line=line, col=col))
        elif back:
            tmp = f"__toplevel_back_{k}"
            out.append(A.Let([tmp], None, call, False, line=line, col=col))
            for j, w in enumerate(back):
                out.append(A.Assign(A.Name(w, line=line, col=col),
                                    A.Index(A.Name(tmp, line=line, col=col), A.Num(j, str(j), None, line=line, col=col),
                                            line=line, col=col), None, line=line, col=col))
        else:
            out.append(A.ExprStmt(call, line=line, col=col))
    prog.body[:] = out
    return k
