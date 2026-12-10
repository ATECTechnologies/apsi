"""Speed hints: loops that compute what a built-in function already does, many times faster.

`apsi check` and `apsi build` print one line for each such loop, naming the function to call instead. Loops the
compiler replaces itself (a matrix product, a matrix times a vector: apsi/idioms.py) and loops inside @native or
@gpu functions (compiled to machine code anyway) get no hint. A hint never changes what a program does.

    apsi check app.apsi
    app.apsi:12:5: hint: this loop computes a softmax; softmax(x, axis=-1) is one fused pass (CPU and GPU)
"""
from . import ast as A

SOFTMAX = "this loop computes a softmax; softmax(x, axis=-1) is one fused pass on the processor and on the card"
LAYERNORM = ("this loop normalises by the mean and the spread (a layer norm); layer_norm(x) or "
             "(x - mean(x, axis=-1, keepdims=true)) / sqrt(var(x, axis=-1, keepdims=true) + eps) works on whole tensors")
CONV = ("this loop nest slides a window over an array (a convolution); conv2d (use nn) runs it as matrix "
        "products on every core or on the card")
MATMUL = "this loop nest multiplies matrices; a @ b runs on the tuned product kernel (all cores, or the card)"
REDUCE = "this loop adds up a tensor element by element; sum(x) (or sum(a * b), dot(a, b)) works on the whole tensor"
PARALLEL = ("this parallel for cannot become machine code (it calls a function or uses values native code does not "
            "take, or assigns names other than one += total), so it runs one iteration at a time; with tensors, "
            "numbers and one += total it runs on every core")
MAP = ("this loop sets every element from the same expression; one whole-tensor expression (y = f(x)) or @native "
       "on the function avoids a step of the interpreter per element")


def _walk(n):
    from .native.compiler import _walk as w
    return w(n if isinstance(n, list) else [n])


def _calls(nodes, names):
    return any(isinstance(n, A.Call) and isinstance(n.func, A.Name) and n.func.id in names for n in _walk(nodes))


def _loops_depth(s):
    """How many `for` loops are nested at the top of s (each the only loop of its parent's body)."""
    d = 0
    while isinstance(s, A.For):
        d += 1
        inner = [x for x in s.body if isinstance(x, A.For)]
        if len(inner) != 1:
            break
        s = inner[0]
    return d


def _loop_vars(s):
    out = set()
    for n in _walk(s):
        if isinstance(n, A.For):
            out |= {t for t in n.targets if isinstance(t, str)}
    return out


def _index_sums(nodes, vars_):
    """Whether an index is a sum of two loop variables (x[i + k]): a sliding window."""
    for n in _walk(nodes):
        if isinstance(n, A.Index):
            items = n.index.items if isinstance(n.index, A.TupleLit) else [n.index]
            for it in items:
                if isinstance(it, A.Binary) and it.op in ("+", "-"):
                    names = {x.id for x in _walk(it) if isinstance(x, A.Name)}
                    if len(names & vars_) >= 2:
                        return True
    return False


def _augs(nodes):
    return [n for n in _walk(nodes) if isinstance(n, A.AugAssign) and n.op == "+"]


def _uses_var(e, v):
    """Whether e indexes an array with the loop variable v (x[i], x[i, j])."""
    for n in _walk(e):
        if isinstance(n, A.Index):
            items = n.index.items if isinstance(n.index, A.TupleLit) else [n.index]
            if any(isinstance(x, A.Name) and x.id == v for x in items):
                return True
    return False


def _is_indexed(e):
    return any(isinstance(n, A.Index) for n in _walk(e))


def _divided_by(nodes, name):
    return any(isinstance(n, A.Binary) and n.op == "/" and isinstance(n.right, A.Name) and n.right.id == name
               for n in _walk(nodes))


def _softmax(body):
    """s += exp(...) into a scalar, and something divided by s."""
    for a in _augs(body):
        if isinstance(a.target, A.Name) and isinstance(a.value, A.Call) and isinstance(a.value.func, A.Name) \
                and a.value.func.id == "exp" and _is_indexed(a.value) and _divided_by(body, a.target.id):
            return True
    return False


def _squared_diff(e):
    if isinstance(e, A.Binary) and e.op == "**" and isinstance(e.right, A.Num) and e.right.value == 2:
        e = e.left
        return isinstance(e, A.Binary) and e.op == "-" and _is_indexed(e)
    if isinstance(e, A.Binary) and e.op == "*" and repr(e.left) == repr(e.right):
        return isinstance(e.left, A.Binary) and e.left.op == "-" and _is_indexed(e.left)
    return False


def _layernorm(body):
    """A sum of the values, a sum of squared differences from a mean, and a sqrt: normalising a row."""
    augs = _augs(body)
    plain = any(isinstance(a.target, A.Name) and isinstance(a.value, A.Index) for a in augs)
    sq = any(isinstance(a.target, A.Name) and _squared_diff(a.value) for a in augs)
    return plain and sq and _calls(body, {"sqrt"})


def loop_hint(s):
    """The hint for one top-level loop statement, or None."""
    from .idioms import match_gemm, match_gemv, match_reduce
    if not isinstance(s, A.For) or s.is_async:
        return None
    if match_gemm(s) is not None or match_gemv(s) is not None or match_reduce(s) is not None:
        return None                                   # replaced by the compiler already
    body = s.body
    vars_ = _loop_vars(s)
    if _softmax(body):
        return SOFTMAX
    if _layernorm(body):
        return LAYERNORM
    depth = _loops_depth(s)
    augs = _augs(body)
    prods = [a for a in augs if isinstance(a.value, A.Binary) and a.value.op == "*" and _is_indexed(a.value.left)
             and _is_indexed(a.value.right)]
    if depth >= 3 and prods and _index_sums(body, vars_):
        return CONV
    if depth >= 3 and prods:
        return MATMUL
    counted = isinstance(s.iter, A.Range) or (isinstance(s.iter, A.Call) and isinstance(s.iter.func, A.Name)
                                              and s.iter.func.id == "range")
    if not counted:
        return None
    if depth == 1 and len(body) == 1 and isinstance(body[0], A.AugAssign) and body[0].op == "+" \
            and isinstance(body[0].target, A.Name) and _uses_var(body[0].value, s.targets[0]) \
            and not _calls(body, {"print"}):
        return REDUCE
    if depth == 1 and len(body) == 1 and isinstance(body[0], A.Assign) and isinstance(body[0].target, A.Index) \
            and _uses_var(body[0].value, s.targets[0]) and _uses_var(body[0].target, s.targets[0]) \
            and not any(isinstance(n, A.Call) and not (isinstance(n.func, A.Name) and n.func.id in _PURE)
                        for n in _walk(body[0].value)):
        return MAP
    return None


_PURE = {"sqrt", "exp", "log", "sin", "cos", "tan", "tanh", "abs", "min", "max", "floor", "ceil", "float"}


def _compiled(fd):
    for d in fd.decorators or []:
        f = d.func if isinstance(d, A.Call) else d
        if isinstance(f, A.Name) and f.id in ("native", "gpu"):
            return True
    return False


def _machine_code(fd, body):
    """A top-level function the build makes machine code of by itself (typed or guessed parameters): its loops are
    fast already, so no hint about them."""
    if fd.decorators or not fd.params or fd not in body:
        return False
    if all(getattr(p, "type", None) is not None for p in fd.params):
        return True
    from .aot.llvm_native import guess_kinds
    return guess_kinds(fd, body) is not None


def hints(prog):
    """[(line, col, message)] for a parsed program."""
    out = []

    def visit(stmts):
        if not isinstance(stmts, list):
            return
        for s in stmts:
            if isinstance(s, A.FnDef):
                if not _compiled(s) and not s.is_expr and not _machine_code(s, prog.body):
                    visit(s.body)
                continue
            if isinstance(s, A.For) and s.parallel:
                from .aot.native_loops import analyse
                from .aot.llvm_native import program_table
                if analyse(s, program_table(prog.body)) is None:
                    out.append((s.line, s.col, PARALLEL))
                continue
            if isinstance(s, A.For):
                h = loop_hint(s)
                if h is not None:
                    out.append((s.line, s.col, h))
                    continue
                visit(s.body)
                continue
            for attr in ("body", "else_body", "orelse"):
                sub = getattr(s, attr, None)
                if isinstance(sub, list):
                    visit([x for x in sub if isinstance(x, A.AST)])
            for m in getattr(s, "methods", None) or []:
                if isinstance(m, A.FnDef) and not _compiled(m) and not m.is_expr:
                    visit(m.body)
    visit(prog.body)
    return out


def lines_for(path, src=None):
    """The hint lines of a file (`path:line:col: hint: ...`); [] when it cannot be read or parsed."""
    try:
        from .parser import parse
        if src is None:
            with open(path, encoding="utf-8-sig") as fh:
                src = fh.read()
        return [f"{path}:{ln}:{col}: hint: {msg}" for ln, col, msg in hints(parse(src))]
    except Exception:                                 # noqa: BLE001 - a hint is never worth an error
        return []
