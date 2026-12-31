"""Speed for converted code (`apsi convert` from C, C++ and Fortran).

A converted program is first written to be right; this pass then makes its number-crunching functions fast,
without changing what they compute:

- a list made at a fixed size (`var a = [0.0] * (n)`) that the function only indexes and measures becomes a
  tensor (`zeros(n)`): one block of machine numbers instead of a list of objects;
- a function of numbers (Int, Float, Bool parameters and result, tensors and number lists inside) with a loop in
  it, and no text, output, dicts or objects, is marked `@native`: the native compiler gives every variable a
  machine type, which is what makes the loop run at C speed.

Both rules are conservative: anything they cannot prove stays as it was (a list passed to another function, a
list that grows, a function that prints)."""
import re

_FILL = {"0": "int", "0.0": "", "false": "bool", "true": "bool"}
_NUM_T = ("Int", "Float", "Bool")


def _blocks(lines):
    """(start, end) of each top-level fn, decorators not included"""
    out, i = [], 0
    while i < len(lines):
        if lines[i].startswith("fn "):
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or lines[j].startswith((" ", "\t"))):
                j += 1
            while j > i + 1 and not lines[j - 1].strip():
                j -= 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _only_indexed(name, body, decl_at):
    pat = re.compile(rf"(?<![\w.]){re.escape(name)}(?!\w)")
    for k, ln in enumerate(body):
        for m in pat.finditer(ln):
            if k == decl_at and ln[:m.start()].rstrip().endswith("var"):
                continue
            after = ln[m.end():]
            before = ln[:m.start()]
            if after.startswith("["):
                continue
            if before.endswith("len(") and after.startswith(")"):
                continue
            return False
    return True


def _uses(name, ln):
    """(start, end) of each name[...] in the line"""
    for m in re.finditer(rf"(?<![\w.]){re.escape(name)}\[", ln):
        depth, k = 0, m.end() - 1
        while k < len(ln):
            depth += ln[k] == "["
            depth -= ln[k] == "]"
            if depth == 0:
                break
            k += 1
        yield m.start(), k + 1


def _flags_only(name, body, decl_at):
    """a whole-number array used only as yes/no flags: set to 0 or 1, read as x != 0, x == 0 or truth"""
    for k, ln in enumerate(body):
        if k == decl_at:
            continue
        for a, e in _uses(name, ln):
            after = ln[e:]
            if re.match(r"^\s*=\s*(0|1|true|false)\s*$", after):
                continue
            if re.match(r"^\s*(!=|==)\s*0\b", after):
                continue
            if re.match(r"^\s*(:|\)|and\b|or\b|$)", after) and re.search(r"(\bif|\bnot|\bwhile|\band|\bor)\s*\(?\s*$", ln[:a]):
                continue
            return False
    return True


def _tensorize(body):
    out = list(body)
    decl = re.compile(r"^(\s*)var (\w+) = \[(0|0\.0|false|true)\] \* (.+)$")
    for k, ln in enumerate(body):
        m = decl.match(ln)
        if not m:
            continue
        pad, name, fill, n = m.groups()
        if sum(1 for b in body if re.match(rf"^\s*(var|let) {re.escape(name)}\b", b)) != 1:
            continue                                      # declared twice (two scopes): leave it
        if not _only_indexed(name, body, k):
            continue
        dt = _FILL[fill]
        if dt == "int" and _flags_only(name, body, k):     # (flags: one byte each, not eight)
            dt = "bool"
            for j, ln in enumerate(out):
                if j != k:
                    out[j] = re.sub(rf"((?<![\w.]){re.escape(name)}\[[^\]]*\]\s*=\s*)1\s*$", r"\1true", ln)
                    out[j] = re.sub(rf"((?<![\w.]){re.escape(name)}\[[^\]]*\]\s*=\s*)0\s*$", r"\1false", out[j])
        d = f", dtype={dt}" if dt else ""
        out[k] = f"{pad}var {name} = {'ones' if fill == 'true' else 'zeros'}({n}{d})"
    return out


def _numeric(head, body, structs):
    m = re.match(r"^fn \w+\((.*)\)\s*(?:->\s*(\w+))?\s*(:|=)", head)
    if not m:
        return False
    params, ret = m.group(1), m.group(2)
    if ret is not None and ret not in _NUM_T:
        return False
    for p in filter(None, (x.strip() for x in params.split(","))):
        if ":" not in p or p.split(":", 1)[1].split("=")[0].strip() not in _NUM_T:
            return False
    text = "\n".join(body)
    if not re.search(r"^\s*(for|while) ", text, re.M):
        return False
    if re.search(r"[\"']|\bwrite_out\(|\bprint\(|\bfmtnum\(|[{}]|\.append\(|\.pop\(|\.get\(|\bstr\(|\bsorted\("
                 r"|\.sort\(|\binput\(|\bopen\(|\bread_text\(|\bexit\(", text):
        return False
    for st in structs:
        if re.search(rf"\b{re.escape(st)}\(", text):
            return False
    return True


_REM0 = re.compile(r"\brem\((\w+), (\w+)\) == 0\b")
_MOD0 = re.compile(r"\(?(\w+) % (\w+)\)? == 0")


def _exact_division(lines):
    """C's x / d where x % d == 0 was just tested: the division is exact, so x // d (one shift for d = 2^k)
    is the same number; and rem(x, d) == 0 is x % d == 0 (the sign rule does not matter for zero)"""
    out = [_REM0.sub(lambda m: f"{m.group(1)} % {m.group(2)} == 0", ln) for ln in lines]
    for k, ln in enumerate(out):
        for m in _MOD0.finditer(ln):
            v, d = m.group(1), m.group(2)
            q = f"quot({v}, {d})"
            if q in ln:                                   # (q if v % d == 0 else ...) on one line
                cond_at = ln.find(m.group(0))
                if " if " in ln[:cond_at] and ln.find(q) < cond_at:
                    out[k] = ln = ln.replace(q, f"{v} // {d}", 1)
            if re.match(r"^\s*(if|elif) ", ln) and ln.rstrip().endswith(":") and " or " not in ln:
                ind = len(ln) - len(ln.lstrip())
                j = k + 1
                while j < len(out) and (not out[j].strip() or len(out[j]) - len(out[j].lstrip()) > ind):
                    body = out[j]
                    if q in body:
                        out[j] = body = body.replace(q, f"{v} // {d}")
                    if re.match(rf"^\s*{re.escape(v)}\s*(=|\+=|-=|\*=)", body):
                        break                             # (v changes: the fact is over)
                    j += 1
    return out


_FOR = re.compile(r"^(\s*)for (\w+) in (?:range\((.+)\)|(.+?)\.\.(.+)):\s*$")


def _ind(ln):
    return len(ln) - len(ln.lstrip())


def _strip(e):
    e = e.strip()
    while e.startswith("(") and e.endswith(")") and _balanced(e[1:-1]):
        e = e[1:-1].strip()
    return e


def _norm(e):
    """the same bound written two ways: (n - 1) + 1 is n"""
    e = _strip(e)
    m = re.match(r"^\((.*) - 1\) \+ 1$", e) or re.match(r"^(.*) - 1 \+ 1$", e)
    return _strip(m.group(1)) if m else e


def _balanced(e):
    d = 0
    for c in e:
        d += c == "("
        d -= c == ")"
        if d < 0:
            return False
    return d == 0


def _range_parts(m):
    if m.group(3) is not None:
        parts = [x.strip() for x in _split_args(m.group(3))]
        if len(parts) == 1:
            return "0", parts[0]
        if len(parts) == 2:
            return parts[0], parts[1]
        return None
    return m.group(4).strip(), m.group(5).strip()


def _split_args(s):
    out, d, cur = [], 0, ""
    for c in s:
        if c == "," and d == 0:
            out.append(cur)
            cur = ""
            continue
        d += c in "(["
        d -= c in ")]"
        cur += c
    out.append(cur)
    return out


def _parallelize(lines, user_fns):
    """the outermost loop of a number function runs on every core (parallel for) when Apsi can see that its
    iterations are independent: each writes only its own items (t[i], t[i * n + j] with j < n), its own
    variables, and whole-number sums, maxima and minima (exact in any order); anything else stays one loop"""
    out = list(lines)
    k = 0
    while k < len(out):
        m = _FOR.match(out[k])
        if not m or _ind(out[k]) != 4:
            k += 1
            continue
        ind, v = len(m.group(1)), m.group(2)
        j = k + 1
        while j < len(out) and (not out[j].strip() or _ind(out[j]) > ind):
            j += 1
        block = out[k + 1:j]
        rewritten = _independent(v, block, out[:k], user_fns, out[j:])
        if rewritten is not None:
            out[k] = out[k].replace("for ", "parallel for ", 1)
            out[k + 1:j] = rewritten
        k = j
    return out


def _private(name, block, after, top):
    """a variable each iteration sets before it reads it, and nothing reads after the loop: each iteration's own"""
    pat = re.compile(rf"(?<![\w.]){re.escape(name)}(?!\w)")
    for n, ln in enumerate(block):
        if pat.search(ln):
            m = re.match(rf"^(\s*){re.escape(name)} = (.*)$", ln)
            if not m or pat.search(m.group(2)):
                return None
            d = len(m.group(1))
            if d != top:                                  # set inside a nested block: read only inside it
                if any(m2.startswith("elif") or m2.startswith("else") for m2 in
                       (x.strip() for x in block[n + 1:n + 2])):
                    return None
                left = False
                for x in block[n + 1:]:
                    if x.strip() and _ind(x) < d:
                        left = True
                    if left and pat.search(x):
                        return None
            for a in after:
                if pat.search(a):
                    if re.match(rf"^\s{{4}}{re.escape(name)} = ", a) and not pat.search(a.split("=", 1)[1]):
                        break
                    return None
            return n
    return None


def _independent(v, block, before, user_fns, after=()):
    text = "\n".join(block)
    if not re.search(r"^\s*(for|while) ", text, re.M):
        return None                                       # (too little work per iteration)
    if re.search(r"^\s*(break|return|global|parallel)\b", text, re.M) or "print(" in text:
        return None
    local = set(re.findall(r"^\s*(?:var|let) (\w+)", text, re.M))
    inner = {}
    for ln in block:
        mm = _FOR.match(ln)
        if mm:
            local.add(mm.group(2))
            rp = _range_parts(mm)
            if rp:
                inner[mm.group(2)] = rp
    for fn in user_fns:                                    # (a call could write a tensor it is given)
        for c in re.finditer(rf"(?<![\w.]){re.escape(fn)}\(", text):
            d, q = 1, c.end()
            while q < len(text) and d:
                d += text[q] == "("
                d -= text[q] == ")"
                q += 1
            if any(re.match(r"^\w+$", a.strip()) and a.strip() not in local and a.strip() != v
                   for a in _split_args(text[c.end():q - 1])):
                return None
    out = list(block)
    scalar_writes, writes = {}, {}
    for n, ln in enumerate(block):
        mt = re.match(r"^\s*(\w+)\[(.*)\]\s*(=|\+=|-=|\*=)(?!=)", ln)
        if mt:
            writes.setdefault(mt.group(1), set()).add(_strip(mt.group(2)))
            continue
        ms = re.match(r"^\s*(\w+)\s*(=|\+=|-=|\*=|//=|%=)(?!=)", ln)
        if ms and not re.match(r"^\s*(var|let) ", ln):
            scalar_writes.setdefault(ms.group(1), []).append((n, ms.group(2)))
    top = min((_ind(x) for x in block if x.strip()), default=8)
    for name, ws in scalar_writes.items():
        if name in local:
            continue
        pv = _private(name, block, after, top)
        if pv is not None:
            out[pv] = out[pv].replace(f"{name} = ", f"var {name} = ", 1)
            local.add(name)
            continue
        init = None
        for b in reversed(before):
            mi = re.match(rf"^\s*var {re.escape(name)} = (-?\d+)\s*$", b)
            if mi:
                init = mi.group(1)
                break
        if init is None:
            return None                                   # (not a whole number: an order-dependent sum)
        uses = [n for n, ln in enumerate(block) if re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", ln)]
        if all(op == "+=" for _n, op in ws) and set(uses) == {n for n, _op in ws} and \
                all(not re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", block[n].split("+=", 1)[1]) for n, _o in ws):
            continue                                      # a whole-number sum
        if len(ws) == 1 and ws[0][1] == "=":              # if e > best: best = e  ->  best = max(best, e)
            n = ws[0][0]
            mx = re.match(rf"^(\s*)if \(?(\w+) (>|<) {re.escape(name)}\)?:\s*$", block[n - 1]) if n else None
            if mx and re.match(rf"^\s*{re.escape(name)} = {re.escape(mx.group(2))}\s*$", block[n]) and \
                    set(uses) == {n - 1, n} and (n + 1 >= len(block) or _ind(block[n + 1]) <= len(mx.group(1))):
                f = "max" if mx.group(3) == ">" else "min"
                out[n - 1] = f"{mx.group(1)}{name} = {f}({name}, {mx.group(2)})"
                out[n] = None
                continue
        return None
    for t, idxs in writes.items():
        if t in local:
            continue
        for ix in idxs:
            if ix == v:
                continue
            ma = re.match(rf"^\(?{re.escape(v)} \* (\w+)\)? \+ (\w+)$", ix)
            if not ma or ma.group(2) not in inner or _norm(inner[ma.group(2)][0]) != "0" or \
                    _norm(inner[ma.group(2)][1]) != ma.group(1) or ma.group(1) in scalar_writes:
                return None
        for ln in block:                                  # reads of a written tensor: only where it is written
            for mr in re.finditer(rf"(?<![\w.]){re.escape(t)}\[", ln):
                d, q = 0, mr.end() - 1
                while q < len(ln):
                    d += ln[q] == "["
                    d -= ln[q] == "]"
                    if d == 0:
                        break
                    q += 1
                if _strip(ln[mr.end():q]) not in idxs:
                    return None
        if re.search(rf"(?<![\w.]){re.escape(t)}(?![\w\[])", text):
            return None                                   # (the whole tensor used: len() is fine, others not)
    return [x for x in out if x is not None]


def tune(source, parallel=True):
    lines = _exact_division(source.split("\n"))
    structs = set(re.findall(r"^(?:class|struct) (\w+)", source, re.M))
    fns = set(re.findall(r"^fn (\w+)", source, re.M))
    for s, e in reversed(_blocks(lines)):
        body = _tensorize(lines[s + 1:e])
        if parallel and s > 0 and lines[s - 1] == UNCHECKED:
            body = _parallelize(body, fns)
        lines[s + 1:e] = body
        decorated = s > 0 and lines[s - 1].startswith("@")
        if not decorated and not lines[s].startswith("fn main(") and _numeric(lines[s], body, structs):
            if parallel:
                lines[s + 1:s + 1 + len(body)] = _parallelize(body, fns)
            lines.insert(s, UNCHECKED)
    return "\n".join(lines)


UNCHECKED = '@native("unchecked")'
