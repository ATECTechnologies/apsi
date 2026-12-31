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


def tune(source):
    lines = source.split("\n")
    structs = set(re.findall(r"^(?:class|struct) (\w+)", source, re.M))
    for s, e in reversed(_blocks(lines)):
        body = _tensorize(lines[s + 1:e])
        lines[s + 1:e] = body
        decorated = s > 0 and lines[s - 1].startswith("@")
        if not decorated and not lines[s].startswith("fn main(") and _numeric(lines[s], body, structs):
            lines.insert(s, "@native")
    return "\n".join(lines)
