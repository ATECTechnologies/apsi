"""The case matrix: small Apsi programs with the output Python's own semantics give (Apsi follows them for numbers,
strings, lists and dicts), generated, not hand-written, so every case has a reference computed here.

Each case is (id, apsi_source, expected_stdout). tests/test_matrix.py runs every case on the bytecode engine and
on Apsi's own runtime (and a sample as one native build) and compares."""
import math
import random


def rep(v):
    """a value as Apsi's print writes it"""
    if v is None:
        return "none"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v in (math.inf, -math.inf):
            return "inf" if v > 0 else "-inf"
        return repr(v)
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    return inner(v)


def inner(v):
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(inner(x) for x in v) + "]"
    if isinstance(v, tuple):
        return "(" + ", ".join(inner(x) for x in v) + ("," if len(v) == 1 else "") + ")"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{inner(k)}: {inner(x)}" for k, x in v.items()) + "}"
    return rep(v)


def lit(v):
    """a Python value as Apsi source"""
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "none"
    if isinstance(v, float):
        r = repr(v)
        return r if ("." in r or "e" in r or "n" in r) else r + ".0"
    if isinstance(v, (int,)):
        return str(v) if v >= 0 else f"({v})"
    if isinstance(v, str):
        return inner(v)
    if isinstance(v, list):
        return "[" + ", ".join(lit(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{lit(k)}: {lit(x)}" for k, x in v.items()) + "}"
    raise TypeError(v)


def _c_quot(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def int_cases(rnd, k=1):
    vals = [0, 1, 2, 3, 7, 10, 13, 100, 255, 1024, 99991, 2 ** 31 - 1, 2 ** 31, 2 ** 62, 2 ** 63 - 1, 2 ** 64 + 5,
            10 ** 20, 3 ** 41]
    vals = vals + [-v for v in vals if v]
    out = []
    ops = [("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b),
           ("//", lambda a, b: a // b), ("%", lambda a, b: a % b)]
    for sym, f in ops:
        pairs = set()
        while len(pairs) < 70 * k:
            a, b = rnd.choice(vals), rnd.choice(vals)
            if sym in ("//", "%") and b == 0:
                continue
            pairs.add((a, b))
        for a, b in sorted(pairs):
            out.append((f"int{sym}_{a}_{b}", f"print({lit(a)} {sym} {lit(b)})", rep(f(a, b))))
    for a in (2, 3, -2, 10, 7):
        for e in (0, 1, 5, 31, 62, 63, 64, 100):
            out.append((f"pow_{a}_{e}", f"print({lit(a)} ^ {e})", rep(a ** e)))
    for a, b in sorted({(rnd.choice(vals), rnd.choice([v for v in vals if v])) for _ in range(60 * k)}):
        out.append((f"quot_{a}_{b}", f"print(quot({lit(a)}, {lit(b)}), rem({lit(a)}, {lit(b)}))",
                     f"{_c_quot(a, b)} {a - b * _c_quot(a, b)}"))
    for a in vals[:20]:
        out.append((f"abs_{a}", f"print(abs({lit(a)}), -({lit(a)}), str({lit(a)}), len(str({lit(a)})))",
                     f"{abs(a)} {-a} {a} {len(str(a))}"))
    for a, b in sorted({(rnd.choice(vals), rnd.choice(vals)) for _ in range(40 * k)}):
        out.append((f"cmp_{a}_{b}", f"print({lit(a)} < {lit(b)}, {lit(a)} == {lit(b)}, {lit(a)} >= {lit(b)}, "
                                    f"max({lit(a)}, {lit(b)}), min({lit(a)}, {lit(b)}))",
                     f"{rep(a < b)} {rep(a == b)} {rep(a >= b)} {max(a, b)} {min(a, b)}"))
    return out


def float_cases(rnd, k=1):
    vals = [0.0, 0.5, 1.0, 1.5, 2.25, 3.141592653589793, 0.1, 0.2, 1e-9, 1e10, 123456.789, 2.0 ** 52, 7.0]
    vals = vals + [-v for v in vals if v]
    out = []
    for sym, f in (("+", lambda a, b: a + b), ("-", lambda a, b: a - b), ("*", lambda a, b: a * b),
                   ("/", lambda a, b: a / b)):
        pairs = set()
        while len(pairs) < 45 * k:
            a, b = rnd.choice(vals), rnd.choice(vals)
            if sym == "/" and b == 0:
                continue
            pairs.add((a, b))
        for a, b in sorted(pairs):
            out.append((f"flt{sym}_{a}_{b}", f"print({lit(a)} {sym} {lit(b)})", rep(f(a, b))))
    for a in vals:
        if a >= 0:
            out.append((f"sqrt_{a}", f"print(sqrt({lit(a)}))", rep(math.sqrt(a))))
        out.append((f"floor_{a}", f"print(floor({lit(a)}), ceil({lit(a)}))",
                     f"{rep(float(math.floor(a)) if False else math.floor(a))} {math.ceil(a)}"))
    for a in vals:
        for spec in (".2f", ".3e", "10.4f", "g"):
            out.append((f"fmt_{a}_{spec}", f'let x = {lit(a)}\nprint(f"{{x:{spec}}}")', format(a, spec)))
    return out


WORDS = ["", "a", "abc", "Hello", "hello world", "  pad  ", "a,b,,c", "MiXeD", "123", "x-y-z", "tab\tsep",
         "ünïcödé", "repeat repeat", "end."]


def str_cases(rnd, k=1):
    out = []
    words = list(WORDS)
    while len(words) < len(WORDS) * k:
        words.append("".join(rnd.choice("abcde ,.-XYZ\u00e9") for _ in range(rnd.randint(1, 14))))
    for k, w in enumerate(words):
        L = lit(w)
        out.append((f"str_case_{k}", f"print({L}.upper(), {L}.lower(), len({L}))",
                     f"{w.upper()} {w.lower()} {len(w)}"))
        out.append((f"str_strip_{k}", f"print(\"[\" + {L}.strip() + \"]\")", f"[{w.strip()}]"))
        out.append((f"str_split_{k}", f"print({L}.split(\",\"))", inner(w.split(","))))
        out.append((f"str_words_{k}", f"print({L}.split())", inner(w.split())))
        out.append((f"str_find_{k}", f"print({L}.find(\"e\"), {L}.startswith(\"a\"), {L}.endswith(\".\"))",
                     f"{w.find('e')} {rep(w.startswith('a'))} {rep(w.endswith('.'))}"))
        out.append((f"str_replace_{k}", f"print({L}.replace(\"e\", \"E\"))", w.replace("e", "E")))
        out.append((f"str_rev_{k}", f"print({L}[::-1])", w[::-1]))
        for a, b in ((0, 2), (1, 4), (-3, None), (None, -1), (2, 2)):
            sa = "" if a is None else str(a)
            sb = "" if b is None else str(b)
            out.append((f"str_slice_{k}_{sa}_{sb}", f"print(\"<\" + {L}[{sa}:{sb}] + \">\")", f"<{w[a:b]}>"))
        out.append((f"str_mul_{k}", f"print({L} * 3)", w * 3))
        out.append((f"str_in_{k}", f"print(\"a\" in {L}, {L}.count(\"a\"))", f"{rep('a' in w)} {w.count('a')}"))
        out.append((f"str_join_{k}", f"print(\"-\".join({L}.split(\",\")))", "-".join(w.split(","))))
        out.append((f"str_fmt_{k}", f'let s = {L}\nprint(f"[{{s:>12}}][{{s:<6}}][{{s:^9}}]")',
                     f"[{w:>12}][{w:<6}][{w:^9}]"))
    return out


def list_cases(rnd, k=1):
    out = []
    for k in range(60 * k):
        xs = [rnd.randint(-50, 50) for _ in range(rnd.randint(0, 9))]
        L = lit(xs)
        out.append((f"list_sum_{k}", f"print(sum({L}), len({L}))", f"{sum(xs)} {len(xs)}"))
        out.append((f"list_sorted_{k}", f"print(sorted({L}), sorted({L}, reverse=true))",
                     f"{inner(sorted(xs))} {inner(sorted(xs, reverse=True))}"))
        out.append((f"list_comp_{k}", f"print([x * 2 for x in {L} if x > 0])", inner([x * 2 for x in xs if x > 0])))
        out.append((f"list_slice_{k}", f"let v = {L}\nprint(v[1:4], v[::2], v[-2:])",
                     f"{inner(xs[1:4])} {inner(xs[::2])} {inner(xs[-2:])}"))
        ys = list(xs) + [99]
        ys.insert(0, -1)
        out.append((f"list_mut_{k}", f"var v = {L}\nv.append(99)\nv.insert(0, -1)\nprint(v, v.pop(), v)",
                     f"{inner(ys[:-1])} 99 {inner(ys[:-1])}"))   # (one list: printed after the pop)
        if xs:
            out.append((f"list_minmax_{k}", f"print(min({L}), max({L}), {L}.index({lit(xs[-1])}))",
                        f"{min(xs)} {max(xs)} {xs.index(xs[-1])}"))
        out.append((f"list_key_{k}", f"print(sorted({L}, key=fn(x) => abs(x)))", inner(sorted(xs, key=abs))))
        out.append((f"list_enum_{k}", f"var s = 0\nfor i, x in enumerate({L}):\n    s += i * x\nprint(s)",
                     str(sum(i * x for i, x in enumerate(xs)))))
        out.append((f"list_zip_{k}", f"print([a + b for a, b in zip({L}, {lit(xs[::-1])})])",
                     inner([a + b for a, b in zip(xs, xs[::-1])])))
    return out


def dict_cases(rnd, k=1):
    out = []
    keys = ["a", "b", "c", "dd", "e", "fff", "g"]
    for k in range(40 * k):
        d = {rnd.choice(keys): rnd.randint(0, 9) for _ in range(rnd.randint(0, 6))}
        D = lit(d)
        out.append((f"dict_basic_{k}", f"let d = {D}\nprint(len(d), d.get(\"a\", -1), \"b\" in d)",
                     f"{len(d)} {d.get('a', -1)} {rep('b' in d)}"))
        out.append((f"dict_items_{k}", f"let d = {D}\nprint([k + str(v) for k, v in d.items()])",
                     inner([kk + str(v) for kk, v in d.items()])))
        e = dict(d)
        e["zz"] = 1
        e.pop(next(iter(d)), None) if d else None
        first = lit(next(iter(d))) if d else '"zz"'
        out.append((f"dict_mut_{k}", f"var d = {D}\nd[\"zz\"] = 1\nd.pop({first}, none)\nprint(d)",
                     inner(e) if d else inner({})))
        out.append((f"dict_comp_{k}", f"let d = {D}\nprint({{k: v * v for k, v in d.items() if v > 3}})",
                     inner({kk: v * v for kk, v in d.items() if v > 3})))
        out.append((f"dict_sorted_{k}", f"let d = {D}\nprint(sorted(d.keys()), sum(d.values()))",
                     f"{inner(sorted(d))} {sum(d.values())}"))
    return out


def program_cases(rnd, k=1):
    out = []
    for n in range(0, 25):
        a, b = 0, 1
        for _ in range(n):
            a, b = b, a + b
        out.append((f"fib_{n}", "fn fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n"
                                f"print(fib({n}))", str(a)))
    for a, b in sorted({(rnd.randint(1, 10 ** 6), rnd.randint(1, 10 ** 6)) for _ in range(30 * k)}):
        out.append((f"gcd_{a}_{b}", "fn g(a0, b0):\n    var a = a0\n    var b = b0\n    while b != 0:\n        let t = b\n"
                                    "        b = a % b\n        a = t\n    return a\n"
                                    f"print(g({a}, {b}))", str(math.gcd(a, b))))
    for n in (1, 2, 10, 97, 100, 1000, 7919):
        primes = [p for p in range(2, n + 1) if all(p % q for q in range(2, int(p ** 0.5) + 1))]
        out.append((f"primes_{n}", f"var c = 0\nfor p in range(2, {n} + 1):\n    var ok = true\n"
                                   "    var q = 2\n    while q * q <= p:\n        if p % q == 0:\n"
                                   "            ok = false\n            break\n        q += 1\n"
                                   "    if ok:\n        c += 1\nprint(c)", str(len(primes))))
    for n in range(0, 12):
        out.append((f"closure_{n}", f"fn make(k):\n    return fn(x) => x * k + {n}\nlet f = make(3)\nprint(f(5))",
                     str(5 * 3 + n)))
    for n in range(0, 10):
        out.append((f"class_{n}", "class Acc:\n    fn __init__(self, v):\n        self.v = v\n"
                                  "    fn add(self, x):\n        self.v += x\n        return self\n"
                                  f"let a = Acc({n})\na.add(2).add(3)\nprint(a.v)", str(n + 5)))
    errs = [("IndexError", "let v = [1, 2]\nprint(v[5])"), ("KeyError", "let d = {\"a\": 1}\nprint(d[\"b\"])"),
            ("ZeroDivisionError", "print(1 // 0)"), ("ZeroDivisionError", "print(5 % 0)"),
            ("ValueError", "print(int(\"x1\"))")]
    for k, (kind, src) in enumerate(errs):
        body = "\n".join("    " + ln for ln in src.split("\n"))
        out.append((f"err_{k}_{kind}", f"try:\n{body}\nexcept {kind}:\n    print(\"caught {kind}\")",
                     f"caught {kind}"))
    for n in range(0, 15):
        out.append((f"while_else_{n}", f"var i = 0\nwhile i < {n}:\n    if i == 7:\n        break\n    i += 1\n"
                                       "else:\n    print(\"done\")\nprint(i)",
                     ("done\n" if n <= 7 else "") + str(min(n, 7))))
    for n in range(0, 8):
        out.append((f"match_{n}", f"match {n}:\n    case 0:\n        print(\"zero\")\n    case 1 | 2:\n"
                                  "        print(\"small\")\n    case _:\n        print(\"big\")",
                     "zero" if n == 0 else "small" if n in (1, 2) else "big"))
    return out


def all_cases(seed=20270101, k=1, prefix="", extra=()):
    rnd = random.Random(seed)
    cases = []
    for g in (int_cases, float_cases, str_cases, list_cases, dict_cases, program_cases) + tuple(extra):
        cases += [(prefix + c, s, w) for c, s, w in g(rnd, k)]
    seen, out = set(), []
    for cid, src, want in cases:
        cid = "".join(c if c.isalnum() or c in "_-." else "_" for c in cid)
        while cid in seen:
            cid += "_"
        seen.add(cid)
        out.append((cid, src, want))
    return out
