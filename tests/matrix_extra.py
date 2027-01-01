"""About 15,000 more generated cases (tests/test_matrix_extra.py): the case matrix at eight times the size with
another seed, and kinds of their own - tensors (whole-number values, so every order of adding gives the same
floats), derivatives of polynomials (exact at whole numbers), lengths with units, sets, generators, number
formats, nested data and small training loops. Every case has a reference computed here."""
import random

import numpy as np

from matrix_cases import all_cases, inner, lit, rep


def tensor_cases(rnd, k=1):
    out = []
    for n in range(120 * k // 2):
        r, c, q = rnd.randint(1, 4), rnd.randint(1, 4), rnd.randint(1, 4)
        a = [[float(rnd.randint(-5, 5)) for _ in range(c)] for _ in range(r)]
        b = [[float(rnd.randint(-5, 5)) for _ in range(q)] for _ in range(c)]
        A, B = np.array(a), np.array(b)
        out.append((f"tmm_{n}", f"let a = tensor({lit(a)})\nlet b = tensor({lit(b)})\n"
                                "print(float(sum(a @ b)), float(max(a @ b)), float(min(a)), shape(a @ b))",
                    f"{rep(float((A @ B).sum()))} {rep(float((A @ B).max()))} {rep(float(A.min()))} "
                    f"{inner(tuple((A @ B).shape))}"))
        out.append((f"tel_{n}", f"let a = tensor({lit(a)})\nprint(float(sum(a * a + 2.0 * a - 1.0)), "
                                "float(sum(abs(a))), float(a[0, 0]), float(sum(a.T @ a)))",
                    f"{rep(float((A * A + 2 * A - 1).sum()))} {rep(float(abs(A).sum()))} {rep(float(A[0, 0]))} "
                    f"{rep(float((A.T @ A).sum()))}"))
    return out


def grad_cases(rnd, k=1):
    out = []
    for n in range(40 * k):
        a, b, c = rnd.randint(-4, 4), rnd.randint(-4, 4), rnd.randint(-9, 9)
        x = rnd.randint(-6, 6)
        want = float(3 * a * x * x + 2 * b * x + c)
        out.append((f"grad_{n}", f"let f = fn(x) => {a}.0 * x ^ 3 + {b}.0 * x ^ 2 + {c}.0 * x\n"
                                 f"print(grad(f)({x}.0))", rep(want)))
    return out


def unit_cases(rnd, k=1):
    out = []
    for n in range(30 * k):
        a, b = rnd.randint(0, 40), rnd.choice([0, 25, 50, 75, 125, 250])
        t = rnd.choice([1, 2, 4, 5, 8])
        out.append((f"unit_{n}", f"let d = {a}m + {b}cm\nprint(d / 1[m], (d / {t}s) / 1[m/s])",
                    f"{rep(a + b / 100)} {rep((a + b / 100) / t)}"))
    return out


def set_cases(rnd, k=1):
    out = []
    for n in range(40 * k):
        x = {rnd.randint(0, 12) for _ in range(rnd.randint(0, 8))}
        y = {rnd.randint(0, 12) for _ in range(rnd.randint(0, 8))}
        out.append((f"set_{n}", f"let x = {{{', '.join(map(str, sorted(x))) or ''}}}\n".replace("{}", "set()")
                    + f"let y = {{{', '.join(map(str, sorted(y)))}}}\n".replace("{}", "set()")
                    + "print(sorted(x | y), sorted(x & y), sorted(x - y), len(bxor(x, y)), 3 in x)",
                    f"{inner(sorted(x | y))} {inner(sorted(x & y))} {inner(sorted(x - y))} {len(x ^ y)} "
                    f"{rep(3 in x)}"))
    return out


def gen_cases(rnd, k=1):
    out = []
    for n in range(30 * k):
        m, p = rnd.randint(0, 30), rnd.randint(1, 5)
        out.append((f"gen_{n}", f"fn g(n):\n    for i in range(n):\n        if i % {p} == 0:\n            yield i * i\n"
                                f"print(sum(g({m})), list(g({min(m, 12)})))",
                    f"{sum(i * i for i in range(m) if i % p == 0)} "
                    f"{inner([i * i for i in range(min(m, 12)) if i % p == 0])}"))
    return out


def intfmt_cases(rnd, k=1):
    out = []
    specs = ["08b", "x", "X", "o", ",", ">10", "<6", "^9", "+d", "05d"]
    for n in range(25 * k):
        v = rnd.choice([0, 1, 7, 42, 255, 1000, 65535, 123456789, rnd.randint(0, 10 ** 9)])
        for s in specs:
            out.append((f"ifmt_{n}_{s}", f"let v = {v}\nprint(f\"[{{v:{s}}}]\")", f"[{format(v, s)}]"))
    return out


def nested_cases(rnd, k=1):
    out = []
    for n in range(40 * k):
        d = {f"k{i}": [rnd.randint(0, 9) for _ in range(rnd.randint(0, 4))] for i in range(rnd.randint(0, 5))}
        out.append((f"nest_{n}", f"let d = {lit(d)}\n"
                                 "print(sum([sum(v) for v in d.values()]), [k for k in d if len(d[k]) > 1], "
                                 "{k: len(v) for k, v in d.items()})",
                    f"{sum(sum(v) for v in d.values())} {inner([kk for kk in d if len(d[kk]) > 1])} "
                    f"{inner({kk: len(v) for kk, v in d.items()})}"))
    return out


def train_cases(rnd, k=1):
    """gradient descent on (w - t)^2: exact halving steps (lr 0.25 -> the distance halves each step)"""
    out = []
    for n in range(20 * k):
        t, w0, steps = rnd.randint(-8, 8), rnd.randint(-8, 8), rnd.randint(1, 12)
        w = float(w0)
        for _ in range(steps):
            w = w - 0.25 * (2 * (w - t))
        out.append((f"train_{n}", f"var w = {w0}.0\nlet loss = fn(v) => (v - {t}.0) ^ 2\n"
                                  f"for s in range({steps}):\n    w = w - 0.25 * grad(loss)(w)\nprint(w)", rep(w)))
    return out


EXTRA = (tensor_cases, grad_cases, unit_cases, set_cases, gen_cases, intfmt_cases, nested_cases, train_cases)


def extra_cases():
    return all_cases(seed=7, k=8, prefix="x_", extra=EXTRA)
