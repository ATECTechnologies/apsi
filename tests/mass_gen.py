"""Random Apsi programs for tests/test_mass_diff.py: each case is a small function of locals, loops, branches and
expressions over Int, Float, Str, List and Bool, its value printed with repr (or the name of the error it raises).
The same seed gives the same cases on every machine."""
import random

NAMES_I = ["a", "b", "c", "n"]
NAMES_F = ["x", "y"]
NAMES_S = ["s", "t"]
NAMES_L = ["xs", "ys"]


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)

    def pick(self, xs):
        return self.r.choice(xs)

    def chance(self, p):
        return self.r.random() < p

    # ---- expressions (depth-limited)
    def int_lit(self):
        r = self.r.random()
        if r < 0.05:
            return str(self.r.randint(2 ** 62, 2 ** 70))          # past 64 bits: big Ints
        if r < 0.15:
            return str(-self.r.randint(1, 50))
        return str(self.r.randint(0, 20))

    def e_int(self, d=0):
        if d > 2 or self.chance(0.3):
            return self.pick(NAMES_I) if self.chance(0.6) else self.int_lit()
        k = self.r.randint(0, 13)
        a, b = self.e_int(d + 1), self.e_int(d + 1)
        if k <= 2:
            return f"({a} {self.pick(['+', '-', '*'])} {b})"
        if k == 3:
            return f"({a} // {b})"
        if k == 4:
            return f"({a} % {b})"
        if k == 5:
            return f"({a} ^ {self.r.randint(0, 4)})"
        if k == 6:
            return f"{self.pick(['bxor', 'band', 'bor'])}({a}, {b})"
        if k == 7:
            return f"({a} << {self.r.randint(0, 8)})"
        if k == 8:
            return f"{self.pick(['min', 'max'])}({a}, {b})"
        if k == 9:
            return f"abs({a})"
        if k == 10:
            return f"len({self.e_str(d + 1) if self.chance(0.5) else self.e_list(d + 1)})"
        if k == 11:
            return f"({a} if {self.e_bool(d + 1)} else {b})"
        if k == 12:
            return f"int({self.e_float(d + 1)})"
        return f"sum({self.e_list(d + 1)})"

    def e_float(self, d=0):
        if d > 2 or self.chance(0.35):
            if self.chance(0.5):
                return self.pick(NAMES_F)
            return self.pick(["0.5", "1.25", "3.0", "-2.75", "0.1", "1e-3", "2.5e10", "100.0"])
        k = self.r.randint(0, 6)
        a, b = self.e_float(d + 1), self.e_float(d + 1)
        if k <= 2:
            return f"({a} {self.pick(['+', '-', '*'])} {b})"
        if k == 3:
            return f"({a} / {b})"
        if k == 4:
            return f"({self.e_int(d + 1)} / {self.pick(['2', '3', '7', '0.5'])})"
        if k == 5:
            return f"round({a}, {self.r.randint(0, 4)})"
        return f"float({self.e_int(d + 1)})"

    def str_lit(self):
        return self.pick(['"abc"', '"Hello"', '""', '"a b c"', '"x,y,z"', '"héllo"', '"42"', "\"it's\""])

    def e_str(self, d=0):
        if d > 2 or self.chance(0.35):
            return self.pick(NAMES_S) if self.chance(0.5) else self.str_lit()
        k = self.r.randint(0, 9)
        a = self.e_str(d + 1)
        if k == 0:
            return f"({a} + {self.e_str(d + 1)})"
        if k == 1:
            return f"({a} * {self.r.randint(0, 3)})"
        if k == 2:
            return f"{a}[{self.r.randint(-3, 3)}:{self.r.randint(-3, 5)}]"
        if k == 3:
            return f"{a}.{self.pick(['upper', 'lower', 'strip', 'title'])}()"
        if k == 4:
            return f"str({self.e_int(d + 1)})"
        if k == 5:
            return f'f"<{{{self.e_int(d + 1)}}}|{{{a}}}>"'
        if k == 6:
            return f'",".join([str(v) for v in {self.e_list(d + 1)}])'
        if k == 7:
            return f'{a}.replace("a", "-")'
        if k == 8:
            return f"{a}[::-1]"
        return f"str({self.e_float(d + 1)})"

    def e_list(self, d=0):
        if d > 2 or self.chance(0.35):
            if self.chance(0.5):
                return self.pick(NAMES_L)
            return "[" + ", ".join(self.int_lit() for _ in range(self.r.randint(0, 4))) + "]"
        k = self.r.randint(0, 5)
        a = self.e_list(d + 1)
        if k == 0:
            return f"({a} + {self.e_list(d + 1)})"
        if k == 1:
            return f"sorted({a})"
        if k == 2:
            return f"[v * {self.e_int(d + 1)} for v in {a}]"
        if k == 3:
            return f"[v for v in {a} if v % 2 == 0]"
        if k == 4:
            return f"{a}[{self.r.randint(-2, 2)}:]"
        return f"list(0..{self.r.randint(0, 6)})"

    def e_bool(self, d=0):
        k = self.r.randint(0, 5)
        if k == 0:
            return f"({self.e_int(d + 1)} {self.pick(['<', '<=', '==', '!=', '>', '>='])} {self.e_int(d + 1)})"
        if k == 1:
            return f"({self.e_str(d + 1)} {self.pick(['<', '==', '!='])} {self.e_str(d + 1)})"
        if k == 2:
            return f"({self.e_int(d + 1)} in {self.e_list(d + 1)})"
        if k == 3 and d < 2:
            return f"({self.e_bool(d + 1)} {self.pick(['and', 'or'])} {self.e_bool(d + 1)})"
        if k == 4 and d < 2:
            return f"not {self.e_bool(d + 1)}"
        return f"({self.e_float(d + 1)} < {self.e_float(d + 1)})"

    def e_any(self):
        return self.pick([self.e_int, self.e_float, self.e_str, self.e_list, self.e_bool])()

    # ---- statements
    def stmts(self, ind, depth, out, n):
        p = "    " * ind
        for _ in range(n):
            k = self.r.randint(0, 9)
            if k <= 2:
                out.append(f"{p}{self.pick(NAMES_I)} = {self.e_int()}")
            elif k == 3:
                out.append(f"{p}{self.pick(NAMES_F)} = {self.e_float()}")
            elif k == 4:
                out.append(f"{p}{self.pick(NAMES_S)} = {self.e_str()}")
            elif k == 5:
                out.append(f"{p}{self.pick(NAMES_L)}.append({self.e_int()})")
            elif k == 6 and depth < 2:
                out.append(f"{p}for i in 0..{self.r.randint(0, 6)}:")
                out.append(f"{p}    {self.pick(NAMES_I)} = {self.pick(NAMES_I)} + i * {self.int_lit()}")
                self.stmts(ind + 1, depth + 1, out, self.r.randint(0, 2))
            elif k == 7 and depth < 2:
                out.append(f"{p}if {self.e_bool()}:")
                self.stmts(ind + 1, depth + 1, out, self.r.randint(1, 2))
                out.append(f"{p}else:")
                self.stmts(ind + 1, depth + 1, out, self.r.randint(1, 2))
            elif k == 8 and depth < 2:
                out.append(f"{p}var w = 0")
                out.append(f"{p}while w < {self.r.randint(0, 5)}:")
                out.append(f"{p}    w = w + 1")
                out.append(f"{p}    {self.pick(NAMES_S)} = {self.pick(NAMES_S)} + str(w)")
            else:
                out.append(f"{p}d[{self.str_lit()}] = {self.e_any()}")

    def case(self, i):
        out = [f"fn case_{i}():"]
        out += ["    var a = 3", "    var b = -4", "    var c = 7", "    var n = 10", "    var x = 1.5",
                "    var y = -0.25", '    var s = "ab"', '    var t = "Q"', "    var xs = [1, 2, 3]", "    var ys = []",
                "    var d = {}"]
        self.stmts(1, 0, out, self.r.randint(1, 5))
        out.append(f"    return [{self.e_any()}, {self.pick(NAMES_I)}, {self.pick(NAMES_S)}, xs, ys, d]")
        out.append("try:")
        out.append(f"    print({i}, repr(case_{i}()))")
        out.append("except Exception as e:")
        out.append(f"    print({i}, \"error\", type(e).__name__)")
        return out


def program(start, count, seed=2026):
    """The cases start .. start + count - 1 as one program."""
    lines = []
    for i in range(start, start + count):
        lines += Gen(seed * 1000003 + i).case(i)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    print(program(int(sys.argv[1]), int(sys.argv[2])), end="")
