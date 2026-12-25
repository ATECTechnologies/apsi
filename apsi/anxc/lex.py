"""ANX C: the lexer and preprocessor of Apsi's own C compiler (apsi/anxc). It compiles the C that Apsi's code
generator writes and Apsi's runtime with ANX, without another C compiler.

Tokens: (kind, text, file, line, hide, space) with kind one of: id, num, str, chr, punct, nl (only inside the
preprocessor). `hide` is the set of macro names that may not expand again (the C standard's painted tokens);
`space`: whitespace came before it (a function-like macro's "(" follows its name directly)."""
import os
import re


class CError(Exception):
    def __init__(self, msg, tok=None):
        where = f"{tok[2]}:{tok[3]}: " if tok else ""
        super().__init__(where + msg)


_PUNCT = sorted("""... <<= >>= -> ++ -- << >> <= >= == != && || += -= *= /= %= &= ^= |= ## [ ] ( ) { } . & * + - ~ !
/ % < > ^ | ? : ; = , #""".split(), key=len, reverse=True)
_TOKEN = re.compile(r"""
 (?P<ws>[ \t\r\f\v]+|//[^\n]*|/\*.*?\*/)
|(?P<nl>\n)
|(?P<num>\.?[0-9](?:[eEpP][+-]|[0-9a-zA-Z_.])*)
|(?P<str>(?:u8|[uUL])?"(?:[^"\\\n]|\\.)*")
|(?P<chr>(?:[uUL])?'(?:[^'\\\n]|\\.)+')
|(?P<id>[A-Za-z_][A-Za-z_0-9]*)
|(?P<punct>""" + "|".join(re.escape(p) for p in _PUNCT) + r""")
""", re.S | re.X)


def tokenize(text, file):
    text = text.replace("\\\n", "")                       # (line splices; line numbers shift a little)
    out = []
    line = 1
    pos = 0
    sp = True
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            raise CError(f"unexpected character {text[pos]!r}", (None, None, file, line))
        kind = m.lastgroup
        s = m.group()
        if kind == "ws":
            line += s.count("\n")
            sp = True
        elif kind == "nl":
            out.append(("nl", "\n", file, line, frozenset(), True))
            line += 1
            sp = True
        else:
            out.append((kind, s, file, line, frozenset(), sp))
            sp = False
        pos = m.end()
    out.append(("nl", "\n", file, line, frozenset(), True))
    return out


class Macro:
    def __init__(self, name, body, params=None, variadic=False):
        self.name, self.body, self.params, self.variadic = name, body, params, variadic


class Preprocessor:
    """#include, #define (object and function-like, # and ##, __VA_ARGS__), #undef, #if / #ifdef / #ifndef / #elif /
    #else / #endif with defined(), #error, #pragma (ignored but `#pragma anx avx`), #line (ignored). <system> headers come from ANX C's own
    headers (apsi/anxc/include), so no system C headers are read."""

    def __init__(self, include_dirs, defines=None):
        self.dirs = list(include_dirs)
        self.macros = {}
        self.once = set()
        self.flags = set()                                  # #pragma anx avx / avx1: AVX2 + FMA / AVX alone
        for k, v in (defines or {}).items():
            self.macros[k] = Macro(k, tokenize(str(v), "<define>")[:-1])

    def find(self, name, system, cur_dir):
        dirs = ([] if system else [cur_dir]) + self.dirs
        for d in dirs:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
        return None

    def run(self, path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        return [t for t in self.process(tokenize(text, path), os.path.dirname(os.path.abspath(path)))
                if t[0] != "nl"]

    def run_text(self, text, name, cur_dir):
        return [t for t in self.process(tokenize(text, name), cur_dir) if t[0] != "nl"]

    def process(self, toks, cur_dir):
        out = []
        stack = []                                          # [active, taken, parent_active]
        i = 0
        n = len(toks)
        active = True
        while i < n:
            t = toks[i]
            at_bol = i == 0 or toks[i - 1][0] == "nl"
            if t[1] == "#" and t[0] == "punct" and at_bol:
                j = i + 1
                while j < n and toks[j][0] != "nl":
                    j += 1
                line = toks[i + 1:j]
                i = j + 1
                if not line:
                    continue
                d = line[0][1]
                rest = line[1:]
                if d in ("ifdef", "ifndef", "if"):
                    if not active:
                        stack.append([False, True, False])
                        continue
                    if d == "ifdef":
                        c = rest[0][1] in self.macros
                    elif d == "ifndef":
                        c = rest[0][1] not in self.macros
                    else:
                        c = self.eval_cond(rest)
                    stack.append([c, c, True])
                    active = c
                    continue
                if d == "elif":
                    top = stack[-1]
                    if top[2] and not top[1] and self.eval_cond(rest):
                        top[0] = top[1] = True
                    else:
                        top[0] = False
                    active = top[0]
                    continue
                if d == "else":
                    top = stack[-1]
                    top[0] = top[2] and not top[1]
                    top[1] = True
                    active = top[0]
                    continue
                if d == "endif":
                    stack.pop()
                    active = stack[-1][0] if stack else True
                    continue
                if not active:
                    continue
                if d == "define":
                    self.define(rest)
                elif d == "undef":
                    self.macros.pop(rest[0][1], None)
                elif d == "include":
                    inc = self.expand(rest) if rest and rest[0][0] == "id" else rest
                    if inc[0][0] == "str":
                        name, system = inc[0][1][1:-1], False
                    else:
                        name, system = "".join(x[1] for x in inc[1:-1]), True
                    p = self.find(name, system, cur_dir)
                    if p is None:
                        raise CError(f"cannot find the header <{name}>" if system else f'cannot find "{name}"', line[0])
                    if p in self.once:
                        continue
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        sub = tokenize(fh.read(), p)
                    if any(x[1] == "pragma" for x in sub[:3]) and any(x[1] == "once" for x in sub[:4]):
                        self.once.add(p)
                    out.extend(self.process(sub, os.path.dirname(p)))
                elif d == "error":
                    raise CError("#error " + " ".join(x[1] for x in rest), line[0])
                elif d == "pragma" and len(rest) >= 2 and rest[0][1] == "anx" and rest[1][1] in ("avx", "avx1"):
                    self.flags.add(rest[1][1])
                continue                                    # pragma, line, warning: nothing
            if not active:
                i += 1
                continue
            # a run of ordinary tokens up to the next directive line
            j = i
            while j < n and not (toks[j][1] == "#" and toks[j][0] == "punct" and (j == 0 or toks[j - 1][0] == "nl")):
                j += 1
            out.extend(self.expand([x for x in toks[i:j] if x[0] != "nl"]))
            i = j
        return out

    def define(self, rest):
        name = rest[0]
        if len(rest) > 1 and rest[1][1] == "(" and not rest[1][5]:
            params, k, variadic = [], 2, False
            while rest[k][1] != ")":
                if rest[k][1] == "...":
                    variadic = True
                elif rest[k][1] != ",":
                    params.append(rest[k][1])
                k += 1
            self.macros[name[1]] = Macro(name[1], rest[k + 1:], params, variadic)
        else:
            self.macros[name[1]] = Macro(name[1], rest[1:])

    def eval_cond(self, toks):
        res = []
        k = 0
        while k < len(toks):                                # defined X / defined(X) before expanding
            t = toks[k]
            if t[1] == "defined":
                if toks[k + 1][1] == "(":
                    nm = toks[k + 2][1]
                    k += 4
                else:
                    nm = toks[k + 1][1]
                    k += 2
                res.append(("num", "1" if nm in self.macros else "0", t[2], t[3], frozenset(), True))
                continue
            res.append(t)
            k += 1
        ex = self.expand(res)
        ex = [("num", "0", t[2], t[3], t[4], True) if t[0] == "id" else t for t in ex]   # unknown names are 0
        from .parse import const_eval_tokens
        return bool(const_eval_tokens(ex))

    def expand(self, toks):
        out = []
        toks = list(toks)
        i = 0
        while i < len(toks):
            t = toks[i]
            m = self.macros.get(t[1]) if t[0] == "id" else None
            if m is None and t[0] == "id" and t[1] in ("__FILE__", "__LINE__"):
                if t[1] == "__LINE__":                      # (the line where it stands, or where its macro was used)
                    out.append(("num", str(t[3] or 0), t[2], t[3], t[4], t[5]))
                else:
                    f = str(t[2] or "").replace("\\", "\\\\").replace('"', '\\"')
                    out.append(("str", '"' + f + '"', t[2], t[3], t[4], t[5]))
                i += 1
                continue
            if m is None or t[1] in t[4]:
                out.append(t)
                i += 1
                continue
            if m.params is None:
                body = [(b[0], b[1], t[2], t[3], t[4] | {m.name}, b[5]) for b in self.paste(m.body, {})]
                toks[i:i + 1] = body
                continue
            if i + 1 >= len(toks) or toks[i + 1][1] != "(":
                out.append(t)
                i += 1
                continue
            args, depth, cur, k = [], 0, [], i + 2
            while k < len(toks):
                x = toks[k]
                if x[1] in ("(", "[", "{") and x[0] == "punct":
                    depth += 1
                elif x[1] in (")", "]", "}") and x[0] == "punct":
                    if depth == 0 and x[1] == ")":
                        break
                    depth -= 1
                elif x[1] == "," and depth == 0 and x[0] == "punct":
                    args.append(cur)
                    cur = []
                    k += 1
                    continue
                cur.append(x)
                k += 1
            args.append(cur)
            if len(m.params) == 0 and args == [[]]:
                args = []
            env = {}
            for pi, p in enumerate(m.params):
                env[p] = args[pi] if pi < len(args) else []
            if m.variadic:
                va = []
                for a in args[len(m.params):]:
                    if va:
                        va.append(("punct", ",", t[2], t[3], frozenset(), False))
                    va.extend(a)
                env["__VA_ARGS__"] = va
            body = self.substitute(m, env)
            body = [(b[0], b[1], t[2], t[3], b[4] | t[4] | {m.name}, b[5]) for b in body]
            toks[i:k + 1] = body
        return out

    def substitute(self, m, env):
        body = m.body
        res = []
        k = 0
        while k < len(body):
            b = body[k]
            if b[1] == "#" and k + 1 < len(body) and body[k + 1][1] in env:
                s = " ".join(x[1] for x in env[body[k + 1][1]])
                res.append(("str", '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"', b[2], b[3], frozenset(), True))
                k += 2
                continue
            nxt_paste = k + 1 < len(body) and body[k + 1][1] == "##"
            prev_paste = bool(res) and res[-1][1] == "##"
            if b[0] == "id" and b[1] in env:
                arg = env[b[1]]
                res.extend(arg if (nxt_paste or prev_paste) else self.expand(arg))
            else:
                res.append(b)
            k += 1
        return self.paste(res, env)

    @staticmethod
    def paste(toks, env):
        out = []
        k = 0
        while k < len(toks):
            if toks[k][1] == "##" and out and k + 1 < len(toks):
                a, b = out.pop(), toks[k + 1]
                s = a[1] + b[1]
                kind = "id" if re.match(r"[A-Za-z_]\w*$", s) else "num" if s[:1].isdigit() else "punct"
                out.append((kind, s, a[2], a[3], a[4], a[5]))
                k += 2
                continue
            out.append(toks[k])
            k += 1
        return out
