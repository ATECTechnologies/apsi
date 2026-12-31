"""JSX to JavaScript, in Apsi itself (no Babel, no CDN, no build step): `apsi web` serves .jsx / .tsx files already
turned into plain JavaScript, so a React (or Preact, or any `h`) page works offline.

    <div className="x" {...rest}>Hi {name}!<br/></div>
    -> React.createElement("div", Object.assign({className: "x"}, rest), "Hi ", name, "!",
                           React.createElement("br", null))

- elements, attributes (strings, {expressions}, bare names = true), spread attributes and children, fragments
  (<>...</> -> React.Fragment), member tags (<Foo.Bar>), components (capitalised names are values), text with
  whitespace collapsed as React does, HTML entities (&amp; &lt; &gt; &quot; &nbsp; &#123; &#x7b;)
- the pragma comment `/** @jsx h */` (and `@jsxFrag Fragment`) picks other functions
- strings, template literals, comments and regular expressions are left as they are
- TypeScript in .tsx: type annotations are not removed (write .jsx, or plain JS types in JSDoc)
"""
import html
import re


class JSXError(Exception):
    pass


_ENT = re.compile(r"&(#x[0-9a-fA-F]+|#\d+|[A-Za-z]+);")
_PRE_JSX = set("([{,;:?=!&|+-*%~^<>}") | {"return", "case", "default", "yield", "await", "=>", ""}


def _entities(s):
    def rep(m):
        t = m.group(1)
        if t.startswith("#x"):
            return chr(int(t[2:], 16))
        if t.startswith("#"):
            return chr(int(t[1:]))
        r = html.unescape("&" + t + ";")
        return r
    return _ENT.sub(rep, s)


def _js_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\u2028", "\\u2028") + '"'


def _text_child(raw):
    """JSX text as React keeps it: lines trimmed, blank lines dropped, joined with one space"""
    lines = raw.split("\n")
    out = []
    for i, ln in enumerate(lines):
        t = ln.replace("\t", " ")
        if i > 0:
            t = t.lstrip(" ")
        if i < len(lines) - 1:
            t = t.rstrip(" ")
        if t:
            out.append(t)
    s = " ".join(out)
    return _js_str(_entities(s)) if s else None


class _T:
    def __init__(self, src, pragma, frag):
        self.s, self.i, self.pragma, self.frag = src, 0, pragma, frag
        self.out = []

    def run(self):
        s = self.s
        n = len(s)
        last = ""                                         # the last significant token: does a < start JSX here?
        while self.i < n:
            c = s[self.i]
            if c in "'\"`":
                j = self._skip_string(self.i)
                self.out.append(s[self.i:j])
                self.i = j
                last = "str"
                continue
            if s.startswith("//", self.i):
                j = s.find("\n", self.i)
                j = n if j < 0 else j
                self.out.append(s[self.i:j])
                self.i = j
                continue
            if s.startswith("/*", self.i):
                j = s.find("*/", self.i + 2)
                j = n if j < 0 else j + 2
                self.out.append(s[self.i:j])
                self.i = j
                continue
            if c == "/" and last in _PRE_JSX:             # a regular expression literal
                j = self._skip_regex(self.i)
                self.out.append(s[self.i:j])
                self.i = j
                last = "re"
                continue
            if c == "<" and last in _PRE_JSX and self.i + 1 < n and (s[self.i + 1].isalpha() or s[self.i + 1] in ">_$"):
                self.out.append(self.element())
                last = ")"
                continue
            if c.isspace():
                self.out.append(c)
                self.i += 1
                continue
            m = re.compile(r"[A-Za-z_$][\w$]*|=>|\d[\w.]*|.").match(s, self.i)
            tok = m.group(0)
            self.out.append(tok)
            self.i = m.end()
            last = tok if (tok in _PRE_JSX or tok in ("return", "case", "default", "yield", "await")) else "id"
        return "".join(self.out)

    def _skip_string(self, i):
        s, q = self.s, self.s[i]
        j = i + 1
        while j < len(s):
            if s[j] == "\\":
                j += 2
                continue
            if q == "`" and s.startswith("${", j):
                depth, j = 1, j + 2
                while j < len(s) and depth:
                    if s[j] in "'\"`":
                        j = self._skip_string(j)
                        continue
                    depth += s[j] == "{"
                    depth -= s[j] == "}"
                    j += 1
                continue
            if s[j] == q:
                return j + 1
            if s[j] == "\n" and q != "`":
                raise JSXError("a string is not closed")
            j += 1
        raise JSXError("a string is not closed")

    def _skip_regex(self, i):
        s, j, cls = self.s, i + 1, False
        while j < len(s):
            c = s[j]
            if c == "\\":
                j += 2
                continue
            if c == "[":
                cls = True
            elif c == "]":
                cls = False
            elif c == "/" and not cls:
                j += 1
                while j < len(s) and s[j].isalpha():
                    j += 1
                return j
            elif c == "\n":
                return i + 1                              # (a division after all)
            j += 1
        return i + 1

    # ---------------------------------------------------------------- JSX
    def ws(self):
        while self.i < len(self.s) and self.s[self.i].isspace():
            self.i += 1

    def name(self):
        m = re.compile(r"[A-Za-z_$][\w$\-]*(?:[.:][A-Za-z_$][\w$\-]*)*").match(self.s, self.i)
        if not m:
            raise JSXError(f"a tag name expected at {self.s[self.i:self.i + 20]!r}")
        self.i = m.end()
        return m.group(0)

    def braced(self):
        """{ ... } with nested JSX inside: the JavaScript inside, turned"""
        assert self.s[self.i] == "{"
        depth, j = 0, self.i
        start = self.i + 1
        while j < len(self.s):
            c = self.s[j]
            if c in "'\"`":
                j = self._skip_string(j)
                continue
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    inner = self.s[start:j]
                    self.i = j + 1
                    return _T(inner, self.pragma, self.frag).run()
            j += 1
        raise JSXError("a { in JSX is not closed")

    def element(self):
        s = self.s
        self.i += 1                                       # <
        if s[self.i] == ">":                              # <> fragment
            self.i += 1
            kids = self.children("")
            return f"{self.pragma}({self.frag}, null{''.join(', ' + k for k in kids)})"
        tag = self.name()
        props, spreads, order = [], [], []
        while True:
            self.ws()
            if self.i >= len(s):
                raise IndexError(tag)
            if s.startswith("/>", self.i):
                self.i += 2
                return self._make(tag, order, [])
            if s[self.i] == ">":
                self.i += 1
                kids = self.children(tag)
                return self._make(tag, order, kids)
            if s[self.i] == "{":                          # {...spread}
                inner = self.braced().strip()
                if not inner.startswith("..."):
                    raise JSXError("an attribute in braces is a spread: {...props}")
                order.append(("spread", inner[3:].strip()))
                continue
            an = self.name()
            self.ws()
            if s[self.i] == "=":
                self.i += 1
                self.ws()
                if s[self.i] in "'\"":
                    j = s.index(s[self.i], self.i + 1)
                    val = _js_str(_entities(s[self.i + 1:j]))
                    self.i = j + 1
                elif s[self.i] == "{":
                    val = self.braced()
                elif s[self.i] == "<":
                    val = self.element()
                else:
                    raise JSXError(f"the value of {an} must be a string or {{...}}")
            else:
                val = "true"
            key = an if re.match(r"^[A-Za-z_$][\w$]*$", an) else _js_str(an)
            order.append(("prop", f"{key}: {val}"))

    def _make(self, tag, order, kids):
        t = tag if (tag[0].isupper() or "." in tag or tag[0] in "_$") else _js_str(tag)
        if not order:
            props = "null"
        elif all(k == "prop" for k, _ in order):
            props = "{" + ", ".join(v for _, v in order) + "}"
        else:
            parts, cur = [], []
            for k, v in order:
                if k == "prop":
                    cur.append(v)
                else:
                    if cur:
                        parts.append("{" + ", ".join(cur) + "}")
                        cur = []
                    parts.append(v)
            if cur:
                parts.append("{" + ", ".join(cur) + "}")
            props = "Object.assign({}, " + ", ".join(parts) + ")"
        return f"{self.pragma}({t}, {props}{''.join(', ' + k for k in kids)})"

    def children(self, tag):
        s, kids, buf = self.s, [], ""
        while self.i < len(s):
            if s.startswith("</", self.i):
                t = _text_child(buf)
                if t:
                    kids.append(t)
                self.i += 2
                self.ws()
                close = "" if s[self.i] == ">" else self.name()
                self.ws()
                if s[self.i] != ">" or close != tag:
                    raise JSXError(f"<{tag or ''}> is closed by </{close}>")
                self.i += 1
                return kids
            c = s[self.i]
            if c == "<":
                t = _text_child(buf)
                if t:
                    kids.append(t)
                buf = ""
                kids.append(self.element())
                continue
            if c == "{":
                t = _text_child(buf)
                if t:
                    kids.append(t)
                buf = ""
                inner = self.braced().strip()
                if inner and not re.fullmatch(r"/\*.*\*/", inner, re.S):
                    kids.append(inner[3:].strip() if inner.startswith("...") else inner)
                continue
            buf += c
            self.i += 1
        raise JSXError(f"<{tag or ''}> is not closed")


def transform(src):
    """JavaScript with JSX in it -> plain JavaScript"""
    m = re.search(r"@jsx\s+([\w.$]+)", src[:2000])
    pragma = m.group(1) if m else "React.createElement"
    m = re.search(r"@jsxFrag\s+([\w.$]+)", src[:2000])
    frag = m.group(1) if m else ("React.Fragment" if pragma == "React.createElement" else "Fragment")
    t = _T(src, pragma, frag)
    try:
        return t.run()
    except (IndexError, ValueError, AssertionError):    # the text ended inside a tag or an attribute
        line = src.count("\n", 0, min(t.i, len(src))) + 1
        raise JSXError(f"line {line}: the JSX is not complete (a tag, attribute or {{...}} is not closed)") from None
