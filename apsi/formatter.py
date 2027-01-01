"""`apsi fmt` — canonical formatting for .apsi files.

Safe by construction: the formatted text must parse to exactly the same syntax
tree as the original, otherwise the file is left untouched.
"""
from . import ast as A
from .errors import ApsiError
from .parser import parse
from .fmt_text import SPACED, _annotated_item, _format_line, _bracket_delta, format_source   # noqa: F401

def _tree(src):
    import re
    hidden = {}                       # the parser's hidden names (__d3, __p4, __q5) differ between two parses

    def norm(n):
        if isinstance(n, str) and re.fullmatch(r"__[dpq]\d+", n):
            return hidden.setdefault(n, f"__hidden{len(hidden)}")
        if isinstance(n, list):
            return [norm(x) for x in n]
        if isinstance(n, tuple):
            return tuple(norm(x) for x in n)
        if isinstance(n, A.AST):
            return (type(n).__name__,) + tuple(norm(getattr(n, f)) for f in n._fields)
        return n
    return norm(parse(src).body)


def format_checked(src):
    """Return (formatted, changed). Raises ApsiError if the input doesn't parse."""
    before = _tree(src)
    new = format_source(src)
    try:
        after = _tree(new)
    except ApsiError:
        return src, False
    if after != before:
        return src, False
    return new, new != src
