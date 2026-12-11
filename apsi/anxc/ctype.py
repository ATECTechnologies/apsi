"""ANX C: C types with the target's sizes (LP64: Linux, macOS; LLP64: Windows)."""


class CType:
    __slots__ = ("kind", "size", "align", "unsigned", "base", "length", "fields", "ret", "params", "variadic",
                 "abi", "name", "complete", "is_const", "tag", "bits", "vla")

    def __init__(self, kind, size=0, align=1, unsigned=False, base=None):
        self.kind, self.size, self.align, self.unsigned, self.base = kind, size, align, unsigned, base
        self.length = None
        self.fields = None
        self.ret = None
        self.params = None
        self.variadic = False
        self.abi = None
        self.name = None
        self.complete = True
        self.is_const = False
        self.tag = None
        self.bits = None
        self.vla = None

    def __repr__(self):
        if self.kind == "ptr":
            return f"{self.base!r}*"
        if self.kind == "array":
            return f"{self.base!r}[{self.length}]"
        if self.kind in ("struct", "union"):
            return f"{self.kind} {self.tag or '?'}"
        if self.kind == "func":
            return f"fn({', '.join(map(repr, self.params or []))}) -> {self.ret!r}"
        return ("u" if self.unsigned else "") + self.kind

    # ---- classification
    def is_int(self):
        return self.kind in ("bool", "char", "short", "int", "long", "llong", "enum")

    def is_flt(self):
        return self.kind in ("float", "double", "ldouble")

    def is_num(self):
        return self.is_int() or self.is_flt()

    def is_ptr(self):
        return self.kind == "ptr"

    def is_scalar(self):
        return self.is_num() or self.kind == "ptr"

    def is_agg(self):
        return self.kind in ("struct", "union", "array")


class Target:
    """sizes and conventions of one target"""

    def __init__(self, os_name="linux", arch="x86_64"):
        self.os, self.arch = os_name, arch
        self.win = os_name == "windows"
        self.long_size = 4 if self.win else 8
        self.char_unsigned = arch == "aarch64" and not self.win and os_name != "macos"

    def make(self, kind, unsigned=False):
        sizes = {"void": 1, "bool": 1, "char": 1, "short": 2, "int": 4, "long": self.long_size, "llong": 8,
                 "float": 4, "double": 8, "ldouble": 8, "enum": 4}
        t = CType(kind, sizes[kind], sizes[kind] if kind != "void" else 1, unsigned)
        return t

    def ptr(self, base):
        return CType("ptr", 8, 8, True, base)

    def array(self, base, n):
        t = CType("array", (base.size * n) if n is not None else 0, base.align, False, base)
        t.length = n
        t.complete = n is not None
        return t

    def func(self, ret, params, variadic=False, abi=None):
        t = CType("func", 1, 1)
        t.ret, t.params, t.variadic, t.abi = ret, params, variadic, abi
        return t


def layout(t, members, union=False):
    """members: [(name or None, type, bits or None)] -> t.fields [(name, type, offset, bitoff, bits)], size, align;
    anonymous struct / union members are flattened (their fields reachable by name)"""
    fields = []
    off = 0
    align = 1
    bit = 0                                                   # bit position inside the current storage unit
    unit = None                                               # (offset, size) of the bit-field storage unit
    for name, ft, bits in members:
        if bits is not None:
            if bits == 0:
                unit = None
                bit = 0
                continue
            sz = ft.size
            if unit is None or bit + bits > sz * 8 or unit[1] != sz:
                o = (off + ft.align - 1) // ft.align * ft.align if not union else 0
                unit = (o, sz)
                bit = 0
                if not union:
                    off = o + sz
            fields.append((name, ft, unit[0], bit, bits))
            bit += bits
            align = max(align, ft.align)
            if union:
                off = max(off, sz)
            continue
        unit = None
        bit = 0
        o = 0 if union else (off + ft.align - 1) // ft.align * ft.align
        if name is None and ft.kind in ("struct", "union"):
            for (n2, t2, o2, b2, w2) in ft.fields:
                fields.append((n2, t2, o + o2, b2, w2))
        else:
            fields.append((name, ft, o, None, None))
        align = max(align, ft.align)
        off = max(off, ft.size) if union else o + ft.size
    size = (off + align - 1) // align * align
    t.fields, t.size, t.align, t.complete = fields, size, align, True
    return t


def field(t, name):
    for f in t.fields or []:
        if f[0] == name:
            return f
    return None
