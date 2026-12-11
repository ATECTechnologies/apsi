"""Types of Apsi's shader language (GPU kernels and shaders, compiled by Apsi to SPIR-V for Vulkan and GLSL for OpenGL).

On the GPU `Float` is 32-bit and `Int` is a 32-bit signed integer (what every GPU runs at full speed); `Float64` is
the 64-bit float for cards that have it."""


class T:
    __slots__ = ("kind", "elem", "n", "name", "fields")

    def __init__(self, kind, elem=None, n=0, name="", fields=None):
        self.kind, self.elem, self.n, self.name, self.fields = kind, elem, n, name, fields

    def key(self):
        if self.kind == "struct":
            return ("struct", self.name)
        return (self.kind, self.elem.key() if self.elem else None, self.n)

    def __eq__(self, o):
        return isinstance(o, T) and self.key() == o.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        if self.kind == "vec":
            return {"f32": "Vec", "i32": "IVec", "bool": "BVec", "f64": "DVec"}[self.elem.kind] + str(self.n)
        if self.kind == "mat":
            return f"Mat{self.n}"
        if self.kind == "buffer":
            return f"Buffer[{self.elem!r}]"
        if self.kind == "struct":
            return self.name
        return {"f32": "Float", "i32": "Int", "u32": "UInt", "bool": "Bool", "f64": "Float64", "void": "None",
                "texture": "Texture", "uniform": f"Uniform[{self.elem!r}]"}.get(self.kind, self.kind)

    @property
    def scalar(self):
        return self.kind in ("f32", "i32", "u32", "bool", "f64")

    @property
    def base(self):
        """the scalar kind of a scalar or vector"""
        return self.elem.kind if self.kind == "vec" else self.kind

    @property
    def numeric(self):
        return self.base in ("f32", "i32", "u32", "f64")

    @property
    def floating(self):
        return self.base in ("f32", "f64") or self.kind == "mat"


VOID = T("void")
BOOL = T("bool")
F32 = T("f32")
F64 = T("f64")
I32 = T("i32")
U32 = T("u32")
TEXTURE = T("texture")


def vec(elem, n):
    return T("vec", elem, n) if n > 1 else elem


def mat(n):
    return T("mat", vec(F32, n), n)


def buffer(elem):
    return T("buffer", elem)


def uniform(st):
    return T("uniform", st)


NAMED = {"Float": F32, "Float32": F32, "Float64": F64, "Int": I32, "Int32": I32, "UInt": U32, "Bool": BOOL,
         "Vec2": vec(F32, 2), "Vec3": vec(F32, 3), "Vec4": vec(F32, 4), "IVec2": vec(I32, 2), "IVec3": vec(I32, 3),
         "IVec4": vec(I32, 4), "Mat2": mat(2), "Mat3": mat(3), "Mat4": mat(4), "Texture": TEXTURE, "None": VOID}


def size_align_std430(t, std140=False):
    """(size, alignment) of t in a buffer (std430; std140 for uniform blocks)"""
    if t.kind in ("f32", "i32", "u32", "bool"):
        return 4, 4
    if t.kind == "f64":
        return 8, 8
    if t.kind == "vec":
        s, _ = size_align_std430(t.elem)
        n = 4 if t.n == 3 else t.n
        return s * t.n, s * n
    if t.kind == "mat":
        col, al = size_align_std430(t.elem, std140)
        al = max(al, 16) if std140 else al
        stride = (col + al - 1) // al * al
        return stride * t.n, al
    if t.kind == "struct":
        off, al = 0, 4
        for _, ft in t.fields:
            s, a = size_align_std430(ft, std140)
            off = (off + a - 1) // a * a + s
            al = max(al, a)
        if std140:
            al = max(al, 16)
        return (off + al - 1) // al * al, al
    raise TypeError(f"no buffer layout for {t!r}")


def field_offsets(st, std140=False):
    out, off = [], 0
    for name, ft in st.fields:
        s, a = size_align_std430(ft, std140)
        off = (off + a - 1) // a * a
        out.append((name, ft, off))
        off += s
    return out
