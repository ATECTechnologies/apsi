"""The types of Apsi's IR (apsi/ir): what ANX C and the native compiler build, and ANX x64 / AArch64 read.
Written as LLVM's textual IR spells them (the GPU's path prints the module and reads it back), compared by that
spelling, and the scalar ones made once each (IntType(64) is IntType(64))."""


class Type:
    is_pointer = False

    def as_pointer(self, addrspace=0):
        return PointerType(self, addrspace)

    def __eq__(self, other):
        return isinstance(other, Type) and str(self) == str(other)

    def __ne__(self, other):
        return not self == other

    def __hash__(self):
        return hash(str(self))

    def __repr__(self):
        return f"<{type(self).__name__} {self}>"

    def _to_string(self):
        return str(self)

    def gep(self, i):
        raise TypeError(f"no element in {self}")


class _Single(Type):
    _one = None
    _text = ""

    def __new__(cls):
        if cls.__dict__.get("_one") is None:
            cls._one = super().__new__(cls)
        return cls._one

    def __str__(self):
        return self._text


class VoidType(_Single):
    _one = None
    _text = "void"


class LabelType(_Single):
    _one = None
    _text = "label"


class MetaDataType(_Single):
    _one = None
    _text = "metadata"


class HalfType(_Single):
    _one = None
    _text = "half"
    intrinsic_name = "f16"


class FloatType(_Single):
    _one = None
    _text = "float"
    intrinsic_name = "f32"


class DoubleType(_Single):
    _one = None
    _text = "double"
    intrinsic_name = "f64"


class IntType(Type):
    _made = {}

    def __new__(cls, bits):
        t = cls._made.get(bits)
        if t is None:
            t = super().__new__(cls)
            t.width = bits
            cls._made[bits] = t
        return t

    def __init__(self, bits):
        pass

    def __str__(self):
        return f"i{self.width}"

    @property
    def intrinsic_name(self):
        return str(self)

    def __getnewargs__(self):
        return (self.width,)


class PointerType(Type):
    is_pointer = True

    def __init__(self, pointee, addrspace=0):
        self.pointee = pointee
        self.addrspace = addrspace

    def __str__(self):
        return f"{self.pointee}{f' addrspace({self.addrspace})' if self.addrspace else ''}*"

    @property
    def intrinsic_name(self):
        return f"p{self.addrspace}{self.pointee.intrinsic_name}"

    def gep(self, i):
        return self.pointee


class ArrayType(Type):
    def __init__(self, element, count):
        self.element = element
        self.count = count

    @property
    def elements(self):
        return [self.element] * self.count

    def __str__(self):
        return f"[{self.count} x {self.element}]"

    def gep(self, i):
        return self.element


class VectorType(Type):
    def __init__(self, element, count):
        self.element = element
        self.count = count

    @property
    def elements(self):
        return [self.element] * self.count

    def __str__(self):
        return f"<{self.count} x {self.element}>"

    @property
    def intrinsic_name(self):
        return f"v{self.count}{self.element.intrinsic_name}"

    def gep(self, i):
        return self.element


class LiteralStructType(Type):
    def __init__(self, elements, packed=False):
        self.elements = tuple(elements)
        self.packed = packed

    def __str__(self):
        body = ", ".join(str(e) for e in self.elements)
        return f"<{{{body}}}>" if self.packed else f"{{{body}}}"

    def gep(self, i):
        return self.elements[int(getattr(i, "constant", i))]


class IdentifiedStructType(Type):
    """a struct with a name (its body given later: set_body)"""

    def __init__(self, context, name, packed=False):
        self.context = context
        self.name = name
        self.packed = packed
        self.elements = None

    def set_body(self, *elements):
        self.elements = tuple(elements)

    @property
    def is_opaque(self):
        return self.elements is None

    def __str__(self):
        return f'%"{self.name}"'

    def __eq__(self, other):
        return self is other

    def __hash__(self):
        return id(self)

    def gep(self, i):
        return self.elements[int(getattr(i, "constant", i))]


class FunctionType(Type):
    def __init__(self, return_type, args, var_arg=False):
        self.return_type = return_type
        self.args = tuple(args)
        self.var_arg = var_arg

    def __str__(self):
        a = [str(t) for t in self.args] + (["..."] if self.var_arg else [])
        return f"{self.return_type} ({', '.join(a)})"
