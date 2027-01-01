"""Apsi's IR: the typed SSA form ANX C (apsi/anxc) and the native compiler (apsi/native/compiler.py) build, and
ANX x64 / AArch64 turn into machine code. Its text is LLVM's textual IR (the GPU's path prints a module and reads
it back); the builder's method names are that language's instruction names.

    m = Module("name"); f = Function(m, FunctionType(i64, [i64]), name="f")
    b = IRBuilder(f.append_basic_block("entry")); b.ret(b.add(f.args[0], Constant(i64, 1)))
"""
import contextlib
import struct

from .types import (Type, VoidType, LabelType, MetaDataType, HalfType, FloatType, DoubleType, IntType,  # noqa: F401
                    PointerType, ArrayType, VectorType, LiteralStructType, IdentifiedStructType, FunctionType)


# ------------------------------------------------------------------------------------------------- values
def _quote(name):
    return '"' + name.replace("\\", "\\5c").replace('"', "\\22") + '"'


class _Undefined:
    """the value 'undef' (Constant(t, Undefined))"""

    def __repr__(self):
        return "Undefined"


Undefined = _Undefined()


class Value:
    name = ""

    def __str__(self):
        return f"{self.type} {self.get_reference()}"

    def get_reference(self):
        return "%" + _quote(self.name)


def _fmt_float(t, v):
    tn = type(t).__name__
    if tn == "HalfType":
        h = struct.unpack("<H", struct.pack("<e", float(v)))[0]
        return "0xH%04X" % h
    if tn == "FloatType":
        v = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    return "0x%016X" % struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def _fmt_const(t, c):
    """the text of a constant of type t (without the type)"""
    tn = type(t).__name__
    if isinstance(c, _Undefined):
        return "undef"
    if tn in ("LiteralStructType", "IdentifiedStructType", "ArrayType", "VectorType"):
        if c is None:
            return "zeroinitializer"
        if isinstance(c, (bytes, bytearray)):
            return 'c"' + "".join(chr(x) if 32 <= x < 127 and x not in (34, 92) else "\\%02X" % x for x in c) + '"'
        els = t.elements if tn != "IdentifiedStructType" else t.elements
        items = []
        for k, e in enumerate(c):
            et = els[k] if tn in ("LiteralStructType", "IdentifiedStructType") else t.element
            items.append(str(e) if isinstance(e, Value) else f"{et} {_fmt_const(et, e)}")
        body = ", ".join(items)
        if tn == "ArrayType":
            return f"[{body}]"
        if tn == "VectorType":
            return f"<{body}>"
        return f"<{{{body}}}>" if t.packed else f"{{{body}}}"
    if tn == "IntType":
        if c is None:
            return "0"
        if t.width == 1:
            return "true" if c else "false"
        return str(int(c))
    if tn in ("FloatType", "DoubleType", "HalfType"):
        return _fmt_float(t, 0.0 if c is None else c)
    if tn == "PointerType":
        if c is None:
            return "null"
        if isinstance(c, Value):
            return c.get_reference()
        return f"inttoptr (i64 {int(c)} to {t})"
    if c is None:
        return "zeroinitializer"
    return str(c)


class _ConstOps:
    """constant expressions made from a constant or a global (bitcast, gep, ...)"""

    def bitcast(self, typ):
        return ConstExpr(typ, f"bitcast ({self} to {typ})", "bitcast", [self])

    def inttoptr(self, typ):
        return ConstExpr(typ, f"inttoptr ({self} to {typ})", "inttoptr", [self])

    def ptrtoint(self, typ):
        return ConstExpr(typ, f"ptrtoint ({self} to {typ})", "ptrtoint", [self])

    def gep(self, indices):
        src = self.type.pointee
        rt = _gep_type(src, indices, self.type.addrspace)
        idx = ", ".join(str(i) for i in indices)
        return ConstExpr(rt, f"getelementptr ({src}, {self}, {idx})", "getelementptr", [self] + list(indices))


class Constant(_ConstOps, Value):
    def __init__(self, typ, constant):
        self.type = typ
        self.constant = constant

    def get_reference(self):
        return _fmt_const(self.type, self.constant)

    def __repr__(self):
        return f"<Constant {self}>"

    @classmethod
    def literal_array(cls, elems):
        return cls(ArrayType(elems[0].type, len(elems)), list(elems))

    @classmethod
    def literal_struct(cls, elems):
        return cls(LiteralStructType([e.type for e in elems]), list(elems))


class ConstExpr(_ConstOps, Value):
    """a constant expression (bitcast (T @g to U), getelementptr (...))"""

    def __init__(self, typ, text, opname, operands):
        self.type = typ
        self._text = text
        self.opname = opname
        self.operands = list(operands)

    def get_reference(self):
        return self._text


FormattedConstant = ConstExpr


class MetaDataString(Value):
    def __init__(self, module, string):
        self.type = MetaDataType()
        self.string = string

    def get_reference(self):
        return '!"' + self.string.replace('"', "\\22") + '"'

    def __str__(self):
        return self.get_reference()


class MDValue(Value):
    def __init__(self, module, operands, index):
        self.type = MetaDataType()
        self.operands = list(operands)
        self.index = index

    def get_reference(self):
        return f"!{self.index}"

    def __str__(self):
        return self.get_reference()

    def body(self):
        parts = []
        for o in self.operands:
            if o is None:
                parts.append("null")
            elif isinstance(o, (MetaDataString, MDValue)):
                parts.append(o.get_reference())
            else:
                parts.append(str(o))
        return "!{" + ", ".join(parts) + "}"


class NamedMetaData:
    def __init__(self, name):
        self.name = name
        self.operands = []

    def add(self, md):
        self.operands.append(md)


class _AttrSet:
    """A set of attribute names, written sorted (a plain class: the Apsi converter makes no subclass of set)"""

    def __init__(self, items=()):
        self.items = set(items or ())

    def add(self, name):
        self.items.add(name)

    def discard(self, name):
        self.items.discard(name)

    def __contains__(self, name):
        return name in self.items

    def __iter__(self):
        return iter(self.items)

    def __len__(self):
        return len(self.items)

    def __bool__(self):
        return len(self.items) > 0

    def __str__(self):
        return " ".join(sorted(self.items))


class GlobalValue(_ConstOps, Value):
    def get_reference(self):
        return "@" + _quote(self.name)


class GlobalVariable(GlobalValue):
    def __init__(self, module, typ, name, addrspace=0):
        self.module = module
        self.value_type = typ
        self.type = PointerType(typ, addrspace)
        self.addrspace = addrspace
        self.name = module._global_name(name)
        self.initializer = None
        self.global_constant = False
        self.linkage = ""
        self.unnamed_addr = False
        self.align = None
        self.section = None
        self.storage_class = ""
        module.globals[self.name] = self

    def descr(self):
        kind = "constant" if self.global_constant else "global"
        lk = f"{self.linkage} " if self.linkage else ""
        if self.initializer is None and not self.linkage:
            lk = "external "
        ua = "unnamed_addr " if self.unnamed_addr else ""
        sp = f"addrspace({self.addrspace}) " if self.addrspace else ""
        init = f" {self.initializer.get_reference()}" if self.initializer is not None else ""
        al = f", align {self.align}" if self.align else ""
        sec = f', section "{self.section}"' if self.section else ""
        return f"{self.get_reference()} = {lk}{ua}{sp}{kind} {self.value_type}{init}{sec}{al}"


class Argument(Value):
    def __init__(self, parent, typ, name=""):
        self.parent = parent
        self.type = typ
        self.name = name
        self.attributes = _AttrSet()

    def add_attribute(self, attr):
        self.attributes.add(attr)


class Block(Value):
    def __init__(self, parent, name=""):
        self.parent = parent
        self.name = name
        self.instructions = []
        self.type = LabelType()

    @property
    def function(self):
        return self.parent

    @property
    def terminator(self):
        if self.instructions and self.instructions[-1].opname in _TERMINATORS:
            return self.instructions[-1]
        return None

    @property
    def is_terminated(self):
        return self.terminator is not None

    def __str__(self):
        return self.get_reference()

    def descr(self):
        lines = [f"{_quote(self.name)}:"]
        lines += ["  " + i.descr() for i in self.instructions]
        return "\n".join(lines)


class Function(GlobalValue):
    def __init__(self, module, ftype, name):
        self.module = module
        self.function_type = ftype
        self.type = PointerType(ftype)
        self.name = module._global_name(name)
        self.args = tuple(Argument(self, t, f".{k + 1}") for k, t in enumerate(ftype.args))
        self.blocks = []
        self.linkage = ""
        self.calling_convention = ""
        self.attributes = _AttrSet()
        self._names = {a.name: 0 for a in self.args}
        module.globals[self.name] = self

    @property
    def basic_blocks(self):
        return self.blocks

    @property
    def is_declaration(self):
        return not self.blocks

    @property
    def return_value(self):
        return self.function_type.return_type

    def _local_name(self, name):
        """a name not used yet in this function (names repeat in the source: .1, .2 appended)"""
        base = name or ""
        n = self._names.get(base)
        if n is None:
            self._names[base] = 0
            if base:
                return base
        k = (n or 0) + 1
        while True:
            cand = f"{base}.{k}"
            if cand not in self._names:
                self._names[base] = k
                self._names[cand] = 0
                return cand
            k += 1

    def append_basic_block(self, name=""):
        b = Block(self, self._local_name(name))
        self.blocks.append(b)
        return b

    def insert_basic_block(self, before, name=""):
        b = Block(self, self._local_name(name))
        self.blocks.insert(before, b)
        return b

    def descr(self):
        ft = self.function_type
        args = [f"{a.type} {a.get_reference()}" for a in self.args] + (["..."] if ft.var_arg else [])
        cc = f"{self.calling_convention} " if self.calling_convention else ""
        attrs = f" {self.attributes}" if self.attributes else ""
        head = f"{cc}{ft.return_type} {self.get_reference()}({', '.join(args)}){attrs}"
        if not self.blocks:
            return f"declare {head}"
        lk = f"{self.linkage} " if self.linkage else ""
        body = "\n".join(b.descr() for b in self.blocks)
        return f"define {lk}{head}\n{{\n{body}\n}}"


class InlineAsm:
    def __init__(self, ftype, asm, constraint, side_effect=False):
        self.type = ftype.return_type
        self.function_type = ftype
        self.asm = asm
        self.constraint = constraint
        self.side_effect = side_effect
        self.calling_convention = ""

    def get_reference(self):
        se = " sideeffect" if self.side_effect else ""
        esc = self.asm.replace('"', "\\22")
        return f'asm{se} "{esc}", "{self.constraint}"'

    def __str__(self):
        return f"{self.type} {self.get_reference()}"


# ------------------------------------------------------------------------------------------------- instructions
_TERMINATORS = {"br", "ret", "ret void", "unreachable", "switch", "indirectbr"}
_ICMP = {"==": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge"}


class Instruction(Value):
    def __init__(self, parent, typ, opname, operands, name="", flags=()):
        self.parent = parent
        self.type = typ
        self.opname = opname
        self.operands = list(operands)
        self.flags = list(flags)
        self.metadata = {}
        self.name = parent.parent._local_name(name) if (parent is not None and not isinstance(typ, VoidType)) \
            else name

    @property
    def function(self):
        return self.parent.parent

    @property
    def module(self):
        return self.parent.parent.module

    def replace_usage(self, old, new):
        self.operands = [new if o is old else o for o in self.operands]

    def set_metadata(self, name, node):
        self.metadata[name] = node

    def _ops_text(self, ops):
        return ", ".join(str(o) for o in ops)

    def descr(self):
        res = f"{self.get_reference()} = " if not isinstance(self.type, VoidType) else ""
        fl = "".join(f" {f}" for f in self.flags)
        return f"{res}{self._body(fl)}"

    def _body(self, fl):
        op = self.opname
        o = self.operands
        if len(o) == 2 and op not in ("store",):
            return f"{op}{fl} {o[0].type} {o[0].get_reference()}, {o[1].get_reference()}"
        if len(o) == 1:
            return f"{op}{fl} {o[0]}"
        return f"{op}{fl} {self._ops_text(o)}"


class CallInstr(Instruction):
    def __init__(self, parent, func, args, name="", cconv=None, tail=False, fastmath=(), attrs=()):
        ft = func.function_type if hasattr(func, "function_type") else func.type.pointee   # (through a pointer)
        self._ftype = ft
        params = ft.args
        args = list(args)
        if len(args) < len(params) or (len(args) != len(params) and not ft.var_arg):
            raise TypeError(f"{getattr(func, 'name', 'the function')} takes {len(params)} arguments, given {len(args)}")
        for k, (a, p) in enumerate(zip(args, params)):
            if a.type != p:
                raise TypeError(f"Type of #{k + 1} arg mismatch: {p} != {a.type}")
        super().__init__(parent, ft.return_type, "call", [func] + args, name=name)
        self.cconv = cconv if cconv is not None else getattr(func, "calling_convention", "")
        self.tail = tail
        self.fastmath = _AttrSet(fastmath)
        self.attributes = _AttrSet(attrs)
        self.arg_attributes = {}

    @property
    def callee(self):
        return self.operands[0]

    @callee.setter
    def callee(self, f):
        self.operands[0] = f

    @property
    def args(self):
        return self.operands[1:]

    def _body(self, fl):
        f = self.callee
        ft = self._ftype
        tail = "tail " if self.tail else ""
        fm = "".join(f" {x}" for x in sorted(self.fastmath))
        cc = f" {self.cconv}" if self.cconv else ""
        sig = f"{ft.return_type}" if not ft.var_arg else f"{ft}"
        return f"{tail}call{fm}{cc} {sig} {f.get_reference()}({self._ops_text(self.args)})"


class PhiInstr(Instruction):
    def __init__(self, parent, typ, name="", flags=()):
        super().__init__(parent, typ, "phi", [], name=name, flags=flags)
        self.incomings = []

    def add_incoming(self, value, block):
        self.incomings.append((value, block))

    def replace_usage(self, old, new):
        self.incomings = [((new if v is old else v), b) for v, b in self.incomings]

    def _body(self, fl):
        inc = ", ".join(f"[{v.get_reference()}, {b.get_reference()}]" for v, b in self.incomings)
        return f"phi{fl} {self.type} {inc}"


class CompareInstr(Instruction):
    def __init__(self, parent, opname, op, lhs, rhs, name="", flags=()):
        super().__init__(parent, IntType(1) if not isinstance(lhs.type, VectorType)
                         else VectorType(IntType(1), lhs.type.count), opname, [lhs, rhs], name=name, flags=flags)
        self.op = op

    def _body(self, fl):
        a, b = self.operands
        return f"{self.opname}{fl} {self.op} {a.type} {a.get_reference()}, {b.get_reference()}"


class CastInstr(Instruction):
    def __init__(self, parent, op, val, typ, name=""):
        super().__init__(parent, typ, op, [val], name=name)

    def _body(self, fl):
        return f"{self.opname} {self.operands[0]} to {self.type}"


class LoadInstr(Instruction):
    def __init__(self, parent, ptr, name="", typ=None):
        super().__init__(parent, typ if typ is not None else ptr.type.pointee, "load", [ptr], name=name)
        self.align = None

    @property
    def pointer(self):
        return self.operands[0]

    def _body(self, fl):
        al = f", align {self.align}" if self.align else ""
        return f"load {self.type}, {self.operands[0]}{al}"


class StoreInstr(Instruction):
    def __init__(self, parent, val, ptr):
        super().__init__(parent, VoidType(), "store", [val, ptr])
        self.align = None

    @property
    def value(self):
        return self.operands[0]

    @property
    def pointer(self):
        return self.operands[1]

    def _body(self, fl):
        al = f", align {self.align}" if self.align else ""
        return f"store {self.operands[0]}, {self.operands[1]}{al}"


class LoadAtomicInstr(Instruction):
    def __init__(self, parent, ptr, ordering, align, name="", typ=None):
        super().__init__(parent, typ if typ is not None else ptr.type.pointee, "load atomic", [ptr], name=name)
        self.ordering = ordering
        self.align = align

    def _body(self, fl):
        return f"load atomic {self.type}, {self.operands[0]} {self.ordering}, align {self.align}"


class StoreAtomicInstr(Instruction):
    def __init__(self, parent, val, ptr, ordering, align):
        super().__init__(parent, VoidType(), "store atomic", [val, ptr])
        self.ordering = ordering
        self.align = align

    def _body(self, fl):
        return f"store atomic {self.operands[0]}, {self.operands[1]} {self.ordering}, align {self.align}"


class AllocaInstr(Instruction):
    def __init__(self, parent, typ, count, name=""):
        super().__init__(parent, PointerType(typ), "alloca", [count] if count is not None else [], name=name)
        self.allocated_type = typ
        self.align = None

    def _body(self, fl):
        n = f", {self.operands[0]}" if self.operands else ""
        al = f", align {self.align}" if self.align else ""
        return f"alloca {self.allocated_type}{n}{al}"


def _gep_type(src, indices, addrspace=0):
    t = src
    for i in list(indices)[1:]:
        t = t.gep(i)
    return PointerType(t, addrspace)


class GEPInstr(Instruction):
    def __init__(self, parent, ptr, indices, inbounds, name="", source_etype=None):
        src = source_etype if source_etype is not None else ptr.type.pointee
        super().__init__(parent, _gep_type(src, indices, getattr(ptr.type, "addrspace", 0)), "getelementptr",
                         [ptr] + list(indices), name=name)
        self.source_etype = src
        self.inbounds = inbounds

    @property
    def pointer(self):
        return self.operands[0]

    @property
    def indices(self):
        return self.operands[1:]

    def _body(self, fl):
        ib = " inbounds" if self.inbounds else ""
        return f"getelementptr{ib} {self.source_etype}, {self._ops_text(self.operands)}"


class SelectInstr(Instruction):
    def __init__(self, parent, cond, lhs, rhs, name="", flags=()):
        super().__init__(parent, lhs.type, "select", [cond, lhs, rhs], name=name, flags=flags)

    def _body(self, fl):
        return f"select{fl} {self._ops_text(self.operands)}"


def _agg_type(t, indices):
    for i in indices:
        t = t.gep(i)
    return t


class ExtractValue(Instruction):
    def __init__(self, parent, agg, indices, name=""):
        super().__init__(parent, _agg_type(agg.type, indices), "extractvalue", [agg], name=name)
        self.indices = list(indices)

    @property
    def aggregate(self):
        return self.operands[0]

    def _body(self, fl):
        return f"extractvalue {self.operands[0]}, {', '.join(str(i) for i in self.indices)}"


class InsertValue(Instruction):
    def __init__(self, parent, agg, elem, indices, name=""):
        super().__init__(parent, agg.type, "insertvalue", [agg, elem], name=name)
        self.indices = list(indices)

    @property
    def aggregate(self):
        return self.operands[0]

    @property
    def value(self):
        return self.operands[1]

    def _body(self, fl):
        return f"insertvalue {self.operands[0]}, {self.operands[1]}, {', '.join(str(i) for i in self.indices)}"


class ExtractElement(Instruction):
    def __init__(self, parent, vector, index, name=""):
        super().__init__(parent, vector.type.element, "extractelement", [vector, index], name=name)

    def _body(self, fl):
        return f"extractelement {self._ops_text(self.operands)}"


class InsertElement(Instruction):
    def __init__(self, parent, vector, value, index, name=""):
        super().__init__(parent, vector.type, "insertelement", [vector, value, index], name=name)

    def _body(self, fl):
        return f"insertelement {self._ops_text(self.operands)}"


class ShuffleVector(Instruction):
    def __init__(self, parent, v1, v2, mask, name=""):
        n = mask.type.count if hasattr(mask.type, "count") else len(mask.constant)
        super().__init__(parent, VectorType(v1.type.element, n), "shufflevector", [v1, v2, mask], name=name)

    def _body(self, fl):
        return f"shufflevector {self._ops_text(self.operands)}"


class AtomicRMW(Instruction):
    def __init__(self, parent, op, ptr, val, ordering, name=""):
        super().__init__(parent, val.type, "atomicrmw", [ptr, val], name=name)
        self.operation = op
        self.ordering = ordering

    def _body(self, fl):
        return f"atomicrmw {self.operation} {self._ops_text(self.operands)} {self.ordering}"


class CmpXchg(Instruction):
    def __init__(self, parent, ptr, cmp, val, ordering, failordering, name=""):
        super().__init__(parent, LiteralStructType([val.type, IntType(1)]), "cmpxchg", [ptr, cmp, val], name=name)
        self.ordering = ordering
        self.failordering = failordering

    def _body(self, fl):
        return f"cmpxchg {self._ops_text(self.operands)} {self.ordering} {self.failordering}"


class Fence(Instruction):
    def __init__(self, parent, ordering, targetscope=None, name=""):
        super().__init__(parent, VoidType(), "fence", [], name=name)
        self.ordering = ordering
        self.targetscope = targetscope

    def _body(self, fl):
        sc = f' syncscope("{self.targetscope}")' if self.targetscope else ""
        return f"fence{sc} {self.ordering}"


class Branch(Instruction):
    def _body(self, fl):
        o = self.operands
        if len(o) == 1:
            return f"br {o[0].type} {o[0].get_reference()}"
        return f"br {o[0]}, label {o[1].get_reference()}, label {o[2].get_reference()}"


class Ret(Instruction):
    @property
    def return_value(self):
        return self.operands[0] if self.operands else None

    def _body(self, fl):
        return f"ret {self.operands[0]}" if self.operands else "ret void"


class Unreachable(Instruction):
    def _body(self, fl):
        return "unreachable"


class SwitchInstr(Instruction):
    def __init__(self, parent, val, default):
        super().__init__(parent, VoidType(), "switch", [val, default])
        self.cases = []

    @property
    def default(self):
        return self.operands[1]

    def add_case(self, val, block):
        if not isinstance(val, Value):
            val = Constant(self.operands[0].type, val)
        self.cases.append((val, block))

    def _body(self, fl):
        cs = " ".join(f"{v}, label {b.get_reference()}" for v, b in self.cases)
        return f"switch {self.operands[0]}, label {self.operands[1].get_reference()} [{cs}]"


# ------------------------------------------------------------------------------------------------- the builder
class IRBuilder:
    def __init__(self, block=None):
        self._block = None
        self._at = None                                 # (insert before this index; None: at the end)
        if block is not None:
            self.position_at_end(block)

    @property
    def block(self):
        return self._block

    basic_block = block

    @property
    def function(self):
        return self._block.parent

    @property
    def module(self):
        return self._block.parent.module

    def position_at_end(self, block):
        self._block = block
        self._at = None

    def position_at_start(self, block):
        self._block = block
        self._at = 0

    def position_before(self, instr):
        self._block = instr.parent
        self._at = instr.parent.instructions.index(instr)

    def position_after(self, instr):
        self._block = instr.parent
        self._at = instr.parent.instructions.index(instr) + 1

    def goto_block(self, block):
        return self._goto(block, None)

    @contextlib.contextmanager
    def _goto(self, block, at):
        old = self._block, self._at
        self._block, self._at = block, at
        try:
            yield
        finally:
            self._block, self._at = old

    def append_basic_block(self, name=""):
        return self.function.append_basic_block(name)

    def _insert(self, instr):
        if self._at is None:
            self._block.instructions.append(instr)
        else:
            self._block.instructions.insert(self._at, instr)
            self._at += 1
        return instr

    # -- arithmetic
    def _bin(self, op, a, b, name="", flags=()):
        if a.type != b.type:
            raise ValueError(f"operands of {op} differ in type: {a.type} and {b.type}")
        return self._insert(Instruction(self._block, a.type, op, [a, b], name=name, flags=flags))

    def add(self, a, b, name="", flags=()): return self._bin("add", a, b, name, flags)
    def sub(self, a, b, name="", flags=()): return self._bin("sub", a, b, name, flags)
    def mul(self, a, b, name="", flags=()): return self._bin("mul", a, b, name, flags)
    def sdiv(self, a, b, name="", flags=()): return self._bin("sdiv", a, b, name, flags)
    def udiv(self, a, b, name="", flags=()): return self._bin("udiv", a, b, name, flags)
    def srem(self, a, b, name="", flags=()): return self._bin("srem", a, b, name, flags)
    def urem(self, a, b, name="", flags=()): return self._bin("urem", a, b, name, flags)
    def shl(self, a, b, name="", flags=()): return self._bin("shl", a, b, name, flags)
    def lshr(self, a, b, name="", flags=()): return self._bin("lshr", a, b, name, flags)
    def ashr(self, a, b, name="", flags=()): return self._bin("ashr", a, b, name, flags)
    def and_(self, a, b, name="", flags=()): return self._bin("and", a, b, name, flags)
    def or_(self, a, b, name="", flags=()): return self._bin("or", a, b, name, flags)
    def xor(self, a, b, name="", flags=()): return self._bin("xor", a, b, name, flags)
    def fadd(self, a, b, name="", flags=()): return self._bin("fadd", a, b, name, flags)
    def fsub(self, a, b, name="", flags=()): return self._bin("fsub", a, b, name, flags)
    def fmul(self, a, b, name="", flags=()): return self._bin("fmul", a, b, name, flags)
    def fdiv(self, a, b, name="", flags=()): return self._bin("fdiv", a, b, name, flags)
    def frem(self, a, b, name="", flags=()): return self._bin("frem", a, b, name, flags)

    def fneg(self, a, name="", flags=()):
        i = Instruction(self._block, a.type, "fneg", [a], name=name, flags=flags)
        i._body = lambda fl, i=i: f"fneg{fl} {i.operands[0]}"
        return self._insert(i)

    def not_(self, a, name=""):
        ones = Constant(a.type, -1) if isinstance(a.type, IntType) else \
            Constant(a.type, [-1] * a.type.count)
        return self.xor(a, ones, name=name)

    def neg(self, a, name=""):
        return self.sub(Constant(a.type, 0), a, name=name)

    def _with_overflow(self, op, a, b, name=""):
        t = a.type
        fn = self.module.declare_intrinsic(f"llvm.{op}.with.overflow.{t}",
                                           fnty=FunctionType(LiteralStructType([t, IntType(1)]), [t, t]))
        return self.call(fn, [a, b], name=name)

    def sadd_with_overflow(self, a, b, name=""): return self._with_overflow("sadd", a, b, name)
    def ssub_with_overflow(self, a, b, name=""): return self._with_overflow("ssub", a, b, name)
    def smul_with_overflow(self, a, b, name=""): return self._with_overflow("smul", a, b, name)
    def uadd_with_overflow(self, a, b, name=""): return self._with_overflow("uadd", a, b, name)
    def usub_with_overflow(self, a, b, name=""): return self._with_overflow("usub", a, b, name)
    def umul_with_overflow(self, a, b, name=""): return self._with_overflow("umul", a, b, name)

    # -- comparisons
    def _icmp(self, pre, op, a, b, name=""):
        p = _ICMP.get(op, op)
        if p in ("lt", "le", "gt", "ge"):
            p = pre + p
        return self._insert(CompareInstr(self._block, "icmp", p, a, b, name=name))

    def icmp_signed(self, op, a, b, name=""): return self._icmp("s", op, a, b, name)
    def icmp_unsigned(self, op, a, b, name=""): return self._icmp("u", op, a, b, name)

    def _fcmp(self, pre, op, a, b, name="", flags=()):
        p = op if op in ("ord", "uno") else pre + _ICMP.get(op, op)
        return self._insert(CompareInstr(self._block, "fcmp", p, a, b, name=name, flags=flags))

    def fcmp_ordered(self, op, a, b, name="", flags=()): return self._fcmp("o", op, a, b, name, flags)
    def fcmp_unordered(self, op, a, b, name="", flags=()): return self._fcmp("u", op, a, b, name, flags)

    # -- conversions
    def _cast(self, op, v, t, name=""):
        if v.type == t:                                 # (no change: the value itself)
            return v
        return self._insert(CastInstr(self._block, op, v, t, name=name))

    def trunc(self, v, t, name=""): return self._cast("trunc", v, t, name)
    def zext(self, v, t, name=""): return self._cast("zext", v, t, name)
    def sext(self, v, t, name=""): return self._cast("sext", v, t, name)
    def fptrunc(self, v, t, name=""): return self._cast("fptrunc", v, t, name)
    def fpext(self, v, t, name=""): return self._cast("fpext", v, t, name)
    def bitcast(self, v, t, name=""): return self._cast("bitcast", v, t, name)
    def addrspacecast(self, v, t, name=""): return self._cast("addrspacecast", v, t, name)
    def fptoui(self, v, t, name=""): return self._cast("fptoui", v, t, name)
    def uitofp(self, v, t, name=""): return self._cast("uitofp", v, t, name)
    def fptosi(self, v, t, name=""): return self._cast("fptosi", v, t, name)
    def sitofp(self, v, t, name=""): return self._cast("sitofp", v, t, name)
    def ptrtoint(self, v, t, name=""): return self._cast("ptrtoint", v, t, name)
    def inttoptr(self, v, t, name=""): return self._cast("inttoptr", v, t, name)

    # -- memory
    def alloca(self, typ, size=None, name=""):
        return self._insert(AllocaInstr(self._block, typ, size, name=name))

    def load(self, ptr, name="", align=None, typ=None):
        i = LoadInstr(self._block, ptr, name=name, typ=typ)
        i.align = align
        return self._insert(i)

    def store(self, value, ptr, align=None):
        if ptr.type.pointee != value.type:
            raise TypeError(f"cannot store {value.type} to {ptr.type}: mismatching types")
        i = StoreInstr(self._block, value, ptr)
        i.align = align
        return self._insert(i)

    def load_atomic(self, ptr, ordering, align, name="", typ=None):
        return self._insert(LoadAtomicInstr(self._block, ptr, ordering, align, name=name, typ=typ))

    def store_atomic(self, value, ptr, ordering, align):
        return self._insert(StoreAtomicInstr(self._block, value, ptr, ordering, align))

    def gep(self, ptr, indices, inbounds=False, name="", source_etype=None):
        return self._insert(GEPInstr(self._block, ptr, indices, inbounds, name=name, source_etype=source_etype))

    def atomic_rmw(self, op, ptr, val, ordering, name=""):
        return self._insert(AtomicRMW(self._block, op, ptr, val, ordering, name=name))

    def cmpxchg(self, ptr, cmp, val, ordering, failordering=None, name=""):
        return self._insert(CmpXchg(self._block, ptr, cmp, val, ordering, failordering or ordering, name=name))

    def fence(self, ordering, targetscope=None, name=""):
        return self._insert(Fence(self._block, ordering, targetscope, name=name))

    # -- aggregates and vectors
    def extract_value(self, agg, idx, name=""):
        return self._insert(ExtractValue(self._block, agg, idx if isinstance(idx, (list, tuple)) else [idx], name=name))

    def insert_value(self, agg, value, idx, name=""):
        return self._insert(InsertValue(self._block, agg, value, idx if isinstance(idx, (list, tuple)) else [idx],
                                        name=name))

    def extract_element(self, vector, idx, name=""):
        return self._insert(ExtractElement(self._block, vector, idx, name=name))

    def insert_element(self, vector, value, idx, name=""):
        return self._insert(InsertElement(self._block, vector, value, idx, name=name))

    def shuffle_vector(self, v1, v2, mask, name=""):
        return self._insert(ShuffleVector(self._block, v1, v2, mask, name=name))

    def select(self, cond, a, b, name="", flags=()):
        return self._insert(SelectInstr(self._block, cond, a, b, name=name, flags=flags))

    def phi(self, typ, name="", flags=()):
        return self._insert(PhiInstr(self._block, typ, name=name, flags=flags))

    # -- calls and control flow
    def call(self, fn, args, name="", cconv=None, tail=False, fastmath=(), attrs=(), arg_attrs=None):
        return self._insert(CallInstr(self._block, fn, args, name=name, cconv=cconv, tail=tail, fastmath=fastmath,
                                      attrs=attrs))

    def branch(self, target):
        return self._insert(Branch(self._block, VoidType(), "br", [target]))

    def cbranch(self, cond, t, f):
        return self._insert(Branch(self._block, VoidType(), "br", [cond, t, f]))

    def switch(self, value, default):
        return self._insert(SwitchInstr(self._block, value, default))

    def ret(self, value):
        return self._insert(Ret(self._block, VoidType(), "ret", [value]))

    def ret_void(self):
        return self._insert(Ret(self._block, VoidType(), "ret void", []))

    def unreachable(self):
        return self._insert(Unreachable(self._block, VoidType(), "unreachable", []))

    @contextlib.contextmanager
    def if_then(self, pred, likely=None):
        bb = self._block
        then = self.append_basic_block(bb.name + ".if")
        after = self.append_basic_block(bb.name + ".endif")
        self.cbranch(pred, then, after)
        self.position_at_end(then)
        yield after
        if not self._block.is_terminated:
            self.branch(after)
        self.position_at_end(after)

    @contextlib.contextmanager
    def if_else(self, pred, likely=None):
        bb = self._block
        then = self.append_basic_block(bb.name + ".if")
        other = self.append_basic_block(bb.name + ".else")
        after = self.append_basic_block(bb.name + ".endif")
        self.cbranch(pred, then, other)

        @contextlib.contextmanager
        def go(block):
            self.position_at_end(block)
            yield block
            if not self._block.is_terminated:
                self.branch(after)
        yield go(then), go(other)
        self.position_at_end(after)


# ------------------------------------------------------------------------------------------------- the module
class Context:
    def __init__(self):
        self.identified_types = {}

    def get_identified_type(self, name, packed=False):
        t = self.identified_types.get(name)
        if t is None:
            t = self.identified_types[name] = IdentifiedStructType(self, name, packed)
        return t


global_context = Context()


class Module:
    def __init__(self, name="", context=global_context):
        self.name = name
        self.context = context
        self.globals = {}
        self.triple = ""
        self.data_layout = ""
        self.metadata = []
        self.namedmetadata = {}

    def _global_name(self, name):
        if name in self.globals:
            raise KeyError(f"the name {name!r} is used already in the module")
        return name

    @property
    def functions(self):
        return [v for v in self.globals.values() if isinstance(v, Function)]

    @property
    def global_values(self):
        return list(self.globals.values())

    def get_global(self, name):
        return self.globals[name]

    def add_global(self, gv):
        self.globals[gv.name] = gv

    def get_unique_name(self, name=""):
        k, cand = 0, name
        while cand in self.globals:
            k += 1
            cand = f"{name}.{k}"
        return cand

    def declare_intrinsic(self, name, types=(), fnty=None):
        f = self.globals.get(name)
        if f is not None:
            return f
        if fnty is None:
            raise ValueError(f"the type of {name} is needed")
        return Function(self, fnty, name=name)

    def add_metadata(self, operands):
        md = MDValue(self, operands, len(self.metadata))
        self.metadata.append(md)
        return md

    def add_named_metadata(self, name, element=None):
        nm = self.namedmetadata.get(name)
        if nm is None:
            nm = self.namedmetadata[name] = NamedMetaData(name)
        if element is not None:
            nm.add(self.add_metadata(element) if not isinstance(element, MDValue) else element)
        return nm

    def __str__(self):
        out = [f'; ModuleID = "{self.name}"']
        if self.triple:
            out.append(f'target triple = "{self.triple}"')
        if self.data_layout:
            out.append(f'target datalayout = "{self.data_layout}"')
        out.append("")
        for t in self.context.identified_types.values():
            if t.elements is not None:
                body = ", ".join(str(e) for e in t.elements)
                out.append(f"{t} = type {'<' if t.packed else ''}{{{body}}}{'>' if t.packed else ''}")
        for g in self.globals.values():
            if isinstance(g, GlobalVariable):
                out.append(g.descr())
        out.append("")
        for g in self.globals.values():
            if isinstance(g, Function):
                out.append(g.descr())
                out.append("")
        for nm in self.namedmetadata.values():
            out.append(f"!{nm.name} = !{{{', '.join(m.get_reference() for m in nm.operands)}}}")
        for md in self.metadata:
            out.append(f"{md.get_reference()} = {md.body()}")
        return "\n".join(out) + "\n"
