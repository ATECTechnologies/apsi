"""apsi_plan: the parts of apsi.native the AOT compilers use (no in-process engine)"""


class NativeFunction:
    """(apsi run's machine-code functions: there are none in a build)"""


def _unpack(b, t, slot, C):
    ir = C.ir
    if t == C.I64:
        return slot()
    if t == C.BOOL:
        return b.trunc(slot(), ir.IntType(1))
    if t == C.F64:
        return b.bitcast(slot(), ir.DoubleType())
    if t == C.F32:
        return b.fptrunc(b.bitcast(slot(), ir.DoubleType()), ir.FloatType())
    if t[0] == "a":
        st = ir.Constant(C.lltype(t), ir.Undefined)
        st = b.insert_value(st, b.inttoptr(slot(), C.elem_ll(t[1]).as_pointer()), 0)
        st = b.insert_value(st, b.inttoptr(slot(), C.i8p()), 1)
        for k in range(t[2]):
            st = b.insert_value(st, slot(), [2, k])
        for k in range(t[2]):
            st = b.insert_value(st, slot(), [3, k])
        return st
    raise C.Unsupported(f"passing {C.tname(t)} from Python")
