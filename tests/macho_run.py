"""Run an x86-64 macOS program that ANX linked, here on x86-64 Linux, to check what the Mach-O linker wrote (tests
only; a Mac runs them itself). The image is read as dyld reads it: the segments of the load commands mapped, the
rebase and bind opcodes carried out, then main(argc, argv, envp, apple) from LC_MAIN. Imports bind to the C
library here (`_printf` -> printf); the few names macOS spells differently are mapped. Only plain C programs whose
structures match on both systems run correctly this way."""
import ctypes
import ctypes.util
import struct
import sys

LC_SEGMENT_64, LC_DYLD_INFO_ONLY, LC_MAIN = 0x19, 0x80000022, 0x80000028

libc = ctypes.CDLL(None)
libm = ctypes.CDLL(ctypes.util.find_library("m"))
_keep = []
MISSING = []


def _sym(name):
    n = name[1:] if name.startswith("_") else name
    n = n.split("$")[0]
    if n == "__stdoutp":
        return ctypes.addressof(ctypes.c_void_p.in_dll(libc, "stdout"))
    if n == "__stderrp":
        return ctypes.addressof(ctypes.c_void_p.in_dll(libc, "stderr"))
    if n == "__stdinp":
        return ctypes.addressof(ctypes.c_void_p.in_dll(libc, "stdin"))
    if n == "__error":
        n = "__errno_location"
    if n == "_NSGetEnviron":
        env = ctypes.c_void_p.in_dll(libc, "environ")
        f = ctypes.CFUNCTYPE(ctypes.c_void_p)(lambda: ctypes.addressof(env))
        _keep.append(f)
        return ctypes.cast(f, ctypes.c_void_p).value
    for lib in (libc, libm):
        try:
            return ctypes.cast(getattr(lib, n), ctypes.c_void_p).value
        except AttributeError:
            pass
    MISSING.append(name)
    return 0                                     # (not on this system: a call to it faults)


def _uleb(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            return v, i


def _sleb(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if not c & 0x80:
            if c & 0x40:
                v -= 1 << s
            return v, i


def load(data):
    magic, cpu, sub, ftype, ncmds, size, flags, _ = struct.unpack_from("<IiiIIIII", data, 0)
    assert magic == 0xFEEDFACF and cpu == 0x01000007 and ftype == 2, "not an x86-64 Mach-O executable"
    segs, info, entry = [], None, None
    o = 32
    for _ in range(ncmds):
        cmd, cs = struct.unpack_from("<II", data, o)
        assert cs and cs % 8 == 0, f"load command {cmd:#x}: size {cs}"
        if cmd == LC_SEGMENT_64:
            name, vm, vms, fo, fs = struct.unpack_from("<16sQQQQ", data, o + 8)
            segs.append((name.rstrip(b"\0").decode(), vm, vms, fo, fs))
        elif cmd == LC_DYLD_INFO_ONLY:
            info = struct.unpack_from("<10I", data, o + 8)
        elif cmd == LC_MAIN:
            entry = struct.unpack_from("<Q", data, o + 8)[0]
        o += cs
    assert o == 32 + size, "load commands' sizes"
    base_vm = min(vm for n, vm, vms, fo, fs in segs if n != "__PAGEZERO")
    top = max(vm + vms for n, vm, vms, fo, fs in segs)
    span = top - base_vm
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    mem = libc.mmap(None, span, 7, 0x22, -1, 0)
    slide = mem - base_vm
    for n, vm, vms, fo, fs in segs:
        if n != "__PAGEZERO" and fs:
            ctypes.memmove(vm + slide, data[fo:fo + fs], fs)
    seg_addr = [vm + slide for n, vm, vms, fo, fs in segs]
    rb_off, rb_size, bd_off, bd_size = info[:4]
    # rebase opcodes
    b, i, seg, off, n_reb = data[rb_off:rb_off + rb_size], 0, 0, 0, 0
    while i < len(b):
        op, imm = b[i] & 0xF0, b[i] & 0x0F
        i += 1
        if op == 0x00:
            break
        if op == 0x10:
            assert imm == 1
        elif op == 0x20:
            seg = imm
            off, i = _uleb(b, i)
        elif op == 0x50:
            for _ in range(imm):
                p = seg_addr[seg] + off
                ctypes.c_uint64.from_address(p).value += slide
                off += 8
                n_reb += 1
        else:
            raise ValueError(f"rebase opcode {op:#x}")
    # bind opcodes
    b, i, seg, off, name, add, n_bind = data[bd_off:bd_off + bd_size], 0, 0, 0, None, 0, 0
    while i < len(b):
        op, imm = b[i] & 0xF0, b[i] & 0x0F
        i += 1
        if op == 0x00:
            break
        if op == 0x10:
            assert imm == 1
        elif op == 0x40:
            e = b.index(b"\0", i)
            name = b[i:e].decode()
            i = e + 1
        elif op == 0x50:
            assert imm == 1
        elif op == 0x60:
            add, i = _sleb(b, i)
        elif op == 0x70:
            seg = imm
            off, i = _uleb(b, i)
        elif op == 0x90:
            ctypes.c_uint64.from_address(seg_addr[seg] + off).value = (_sym(name) + add) & (2 ** 64 - 1)
            off += 8
            add = 0
            n_bind += 1
        else:
            raise ValueError(f"bind opcode {op:#x}")
    return mem, base_vm, entry, n_reb, n_bind


def run(path, args=()):
    with open(path, "rb") as fh:
        data = fh.read()
    mem, base_vm, entry, _, _ = load(data)
    main = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))(mem + entry)
    argv = (ctypes.c_char_p * (len(args) + 2))(path.encode(), *[a.encode() for a in args], None)
    r = main(len(args) + 1, argv)
    libc.fflush(None)
    return r


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], sys.argv[2:]))
