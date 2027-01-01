"""ANX's in-process loader: C compiled by ANX (ELF objects on Linux, COFF on Windows) placed in this process's
memory and called through ctypes, with no C compiler, no linker and no shared library on disk.

    lib = load_c(path)                 # compiled once (kept by the source's hash), loaded here
    f = lib.apsi_x25519                # a ctypes function: set .argtypes / .restype as with ctypes.CDLL
    lib.address("name")                # a symbol's address

One block of memory holds the code, the read-only data, the data and one stub per imported function (the C
library's: `jmp [slot]`), so 32-bit relative references reach everything. The code is made executable and not
writable once the relocations are written. Thread-local variables and constructors are not supported here (the
host libraries do not use them): a program that needs them is built with `apsi build`.
"""
import ctypes
import ctypes.util
import hashlib
import os
import struct
import sys

from .elf import LinkError

WINDOWS = sys.platform == "win32"
PAGE = 0x1000


def _al(x, a):
    return (x + a - 1) // a * a


# ------------------------------------------------------------------ memory
class _Mem:
    def __init__(self, size):
        self.size = _al(max(size, 1), PAGE)
        if WINDOWS:
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.VirtualAlloc.restype = ctypes.c_void_p
            k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
            k.VirtualProtect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
                                         ctypes.POINTER(ctypes.c_uint32)]
            self._k = k
            self.base = k.VirtualAlloc(None, self.size, 0x3000, 0x04)          # MEM_COMMIT|RESERVE, READWRITE
            if not self.base:
                raise MemoryError("ANX loader: VirtualAlloc failed")
        else:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_long]
            libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            self._libc = libc
            flags = 0x22 if sys.platform != "darwin" else 0x1002                # MAP_PRIVATE|MAP_ANONYMOUS
            p = libc.mmap(None, self.size, 3, flags, -1, 0)                     # PROT_READ|PROT_WRITE
            if p in (None, ctypes.c_void_p(-1).value):
                raise MemoryError("ANX loader: mmap failed")
            self.base = p

    def write(self, off, data):
        ctypes.memmove(self.base + off, bytes(data), len(data))

    def protect_code(self, off, size):
        """[off, off+size) (page-aligned): readable and executable, no longer writable"""
        if size <= 0:
            return
        if WINDOWS:
            old = ctypes.c_uint32()
            if not self._k.VirtualProtect(self.base + off, size, 0x20, ctypes.byref(old)):   # EXECUTE_READ
                raise OSError("ANX loader: VirtualProtect failed")
        elif self._libc.mprotect(self.base + off, size, 5) != 0:                # PROT_READ|PROT_EXEC
            raise OSError(ctypes.get_errno(), "ANX loader: mprotect failed (is executable memory allowed?)")


# ------------------------------------------------------------------ what the C library gives
_LIBS = None


def _libs():
    global _LIBS
    if _LIBS is None:
        libs = []
        if WINDOWS:
            for n in ("ucrtbase", "kernel32", "ntdll", "ws2_32", "bcrypt", "advapi32"):
                try:
                    libs.append(ctypes.WinDLL(n))
                except OSError:
                    pass
        else:
            for n in (None, ctypes.util.find_library("m"), ctypes.util.find_library("c")):
                try:
                    libs.append(ctypes.CDLL(n))
                except OSError:
                    pass
        _LIBS = libs
    return _LIBS


def _resolve(name):
    if sys.platform == "darwin":
        from .macho import VARIANTS                     # (the 64-bit-inode functions ANX's headers describe)
        name = VARIANTS.get(name, name)
    for lib in _libs():
        try:
            return ctypes.cast(getattr(lib, name), ctypes.c_void_p).value
        except AttributeError:
            continue
    return None


# ------------------------------------------------------------------ objects to (sections, symbols, relocations)
def _elf_parts(data, name):
    """[(key, kind, body or None, size, align)], {global name: (key, offset)}, [(key, off, type, target, addend)]"""
    from .elf import Obj, _kind
    o = Obj(data, name)
    secs, syms, rels = [], {}, []
    for k, (nm, flags, body, align, size) in o.sections.items():
        if flags & 0x400:
            if size:
                raise LinkError(f"{name}: thread-local variables are not supported by the in-process loader")
            continue
        kind = "bss" if body is None else _kind(nm, flags)
        secs.append(((name, k), kind, body, size, align))
    commons = []
    for nm, bind, typ, shndx, value, size in o.syms:
        if bind in (1, 2) and nm:
            if shndx == 0xFFF2:
                commons.append((nm, size, max(value, 1)))
            elif 0 < shndx < 0xFF00 and shndx in o.sections:
                if nm not in syms or bind == 1:
                    syms[nm] = ((name, shndx), value)
    for nm, size, al in commons:
        key = (name, "common", nm)
        secs.append((key, "bss", None, size, al))
        syms.setdefault(nm, (key, 0))
    for k, rs in o.relocs.items():
        for off, typ, si, add in rs:
            nm, bind, styp, shndx, value, size = o.syms[si]
            if bind == 0 and 0 < shndx < 0xFF00:
                target = ("l", (name, shndx), value)
            else:
                target = ("g", nm)
            rels.append(((name, k), off, ("elf", typ), target, add))
    return secs, syms, rels


def _coff_parts(data, name):
    from .pe import Coff, _kind
    o = Coff(data, name)
    secs, syms, rels = [], {}, []
    for k, (nm, ch, body, size, al) in o.sections.items():
        if nm.startswith(".tls"):
            if size:
                raise LinkError(f"{name}: thread-local variables are not supported by the in-process loader")
            continue
        secs.append(((name, k), _kind(nm, ch), body, size, al))
    for j, (nm, value, sec, cls) in o.syms.items():
        if cls == 2 and sec > 0 and sec in o.sections:                         # IMAGE_SYM_CLASS_EXTERNAL
            syms[nm] = ((name, sec), value)
        elif cls == 2 and sec == 0 and value:                                  # a common symbol
            key = (name, "common", nm)
            secs.append((key, "bss", None, value, 16))
            syms.setdefault(nm, (key, 0))
    for k, rs in o.relocs.items():
        for va, si, typ in rs:
            nm, value, sec, cls = o.syms[si]
            if cls != 2 and sec > 0:
                target = ("l", (name, sec), value)
            else:
                target = ("g", nm)
            rels.append(((name, k), va, ("coff", typ), target, 0))
    return secs, syms, rels


# ------------------------------------------------------------------ the loader
class Loaded:
    """the loaded code: attribute access gives ctypes functions (as ctypes.CDLL does)"""

    def __init__(self, mem, symbols):
        self._mem = mem
        self._symbols = symbols
        self._funcs = {}

    def address(self, name):
        if name not in self._symbols:
            raise AttributeError(name)
        return self._symbols[name]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        f = self._funcs.get(name)
        if f is None:
            proto = (ctypes.WINFUNCTYPE if WINDOWS else ctypes.CFUNCTYPE)(ctypes.c_int)
            f = self._funcs[name] = proto(self.address(name))
        return f


def load_objects(objects, extra=None):
    """objects: [(name, bytes)] -> Loaded; extra: {name: address} of what the objects may call outside (before
    the host's own libraries are looked in)"""
    secs, syms, rels = [], {}, []
    for name, data in objects:
        s, y, r = (_coff_parts if data[:2] == b"\x64\x86" else _elf_parts)(data, name)
        secs += s
        for k, v in y.items():
            syms.setdefault(k, v)
        rels += r
    # imports: what no object defines
    imports = []
    for _, _, _, target, _ in rels:
        if target[0] == "g" and target[1] not in syms:
            n = target[1][6:] if target[1].startswith("__imp_") else target[1]     # (COFF: the slot itself)
            if n not in syms and n not in imports:
                imports.append(n)
    # layout: code, stubs | read-only data, data, zeroed data, import slots
    place, off = {}, 0
    for kind in ("text",):
        for key, k, body, size, al in secs:
            if k == kind:
                off = _al(off, al)
                place[key] = off
                off += size
    stubs = _al(off, 16)
    off = stubs + 16 * len(imports)
    code_end = _al(off, PAGE)
    off = code_end
    for kind in ("rodata", "rdata", "data", "bss"):
        for key, k, body, size, al in secs:
            if k == kind:
                off = _al(off, al)
                place[key] = off
                off += size
    slots = _al(off, 8)
    off = slots + 8 * len(imports)
    own = {}                                                                   # GOT slots of defined symbols
    for _, _, (fmt, typ), target, _ in rels:
        if fmt == "elf" and typ in (9, 41, 42) and (target[0] == "l" or target[1] in syms):
            k = target if target[0] == "l" else ("g", target[1])
            if k not in own:
                own[k] = off
                off += 8
    mem = _Mem(off)
    base = mem.base
    for key, k, body, size, al in secs:
        if body is not None:
            mem.write(place[key], body)
    addr = {}
    missing = []
    for i, n in enumerate(imports):
        a = extra.get(n) if extra else None
        if a is None:
            a = _resolve(n)
        if a is None:
            missing.append(n)
            a = base + stubs + 16 * i + 14                                     # (ud2: a call to it stops here)
        mem.write(slots + 8 * i, struct.pack("<Q", a))
        stub = b"\xff\x25" + struct.pack("<i", (slots + 8 * i) - (stubs + 16 * i + 6))   # jmp [rip+slot]
        mem.write(stubs + 16 * i, stub + b"\xcc" * 8 + b"\x0f\x0b")
        addr[n] = (base + stubs + 16 * i, base + slots + 8 * i)
    symbols = {n: base + place[key] + v for n, (key, v) in syms.items()}

    def target_addr(t, via_got=False):
        if t[0] == "l":
            return base + place[t[1]] + t[2]
        n = t[1]
        if n in symbols:
            return symbols[n]
        if n.startswith("__imp_"):
            return addr[n[6:]][1] if n[6:] in addr else _imp_own(n[6:])
        stub, slot = addr[n]
        return slot if via_got else stub

    def _imp_own(n):
        raise LinkError(f"ANX loader: __imp_{n} names a function the code defines itself")

    for key, off_, (fmt, typ), target, add in rels:
        at = place[key] + off_
        P = base + at
        if fmt == "elf":
            if typ == 1:                                                       # R_X86_64_64
                v = target_addr(target) if target[0] == "l" or target[1] in symbols else \
                    ctypes.c_uint64.from_address(base + addr[target[1]][1]).value
                mem.write(at, struct.pack("<Q", (v + add) & (2 ** 64 - 1)))
            elif typ in (2, 4):                                                # PC32, PLT32
                mem.write(at, struct.pack("<i", _pc32(target_addr(target) + add - P, target)))
            elif typ in (9, 41, 42):                                           # GOTPCREL(X): through a slot
                if target[0] == "g" and target[1] not in symbols:
                    slot = addr[target[1]][1]
                else:                                                          # (own symbol: a slot of its own)
                    k = target if target[0] == "l" else ("g", target[1])
                    slot = base + own[k]
                    mem.write(own[k], struct.pack("<Q", target_addr(target)))
                mem.write(at, struct.pack("<i", _pc32(slot + add - P, target)))
            elif typ == 24:                                                    # PC64
                mem.write(at, struct.pack("<q", target_addr(target) + add - P))
            elif typ in (10, 11):                                              # 32, 32S
                mem.write(at, struct.pack("<I" if typ == 10 else "<i", target_addr(target) + add))
            else:
                raise LinkError(f"ANX loader: ELF relocation type {typ} is not supported")
        else:
            cur = mem_read(base + at, 8 if typ == 1 else 4)
            if typ == 1:                                                       # ADDR64
                v = target_addr(target) if target[0] == "l" or target[1] in symbols else \
                    ctypes.c_uint64.from_address(base + addr[target[1]][1]).value
                mem.write(at, struct.pack("<Q", (v + struct.unpack("<q", cur)[0]) & (2 ** 64 - 1)))
            elif typ in (4, 5, 6, 7, 8, 9):                                     # REL32 .. REL32_5
                a0 = struct.unpack("<i", cur)[0]
                mem.write(at, struct.pack("<i", _pc32(target_addr(target) + a0 - (P + 4 + (typ - 4)), target)))
            elif typ == 3:                                                     # ADDR32NB: an offset from the base
                a0 = struct.unpack("<i", cur)[0]
                mem.write(at, struct.pack("<i", target_addr(target) + a0 - base))
            else:
                raise LinkError(f"ANX loader: COFF relocation type {typ} is not supported")
    mem.protect_code(0, code_end)
    lib = Loaded(mem, symbols)
    lib.missing = missing
    return lib


def mem_read(addr, n):
    return ctypes.string_at(addr, n)


def _pc32(v, target):
    if not -2 ** 31 <= v < 2 ** 31:
        raise LinkError(f"ANX loader: {target} is out of reach of a 32-bit reference")
    return v


# ------------------------------------------------------------------ C source to loaded code
_LOADED = {}


def _source_with_includes(path, seen=None):
    """the text of a C file and of every #include "file" it reaches (the cache key: a changed header rebuilds)"""
    import re
    seen = set() if seen is None else seen
    path = os.path.abspath(path)
    if path in seen or not os.path.isfile(path):
        return b""
    seen.add(path)
    with open(path, "rb") as fh:
        src = fh.read()
    out = [src]
    for m in re.finditer(rb'^[ \t]*#[ \t]*include[ \t]*"([^"]+)"', src, re.M):
        out.append(_source_with_includes(os.path.join(os.path.dirname(path), m.group(1).decode(errors="replace")),
                                         seen))
    return b"\0".join(out)


def load_c(path, cache_root=None, defines=None):
    """compile one C file with ANX (once: kept by its text) and load it into this process"""
    from ..aot import anx_build
    src = _source_with_includes(path)
    key = hashlib.sha256(anx_build._tool_hash().encode() + src + repr(sorted((defines or {}).items())).encode()
                         ).hexdigest()[:24]
    if key in _LOADED:
        return _LOADED[key]
    if cache_root is None:
        from ..compile_cache import cache_dir
        cache_root = cache_dir()
    d = os.path.join(cache_root, "anx-inproc")
    os.makedirs(d, exist_ok=True)
    obj = os.path.join(d, key + ".o")
    if not os.path.isfile(obj):
        anx_build.compile_c_file(path, obj, defines=defines)
    sup = os.path.join(d, "anx_support-" + anx_build._tool_hash() + ".o")    # (128-bit helpers, __thread, ...)
    if not os.path.isfile(sup):
        anx_build.compile_c_file(anx_build.SUPPORT, sup, quick=True)
    objs = []
    for f in (obj, sup):
        with open(f, "rb") as fh:
            objs.append((os.path.basename(f), fh.read()))
    lib = load_objects(objs)
    _LOADED[key] = lib
    return lib


def load_c_many(paths, cache_root=None, defines=None, extra=None):
    """several C files compiled with ANX (each kept by its text) and loaded together into this process"""
    from ..aot import anx_build
    if cache_root is None:
        from ..compile_cache import cache_dir
        cache_root = cache_dir()
    d = os.path.join(cache_root, "anx-inproc")
    os.makedirs(d, exist_ok=True)
    objs = []
    for path in paths:
        key = hashlib.sha256(anx_build._tool_hash().encode() + _source_with_includes(path) +
                             repr(sorted((defines or {}).items())).encode()).hexdigest()[:24]
        obj = os.path.join(d, key + ".o")
        if not os.path.isfile(obj):
            anx_build.compile_c_file(path, obj, defines=defines)
        with open(obj, "rb") as fh:
            objs.append((os.path.basename(path), fh.read()))
    sup = os.path.join(d, "anx_support-" + anx_build._tool_hash() + ".o")
    if not os.path.isfile(sup):
        anx_build.compile_c_file(anx_build.SUPPORT, sup, quick=True)
    with open(sup, "rb") as fh:
        objs.append(("anx_support.o", fh.read()))
    return load_objects(objs, extra)


def usable():
    """ANX code runs in this process: an x86-64 Python, and APSI_BACKEND is not c"""
    import platform
    return os.environ.get("APSI_BACKEND", "anx").lower() != "c" and \
        platform.machine().lower() in ("x86_64", "amd64")


def host_library(path, what):
    """the library a host module needs, from C source: ANX by default (no C compiler); None when APSI_BACKEND=c
    asks for the system's C compiler instead. A failure names what and why."""
    if not usable():
        return None                                     # (ANX writes x86-64: an ARM64 Python uses the C compiler)
    try:
        return load_c(path)
    except Exception as e:                                                     # noqa: BLE001 - reported
        from ..errors import RuntimeErr
        raise RuntimeErr(f"{what}: ANX could not build its C code ({e}); APSI_BACKEND=c uses a C compiler instead")
