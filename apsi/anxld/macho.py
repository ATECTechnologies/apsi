"""ANX's Mach-O linker for x86-64 macOS: ANX's relocatable objects (ELF, the same SysV x86-64 code as on Linux) to a
macOS executable that needs no Xcode, no ld64 and no codesign. It runs on Intel Macs, and on Apple silicon Macs
through Rosetta 2.

  __PAGEZERO   4 GB, no access (null pointers fault)
  __TEXT       r-x  the headers, __text (code, then one stub per imported function: jmp [its GOT slot]), __const
  __DATA       rw-  __data (data, and read-only data holding addresses), __got (imported addresses), __bss
  __LINKEDIT   r--  rebase and bind opcodes for dyld, the symbol table, the ad-hoc code signature

dyld binds every GOT slot when the program loads (non-lazy, as BIND_NOW on Linux) from libSystem.B.dylib, by the
C names with macOS's leading underscore. The image is position independent (MH_PIE): each stored address has a
rebase entry. The program starts at main() (LC_MAIN); returning from main exits. Thread-local variables are not
sections here: ANX C lowers __thread to __anx_tls_addr (anx_support.c, pthread keys) for macOS.

The code signature is the one ld64 writes itself ("linker-signed", ad hoc): SHA-256 of every 4 KB page. x86-64
programs run without one; it is there so Gatekeeper, Rosetta and the arm64 kernel's checks see a signed image.
"""
import hashlib
import struct

from .elf import (LinkError, Obj, _kind, R_64, R_PC32, R_PLT32, R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX, R_PC64,
                  R_32, R_32S, R_GOT32, R_GOTTPOFF, R_TPOFF32)

BASE = 0x100000000
PAGE = 0x4000                 # (16 KB: valid for x86-64, and the page size of Apple silicon, Rosetta included)
SIGN_PAGE = 0x1000

LC_SEGMENT_64, LC_SYMTAB, LC_DYSYMTAB, LC_LOAD_DYLIB, LC_LOAD_DYLINKER = 0x19, 0x2, 0xB, 0xC, 0xE
LC_UUID, LC_CODE_SIGNATURE, LC_BUILD_VERSION = 0x1B, 0x1D, 0x32
LC_DYLD_INFO_ONLY, LC_MAIN = 0x80000022, 0x80000028
MH_NOUNDEFS, MH_DYLDLINK, MH_TWOLEVEL, MH_PIE = 0x1, 0x4, 0x80, 0x200000
LIBSYSTEM = "/usr/lib/libSystem.B.dylib"
MIN_MACOS = (10, 15)


# x86-64 macOS: the functions whose plain names keep the old 32-bit-inode structures; ANX's headers use the
# 64-bit-inode layouts (as the SDK does by default), so they bind to these variants
VARIANTS = {n: n + "$INODE64" for n in ("stat", "fstat", "lstat", "fstatat", "statfs", "fstatfs", "getfsstat",
                                         "opendir", "readdir", "readdir_r", "telldir", "seekdir", "rewinddir",
                                         "scandir", "fdopendir", "getmntinfo", "glob", "globfree", "fts_open",
                                         "fts_read", "fts_children", "fts_close", "fts_set")}


A_ABS64, A_PREL32, A_ADR_PAGE, A_ADD_LO12 = 257, 261, 275, 277
A_LDST = {278: 0, 284: 1, 285: 2, 286: 3, 299: 4}
A_JUMP26, A_CALL26, A_GOT_PAGE, A_GOT_LO12 = 282, 283, 311, 312


def _arm_relocate(img, rels, got, got_at, stubs, stub_at, addr, rebases, binds):
    """AArch64: GOT slots (own symbols rebased, the system's bound), stubs, and the code's relocations"""
    def put(p, w):
        struct.pack_into("<I", img, p, w)

    def get(p):
        return struct.unpack_from("<I", img, p)[0]

    def adrp(p, t):
        d = ((t & ~0xFFF) - (p & ~0xFFF)) >> 12
        if not -(1 << 20) <= d < (1 << 20):
            raise LinkError("ADRP out of range")
        put(p, (get(p) & 0x9F00001F) | ((d & 3) << 29) | (((d >> 2) & 0x7FFFF) << 5))

    def lo12(p, v, sh):
        put(p, (get(p) & ~(0xFFF << 10)) | (((v & 0xFFF) >> sh) << 10))
    for k in got:
        t = k if isinstance(k, tuple) else ("g", k)
        v = addr(t)
        if v is not None:
            struct.pack_into("<Q", img, got_at[k], BASE + v)
            rebases.append(got_at[k])
        else:
            binds.append((got_at[k], k, 0))
    for n in stubs:                                            # adrp x16, slot; ldr x16, [x16]; br x16; nop
        p = stub_at[n]
        put(p, 0x90000010)
        adrp(p, got_at[n])
        put(p + 4, 0xF9400210 | (((got_at[n] & 0xFFF) >> 3) << 10))
        put(p + 8, 0xD61F0200)
        put(p + 12, 0xD503201F)
    for kind, off, typ, target, add in rels:
        P = addr(("l", kind, off))
        S = addr(target)
        if typ == A_ABS64:
            if S is not None:
                struct.pack_into("<Q", img, P, (BASE + S + add) & 0xFFFFFFFFFFFFFFFF)
                rebases.append(P)
            else:
                binds.append((P, target[1], add))
        elif typ in (A_CALL26, A_JUMP26):
            if S is None:
                S = stub_at[target[1]]
            d = (S + add - P) >> 2
            if not -(1 << 25) <= d < (1 << 25):
                raise LinkError(f"a call out of range ({target})")
            put(P, (get(P) & 0xFC000000) | (d & 0x3FFFFFF))
        elif typ in (A_GOT_PAGE, A_GOT_LO12):
            key = target if target[0] == "l" else target[1]
            (adrp(P, got_at[key]) if typ == A_GOT_PAGE else lo12(P, got_at[key], 3))
        elif typ == A_ADR_PAGE:
            adrp(P, S + add)
        elif typ == A_ADD_LO12 or typ in A_LDST:
            lo12(P, S + add, A_LDST.get(typ, 0))
        elif typ == A_PREL32:
            struct.pack_into("<i", img, P, S + add - P)
        else:
            raise LinkError(f"AArch64 relocation type {typ} is not supported (against {target})")


def _al(x, a):
    return (x + a - 1) // a * a


def _uleb(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _sleb(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if (v == 0 and not b & 0x40) or (v == -1 and b & 0x40):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def _cstr(s, n=16):
    b = s.encode()
    if len(b) > n:
        raise LinkError(f"Mach-O name too long: {s}")
    return b + bytes(n - len(b))


def _ver(major, minor, patch=0):
    return (major << 16) | (minor << 8) | patch


def link(objects, out=None, entry="main", stack=256 << 20, ident=None, min_macos=MIN_MACOS):
    """objects: paths or (name, bytes) of ELF x86-64 relocatable objects; out: the executable's path (written,
    made executable). Returns the executable's bytes."""
    raw = []
    for o in objects:
        if isinstance(o, tuple):
            raw.append((o[0], o[1]))
        else:
            with open(o, "rb") as fh:
                raw.append((o, fh.read()))
    arm = bool(raw) and struct.unpack_from("<H", raw[0][1], 18)[0] == 183   # (AArch64 objects: an arm64 program)
    objs = [Obj(d, n, machine=183 if arm else 62) for n, d in raw]
    if arm and min_macos == MIN_MACOS:
        min_macos = (11, 0)

    # ---- sections placed by kind, in object order
    parts = {"text": [], "rodata": [], "data": [], "bss": []}
    sizes = {"text": 0, "rodata": 0, "data": 0, "bss": 0}
    place = {}
    for i, o in enumerate(objs):
        for k, (name, flags, body, align, size) in o.sections.items():
            if flags & 0x400:                                  # SHF_TLS
                if size:
                    raise LinkError(f"{o.name}: thread-local sections (compile for macOS: ANX C lowers __thread)")
                continue
            kind = "bss" if body is None else _kind(name, flags)
            if kind == "rodata" and k in o.relocs and any(t == (257 if arm else R_64) for _, t, _, _ in o.relocs[k]):
                kind = "data"                                  # (addresses inside: rebased when loading)
            off = _al(sizes[kind], align)
            sizes[kind] = off + size
            place[(i, k)] = (kind, off)
            parts[kind].append((off, body, size))
    commons = {}
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if shndx == 0xFFF2 and name not in commons:
                al = max(value, 1)
                off = _al(sizes["bss"], al)
                sizes["bss"] = off + size
                commons[name] = off

    # ---- global symbols
    defined = {}
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if bind not in (1, 2) or not name:
                continue
            if shndx == 0xFFF2:
                defined.setdefault(name, ("bss", commons[name], 1))
                continue
            if shndx == 0 or shndx >= 0xFF00:
                continue
            if (i, shndx) not in place:
                continue
            kind, off = place[(i, shndx)]
            if name in defined and bind == 1 and defined[name][2] == 1:
                raise LinkError(f"{name} is defined twice ({o.name} and an earlier object)")
            if name not in defined or (defined[name][2] == 2 and bind == 1):
                defined[name] = (kind, off + value, bind)
    defined = {n: (k, v) for n, (k, v, _) in defined.items()}
    if entry not in defined:
        raise LinkError(f"no {entry}() in the objects")

    # ---- relocations; what is imported, what needs a GOT slot or a stub
    rels = []                                                  # (kind, offset in kind, type, target, addend)
    for i, o in enumerate(objs):
        for k, rs in o.relocs.items():
            if (i, k) not in place:
                continue
            kind, base = place[(i, k)]
            for off, typ, si, add in rs:
                name, bind, styp, shndx, value, size = o.syms[si]
                if bind == 0 and 0 < shndx < 0xFF00:
                    if (i, shndx) not in place:
                        raise LinkError(f"{o.name}: relocation against a section that is not loaded")
                    sk, so = place[(i, shndx)]
                    target = ("l", sk, so + value)
                elif bind == 0 and shndx == 0 and si == 0:
                    target = ("abs", 0)
                else:
                    target = ("g", name)
                if typ in (R_GOTTPOFF, R_TPOFF32):
                    raise LinkError(f"{o.name}: a thread-local access (compile for macOS: ANX C lowers __thread)")
                rels.append((kind, base + off, typ, target, add))
    imports, got, stubs = [], [], []

    seen = {}                                                 # id(list) -> its items, so need() is O(1)

    def need(lst, n):
        have = seen.setdefault(id(lst), set())
        if n not in have:
            have.add(n)
            lst.append(n)
    for kind, off, typ, target, add in rels:
        if arm:                                                # (every GOT reference has a slot, own symbols too)
            key = target if target[0] == "l" else target[1] if target[0] == "g" else None
            if typ in (A_GOT_PAGE, A_GOT_LO12) and key is not None:
                need(got, key)
            if target[0] == "g" and target[1] not in defined:
                need(imports, target[1])
                if typ in (A_CALL26, A_JUMP26):
                    need(stubs, target[1])
                    need(got, target[1])
            continue
        if target[0] != "g" or target[1] in defined:
            continue
        n = target[1]
        need(imports, n)
        if typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX, R_GOT32):
            need(got, n)
        elif typ in (R_PC32, R_PLT32):
            need(stubs, n)
            need(got, n)

    # ---- layout: the load commands first (their size is known before the addresses)
    uuid = hashlib.sha256(b"".join(o.data for o in objs)).digest()[:16]
    dylinker = b"/usr/lib/dyld\0"
    lc_dylinker = _al(12 + len(dylinker), 8)
    libsys = LIBSYSTEM.encode() + b"\0"
    lc_dylib = _al(24 + len(libsys), 8)
    text_sects = ["__text", "__const"]
    data_sects = ["__data", "__got", "__bss"]
    cmds_size = (72 + (72 + 80 * len(text_sects)) + (72 + 80 * len(data_sects)) + 72 + 48 + 24 + 80 +
                 lc_dylinker + 24 + 24 + 24 + lc_dylib + 16)
    ncmds = 13
    a = 32 + cmds_size
    a = _al(a, 16)
    o_text = a
    a += sizes["text"]
    a = _al(a, 16)
    o_stubs = a
    a += (16 if arm else 8) * len(stubs)
    text_end = a
    a = _al(a, 16)
    o_rodata = a
    a += sizes["rodata"]
    seg_text_end = _al(a, PAGE)
    a = seg_text_end
    o_data = a
    a += sizes["data"]
    a = _al(a, 8)
    o_got = a
    a += 8 * len(got)
    data_file_end = a
    a = _al(a, 64)
    o_bss = a
    a += sizes["bss"]
    seg_data_vmend = _al(max(a, o_data + 1), PAGE)
    seg_data_fileend = _al(data_file_end, PAGE)
    base = {"text": o_text, "rodata": o_rodata, "data": o_data, "bss": o_bss}

    img = bytearray(seg_data_fileend)
    for kind in ("text", "rodata", "data"):
        for off, body, size in parts[kind]:
            if body is not None:
                img[base[kind] + off:base[kind] + off + len(body)] = body
    if sizes["text"] < 0:
        pass
    # (file offsets = addresses - BASE in __TEXT and __DATA: the segments are laid out as in the file)

    def addr(target):
        if target[0] == "l":
            return base[target[1]] + target[2]
        if target[0] == "abs":
            return None
        n = target[1]
        if n in defined:
            k, v = defined[n]
            return base[k] + v
        return None

    got_at = {n: o_got + 8 * k for k, n in enumerate(got)}
    stub_at = {n: o_stubs + (16 if arm else 8) * k for k, n in enumerate(stubs)}
    rebases = []                                               # file offsets in __DATA holding an own address
    binds = []                                                 # (file offset, name, addend)
    if arm:
        _arm_relocate(img, rels, got, got_at, stubs, stub_at, addr, rebases, binds)
    for n in (got if not arm else []):
        binds.append((got_at[n], n, 0))
    for k, n in enumerate(stubs if not arm else []):           # jmp [rip + GOT slot]; 2 bytes of padding
        p = stub_at[n]
        img[p:p + 2] = b"\xFF\x25"
        struct.pack_into("<i", img, p + 2, got_at[n] - (p + 6))
        img[p + 6:p + 8] = b"\x66\x90"
    for kind, off, typ, target, add in (rels if not arm else []):
        P = base[kind] + off
        S = addr(target)
        if typ == R_64:
            if kind not in ("data",):
                raise LinkError(f"an absolute address in {kind} (only data may hold addresses in a PIE)")
            if S is not None:
                struct.pack_into("<Q", img, P, (BASE + S + add) & 0xFFFFFFFFFFFFFFFF)
                rebases.append(P)
            elif target[0] == "abs":
                struct.pack_into("<Q", img, P, add & 0xFFFFFFFFFFFFFFFF)
            else:
                binds.append((P, target[1], add))
        elif typ in (R_PC32, R_PLT32):
            if S is None:
                if target[0] == "abs":
                    raise LinkError("a relative reference to address 0")
                S = stub_at[target[1]]
            v = S + add - P
            if not -(1 << 31) <= v < (1 << 31):
                raise LinkError(f"relocation out of range for {target}")
            struct.pack_into("<i", img, P, v)
        elif typ == R_PC64:
            if S is None:
                raise LinkError(f"PC64 to imported {target[1]}")
            struct.pack_into("<q", img, P, S + add - P)
        elif typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX):
            if S is not None and img[P - 2] == 0x8B:            # mov r, [rip + GOT] -> lea r, [rip + S]
                img[P - 2] = 0x8D
                struct.pack_into("<i", img, P, S + add - P)
            elif target[0] == "g" and target[1] in got_at:
                struct.pack_into("<i", img, P, got_at[target[1]] + add - P)
            else:
                raise LinkError(f"a GOT reference to a defined symbol that is not a mov ({target})")
        elif typ in (R_32, R_32S):
            raise LinkError("a 32-bit absolute address (macOS programs load above 4 GB: compile position "
                            "independent code)")
        else:
            raise LinkError(f"relocation type {typ} is not supported (against {target})")

    # ---- __LINKEDIT: rebase opcodes, bind opcodes, symbols, strings, the signature
    seg_data_index = 2
    rb = bytearray([0x10 | 1])                                 # REBASE_OPCODE_SET_TYPE_IMM: pointer
    for p in sorted(rebases):
        rb += bytes([0x20 | seg_data_index]) + _uleb(p - seg_text_end)   # SET_SEGMENT_AND_OFFSET_ULEB
        rb += bytes([0x50 | 1])                                # DO_REBASE_IMM_TIMES 1
    rb += b"\x00"
    bd = bytearray()
    for p, n, add in sorted(binds, key=lambda b: (b[1], b[0])):
        bd += bytes([0x10 | 1])                                # BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: libSystem
        bd += bytes([0x40]) + ("_" + (n if arm else VARIANTS.get(n, n))).encode() + b"\0"   # SET_SYMBOL_TRAILING_FLAGS_IMM
        bd += bytes([0x50 | 1])                                # SET_TYPE_IMM: pointer
        bd += bytes([0x70 | seg_data_index]) + _uleb(p - seg_text_end)   # SET_SEGMENT_AND_OFFSET_ULEB
        if add:
            bd += bytes([0x60]) + _sleb(add)                   # SET_ADDEND_SLEB
        bd += bytes([0x90])                                    # DO_BIND
    bd += b"\x00"
    strtab = bytearray(b" \0")
    syms = []
    sect_no = {"text": 1, "rodata": 2, "data": 3, "bss": 5}
    for n in sorted(defined):
        k, v = defined[n]
        syms.append((len(strtab), 0x0F, sect_no[k], 0, BASE + base[k] + v))   # N_SECT | N_EXT
        strtab += ("_" + n).encode() + b"\0"
    a = seg_data_fileend
    o_rebase = a
    a += _al(len(rb), 8)
    o_bind = a
    a += _al(len(bd), 8)
    o_symtab = a
    a += 16 * len(syms)
    o_strtab = a
    a += _al(len(strtab), 8)
    o_sig = _al(a, 16)
    ident_b = (ident or "apsi-anx").encode() + b"\0"
    n_pages = (o_sig + SIGN_PAGE - 1) // SIGN_PAGE
    cd_hdr = 88
    cd_len = cd_hdr + len(ident_b) + 32 * n_pages
    sig_len = 12 + 8 + cd_len
    sig_size = _al(sig_len, 16)
    linkedit_end = o_sig + sig_size
    img += bytes(linkedit_end - len(img))
    img[o_rebase:o_rebase + len(rb)] = rb
    img[o_bind:o_bind + len(bd)] = bd
    for k, (sx, ty, sc, desc, val) in enumerate(syms):
        struct.pack_into("<IBBHQ", img, o_symtab + 16 * k, sx, ty, sc, desc, val)
    img[o_strtab:o_strtab + len(strtab)] = strtab

    # ---- the header and the load commands
    c = bytearray()

    def segment(name, vmaddr, vmsize, fileoff, filesize, prot, sects):
        c.extend(struct.pack("<II16sQQQQiiII", LC_SEGMENT_64, 72 + 80 * len(sects), _cstr(name), vmaddr, vmsize,
                             fileoff, filesize, prot, prot, len(sects), 0))
        for sname, saddr, ssize, soff, salign, sflags in sects:
            c.extend(struct.pack("<16s16sQQIIIIIIII", _cstr(sname), _cstr(name), saddr, ssize, soff, salign,
                                 0, 0, sflags, 0, 0, 0))
    segment("__PAGEZERO", 0, BASE, 0, 0, 0, [])
    segment("__TEXT", BASE, seg_text_end, 0, seg_text_end, 5, [
        ("__text", BASE + o_text, text_end - o_text, o_text, 4, 0x80000400),
        ("__const", BASE + o_rodata, sizes["rodata"], o_rodata, 4, 0)])
    segment("__DATA", BASE + seg_text_end, seg_data_vmend - seg_text_end, seg_text_end,
            seg_data_fileend - seg_text_end, 3, [
                ("__data", BASE + o_data, sizes["data"], o_data, 4, 0),
                ("__got", BASE + o_got, 8 * len(got), o_got, 3, 0),
                ("__bss", BASE + o_bss, sizes["bss"], 0, 6, 0x1)])            # S_ZEROFILL
    segment("__LINKEDIT", BASE + seg_data_vmend, _al(linkedit_end - seg_data_fileend, PAGE), seg_data_fileend,
            linkedit_end - seg_data_fileend, 1, [])
    c.extend(struct.pack("<12I", LC_DYLD_INFO_ONLY, 48, o_rebase, len(rb), o_bind, len(bd), 0, 0, 0, 0, 0, 0))
    c.extend(struct.pack("<6I", LC_SYMTAB, 24, o_symtab, len(syms), o_strtab, len(strtab)))
    c.extend(struct.pack("<20I", LC_DYSYMTAB, 80, 0, 0, 0, len(syms), len(syms), 0, *([0] * 12)))
    c.extend(struct.pack("<III", LC_LOAD_DYLINKER, lc_dylinker, 12) + dylinker + bytes(lc_dylinker - 12 - len(dylinker)))
    c.extend(struct.pack("<II", LC_UUID, 24) + uuid)
    c.extend(struct.pack("<6I", LC_BUILD_VERSION, 24, 1, _ver(*min_macos), _ver(14, 0), 0))   # PLATFORM_MACOS
    ek, ev = defined[entry]
    if ek != "text":
        raise LinkError(f"{entry} is not a function")
    c.extend(struct.pack("<IIQQ", LC_MAIN, 24, base[ek] + ev, stack))
    c.extend(struct.pack("<IIIIII", LC_LOAD_DYLIB, lc_dylib, 24, 2, _ver(1311, 0), _ver(1, 0)) + libsys +
             bytes(lc_dylib - 24 - len(libsys)))
    c.extend(struct.pack("<IIII", LC_CODE_SIGNATURE, 16, o_sig, sig_size))
    assert len(c) == cmds_size, (len(c), cmds_size)
    hdr = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x0100000C if arm else 0x01000007, 0 if arm else 3, 2, ncmds, cmds_size,
                      MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE, 0)
    img[0:32] = hdr
    img[32:32 + len(c)] = c

    # ---- the ad-hoc signature: a SuperBlob with one CodeDirectory (big-endian)
    hashes = b"".join(hashlib.sha256(bytes(img[p:min(p + SIGN_PAGE, o_sig)])).digest()
                      for p in range(0, o_sig, SIGN_PAGE))
    cd = struct.pack(">IIIIIIIIIBBBBIIIIQQQQ",
                     0xFADE0C02, cd_len, 0x20400, 0x20002,             # version 2.4; ADHOC | LINKER_SIGNED
                     cd_hdr + len(ident_b),                            # hashOffset
                     cd_hdr,                                           # identOffset
                     0, n_pages, o_sig,                                # nSpecialSlots, nCodeSlots, codeLimit
                     32, 2, 0, 12,                                     # hashSize, SHA-256, platform, 4 KB pages
                     0, 0, 0, 0,                                       # spare2, scatter, team, spare3
                     0,                                                # codeLimit64
                     0, seg_text_end, 1)                               # execSeg base, limit, MAIN_BINARY
    cd += ident_b + hashes
    assert len(cd) == cd_len
    blob = struct.pack(">III", 0xFADE0CC0, sig_len, 1) + struct.pack(">II", 0, 20) + cd
    img[o_sig:o_sig + len(blob)] = blob
    data = bytes(img)
    if out:
        import os
        with open(out, "wb") as fh:
            fh.write(data)
        os.chmod(out, 0o755)
    return data
