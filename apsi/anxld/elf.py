"""ANX's ELF linker for x86-64 Linux.

Relocatable objects (ANX's own, and the usual x86-64 relocations of other compilers' objects) become one
position-independent executable:

  segment 1 (read)          headers, the loader's name, the dynamic symbols and their hash, the dynamic
                            relocations, read-only data
  segment 2 (read, run)     the entry code (_start), every .text, the stubs of imported functions
  segment 3 (read, write)   data, zeroed data, the GOT, the dynamic section

Imported functions and data (the C library's) are bound by the system loader when the program starts
(BIND_NOW): an imported function is called through a stub `jmp [GOT entry]`, imported data is reached through
its GOT entry. Addresses stored in data become R_X86_64_RELATIVE relocations (the program loads anywhere).
"""
import struct

PAGE = 0x1000
INTERP = b"/lib64/ld-linux-x86-64.so.2\0"
LIBS = ["libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2"]

# relocation types
R_64, R_PC32, R_GOT32, R_PLT32, R_COPY, R_GLOB_DAT, R_JUMP_SLOT, R_RELATIVE, R_GOTPCREL = 1, 2, 3, 4, 5, 6, 7, 8, 9
R_32, R_32S, R_PC64, R_GOTPCRELX, R_REX_GOTPCRELX = 10, 11, 24, 41, 42
R_GOTTPOFF, R_TPOFF32 = 22, 23


class LinkError(Exception):
    pass


class Obj:
    """one relocatable object: its allocated sections, symbols and relocations"""

    def __init__(self, data, name, machine=62):
        self.name = name
        if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
            raise LinkError(f"{name}: not a 64-bit little-endian ELF object")
        (etype, mach, _, _, _, shoff, _, _, _, _, shentsize, shnum, shstrndx) = \
            struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
        if etype != 1 or mach != machine:
            raise LinkError(f"{name}: not an {'x86-64' if machine == 62 else 'AArch64'} relocatable object")
        self.sh = []
        for k in range(shnum):
            self.sh.append(struct.unpack_from("<IIQQQQIIQQ", data, shoff + k * shentsize))
        strtab = self.sh[shstrndx]
        self.data = data

        def cstr(off, base):
            e = data.index(b"\0", base + off)
            return data[base + off:e].decode()
        self.secname = [cstr(s[0], strtab[4]) for s in self.sh]
        self.sections = {}                                    # index -> (name, flags, bytes or size, align, nobits)
        for k, s in enumerate(self.sh):
            name, typ, flags, _, off, size, link, info, align, _ = (self.secname[k],) + s[1:]
            if typ in (1, 8) and flags & 2:                   # PROGBITS / NOBITS, SHF_ALLOC
                body = None if typ == 8 else data[off:off + size]
                self.sections[k] = (name, flags, body, max(align, 1), size)
        self.syms = []                                        # (name, bind, type, shndx, value, size)
        for k, s in enumerate(self.sh):
            if s[1] == 2:                                     # SHT_SYMTAB
                strs = self.sh[s[6]][4]
                for j in range(s[5] // 24):
                    nm, info, other, shndx, value, size = struct.unpack_from("<IBBHQQ", data, s[4] + j * 24)
                    self.syms.append((cstr(nm, strs), info >> 4, info & 15, shndx, value, size))
        self.relocs = {}                                      # section index -> [(offset, type, sym index, addend)]
        for k, s in enumerate(self.sh):
            if s[1] == 4 and s[7] in self.sections:           # SHT_RELA for an allocated section
                rs = []
                for j in range(s[5] // 24):
                    off, info, add = struct.unpack_from("<QQq", data, s[4] + j * 24)
                    rs.append((off, info & 0xffffffff, info >> 32, add))
                self.relocs[s[7]] = rs
            elif s[1] == 9 and s[7] in self.sections:
                raise LinkError(f"{name}: REL relocations (no addends) are not supported")


def _kind(name, flags):
    if flags & 4:                                             # SHF_EXECINSTR
        return "text"
    if flags & 0x400:                                         # SHF_TLS: the template of each thread's variables
        return "tdata"
    if flags & 1:                                             # SHF_WRITE
        return "data"
    return "rodata"


def _hash(name):
    h = 0
    for c in name.encode():
        h = ((h << 4) + c) & 0xffffffff
        g = h & 0xf0000000
        if g:
            h ^= g >> 24
        h &= ~g & 0xffffffff
    return h


def link(objects, out, libs=None, entry="main", export_all=True, shared=False, soname=None):
    """objects: paths or (name, bytes); out: the executable's path. Returns the executable's bytes. shared: a
    shared library instead (no loader named, no entry, DT_SONAME; another program's dlopen loads it)."""
    libs = LIBS if libs is None else libs
    objs = []
    for o in objects:
        if isinstance(o, tuple):
            objs.append(Obj(o[1], o[0]))
        else:
            with open(o, "rb") as fh:
                objs.append(Obj(fh.read(), o))

    # ---- the entry code: _start calls __libc_start_main(main, argc, argv, 0, 0, rtld_fini, stack)
    start = bytes([0x31, 0xED, 0x49, 0x89, 0xD1, 0x5E, 0x48, 0x89, 0xE2, 0x48, 0x83, 0xE4, 0xF0, 0x50, 0x54,
                   0x45, 0x31, 0xC0, 0x31, 0xC9, 0x48, 0x8D, 0x3D, 0, 0, 0, 0, 0xFF, 0x15, 0, 0, 0, 0, 0xF4])
    start_relocs = [(23, R_PC32, entry, -4), (29, R_GOTPCREL, "__libc_start_main", -4)]
    if shared:                                                # (a library has no entry of its own)
        start, start_relocs = b"", []

    # ---- sections placed by kind, in object order
    parts = {"text": [], "rodata": [], "data": [], "bss": [], "tdata": []}
    place = {}                                                # (obj index, section index) -> (kind, offset)
    sizes = {"text": len(start), "rodata": 0, "data": 0, "bss": 0, "tdata": 0, "tbss": 0}
    tls_align = 16
    for i, o in enumerate(objs):
        for k, (name, flags, body, align, size) in o.sections.items():
            kind = ("tbss" if flags & 0x400 else "bss") if body is None else _kind(name, flags)
            if kind in ("tdata", "tbss"):
                tls_align = max(tls_align, align)
            if kind == "rodata" and k in o.relocs and any(t in (R_64,) for _, t, _, _ in o.relocs[k]):
                kind = "data"                                 # (addresses inside: written when loading)
            off = (sizes[kind] + align - 1) // align * align
            sizes[kind] = off + size
            place[(i, k)] = (kind, off)
            parts.setdefault(kind, []).append((off, body, size))
    # common symbols (tentative definitions of other compilers): zeroed data
    commons = {}
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if shndx == 0xFFF2 and name not in commons:
                al = max(value, 1)
                off = (sizes["bss"] + al - 1) // al * al
                sizes["bss"] = off + size
                commons[name] = off

    # ---- global symbols
    defined = {}                                              # name -> (kind, offset)
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if bind not in (1, 2) or not name:
                continue
            if shndx == 0xFFF2:
                defined.setdefault(name, ("bss", commons[name]))
                continue
            if shndx == 0 or shndx >= 0xFF00 and shndx != 0xFFF1:
                continue
            if shndx == 0xFFF1:
                raise LinkError(f"{o.name}: absolute symbol {name} is not supported")
            if (i, shndx) not in place:
                continue
            kind, off = place[(i, shndx)]
            if name in defined and bind == 1 and defined[name][2] == 1:
                raise LinkError(f"{name} is defined twice ({o.name} and an earlier object)")
            if name not in defined or (defined[name][2] == 2 and bind == 1):
                defined[name] = (kind, off + value, bind)
    defined = {n: (k, v) for n, (k, v, *_) in defined.items()}

    # ---- what is imported, what needs a GOT entry or a stub
    imports = []                                              # names, in order
    got = []                                                  # names with a GOT entry
    plt = []                                                  # imported functions called directly

    seen = {}                                                 # id(list) -> its items, so need() is O(1)

    def need(lst, n):
        have = seen.setdefault(id(lst), set())
        if n not in have:
            have.add(n)
            lst.append(n)

    def sym_of(i, si):
        o = objs[i]
        return o.syms[si]

    all_relocs = []                                           # (kind, offset in kind, type, target, addend)
    for t in start_relocs:
        all_relocs.append(("text", t[0], t[1], ("g", t[2]), t[3]))
    for i, o in enumerate(objs):
        for k, rs in o.relocs.items():
            if (i, k) not in place:
                continue
            kind, base = place[(i, k)]
            for off, typ, si, add in rs:
                name, bind, styp, shndx, value, size = sym_of(i, si)
                if bind == 0 and shndx not in (0,) and shndx < 0xFF00:   # a local symbol / a section
                    if (i, shndx) not in place:
                        raise LinkError(f"{o.name}: relocation against a section that is not loaded")
                    sk, so = place[(i, shndx)]
                    target = ("l", sk, so + value)
                elif bind == 0 and shndx == 0 and si == 0:
                    target = ("abs", 0)
                else:
                    target = ("g", name)
                all_relocs.append((kind, base + off, typ, target, add))
    for kind, off, typ, target, add in all_relocs:
        if typ == R_GOTTPOFF and target[0] == "l":
            need(got, ("tp",) + target)
        if target[0] != "g":
            continue
        n = target[1]
        if typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX, R_GOT32) and n not in defined:
            need(got, n)
        if typ == R_GOTTPOFF:
            need(got, ("tp", n))
        if n not in defined:
            need(imports, n)
            if typ in (R_PLT32, R_PC32):
                need(plt, n)
                need(got, n)
    for n in plt:
        need(got, n)

    # ---- dynamic symbols and strings
    dynstr = bytearray(b"\0")

    def s_add(s):
        off = len(dynstr)
        dynstr.extend(s.encode() + b"\0")
        return off
    lib_off = [s_add(lib) for lib in libs]
    soname_off = s_add(soname) if shared and soname else None
    exports = sorted(n for n in defined if export_all and n not in ("_start",)
                     and defined[n][0] not in ("tdata", "tbss"))
    dsyms = [None] + imports + exports
    dsym_index = {n: k for k, n in enumerate(dsyms) if n is not None}
    dsym_name = {n: s_add(n) for n in dsyms if n is not None}

    # ---- layout
    nph = 8
    hdr = 64 + 56 * nph
    a = hdr
    o_interp = a
    a += len(INTERP)
    a = (a + 7) // 8 * 8
    o_dynsym = a
    a += 24 * len(dsyms)
    nb = max(1, len(dsyms) // 2 + 1)
    o_hash = a
    a += 4 * (2 + nb + len(dsyms))
    a = (a + 7) // 8 * 8
    o_dynstr = a
    a += len(dynstr)
    a = (a + 7) // 8 * 8
    o_rela = a
    # (dynamic relocations: counted below, after the addresses are known; reserve the most there can be)
    n_rel_max = len(got) + sum(1 for r in all_relocs if r[2] == R_64)
    a += 24 * n_rel_max
    a = (a + 63) // 64 * 64
    o_rodata = a
    a += sizes["rodata"]
    seg1_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_text = a
    a += sizes["text"]
    a = (a + 15) // 16 * 16
    o_plt = a
    a += 8 * len(plt)
    seg2_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_data = a
    a += sizes["data"]
    a = (a + tls_align - 1) // tls_align * tls_align
    o_tdata = a
    a += sizes["tdata"]
    a = (a + 15) // 16 * 16
    o_tbss = a
    a += sizes["tbss"]                                        # (zeros in the file: the template's tail)
    tls_size = a - o_tdata
    tls_block = (tls_size + tls_align - 1) // tls_align * tls_align
    a = (a + 7) // 8 * 8
    o_got = a
    a += 8 * len(got)
    a = (a + 7) // 8 * 8
    o_dynamic = a
    ndyn = len(libs) + 13 + (1 if soname_off is not None else 0)
    a += 16 * ndyn
    file_end = a
    a = (a + 63) // 64 * 64
    o_bss = a
    a += sizes["bss"]
    mem_end = a
    base = {"text": o_text, "rodata": o_rodata, "data": o_data, "bss": o_bss, "tdata": o_tdata, "tbss": o_tbss}

    img = bytearray(file_end)
    img[0:0] = b""
    # contents
    img[o_text:o_text + len(start)] = start
    for kind in ("text", "rodata", "data", "tdata"):
        for off, body, size in parts[kind]:
            if body is not None:
                img[base[kind] + off:base[kind] + off + len(body)] = body
    if sizes["text"] == len(start):
        pass

    def addr(target):
        if target[0] == "l":
            return base[target[1]] + target[2]
        if target[0] == "abs":
            return 0
        n = target[1]
        if n in defined:
            k, v = defined[n]
            return base[k] + v
        return None

    got_at = {n: o_got + 8 * k for k, n in enumerate(got)}
    plt_at = {n: o_plt + 8 * k for k, n in enumerate(plt)}
    dyn = []                                                  # (offset, type, symbol index, addend)
    def tpoff(t):
        return addr(t) - o_tdata - tls_block                  # (x86-64: the thread pointer is the block's end)
    for n, g in got_at.items():
        if isinstance(n, tuple) and n[0] == "tp":
            t = n[1:] if len(n) > 2 else ("g", n[1])
            struct.pack_into("<q", img, g, tpoff(t))
            continue
        if n in defined:
            dyn.append((g, R_RELATIVE, 0, addr(("g", n))))
        else:
            dyn.append((g, R_GLOB_DAT, dsym_index[n], 0))
    for k, n in enumerate(plt):                               # jmp [rip + GOT entry]; 2 bytes of padding
        p = o_plt + 8 * k
        img[p:p + 2] = b"\xFF\x25"
        struct.pack_into("<i", img, p + 2, got_at[n] - (p + 6))
        img[p + 6:p + 8] = b"\x66\x90"
    for kind, off, typ, target, add in all_relocs:
        P = base[kind] + off
        S = addr(target)
        if typ == R_64:
            if S is not None:
                struct.pack_into("<Q", img, P, (S + add) & 0xffffffffffffffff)
                dyn.append((P, R_RELATIVE, 0, S + add))
            else:
                dyn.append((P, R_64, dsym_index[target[1]], add))
        elif typ in (R_PC32, R_PLT32):
            if S is None:
                S = plt_at[target[1]]
            v = S + add - P
            if not -(1 << 31) <= v < (1 << 31):
                raise LinkError(f"relocation out of range for {target}")
            struct.pack_into("<i", img, P, v)
        elif typ == R_PC64:
            if S is None:
                raise LinkError(f"PC64 to imported {target[1]}")
            struct.pack_into("<q", img, P, S + add - P)
        elif typ == R_TPOFF32:
            struct.pack_into("<i", img, P, tpoff(target) + add)
        elif typ == R_GOTTPOFF:
            key = ("tp",) + target if target[0] == "l" else ("tp", target[1])
            struct.pack_into("<i", img, P, got_at[key] + add - P)
        elif typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX):
            if S is not None and img[P - 2] == 0x8B:           # mov r, [rip + GOT] -> lea r, [rip + S]
                img[P - 2] = 0x8D
                struct.pack_into("<i", img, P, S + add - P)
            elif target[0] == "g":
                struct.pack_into("<i", img, P, got_at[target[1]] + add - P)
            else:
                raise LinkError("a GOT reference to a local symbol that is not a mov")
        else:
            raise LinkError(f"relocation type {typ} is not supported (against {target})")
    for n, (k, v) in defined.items():
        pass
    if entry not in defined and not shared:
        raise LinkError(f"no {entry}() in the objects")

    # dynamic symbols
    for k, n in enumerate(dsyms):
        if n is None:
            continue
        p = o_dynsym + 24 * k
        if n in defined:
            kind, v = defined[n]
            shndx = {"text": 2, "rodata": 1, "data": 3, "bss": 3}[kind]   # (any loaded section index works)
            typ = 2 if kind == "text" else 1
            struct.pack_into("<IBBHQQ", img, p, dsym_name[n], (1 << 4) | typ, 0, shndx, base[kind] + v, 0)
        else:
            struct.pack_into("<IBBHQQ", img, p, dsym_name[n], (1 << 4) | 0, 0, 0, 0, 0)
    # hash
    buckets = [0] * nb
    chains = [0] * len(dsyms)
    for k in range(1, len(dsyms)):
        h = _hash(dsyms[k]) % nb
        chains[k] = buckets[h]
        buckets[h] = k
    struct.pack_into(f"<II{nb}I{len(dsyms)}I", img, o_hash, nb, len(dsyms), *buckets, *chains)
    img[o_dynstr:o_dynstr + len(dynstr)] = dynstr
    img[o_interp:o_interp + len(INTERP)] = INTERP
    # relocations: RELATIVE first (DT_RELACOUNT)
    dyn.sort(key=lambda r: (r[1] != R_RELATIVE, r[0]))
    nrel = sum(1 for r in dyn if r[1] == R_RELATIVE)
    for k, (off, typ, si, add) in enumerate(dyn):
        struct.pack_into("<QQq", img, o_rela + 24 * k, off, (si << 32) | typ, add)
    # dynamic section
    d = [(1, x) for x in lib_off] + ([(14, soname_off)] if soname_off is not None else []) + [
        (4, o_hash), (5, o_dynstr), (6, o_dynsym), (10, len(dynstr)), (11, 24),
        (7, o_rela), (8, 24 * len(dyn)), (9, 24), (0x6ffffff9, nrel),
        (21, 0), (30, 8), (0x6ffffffb, 1 if shared else 1 | 0x08000000), (0, 0)]   # DF_1_NOW (| DF_1_PIE)
    assert len(d) == ndyn, (len(d), ndyn)
    for k, (tag, val) in enumerate(d):
        struct.pack_into("<qQ", img, o_dynamic + 16 * k, tag, val)
    # headers
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    struct.pack_into("<16sHHIQQQIHHHHHH", img, 0, e_ident, 3, 62, 1, 0 if shared else o_text, 64, 0, 0, 64, 56, nph,
                     64, 0, 0)
    ph = [
        (6, 4, 64, 64, 64, 56 * nph, 56 * nph, 8),                               # PT_PHDR
        (0, 0, 0, 0, 0, 0, 0, 0) if shared else
        (3, 4, o_interp, o_interp, o_interp, len(INTERP), len(INTERP), 1),        # PT_INTERP
        (1, 4, 0, 0, 0, seg1_end, seg1_end, PAGE),                               # PT_LOAD r
        (1, 5, o_text, o_text, o_text, seg2_end - o_text, seg2_end - o_text, PAGE),   # PT_LOAD r-x
        (1, 6, o_data, o_data, o_data, file_end - o_data, mem_end - o_data, PAGE),    # PT_LOAD rw-
        (2, 6, o_dynamic, o_dynamic, o_dynamic, 16 * ndyn, 16 * ndyn, 8),         # PT_DYNAMIC
        (0x6474e551, 6, 0, 0, 0, 0, 0, 16),                                       # PT_GNU_STACK
        (7, 4, o_tdata, o_tdata, o_tdata, sizes["tdata"], tls_size, tls_align),     # PT_TLS
    ]
    for k, p in enumerate(ph):
        struct.pack_into("<IIQQQQQQ", img, 64 + 56 * k, *p)
    # a symbol table for debuggers and profilers (every function and variable with a name, local ones too) and the
    # section headers it needs; the loader reads none of it
    strtab = bytearray(b"\0")
    symtab = bytearray(24)
    loc, glob_ = [], []
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if not name or typ not in (1, 2) or (i, shndx) not in place:
                continue
            kind, off = place[(i, shndx)]
            if kind in ("tdata", "tbss"):
                continue
            (loc if bind == 0 else glob_).append((name, typ, base[kind] + off + value, size, kind))
    sec_of = {"text": 1, "rodata": 1, "data": 2, "bss": 2}
    loc_set = set(loc)
    for name, typ, value, size, kind in loc + glob_:
        bind = 0 if (name, typ, value, size, kind) in loc_set else 1
        no = len(strtab)
        strtab.extend(name.encode() + b"\0")
        symtab += struct.pack("<IBBHQQ", no, (bind << 4) | typ, 0, sec_of[kind], value, size)
    nlocal = 1 + len(loc)
    shstr = b"\0.text\0.data\0.symtab\0.strtab\0.shstrtab\0"
    o_sym = (len(img) + 7) // 8 * 8
    img.extend(b"\0" * (o_sym - len(img)))
    img.extend(symtab)
    o_str = len(img)
    img.extend(strtab)
    o_shs = len(img)
    img.extend(shstr)
    shoff = (len(img) + 7) // 8 * 8
    img.extend(b"\0" * (shoff - len(img)))
    sh = bytearray(64)
    sh += struct.pack("<IIQQQQIIQQ", 1, 1, 6, o_text, o_text, seg2_end - o_text, 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", 7, 8, 3, o_data, o_data, mem_end - o_data, 0, 0, 16, 0)       # (NOBITS: spans)
    sh += struct.pack("<IIQQQQIIQQ", 13, 2, 0, 0, o_sym, len(symtab), 4, nlocal, 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", 21, 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", 29, 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)
    img.extend(sh)
    struct.pack_into("<Q", img, 40, shoff)                      # e_shoff
    struct.pack_into("<HHH", img, 58, 64, 6, 5)                 # e_shentsize, e_shnum, e_shstrndx
    data = bytes(img)
    if out:
        import os
        with open(out, "wb") as fh:
            fh.write(data)
        os.chmod(out, 0o755)
    return data
