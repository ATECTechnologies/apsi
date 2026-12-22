"""ANX's ELF linker for AArch64 (ARM64) Linux: ANX's relocatable objects (apsi/native/a64.py) to one
position-independent executable that needs no other linker.

  segment 1 (read)          headers, the loader's name, dynamic symbols, hash, strings, dynamic relocations, rodata
  segment 2 (read, run)     the entry code (_start), every .text, one stub per imported function
  segment 3 (read, write)   data, the GOT, the dynamic section, zeroed data

Every symbol code reaches goes through the GOT (ANX's code takes addresses with ADRP + LDR), so the GOT holds
the address of each: R_AARCH64_RELATIVE for the program's own, GLOB_DAT for the C library's, all bound when the
program starts (BIND_NOW). Segments are aligned to 64 KB (kernels with 4, 16 and 64 KB pages load it).
"""
import struct

from .elf import Obj, LinkError, _kind, _hash

PAGE = 0x10000
INTERP = b"/lib/ld-linux-aarch64.so.1\0"
LIBS = ["libc.so.6", "libm.so.6"]

R_ABS64, R_PREL32, R_ADR_LO21, R_ADR_PAGE, R_ADD_LO12 = 257, 261, 274, 275, 277
R_LDST8, R_LDST16, R_LDST32, R_LDST64, R_LDST128 = 278, 284, 285, 286, 299
R_JUMP26, R_CALL26, R_GOT_PAGE, R_GOT_LO12 = 282, 283, 311, 312
R_GLOB_DAT, R_RELATIVE = 1025, 1027


def _page(x):
    return x & ~0xFFF


def link(objects, out=None, libs=None, entry="main"):
    """objects: paths or (name, bytes); returns the executable's bytes (written to `out` when given)"""
    libs = LIBS if libs is None else libs
    objs = []
    for o in objects:
        if isinstance(o, tuple):
            objs.append(Obj(o[1], o[0], machine=183))
        else:
            with open(o, "rb") as fh:
                objs.append(Obj(fh.read(), o, machine=183))

    # _start: x0 = rtld_fini; argc at [sp]; __libc_start_main(main, argc, argv, 0, 0, rtld_fini, sp)
    start = [0xD280001D,                                  # mov x29, #0
             0xD280001E,                                  # mov x30, #0
             0xAA0003E5,                                  # mov x5, x0
             0xF94003E1,                                  # ldr x1, [sp]
             0x910023E2,                                  # add x2, sp, #8
             0x910003E6,                                  # mov x6, sp
             0x90000000,                                  # adrp x0, GOT(main)      (+24)
             0xF9400000,                                  # ldr x0, [x0, lo12]      (+28)
             0xD2800003,                                  # mov x3, #0
             0xD2800004,                                  # mov x4, #0
             0x90000010,                                  # adrp x16, GOT(__libc_start_main)   (+40)
             0xF9400210,                                  # ldr x16, [x16, lo12]    (+44)
             0xD63F0200,                                  # blr x16
             0xD4200000]                                  # brk #0
    start_b = b"".join(struct.pack("<I", w) for w in start)
    start_relocs = [(24, R_GOT_PAGE, entry, 0), (28, R_GOT_LO12, entry, 0),
                    (40, R_GOT_PAGE, "__libc_start_main", 0), (44, R_GOT_LO12, "__libc_start_main", 0)]

    parts = {"text": [], "rodata": [], "data": [], "bss": []}
    place = {}
    sizes = {"text": len(start_b), "rodata": 0, "data": 0, "bss": 0}
    for i, o in enumerate(objs):
        for k, (name, flags, body, align, size) in o.sections.items():
            if flags & 0x400:
                if size:
                    raise LinkError(f"{o.name}: thread-local sections (ANX C lowers __thread for ARM64)")
                continue
            kind = "bss" if body is None else _kind(name, flags)
            if kind == "rodata" and k in o.relocs and any(t == R_ABS64 for _, t, _, _ in o.relocs[k]):
                kind = "data"
            off = (sizes[kind] + align - 1) // align * align
            sizes[kind] = off + size
            place[(i, k)] = (kind, off)
            parts[kind].append((off, body, size))
    commons = {}
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if shndx == 0xFFF2 and name not in commons:
                al = max(value, 1)
                off = (sizes["bss"] + al - 1) // al * al
                sizes["bss"] = off + size
                commons[name] = off

    defined = {}
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if bind not in (1, 2) or not name:
                continue
            if shndx == 0xFFF2:
                defined.setdefault(name, ("bss", commons[name], 1))
                continue
            if shndx == 0 or shndx >= 0xFF00 or (i, shndx) not in place:
                continue
            kind, off = place[(i, shndx)]
            if name in defined and bind == 1 and defined[name][2] == 1:
                raise LinkError(f"{name} is defined twice ({o.name} and an earlier object)")
            if name not in defined or (defined[name][2] == 2 and bind == 1):
                defined[name] = (kind, off + value, bind)
    defined = {n: (k, v) for n, (k, v, _) in defined.items()}
    if entry not in defined:
        raise LinkError(f"no {entry}() in the objects")

    rels = [("text", off, typ, ("g", n), add) for off, typ, n, add in start_relocs]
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
                rels.append((kind, base + off, typ, target, add))

    imports, got, stubs = [], [], []

    seen = {}                                                 # id(list) -> its items, so need() is O(1)

    def need(lst, n):
        have = seen.setdefault(id(lst), set())
        if n not in have:
            have.add(n)
            lst.append(n)
    for kind, off, typ, target, add in rels:
        key = target if target[0] == "l" else target[1] if target[0] == "g" else None
        if typ in (R_GOT_PAGE, R_GOT_LO12) and key is not None:
            need(got, key)
        if target[0] == "g" and target[1] not in defined:
            need(imports, target[1])
            if typ in (R_CALL26, R_JUMP26):
                need(stubs, target[1])
                need(got, target[1])

    # ---- dynamic symbols and strings
    dynstr = bytearray(b"\0")

    def s_add(s):
        o = len(dynstr)
        dynstr.extend(s.encode() + b"\0")
        return o
    lib_off = [s_add(lib) for lib in libs]
    dsyms = [None] + imports
    dsym_index = {n: k for k, n in enumerate(dsyms) if n is not None}
    dsym_name = {n: s_add(n) for n in imports}

    # ---- layout
    nph = 7
    a = 64 + 56 * nph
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
    n_rel_max = len(got) + sum(1 for r in rels if r[2] == R_ABS64)
    a += 24 * n_rel_max
    a = (a + 63) // 64 * 64
    o_rodata = a
    a += sizes["rodata"]
    seg1_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_text = a
    a += sizes["text"]
    a = (a + 15) // 16 * 16
    o_stub = a
    a += 16 * len(stubs)
    seg2_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_data = a
    a += sizes["data"]
    a = (a + 7) // 8 * 8
    o_got = a
    a += 8 * len(got)
    o_dynamic = (a + 7) // 8 * 8
    ndyn = len(libs) + 13
    a = o_dynamic + 16 * ndyn
    file_end = a
    a = (a + 63) // 64 * 64
    o_bss = a
    a += sizes["bss"]
    mem_end = a
    base = {"text": o_text, "rodata": o_rodata, "data": o_data, "bss": o_bss}

    img = bytearray(file_end)
    img[o_text:o_text + len(start_b)] = start_b
    for kind in ("text", "rodata", "data"):
        for off, body, size in parts[kind]:
            if body is not None:
                img[base[kind] + off:base[kind] + off + len(body)] = body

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

    got_at = {k: o_got + 8 * i for i, k in enumerate(got)}
    stub_at = {n: o_stub + 16 * i for i, n in enumerate(stubs)}
    dyn = []
    for k, g in got_at.items():
        t = k if isinstance(k, tuple) else ("g", k)
        v = addr(t)
        if v is not None:
            dyn.append((g, R_RELATIVE, 0, v))
        else:
            dyn.append((g, R_GLOB_DAT, dsym_index[k], 0))

    def put(p, w):
        struct.pack_into("<I", img, p, w)

    def get(p):
        return struct.unpack_from("<I", img, p)[0]

    def adrp(p, target_addr):
        d = (_page(target_addr) - _page(p)) >> 12
        if not -(1 << 20) <= d < (1 << 20):
            raise LinkError("ADRP out of range")
        put(p, (get(p) & 0x9F00001F) | ((d & 3) << 29) | (((d >> 2) & 0x7FFFF) << 5))

    def lo12(p, v, shift):
        put(p, (get(p) & ~(0xFFF << 10)) | (((v & 0xFFF) >> shift) << 10))

    for n, p in stub_at.items():                           # adrp x16, GOT; ldr x17, [x16, lo]; br x17; nop
        put(p, 0x90000010)
        adrp(p, got_at[n])
        put(p + 4, 0xF9400211 | (((got_at[n] & 0xFFF) >> 3) << 10))
        put(p + 8, 0xD61F0220)
        put(p + 12, 0xD503201F)
    for kind, off, typ, target, add in rels:
        P = base[kind] + off
        S = addr(target)
        if typ == R_ABS64:
            if S is not None:
                struct.pack_into("<Q", img, P, (S + add) & 0xFFFFFFFFFFFFFFFF)
                dyn.append((P, R_RELATIVE, 0, S + add))
            else:
                dyn.append((P, R_ABS64, dsym_index[target[1]], add))
        elif typ in (R_CALL26, R_JUMP26):
            if S is None:
                S = stub_at[target[1]]
            d = (S + add - P) >> 2
            if not -(1 << 25) <= d < (1 << 25):
                raise LinkError(f"a call out of range ({target})")
            put(P, (get(P) & 0xFC000000) | (d & 0x3FFFFFF))
        elif typ == R_GOT_PAGE:
            key = target if target[0] == "l" else target[1]
            adrp(P, got_at[key])
        elif typ == R_GOT_LO12:
            key = target if target[0] == "l" else target[1]
            lo12(P, got_at[key], 3)
        elif typ == R_ADR_PAGE:
            if S is None:
                raise LinkError(f"ADRP to the imported {target[1]}")
            adrp(P, S + add)
        elif typ in (R_ADD_LO12, R_LDST8, R_LDST16, R_LDST32, R_LDST64, R_LDST128):
            if S is None:
                raise LinkError(f"a low-12 reference to the imported {target[1]}")
            sh = {R_ADD_LO12: 0, R_LDST8: 0, R_LDST16: 1, R_LDST32: 2, R_LDST64: 3, R_LDST128: 4}[typ]
            lo12(P, S + add, sh)
        elif typ == R_PREL32:
            if S is None:
                raise LinkError(f"PREL32 to the imported {target[1]}")
            struct.pack_into("<i", img, P, S + add - P)
        else:
            raise LinkError(f"AArch64 relocation type {typ} is not supported (against {target})")

    for k, n in enumerate(dsyms):
        if n is not None:
            struct.pack_into("<IBBHQQ", img, o_dynsym + 24 * k, dsym_name[n], (1 << 4) | 0, 0, 0, 0, 0)
    buckets, chains = [0] * nb, [0] * len(dsyms)
    for k in range(1, len(dsyms)):
        h = _hash(dsyms[k]) % nb
        chains[k] = buckets[h]
        buckets[h] = k
    struct.pack_into(f"<II{nb}I{len(dsyms)}I", img, o_hash, nb, len(dsyms), *buckets, *chains)
    img[o_dynstr:o_dynstr + len(dynstr)] = dynstr
    img[o_interp:o_interp + len(INTERP)] = INTERP
    dyn.sort(key=lambda r: (r[1] != R_RELATIVE, r[0]))
    nrel = sum(1 for r in dyn if r[1] == R_RELATIVE)
    for k, (off, typ, si, add) in enumerate(dyn):
        struct.pack_into("<QQq", img, o_rela + 24 * k, off, (si << 32) | typ, add)
    d = [(1, x) for x in lib_off] + [
        (4, o_hash), (5, o_dynstr), (6, o_dynsym), (10, len(dynstr)), (11, 24),
        (7, o_rela), (8, 24 * len(dyn)), (9, 24), (0x6ffffff9, nrel),
        (30, 8), (0x6ffffffb, 1 | 0x08000000), (21, 0), (0, 0)]
    for k, (tag, val) in enumerate(d):
        struct.pack_into("<qQ", img, o_dynamic + 16 * k, tag, val)
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    struct.pack_into("<16sHHIQQQIHHHHHH", img, 0, e_ident, 3, 183, 1, o_text, 64, 0, 0, 64, 56, nph, 64, 0, 0)
    ph = [
        (6, 4, 64, 64, 64, 56 * nph, 56 * nph, 8),
        (3, 4, o_interp, o_interp, o_interp, len(INTERP), len(INTERP), 1),
        (1, 4, 0, 0, 0, seg1_end, seg1_end, PAGE),
        (1, 5, o_text, o_text, o_text, seg2_end - o_text, seg2_end - o_text, PAGE),
        (1, 6, o_data, o_data, o_data, file_end - o_data, mem_end - o_data, PAGE),
        (2, 6, o_dynamic, o_dynamic, o_dynamic, 16 * ndyn, 16 * ndyn, 8),
        (0x6474e551, 6, 0, 0, 0, 0, 0, 16),
    ]
    for k, p in enumerate(ph):
        struct.pack_into("<IIQQQQQQ", img, 64 + 56 * k, *p)
    data = bytes(img)
    if out:
        import os
        with open(out, "wb") as fh:
            fh.write(data)
        os.chmod(out, 0o755)
    return data
