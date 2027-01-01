"""ANX's static ELF linker for x86-64 Linux: one executable that needs nothing but the kernel.

No loader (no PT_INTERP), no shared library, no dynamic section: every address is fixed when linking (the program
is loaded at BASE) and every symbol must be defined by the objects, Apsi's own C library among them
(apsi/aot/rt/libc). The entry is _start (apsi/anxld/startobj.py); thread-local variables are described by
PT_TLS, which the C library reads through the auxiliary vector to make each thread's block.

  segment 1 (read)          headers, read-only data
  segment 2 (read, run)     every .text
  segment 3 (read, write)   data, the TLS template, the GOT, zeroed data
"""
import os
import struct

from .elf import (Obj, LinkError, _kind, R_64, R_PC32, R_PLT32, R_GOTPCREL, R_32, R_32S, R_PC64, R_GOTPCRELX,
                  R_REX_GOTPCRELX, R_GOTTPOFF, R_TPOFF32, R_GOT32)

PAGE = 0x1000
BASE = 0x400000


def link(objects, out, entry="_start"):
    """objects: paths or (name, bytes); out: the executable's path (or None). Returns the executable's bytes."""
    objs = []
    for o in objects:
        if isinstance(o, tuple):
            objs.append(Obj(o[1], o[0]))
        else:
            with open(o, "rb") as fh:
                objs.append(Obj(fh.read(), o))

    # ---- sections placed by kind, in object order
    parts = {"text": [], "rodata": [], "data": [], "bss": [], "tdata": [], "tbss": []}
    place = {}
    sizes = {"text": 0, "rodata": 0, "data": 0, "bss": 0, "tdata": 0, "tbss": 0}
    aligns = {k: 16 for k in sizes}
    for i, o in enumerate(objs):
        for k, (name, flags, body, align, size) in o.sections.items():
            kind = ("tbss" if flags & 0x400 else "bss") if body is None else _kind(name, flags)
            aligns[kind] = max(aligns[kind], align)
            off = (sizes[kind] + align - 1) // align * align
            sizes[kind] = off + size
            place[(i, k)] = (kind, off)
            parts[kind].append((off, body, size))
    commons = {}
    for o in objs:
        for name, bind, typ, shndx, value, size in o.syms:
            if shndx == 0xFFF2 and name not in commons:
                al = max(value, 1)
                off = (sizes["bss"] + al - 1) // al * al
                sizes["bss"] = off + size
                commons[name] = off

    # ---- global symbols (a strong definition wins over a weak one)
    defined, weak_undef = {}, set()
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if bind not in (1, 2) or not name:
                continue
            if shndx == 0xFFF2:
                defined.setdefault(name, ("bss", commons[name], 1))
                continue
            if shndx == 0:
                if bind == 2:
                    weak_undef.add(name)
                continue
            if shndx >= 0xFF00 and shndx != 0xFFF1:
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
    defined = {n: (k, v) for n, (k, v, _) in defined.items()}

    all_relocs = []
    for i, o in enumerate(objs):
        for k, rs in o.relocs.items():
            if (i, k) not in place:
                continue
            kind, base_off = place[(i, k)]
            for off, typ, si, add in rs:
                name, bind, styp, shndx, value, size = o.syms[si]
                if bind == 0 and shndx not in (0,) and shndx < 0xFF00:
                    if (i, shndx) not in place:
                        raise LinkError(f"{o.name}: relocation against a section that is not loaded")
                    sk, so = place[(i, shndx)]
                    target = ("l", sk, so + value)
                elif bind == 0 and shndx == 0 and si == 0:
                    target = ("abs", 0)
                else:
                    target = ("g", name)
                all_relocs.append((kind, base_off + off, typ, target, add))
    missing = sorted({t[1] for _, _, _, t, _ in all_relocs
                      if t[0] == "g" and t[1] not in defined and t[1] not in weak_undef})
    if missing:
        raise LinkError("not defined by any object (a static program has no other library): " + " ".join(missing))
    if entry not in defined:
        raise LinkError(f"no {entry} in the objects")
    got, got_set = [], set()
    for kind, off, typ, target, add in all_relocs:
        key = None
        if typ == R_GOTTPOFF:
            key = ("tp",) + target if target[0] == "l" else ("tp", target[1])
        elif typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX, R_GOT32):
            key = target[1] if target[0] == "g" else target        # (a local symbol's: its own entry)
        if key is not None and key not in got_set:
            got_set.add(key)
            got.append(key)

    # ---- layout: file offset + BASE = address
    nph = 5
    a = 64 + 56 * nph
    a = (a + aligns["rodata"] - 1) // aligns["rodata"] * aligns["rodata"]
    o_rodata = a
    a += sizes["rodata"]
    seg1_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_text = a
    a += sizes["text"]
    seg2_end = a
    a = (a + PAGE - 1) // PAGE * PAGE
    o_data = a
    a += sizes["data"]
    tls_align = max(aligns["tdata"], aligns["tbss"], 16)
    a = (a + tls_align - 1) // tls_align * tls_align
    o_tdata = a
    a += sizes["tdata"]
    a = (a + aligns["tbss"] - 1) // aligns["tbss"] * aligns["tbss"]
    o_tbss = a
    tls_mem = (o_tbss - o_tdata) + sizes["tbss"]
    a = o_tdata + (o_tbss - o_tdata)                          # (the file holds the template's initialised part)
    a = (a + 7) // 8 * 8
    o_got = a
    a += 8 * len(got)
    file_end = a
    a = (a + 63) // 64 * 64
    o_bss = a
    a += sizes["bss"]
    mem_end = a
    tls_block = (tls_mem + tls_align - 1) // tls_align * tls_align
    base = {"text": o_text, "rodata": o_rodata, "data": o_data, "bss": o_bss, "tdata": o_tdata, "tbss": o_tbss}

    img = bytearray(file_end)
    for kind in ("text", "rodata", "data", "tdata"):
        for off, body, size in parts[kind]:
            if body is not None:
                img[base[kind] + off:base[kind] + off + len(body)] = body

    def addr(target):                                         # an address in memory (BASE included)
        if target[0] == "l":
            return BASE + base[target[1]] + target[2]
        if target[0] == "abs":
            return 0
        n = target[1]
        if n in defined:
            k, v = defined[n]
            return BASE + base[k] + v
        return 0                                              # (a weak symbol no object defines)

    def tpoff(target):                                        # x86-64: the thread pointer is the block's end
        if target[0] == "l":
            k, v = target[1], target[2]
        else:
            k, v = defined[target[1]]
        return (base[k] + v) - o_tdata - tls_block

    got_at = {n: o_got + 8 * k for k, n in enumerate(got)}
    for n, g in got_at.items():
        if isinstance(n, tuple) and n[0] == "tp":
            t = n[1:] if len(n) > 2 else ("g", n[1])
            struct.pack_into("<q", img, g, tpoff(t))
        elif isinstance(n, tuple):                             # a local symbol's address
            struct.pack_into("<Q", img, g, addr(n))
        else:
            struct.pack_into("<Q", img, g, addr(("g", n)))
    for kind, off, typ, target, add in all_relocs:
        p_file = base[kind] + off
        P = BASE + p_file
        S = addr(target)
        if kind in ("bss", "tbss"):
            raise LinkError("a relocation in zeroed data")
        if typ == R_64:
            struct.pack_into("<Q", img, p_file, (S + add) & 0xffffffffffffffff)
        elif typ in (R_PC32, R_PLT32):
            v = S + add - P
            if not -(1 << 31) <= v < (1 << 31):
                raise LinkError(f"relocation out of range for {target}")
            struct.pack_into("<i", img, p_file, v)
        elif typ == R_PC64:
            struct.pack_into("<q", img, p_file, S + add - P)
        elif typ == R_32:
            struct.pack_into("<I", img, p_file, (S + add) & 0xffffffff)
        elif typ == R_32S:
            struct.pack_into("<i", img, p_file, S + add)
        elif typ == R_TPOFF32:
            struct.pack_into("<i", img, p_file, tpoff(target) + add)
        elif typ == R_GOTTPOFF:
            key = ("tp",) + target if target[0] == "l" else ("tp", target[1])
            struct.pack_into("<i", img, p_file, BASE + got_at[key] + add - P)
        elif typ in (R_GOTPCREL, R_GOTPCRELX, R_REX_GOTPCRELX):
            if target[0] == "g" and img[p_file - 2] == 0x8B and target[1] in defined:   # mov -> lea
                img[p_file - 2] = 0x8D
                struct.pack_into("<i", img, p_file, S + add - P)
            elif target[0] == "g":
                struct.pack_into("<i", img, p_file, BASE + got_at[target[1]] + add - P)
            elif img[p_file - 2] == 0x8B:                           # a local one: mov -> lea
                img[p_file - 2] = 0x8D
                struct.pack_into("<i", img, p_file, S + add - P)
            else:
                struct.pack_into("<i", img, p_file, BASE + got_at[target] + add - P)
        else:
            raise LinkError(f"relocation type {typ} is not supported (against {target})")

    # ---- headers
    e_ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    entry_at = addr(("g", entry))
    struct.pack_into("<16sHHIQQQIHHHHHH", img, 0, e_ident, 2, 62, 1, entry_at, 64, 0, 0, 64, 56, nph, 64, 0, 0)
    ph = [
        (1, 4, 0, BASE, BASE, seg1_end, seg1_end, PAGE),                                            # r
        (1, 5, o_text, BASE + o_text, BASE + o_text, seg2_end - o_text, seg2_end - o_text, PAGE),     # r-x
        (1, 6, o_data, BASE + o_data, BASE + o_data, file_end - o_data, mem_end - o_data, PAGE),       # rw-
        (7, 4, o_tdata, BASE + o_tdata, BASE + o_tdata, o_tbss - o_tdata, tls_mem, tls_align),       # PT_TLS
        (0x6474e551, 6, 0, 0, 0, 0, 0, 16),                                                          # GNU_STACK
    ]
    for k, p in enumerate(ph):
        struct.pack_into("<IIQQQQQQ", img, 64 + 56 * k, *p)

    # ---- a symbol table for debuggers and profilers (the kernel reads none of it)
    strtab, symtab = bytearray(b"\0"), bytearray(24)
    loc, glob_ = [], []
    for i, o in enumerate(objs):
        for name, bind, typ, shndx, value, size in o.syms:
            if not name or typ not in (1, 2) or (i, shndx) not in place:
                continue
            kind, off = place[(i, shndx)]
            if kind in ("tdata", "tbss"):
                continue
            (loc if bind == 0 else glob_).append((name, typ, BASE + base[kind] + off + value, size, kind))
    sec_of = {"text": 1, "rodata": 1, "data": 2, "bss": 2}
    for group, bind in ((loc, 0), (glob_, 1)):
        for name, typ, value, size, kind in group:
            no = len(strtab)
            strtab.extend(name.encode() + b"\0")
            symtab += struct.pack("<IBBHQQ", no, (bind << 4) | typ, 0, sec_of[kind], value, size)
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
    sh += struct.pack("<IIQQQQIIQQ", 1, 1, 6, BASE + o_text, o_text, seg2_end - o_text, 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", 7, 8, 3, BASE + o_data, o_data, mem_end - o_data, 0, 0, 16, 0)
    sh += struct.pack("<IIQQQQIIQQ", 13, 2, 0, 0, o_sym, len(symtab), 4, 1 + len(loc), 8, 24)
    sh += struct.pack("<IIQQQQIIQQ", 21, 3, 0, 0, o_str, len(strtab), 0, 0, 1, 0)
    sh += struct.pack("<IIQQQQIIQQ", 29, 3, 0, 0, o_shs, len(shstr), 0, 0, 1, 0)
    img.extend(sh)
    struct.pack_into("<Q", img, 40, shoff)
    struct.pack_into("<HHH", img, 58, 64, 6, 5)
    data = bytes(img)
    if out:
        with open(out, "wb") as fh:
            fh.write(data)
        os.chmod(out, 0o755)
    return data
