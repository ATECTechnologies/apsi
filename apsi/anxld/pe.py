"""ANX's PE linker for x86-64 Windows: COFF objects to an .exe that needs no other linker.

  .text    the objects' code, then one stub per imported function (jmp [its IAT slot])
  .rdata   read-only data, then the import tables (directory, lookup and address tables, names)
  .data    data, then the zeroed data (only in memory)

The image loads at its preferred address (0x140000000, no base relocations), the loader fills the import address
table from the DLLs named. Which DLL exports a function is read from the DLLs themselves (System32), once, and kept.
"""
import json
import os
import struct

from .elf import LinkError

IMAGE_BASE = 0x140000000
SECT_ALIGN = 0x1000
FILE_ALIGN = 0x200
# the system's own DLLs (no C runtime: Apsi's own C library, apsi/aot/rt/libc/win_crt.c, gives C's functions)
DLLS = ["kernel32.dll", "ws2_32.dll", "bcrypt.dll", "winhttp.dll", "advapi32.dll", "user32.dll",
        "gdi32.dll", "shell32.dll", "ole32.dll", "ntdll.dll"]

# COFF relocation types (AMD64)
R_ADDR64, R_ADDR32NB, R_REL32 = 1, 3, 4
R_REL32_N = {4: 0, 5: 1, 6: 2, 7: 3, 8: 4, 9: 5}            # REL32, REL32_1 ... REL32_5: bytes after the field


def _align(x, a):
    return (x + a - 1) // a * a


class Coff:
    def __init__(self, data, name):
        self.name = name
        mach, nsec, _, symptr, nsym, optsz, _ = struct.unpack_from("<HHIIIHH", data, 0)
        if mach != 0x8664:
            raise LinkError(f"{name}: not an x86-64 COFF object")
        strtab = symptr + 18 * nsym

        def name_of(raw):
            if raw[:4] == b"\0\0\0\0":
                off = struct.unpack_from("<I", raw, 4)[0]
                e = data.index(b"\0", strtab + off)
                return data[strtab + off:e].decode()
            return raw.rstrip(b"\0").decode()
        self.sections = {}                                     # number -> (name, flags, bytes or None, size, align)
        self.relocs = {}
        for k in range(nsec):
            o = 20 + optsz + 40 * k
            raw = data[o:o + 8]
            vsz, vaddr, rsz, rptr, relptr, _, nrel, _, ch = struct.unpack_from("<IIIIIIHHI", data, o + 8)
            nm = name_of(raw) if raw[0] != ord("/") else raw.rstrip(b"\0").decode()
            if nm.startswith("/"):
                off = int(nm[1:])
                e = data.index(b"\0", strtab + off)
                nm = data[strtab + off:e].decode()
            if ch & 0x800 or ch & 0x200 or nm.startswith(".debug") or nm in (".pdata", ".xdata", ".drectve") or \
                    nm.startswith(".llvm"):                    # (LNK_REMOVE / info / unwind data: not loaded here)
                continue
            al = 1 << (((ch >> 20) & 0xF) - 1) if (ch >> 20) & 0xF else 16
            body = None if ch & 0x80 else data[rptr:rptr + rsz]
            self.sections[k + 1] = (nm, ch, body, rsz, al)
            rs = []
            first = 0
            if ch & 0x01000000 and nrel == 0xFFFF:            # IMAGE_SCN_LNK_NRELOC_OVFL: the count is in entry 0
                nrel = struct.unpack_from("<I", data, relptr)[0]
                first = 1
            for j in range(first, nrel):
                va, si, typ = struct.unpack_from("<IIH", data, relptr + 10 * j)
                rs.append((va, si, typ))
            self.relocs[k + 1] = rs
        self.syms = {}                                         # index -> (name, value, section, class)
        j = 0
        while j < nsym:
            o = symptr + 18 * j
            nm = name_of(data[o:o + 8])
            value, sec, typ, cls, naux = struct.unpack_from("<IhHBB", data, o + 8)
            self.syms[j] = (nm, value, sec, cls)
            j += 1 + naux


def _kind(nm, ch):
    if ch & 0x20000000:                                       # MEM_EXECUTE
        return "text"
    if ch & 0x80:                                             # uninitialized data
        return "bss"
    if ch & 0x80000000:                                       # MEM_WRITE
        return "data"
    return "rdata"


def dll_exports(dlls=None, cache=None):
    """{function name: DLL} from the export tables of the system's DLLs (kept in `cache`, a JSON file)"""
    dlls = dlls or DLLS
    if cache and os.path.isfile(cache):
        with open(cache, encoding="utf-8") as fh:
            got = json.load(fh)
        if got.get("dlls") == dlls and got.get("exports"):
            return got["exports"]
    sysdir = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32")
    if not os.path.isdir(sysdir):                     # (another system: a cross build) the table Apsi carries,
        import gzip                                   # read from Windows 11's DLLs (apsi/anxld/win_exports.json.gz)
        with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "win_exports.json.gz")) as fh:
            t = json.load(fh)
        out = {}
        for dll in dlls:
            for n in t["names"].get(dll, []):
                out.setdefault(n, dll)
        return out
    out = {}
    for dll in dlls:
        p = os.path.join(sysdir, dll)
        if not os.path.isfile(p):
            continue
        with open(p, "rb") as fh:
            b = fh.read()
        for n in _export_names(b):
            out.setdefault(n, dll)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            json.dump({"dlls": dlls, "exports": out}, fh)
    return out


def _export_names(b):
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec, optsz = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    magic = struct.unpack_from("<H", b, opt)[0]
    dd = opt + (112 if magic == 0x20b else 96)
    erva, esz = struct.unpack_from("<II", b, dd)
    if not erva:
        return []
    secs = [struct.unpack_from("<IIII", b, opt + optsz + 40 * k + 8) for k in range(nsec)]

    def off(rva):
        for vsz, va, rsz, rp in secs:
            if va <= rva < va + max(vsz, rsz):
                return rva - va + rp
        raise LinkError("an RVA outside the DLL's sections")
    e = off(erva)
    nnames, names_rva = struct.unpack_from("<I", b, e + 24)[0], struct.unpack_from("<I", b, e + 32)[0]
    out = []
    no = off(names_rva)
    for k in range(nnames):
        p = off(struct.unpack_from("<I", b, no + 4 * k)[0])
        out.append(b[p:b.index(b"\0", p)].decode("ascii", "replace"))
    return out


def link(objects, out, exports=None, entry="__anx_start", subsystem=3, stack=256 << 20):
    """objects: paths or (name, bytes); exports: {function: DLL} (dll_exports() when None)"""
    objs = []
    for o in objects:
        if isinstance(o, tuple):
            objs.append(Coff(o[1], o[0]))
        else:
            with open(o, "rb") as fh:
                objs.append(Coff(fh.read(), o))
    if exports is None:
        exports = dll_exports()
    # sections by kind
    sizes = {"text": 0, "rdata": 0, "data": 0, "bss": 0}
    place = {}
    parts = {"text": [], "rdata": [], "data": [], "bss": []}
    for i, o in enumerate(objs):
        for k, (nm, ch, body, size, al) in o.sections.items():
            kind = _kind(nm, ch)
            off = _align(sizes[kind], al)
            sizes[kind] = off + size
            place[(i, k)] = (kind, off)
            parts[kind].append((off, body, size))
    # global symbols (external class), commons (value > 0 in no section)
    defined = {}
    for i, o in enumerate(objs):
        for j, (nm, value, sec, cls) in o.syms.items():
            if cls != 2:
                continue
            if sec > 0 and (i, sec) in place:
                if nm in defined:
                    raise LinkError(f"{nm} is defined twice ({o.name} and an earlier object)")
                kind, off = place[(i, sec)]
                defined[nm] = (kind, off + value)
            elif sec == 0 and value > 0 and nm not in defined:    # a common symbol
                off = _align(sizes["bss"], 16)
                sizes["bss"] = off + value
                defined[nm] = ("bss", off)
    if entry not in defined:
        raise LinkError(f"no {entry} in the objects (the support library gives it)")
    # imports
    imports = []                                           # names, called through a stub or reached as __imp_
    missing = []
    for i, o in enumerate(objs):
        for k, rs in o.relocs.items():
            if (i, k) not in place:
                continue
            for va, si, typ in rs:
                nm, value, sec, cls = o.syms[si]
                if sec == 0 and nm not in defined:
                    base = nm[6:] if nm.startswith("__imp_") else nm
                    if base not in exports:
                        if base not in missing:
                            missing.append(base)
                        continue
                    if base not in imports:
                        imports.append(base)
    if missing:
        raise LinkError(f"not defined in the objects nor exported by the system's DLLs: {' '.join(missing)}")
    by_dll = {}
    for n in imports:
        by_dll.setdefault(exports[n], []).append(n)
    # layout
    hdr_size = _align(0x40 + 4 + 20 + 240 + 40 * 3, FILE_ALIGN)
    rva = SECT_ALIGN
    text_rva = rva
    stubs_off = _align(sizes["text"], 16)
    text_size = stubs_off + 8 * len(imports)
    rva = _align(text_rva + text_size, SECT_ALIGN)
    rdata_rva = rva
    imp_off = _align(sizes["rdata"], 16)
    # import tables: directory (one entry per DLL + null), then per DLL: lookup table, address table, names
    ndll = len(by_dll)
    idt_off = imp_off
    cur = idt_off + 20 * (ndll + 1)
    ilt, iat, hint, dllname = {}, {}, {}, {}
    for dll, names in by_dll.items():
        ilt[dll] = cur
        cur += 8 * (len(names) + 1)
    iat_start = cur
    for dll, names in by_dll.items():
        iat[dll] = cur
        cur += 8 * (len(names) + 1)
    iat_end = cur
    for dll, names in by_dll.items():
        for n in names:
            hint[n] = cur
            cur += _align(2 + len(n) + 1, 2)
        dllname[dll] = cur
        cur += len(dll) + 1
    rdata_size = cur
    rva = _align(rdata_rva + rdata_size, SECT_ALIGN)
    data_rva = rva
    bss_off = _align(sizes["data"], 16)
    data_vsize = bss_off + sizes["bss"]
    image_size = _align(data_rva + max(data_vsize, 1), SECT_ALIGN)
    secrva = {"text": text_rva, "rdata": rdata_rva, "data": data_rva, "bss": data_rva + bss_off}
    slot = {}                                              # name -> RVA of its IAT slot
    for dll, names in by_dll.items():
        for k, n in enumerate(names):
            slot[n] = rdata_rva + iat[dll] + 8 * k
    stub = {n: text_rva + stubs_off + 8 * k for k, n in enumerate(imports)}

    # contents
    text = bytearray(text_size)
    rdata = bytearray(rdata_size)
    data = bytearray(bss_off)
    buf = {"text": text, "rdata": rdata, "data": data}
    for kind in ("text", "rdata", "data"):
        for off, body, size in parts[kind]:
            if body is not None:
                buf[kind][off:off + len(body)] = body
    for k, n in enumerate(imports):                         # jmp [rip + slot]
        p = stubs_off + 8 * k
        text[p:p + 2] = b"\xFF\x25"
        struct.pack_into("<i", text, p + 2, slot[n] - (text_rva + p + 6))
        text[p + 6:p + 8] = b"\x66\x90"

    def sym_rva(i, si):
        o = objs[i]
        nm, value, sec, cls = o.syms[si]
        if sec > 0:
            if (i, sec) not in place:
                raise LinkError(f"{o.name}: a relocation against a section that is not loaded ({nm})")
            kind, off = place[(i, sec)]
            return secrva[kind] + off + value
        if nm in defined:
            kind, off = defined[nm]
            return secrva[kind] + off
        if nm.startswith("__imp_"):
            return slot[nm[6:]]
        return stub[nm]
    for i, o in enumerate(objs):
        for k, rs in o.relocs.items():
            if (i, k) not in place:
                continue
            kind, base = place[(i, k)]
            if kind == "bss":
                continue
            b = buf[kind]
            for va, si, typ in rs:
                P = base + va
                S = sym_rva(i, si)
                here = secrva[kind] + P
                if typ == R_ADDR64:
                    add = struct.unpack_from("<q", b, P)[0]
                    struct.pack_into("<Q", b, P, IMAGE_BASE + S + add)
                elif typ in R_REL32_N:
                    add = struct.unpack_from("<i", b, P)[0]
                    v = S + add - (here + 4 + R_REL32_N[typ])
                    struct.pack_into("<i", b, P, v)
                elif typ == R_ADDR32NB:
                    add = struct.unpack_from("<i", b, P)[0]
                    struct.pack_into("<I", b, P, S + add)
                else:
                    raise LinkError(f"{o.name}: COFF relocation type {typ} is not supported")
    if os.environ.get("APSI_ANX_MAP"):                    # every symbol's address, for crash reports
        rows = []
        for i, o in enumerate(objs):
            for j, (nm, value, sec, cls) in o.syms.items():
                if sec > 0 and (i, sec) in place and nm and not nm.startswith("."):
                    kind, off = place[(i, sec)]
                    rows.append((secrva[kind] + off + value, nm, o.name))
        with open(os.path.splitext(out)[0] + ".map", "w", encoding="utf-8") as fh:
            for rva, nm, on in sorted(rows):
                fh.write(f"{rva:016x} {nm} {os.path.basename(str(on))}\n")
    # import tables
    for d, (dll, names) in enumerate(by_dll.items()):
        struct.pack_into("<IIIII", rdata, idt_off + 20 * d, rdata_rva + ilt[dll], 0, 0, rdata_rva + dllname[dll],
                         rdata_rva + iat[dll])
        for k, n in enumerate(names):
            struct.pack_into("<Q", rdata, ilt[dll] + 8 * k, rdata_rva + hint[n])
            struct.pack_into("<Q", rdata, iat[dll] + 8 * k, rdata_rva + hint[n])
            rdata[hint[n] + 2:hint[n] + 2 + len(n)] = n.encode()
        rdata[dllname[dll]:dllname[dll] + len(dll)] = dll.encode()
    # headers
    kind, eoff = defined[entry]
    entry_rva = secrva[kind] + eoff
    secs = [(".text", text_rva, text, 0x60000020), (".rdata", rdata_rva, rdata, 0x40000040),
            (".data", data_rva, data, 0xC0000040)]
    img = bytearray(hdr_size)
    img[0:2] = b"MZ"
    struct.pack_into("<I", img, 0x3C, 0x40)
    pe = 0x40
    img[pe:pe + 4] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", img, pe + 4, 0x8664, len(secs), 0, 0, 0, 240, 0x0023)   # exe, large addresses
    opt = pe + 24
    raw = []
    fpos = hdr_size
    for nm, va, body, ch in secs:
        rsz = _align(len(body), FILE_ALIGN)
        raw.append((fpos, rsz))
        fpos += rsz
    code_size = raw[0][1]
    idata_size = raw[1][1] + raw[2][1]
    struct.pack_into("<HBBIIIIIQIIHHHHHHIIIIHHQQQQII", img, opt,
                     0x20b, 14, 0, code_size, idata_size, _align(sizes["bss"], FILE_ALIGN), entry_rva, text_rva,
                     IMAGE_BASE, SECT_ALIGN, FILE_ALIGN, 6, 0, 0, 0, 6, 0, 0, image_size, hdr_size, 0, subsystem,
                     0x8100, stack, 0x10000, 1 << 20, 0x1000, 0, 16)
    dd = opt + 112
    struct.pack_into("<II", img, dd + 8 * 1, rdata_rva + idt_off, 20 * (ndll + 1))       # import directory
    struct.pack_into("<II", img, dd + 8 * 12, rdata_rva + iat_start, iat_end - iat_start)  # IAT
    sh = opt + 240
    for k, (nm, va, body, ch) in enumerate(secs):
        vsize = data_vsize if nm == ".data" else len(body)
        struct.pack_into("<8sIIIIIIHHI", img, sh + 40 * k, nm.encode(), max(vsize, 1), va, raw[k][1], raw[k][0],
                         0, 0, 0, 0, ch)
    out_b = bytearray(img)
    for k, (nm, va, body, ch) in enumerate(secs):
        out_b.extend(body)
        out_b.extend(b"\0" * (raw[k][1] - len(body)))
    if out:
        with open(out, "wb") as fh:
            fh.write(out_b)
    return bytes(out_b)
