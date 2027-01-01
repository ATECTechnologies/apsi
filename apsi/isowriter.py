"""`apsi iso FOLDER -o disk.iso`: an ISO 9660 image of a folder (for an OS project, an installer, a data disc),
written by Apsi itself, with long names (Rock Ridge-free ISO level 3 names kept short, Joliet for long ones) and an
optional El Torito boot image, so the disc boots in a PC's BIOS or a virtual machine.

  apsi iso build/ -o myos.iso --boot boot/boot.img         # no-emulation boot (a 512-byte-sector loader)
  apsi iso build/ -o data.iso --label BACKUP

Writing it to a USB stick is the system's own step (Rufus or Etcher on Windows, `dd` on Linux and macOS), because
that needs the administrator's permission and the right device: Apsi prints the command, it never picks a disk."""
import os
import struct
import time

SECTOR = 2048


def _both16(v):
    return struct.pack("<H", v) + struct.pack(">H", v)


def _both32(v):
    return struct.pack("<I", v) + struct.pack(">I", v)


def _date7(t):
    tm = time.gmtime(t)
    return bytes([tm.tm_year - 1900, tm.tm_mon, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, 0])


def _date17(t):
    tm = time.gmtime(t)
    return time.strftime("%Y%m%d%H%M%S", tm).encode() + b"00" + b"\x00"


def _d_name(name, is_dir):
    """an ISO 9660 name: upper case, A-Z 0-9 _ (level 3 allows the length); files end with ;1"""
    base = "".join(c if c.isalnum() or c in "._" else "_" for c in name.upper())
    if is_dir:
        return base.replace(".", "_")[:31].encode()
    if "." not in base:
        base += "."
    stem, _, ext = base.rpartition(".")
    return (stem.replace(".", "_")[:30 - len(ext[:8])] + "." + ext[:8] + ";1").encode()


def _record(name_b, extent, size, is_dir, t):
    ln = 33 + len(name_b)
    ln += ln % 2
    rec = struct.pack("<BB", ln, 0) + _both32(extent) + _both32(size) + _date7(t) + \
        bytes([2 if is_dir else 0, 0, 0]) + _both16(1) + bytes([len(name_b)]) + name_b
    return rec + b"\x00" * (ln - len(rec))


class _Node:
    def __init__(self, path, name, is_dir):
        self.path, self.name, self.is_dir = path, name, is_dir
        self.children = []
        self.extent = 0
        self.size = 0
        self.jextent = 0
        self.jsize = 0
        self.mtime = os.path.getmtime(path) if path else time.time()


def _tree(root):
    top = _Node(root, "", True)
    stack = [top]
    while stack:
        n = stack.pop()
        for e in sorted(os.listdir(n.path)):
            p = os.path.join(n.path, e)
            c = _Node(p, e, os.path.isdir(p))
            if not c.is_dir:
                c.size = os.path.getsize(p)
            n.children.append(c)
            if c.is_dir:
                stack.append(c)
    return top


def _dir_bytes(n, parent, joliet, t):
    out = bytearray()
    ext = n.jextent if joliet else n.extent
    size = n.jsize if joliet else n.size
    pext = parent.jextent if joliet else parent.extent
    psize = parent.jsize if joliet else parent.size
    out += _record(b"\x00", ext, size, True, t)
    out += _record(b"\x01", pext, psize, True, t)
    for c in n.children:
        if joliet:
            nm = c.name.encode("utf-16-be")[:206] + (b"" if c.is_dir else ";1".encode("utf-16-be"))
        else:
            nm = _d_name(c.name, c.is_dir)
        ce = (c.jextent if joliet else c.extent) if c.is_dir else c.extent
        cs = (c.jsize if joliet else c.size) if c.is_dir else c.size
        rec = _record(nm, ce, cs, c.is_dir, c.mtime)
        if len(out) // SECTOR != (len(out) + len(rec) - 1) // SECTOR:   # a record never crosses a sector
            out += b"\x00" * (SECTOR - len(out) % SECTOR)
        out += rec
    return bytes(out)


def _dirs(top):
    out, q = [], [(top, top)]
    while q:
        n, p = q.pop(0)
        out.append((n, p))
        q += [(c, n) for c in n.children if c.is_dir]
    return out


def _path_table(dirs, joliet, big):
    idx = {id(n): k + 1 for k, (n, _p) in enumerate(dirs)}
    out = bytearray()
    for n, p in dirs:
        name = b"\x00" if n is p else (n.name.encode("utf-16-be")[:206] if joliet else _d_name(n.name, True))
        ext = n.jextent if joliet else n.extent
        parent = idx[id(p)]
        out += bytes([len(name), 0]) + (struct.pack(">IH", ext, parent) if big else struct.pack("<IH", ext, parent))
        out += name + (b"\x00" if len(name) % 2 else b"")
    return bytes(out)


def _pvd(kind, label, vol_sectors, pt_size, pt_l, pt_m, root, joliet, t):
    d = bytearray(SECTOR)
    d[0] = kind
    d[1:6] = b"CD001"
    d[6] = 1
    if joliet:
        lab = label.encode("utf-16-be")[:32].ljust(32, b"\x00")
        d[88:91] = b"%/E"                                    # UCS-2 level 3
    else:
        lab = label.upper().encode()[:32].ljust(32, b" ")
    d[8:40] = (b"APSI".ljust(32, b" ") if not joliet else "APSI".encode("utf-16-be").ljust(32, b"\x00"))
    d[40:72] = lab
    d[80:88] = _both32(vol_sectors)
    d[120:124] = _both16(1)
    d[124:128] = _both16(1)
    d[128:132] = _both16(SECTOR)
    d[132:140] = _both32(pt_size)
    d[140:144] = struct.pack("<I", pt_l)
    d[148:152] = struct.pack(">I", pt_m)
    d[156:190] = _record(b"\x00", root.jextent if joliet else root.extent, root.jsize if joliet else root.size, True, t)
    for off in (318, 446, 574):                              # publisher, preparer, application: blank
        d[off:off + 128] = b" " * 128 if not joliet else b"\x00 " * 64
    d[574:574 + 13] = b"APSI ISO 1.0 ".ljust(13)[:13] if not joliet else d[574:587]
    d[813:830] = _date17(t)
    d[830:847] = _date17(t)
    d[847:864] = b"0" * 16 + b"\x00"
    d[864:881] = b"0" * 16 + b"\x00"
    d[881] = 1
    return bytes(d)


def write_iso(folder, out, label="APSI", boot=None):
    t = time.time()
    top = _tree(folder)
    dirs = _dirs(top)
    # layout: 16 system sectors, PVD, (boot record), (Joliet SVD), terminator, then path tables, dirs, boot catalog, files
    sec = 16
    pvd_at = sec
    sec += 1
    boot_rec_at = None
    if boot:
        boot_rec_at = sec
        sec += 1
    svd_at = sec
    sec += 1
    term_at = sec
    sec += 1
    # directory sizes (ISO and Joliet): whole sectors
    for n, _p in dirs:
        n.size = 0
    for joliet in (False, True):
        for n, p in dirs:
            b = _dir_bytes(n, p, joliet, t)
            sz = (len(b) + SECTOR - 1) // SECTOR * SECTOR
            if joliet:
                n.jsize = sz
            else:
                n.size = sz
    pt_size = len(_path_table(dirs, False, False))
    jpt_size = len(_path_table(dirs, True, False))
    pts = (pt_size + SECTOR - 1) // SECTOR
    jpts = (jpt_size + SECTOR - 1) // SECTOR
    pt_l, pt_m = sec, sec + pts
    sec += 2 * pts
    jpt_l, jpt_m = sec, sec + jpts
    sec += 2 * jpts
    for n, _p in dirs:
        n.extent = sec
        sec += n.size // SECTOR
    for n, _p in dirs:
        n.jextent = sec
        sec += n.jsize // SECTOR
    cat_at = boot_at = None
    boot_data = b""
    if boot:
        boot_data = open(boot, "rb").read()
        cat_at = sec
        sec += 1
        boot_at = sec
        sec += (len(boot_data) + SECTOR - 1) // SECTOR
    files = [c for n, _p in dirs for c in n.children if not c.is_dir]
    for f in files:
        f.extent = sec
        sec += max(1, (f.size + SECTOR - 1) // SECTOR)
    total = sec
    with open(out, "wb") as fh:
        fh.write(b"\x00" * SECTOR * 16)
        fh.write(_pvd(1, label, total, pt_size, pt_l, pt_m, top, False, t))
        if boot:
            br = bytearray(SECTOR)
            br[0] = 0
            br[1:6] = b"CD001"
            br[6] = 1
            br[7:39] = b"EL TORITO SPECIFICATION".ljust(32, b"\x00")
            br[71:75] = struct.pack("<I", cat_at)
            fh.write(bytes(br))
        fh.write(_pvd(2, label, total, jpt_size, jpt_l, jpt_m, top, True, t))
        term = bytearray(SECTOR)
        term[0] = 255
        term[1:6] = b"CD001"
        term[6] = 1
        fh.write(bytes(term))

        def pad(b):
            return b + b"\x00" * ((-len(b)) % SECTOR)
        for joliet, size in ((False, pts), (True, jpts)):
            fh.write(pad(_path_table(dirs, joliet, False)))
            fh.write(pad(_path_table(dirs, joliet, True)))
        for joliet in (False, True):
            for n, p in dirs:
                b = _dir_bytes(n, p, joliet, t)
                fh.write(b + b"\x00" * ((n.jsize if joliet else n.size) - len(b)))
        if boot:
            cat = bytearray(SECTOR)
            ent = bytearray(32)                               # validation entry
            ent[0], ent[1] = 1, 0
            ent[4:28] = b"APSI".ljust(24, b"\x00")
            ent[30], ent[31] = 0x55, 0xAA
            s = sum(struct.unpack("<16H", bytes(ent))) & 0xFFFF
            ent[28:30] = struct.pack("<H", (-s) & 0xFFFF)
            cat[0:32] = ent
            de = bytearray(32)                                # the default entry: bootable, no emulation
            de[0] = 0x88
            de[1] = 0
            de[6:8] = struct.pack("<H", max(1, (len(boot_data) + 511) // 512) if len(boot_data) <= 0xFFFF * 512 else 4)
            de[8:12] = struct.pack("<I", boot_at)
            cat[32:64] = de
            fh.write(bytes(cat))
            fh.write(pad(boot_data))
        for f in files:
            with open(f.path, "rb") as src:
                data = src.read()
            fh.write(data + b"\x00" * ((-len(data)) % SECTOR if data else SECTOR))
    return out, total * SECTOR


def read_iso(path, joliet=True):
    """{path: bytes} of an ISO's Joliet tree (or the ISO 9660 one): used by the tests and `apsi iso --list`"""
    with open(path, "rb") as fh:
        img = fh.read()
    root, use_j = None, False
    for k in range(16, 32):
        d = img[k * SECTOR:(k + 1) * SECTOR]
        if d[1:6] != b"CD001":
            break
        if d[0] == 2 and d[88:91] == b"%/E" and joliet:
            root, use_j = d[156:190], True
        elif d[0] == 1 and (root is None or not joliet):
            root, use_j = d[156:190], False
        if d[0] == 255:
            break
    files = {}

    def walk(ext, size, prefix):
        data = img[ext * SECTOR:ext * SECTOR + size]
        i = 0
        while i < len(data):
            ln = data[i]
            if ln == 0:
                i = (i // SECTOR + 1) * SECTOR
                continue
            r = data[i:i + ln]
            e, sz, flags, nl = struct.unpack("<I", r[2:6])[0], struct.unpack("<I", r[10:14])[0], r[25], r[32]
            nm = r[33:33 + nl]
            i += ln
            if nm in (b"\x00", b"\x01"):
                continue
            name = nm.decode("utf-16-be") if use_j else nm.decode()
            name = name.split(";")[0]
            if flags & 2:
                walk(e, sz, prefix + name + "/")
            else:
                files[prefix + name] = img[e * SECTOR:e * SECTOR + sz]
    walk(struct.unpack("<I", root[2:6])[0], struct.unpack("<I", root[10:14])[0], "")
    return files


def cmd_iso(args):
    if args.list:
        for k, v in sorted(read_iso(args.folder).items()):
            print(f"{len(v):>10}  {k}")
        return 0
    out, size = write_iso(args.folder, args.output, args.label, args.boot)
    print(f"{out}  ({size / 1e6:.1f} MB{', bootable (El Torito, no emulation)' if args.boot else ''})")
    print("  to a USB stick: Rufus or balenaEtcher (Windows, macOS), or on Linux / macOS, after checking the device "
          f"name twice: sudo dd if={out} of=/dev/sdX bs=4M status=progress")
    return 0


def register(sub):
    p = sub.add_parser("iso", help="an ISO 9660 image of a folder (Joliet names, optional El Torito boot image)")
    p.add_argument("folder", help="the folder to put on the disc (with --list: an .iso to list)")
    p.add_argument("-o", "--output", default="disk.iso")
    p.add_argument("--label", default="APSI")
    p.add_argument("--boot", help="a boot image (no-emulation El Torito, loaded at 0x7C00)")
    p.add_argument("--list", action="store_true", help="list the files of an ISO image")
    p.set_defaults(fn=cmd_iso)
    return p
