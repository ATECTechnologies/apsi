"""`apsi bundle PROGRAM`: a native program as a file people install, made by Apsi itself (no packaging tools).

  apsi bundle app.apsi --format deb          # app_1.0.0_amd64.deb: dpkg -i / apt install ./app_1.0.0_amd64.deb
  apsi bundle app.apsi --format tar          # app-1.0.0-linux-x86_64.tar.gz: the program, files it ships, README
  apsi bundle app.apsi --format zip --target x86_64-pc-windows-gnu    # a Windows .zip with app.exe
  apsi bundle app.apsi --format app --target x86_64-apple-darwin      # App.app for macOS, zipped
  apsi bundle app.apsi --format sh           # app-1.0.0.sh: one script carrying the program (sh app-1.0.0.sh ARGS)
  apsi bundle app.apsi --format setup --target x86_64-pc-windows-gnu   # app-1.0.0-setup.exe: an installer program
  apsi bundle app.apsi --format dmg --target x86_64-apple-darwin       # app-1.0.0.dmg: App.app in a disc image

The program is built with `apsi build --native` (one file, no Python inside), so an installer holds the program
and nothing else: a console program is a few megabytes. --name, --version, --description, --maintainer go into
the package's details; --add PATH adds files (installed next to the program). MSI, DMG, APK and iOS packages need
the platforms' own signing tools and are not made here."""
import gzip
import io
import os
import re
import stat
import tarfile
import time
import zipfile


def _ar(members):
    """a Unix ar archive (the outer file of a .deb)"""
    out = io.BytesIO()
    out.write(b"!<arch>\n")
    for name, data in members:
        hdr = f"{name:<16}{int(time.time()) if False else 0:<12}{0:<6}{0:<6}{'100644':<8}{len(data):<10}`\n"
        out.write(hdr.encode())
        out.write(data)
        if len(data) % 2:
            out.write(b"\n")
    return out.getvalue()


def _tar_gz(entries):
    """entries: [(path in the archive, bytes, mode)] -> .tar.gz bytes (directories made as needed)"""
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.GNU_FORMAT) as tf:
            dirs = set()
            for path, data, mode in entries:
                parts = path.strip("./").split("/")[:-1]
                for k in range(1, len(parts) + 1):
                    d = "./" + "/".join(parts[:k])
                    if d not in dirs:
                        dirs.add(d)
                        ti = tarfile.TarInfo(d)
                        ti.type, ti.mode, ti.mtime = tarfile.DIRTYPE, 0o755, 0
                        tf.addfile(ti)
                ti = tarfile.TarInfo(path)
                ti.size, ti.mode, ti.mtime = len(data), mode, 0
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _files(exe, add):
    out = []
    for a in add or []:
        if os.path.isdir(a):
            for root, _dirs, fs in os.walk(a):
                for f in sorted(fs):
                    p = os.path.join(root, f)
                    out.append((os.path.relpath(p, os.path.dirname(os.path.abspath(a))), open(p, "rb").read()))
        else:
            out.append((os.path.basename(a), open(a, "rb").read()))
    return out


def make_deb(exe, out_dir, name, version, description, maintainer, add=(), arch="amd64"):
    pkg = re.sub(r"[^a-z0-9.+-]", "-", name.lower())
    data = open(exe, "rb").read()
    entries = [(f"./usr/lib/{pkg}/{pkg}", data, 0o755)]
    for rel, b in _files(exe, add):
        entries.append((f"./usr/lib/{pkg}/{rel}", b, 0o644))
    launcher = f"#!/bin/sh\nexec /usr/lib/{pkg}/{pkg} \"$@\"\n".encode()
    entries.append((f"./usr/bin/{pkg}", launcher, 0o755))
    size_kb = (sum(len(e[1]) for e in entries) + 1023) // 1024
    control = (f"Package: {pkg}\nVersion: {version}\nArchitecture: {arch}\nMaintainer: {maintainer}\n"
               f"Installed-Size: {size_kb}\nSection: misc\nPriority: optional\n"
               f"Description: {description}\n Built with Apsi (apsi bundle).\n").encode()
    deb = _ar([("debian-binary", b"2.0\n"), ("control.tar.gz", _tar_gz([("./control", control, 0o644)])),
               ("data.tar.gz", _tar_gz(entries))])
    path = os.path.join(out_dir, f"{pkg}_{version}_{arch}.deb")
    with open(path, "wb") as fh:
        fh.write(deb)
    return path


def make_tar(exe, out_dir, name, version, add=(), platform="linux-x86_64"):
    base = f"{name}-{version}"
    entries = [(f"{base}/{os.path.basename(exe)}", open(exe, "rb").read(), 0o755)]
    for rel, b in _files(exe, add):
        entries.append((f"{base}/{rel}", b, 0o644))
    entries.append((f"{base}/README.txt", f"{name} {version}\n\nRun ./{os.path.basename(exe)}\n".encode(), 0o644))
    path = os.path.join(out_dir, f"{base}-{platform}.tar.gz")
    with open(path, "wb") as fh:
        fh.write(_tar_gz(entries))
    return path


def make_zip(exe, out_dir, name, version, add=(), platform="windows-x86_64", app=False, ident=None):
    path = os.path.join(out_dir, f"{name}-{version}-{platform}.zip")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        def put(arc, data, mode):
            zi = zipfile.ZipInfo(arc, (1980, 1, 1, 0, 0, 0))
            zi.external_attr = (stat.S_IFREG | mode) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
        if app:                                    # a macOS application bundle
            title = name[:1].upper() + name[1:]
            root = f"{title}.app/Contents"
            plist = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
                     "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict>"
                     f"<key>CFBundleName</key><string>{title}</string>"
                     f"<key>CFBundleIdentifier</key><string>{ident or 'org.apsi.' + name}</string>"
                     f"<key>CFBundleVersion</key><string>{version}</string>"
                     f"<key>CFBundleShortVersionString</key><string>{version}</string>"
                     f"<key>CFBundleExecutable</key><string>{name}</string>"
                     "<key>CFBundlePackageType</key><string>APPL</string>"
                     "<key>LSMinimumSystemVersion</key><string>14.0</string></dict></plist>\n")
            put(f"{root}/Info.plist", plist, 0o644)
            put(f"{root}/MacOS/{name}", open(exe, "rb").read(), 0o755)
            for rel, b in _files(exe, add):
                put(f"{root}/Resources/{rel}", b, 0o644)
        else:
            put(f"{name}-{version}/{os.path.basename(exe)}", open(exe, "rb").read(), 0o755)
            for rel, b in _files(exe, add):
                put(f"{name}-{version}/{rel}", b, 0o644)
    return path


def make_sh(exe, out_dir, name, version, add=()):
    """one shell script: it unpacks the .tar.gz after it into a folder kept per version and runs the program
    there (`--install DIR` copies the files to DIR instead); as apsi/selfhost/pack.apsi make_sh"""
    base = f"{name}-{version}"
    prog = os.path.basename(exe)
    entries = [(f"{base}/{prog}", open(exe, "rb").read(), 0o755)]
    for rel, b in _files(exe, add):
        entries.append((f"{base}/{rel}", b, 0o644))
    payload = _tar_gz(entries)
    head, skip = "", 0
    for _ in range(4):
        head = ("#!/bin/sh\n# " + base + ": a program built with Apsi, packed as one script (apsi bundle --format sh)\n"
                "set -e\n" "SKIP=" + str(skip) + "\n"
                "if [ \"$1\" = \"--install\" ]; then\n"
                "  dest=\"${2:-.}\"; mkdir -p \"$dest\"\n"
                "  tail -c +$SKIP \"$0\" | tar -xzf - -C \"$dest\"\n"
                "  echo \"installed: $dest/" + base + "/" + prog + "\"; exit 0\n"
                "fi\n"
                "dir=\"${XDG_CACHE_HOME:-$HOME/.cache}/apsi-sh/" + base + "\"\n"
                "if [ ! -x \"$dir/" + base + "/" + prog + "\" ]; then\n"
                "  mkdir -p \"$dir\"\n"
                "  tail -c +$SKIP \"$0\" | tar -xzf - -C \"$dir\"\n"
                "fi\n"
                "exec \"$dir/" + base + "/" + prog + "\" \"$@\"\n"
                "exit 0\n")
        want = len(head.encode()) + 1
        if want == skip:
            break
        skip = want
    path = os.path.join(out_dir, f"{base}.sh")
    with open(path, "wb") as fh:
        fh.write(head.encode() + payload)
    os.chmod(path, 0o755)
    return path


def _setup_source(name, version, prog):
    """the installer program's Apsi source: the one apsi/selfhost/pack.apsi holds (SETUP_SOURCE)"""
    import ast
    text = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selfhost", "pack.apsi"), encoding="utf-8").read()
    a = text.index('let SETUP_SOURCE = """') + len('let SETUP_SOURCE = ')
    b = text.index('"""', a + 3) + 3
    src = ast.literal_eval(text[a:b])                   # (the same escapes in Apsi and Python)
    return src.replace("@NAME@", name).replace("@VERSION@", version).replace("@PROG@", prog)


def make_setup(exe, stub, out_dir, name, version, add=(), windows=False):
    """the installer stub with a zip of the program and its files after it, then b"APSIPAK1" and the zip's offset"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        def put(arc, data, mode):
            zi = zipfile.ZipInfo(arc, (1980, 1, 1, 0, 0, 0))
            zi.external_attr = (stat.S_IFREG | mode) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(zi, data)
        put(os.path.basename(exe), open(exe, "rb").read(), 0o755)
        for rel, b in _files(exe, add):
            put(rel.replace("\\", "/"), b, 0o644)
    head = open(stub, "rb").read()
    path = os.path.join(out_dir, f"{name}-{version}-setup" + (".exe" if windows else ""))
    with open(path, "wb") as fh:
        fh.write(head + buf.getvalue() + b"APSIPAK1" + len(head).to_bytes(8, "little"))
    if not windows:
        os.chmod(path, 0o755)
    return path


def make_dmg(exe, out_dir, name, version, add=(), ident=None):
    """Name.app in a read-only disc image (UDTO: ISO 9660 with Joliet names), as pack.apsi's make_dmg"""
    import shutil
    import tempfile
    from .isowriter import write_iso
    title = name[:1].upper() + name[1:]
    work = tempfile.mkdtemp(prefix="apsi-dmg-")
    try:
        root = os.path.join(work, f"{title}.app", "Contents")
        os.makedirs(os.path.join(root, "MacOS"))
        plist = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" "
                 "\"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\"><dict>"
                 f"<key>CFBundleName</key><string>{title}</string>"
                 f"<key>CFBundleIdentifier</key><string>{ident or 'org.apsi.' + name}</string>"
                 f"<key>CFBundleVersion</key><string>{version}</string>"
                 f"<key>CFBundleShortVersionString</key><string>{version}</string>"
                 f"<key>CFBundleExecutable</key><string>{name}</string>"
                 "<key>CFBundlePackageType</key><string>APPL</string>"
                 "<key>LSMinimumSystemVersion</key><string>14.0</string></dict></plist>\n")
        with open(os.path.join(root, "Info.plist"), "w") as fh:
            fh.write(plist)
        prog = os.path.join(root, "MacOS", name)
        shutil.copy(exe, prog)
        os.chmod(prog, 0o755)
        for rel, b in _files(exe, add):
            p = os.path.join(root, "Resources", rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as fh:
                fh.write(b)
        path = os.path.join(out_dir, f"{name}-{version}.dmg")
        write_iso(work, path, title[:32])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return path


def cmd_bundle(args):
    import shutil
    import tempfile
    from .aot.build import build
    name = args.name or os.path.splitext(os.path.basename(args.file))[0]
    out_dir = os.path.abspath(args.output or "dist")
    os.makedirs(out_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="apsi-bundle-")
    try:
        exe = build(args.file, os.path.join(work, name), target=args.target) if args.target else \
            build(args.file, os.path.join(work, name))
        fmt = args.format
        if fmt == "deb":
            path = make_deb(exe, out_dir, name, args.version, args.description or name,
                            args.maintainer or "unknown <unknown@example.com>", args.add)
        elif fmt == "tar":
            path = make_tar(exe, out_dir, name, args.version, args.add)
        elif fmt == "sh":
            path = make_sh(exe, out_dir, name, args.version, args.add)
        elif fmt == "setup":
            win = exe.lower().endswith(".exe")
            src = os.path.join(work, "setup.apsi")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(_setup_source(name, args.version, os.path.basename(exe)))
            stub = build(src, os.path.join(work, "setup"), target=args.target, perms=15) if args.target else \
                build(src, os.path.join(work, "setup"), perms=15)       # (files and the environment: HOME, LOCALAPPDATA)
            path = make_setup(exe, stub, out_dir, name, args.version, args.add, win)
        elif fmt == "dmg":
            path = make_dmg(exe, out_dir, name, args.version, args.add)
        elif fmt == "zip":
            path = make_zip(exe, out_dir, name, args.version, args.add,
                            platform="windows-x86_64" if exe.lower().endswith(".exe") else "x86_64")
        else:
            path = make_zip(exe, out_dir, name, args.version, args.add, platform="macos", app=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print(f"{path}  ({os.path.getsize(path) / 1e6:.1f} MB)")
    return 0


def register(sub):
    p = sub.add_parser("bundle", help="a native program as a .deb, .tar.gz, Windows .zip, macOS .app or one .sh script")
    p.add_argument("file")
    p.add_argument("--format", choices=["deb", "tar", "zip", "app", "sh", "setup", "dmg"], default="tar")
    p.add_argument("--target", help="a target triple (x86_64-pc-windows-gnu, x86_64-apple-darwin, ...)")
    p.add_argument("--name")
    p.add_argument("--version", default="1.0.0")
    p.add_argument("--description")
    p.add_argument("--maintainer")
    p.add_argument("--add", action="append", help="a file or folder to ship next to the program")
    p.add_argument("-o", "--output", help="the folder for the package (default dist)")
    p.set_defaults(fn=cmd_bundle)
    return p
