"""Windows programs built here (ANX, PE) run under Wine: Apsi's own C library for Windows (apsi/aot/rt/libc/win_crt.c)
in place of ucrtbase.dll. Each program of tests/native_aot that has an .expected file must print it exactly (Windows'
"\\r\\n" read as "\\n"), tests/native_win/crt_check.apsi must print what the Linux build prints, and no program may
import a C runtime DLL. Wine is not Windows: this checks the library against Wine's kernel32, not Microsoft's.
Skipped without a working wine64 (APSI_WINE: the wine64 to use)."""
import glob
import os
import shutil
import struct
import subprocess

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


def _wine():
    for w in (os.environ.get("APSI_WINE"), "/usr/lib/wine/wine64", shutil.which("wine64"), shutil.which("wine")):
        if w and os.path.isfile(w):
            return w
    return None


WINE = _wine()


def wine_run(exe, cwd, args=(), timeout=300):
    """the program under Wine with a clean environment (Wine itself fails with some variables set, as TMPDIR)"""
    prefix = os.environ.get("APSI_WINEPREFIX") or os.path.join(os.path.expanduser("~"), ".wine-apsi")
    env = {"HOME": os.path.expanduser("~"), "PATH": "/usr/bin:/bin", "WINEDEBUG": "-all", "WINEPREFIX": prefix,
           "LANG": "C.UTF-8"}                                  # (Wine reads the arguments as UTF-8)
    return subprocess.run([WINE, exe, *args], cwd=cwd, env=env, capture_output=True, timeout=timeout)


@pytest.fixture(scope="module")
def wine_ok(tmp_path_factory):
    if WINE is None:
        pytest.skip("no wine64")
    r = subprocess.run([WINE, "cmd", "/c", "echo", "ok"], capture_output=True, timeout=300,
                       env={"HOME": os.path.expanduser("~"), "PATH": "/usr/bin:/bin", "WINEDEBUG": "-all",
                            "WINEPREFIX": os.environ.get("APSI_WINEPREFIX") or os.path.join(os.path.expanduser("~"), ".wine-apsi")})
    if b"ok" not in r.stdout:
        pytest.skip("wine64 does not run here")
    return True


def imports(path):
    """{DLL: [function]} from a PE file's import directory"""
    b = open(path, "rb").read()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    nsec, optsz = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    opt = pe + 24
    imp = struct.unpack_from("<I", b, opt + 120)[0]
    secs = [struct.unpack_from("<IIII", b, opt + optsz + 40 * k + 8) for k in range(nsec)]

    def off(rva):
        for vsz, va, rsz, rp in secs:
            if va <= rva < va + max(vsz, rsz):
                return rva - va + rp
        raise ValueError(rva)
    out, d = {}, off(imp)
    while True:
        ilt, _, _, name, iat = struct.unpack_from("<IIIII", b, d)
        if not name:
            return out
        dll = b[off(name):b.index(b"\0", off(name))].decode().lower()
        t, names = off(ilt or iat), []
        while struct.unpack_from("<Q", b, t)[0]:
            h = off(struct.unpack_from("<Q", b, t)[0] & 0x7FFFFFFF) + 2
            names.append(b[h:b.index(b"\0", h)].decode())
            t += 8
        out[dll] = names
        d += 20


PROGS = sorted(p[:-9] + ".apsi" for p in glob.glob(os.path.join(HERE, "native_aot", "*.expected")))


@pytest.mark.parametrize("prog", PROGS, ids=[os.path.basename(p) for p in PROGS])
def test_windows_program_under_wine(prog, tmp_path, wine_ok):
    from apsi.aot.build import build
    exe = build(prog, str(tmp_path / "w"), target="x86_64-windows-gnu")
    dlls = imports(exe)
    assert not [d for d in dlls if "crt" in d or d.startswith("api-ms-win-crt")], dlls
    r = wine_run(exe, str(tmp_path))
    with open(os.path.splitext(prog)[0] + ".expected", encoding="utf-8") as fh:
        want = fh.read()
    assert r.stdout.decode("utf-8", "replace").replace("\r\n", "\n") == want, r.stderr.decode("utf-8", "replace")[-2000:]


def test_c_library_matches_linux(tmp_path, wine_ok):
    from apsi.aot.build import build
    prog = os.path.join(HERE, "native_win", "crt_check.apsi")
    lin = build(prog, str(tmp_path / "lin"))
    win = build(prog, str(tmp_path / "win"), target="x86_64-windows-gnu")
    os.makedirs(tmp_path / "a")
    os.makedirs(tmp_path / "b")
    want = subprocess.run([lin], cwd=str(tmp_path / "a"), capture_output=True, timeout=120)
    got = wine_run(win, str(tmp_path / "b"))
    assert want.returncode == 0 and got.returncode == 0, got.stderr
    assert got.stdout.replace(b"\r\n", b"\n") == want.stdout
    # the command line as Windows programs split it (quotes, backslashes), in UTF-8
    (tmp_path / "args.apsi").write_text('print(args())\n')
    words = ["a b", 'c"d', "e\\", "日本", ""]
    exe = build(str(tmp_path / "args.apsi"), str(tmp_path / "args"), target="x86_64-windows-gnu")
    lexe = build(str(tmp_path / "args.apsi"), str(tmp_path / "argsl"))
    r = wine_run(exe, str(tmp_path), words)
    want = subprocess.run([lexe, *words], capture_output=True, timeout=60).stdout
    assert r.stdout.replace(b"\r\n", b"\n") == want, r.stdout
