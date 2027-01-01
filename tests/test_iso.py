"""apsi iso: an ISO 9660 image with Joliet names and an El Torito boot entry, read back through both trees."""
import os
import shutil
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from apsi.isowriter import read_iso, SECTOR  # noqa: E402


def test_iso_roundtrip(tmp_path):
    src = tmp_path / "src"
    (src / "docs" / "deep").mkdir(parents=True)
    (src / "readme.txt").write_text("hello\n")
    big = os.urandom(70000)
    (src / "docs" / "deep" / "A long file name.bin").write_bytes(big)
    (src / "empty.dat").write_bytes(b"")
    for i in range(120):                                   # a directory of more than one sector
        (src / "docs" / f"note_{i:03d}.txt").write_text(f"n{i}")
    boot = tmp_path / "boot.img"
    boot.write_bytes(b"\xeb\xfe" + b"\x00" * 2046)
    out = tmp_path / "os.iso"
    r = subprocess.run([sys.executable, "-m", "apsi", "iso", str(src), "-o", str(out), "--boot", str(boot), "--label",
                        "MYOS"], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stderr
    j = read_iso(str(out))
    assert j["docs/deep/A long file name.bin"] == big and j["readme.txt"] == b"hello\n" and j["empty.dat"] == b""
    assert len([k for k in j if k.startswith("docs/note_")]) == 120 and j["docs/note_077.txt"] == b"n77"
    plain = read_iso(str(out), joliet=False)                # the ISO 9660 names: upper case, short
    assert plain["README.TXT"] == b"hello\n" and len(plain) == len(j)
    img = out.read_bytes()
    assert img[16 * SECTOR + 1:16 * SECTOR + 6] == b"CD001" and img[16 * SECTOR + 40:16 * SECTOR + 44] == b"MYOS"
    br = img[17 * SECTOR:18 * SECTOR]                       # the boot record points at a valid catalog
    assert br[7:30] == b"EL TORITO SPECIFICATION"
    cat = img[struct.unpack("<I", br[71:75])[0] * SECTOR:][:64]
    assert cat[30:32] == b"\x55\xaa" and sum(struct.unpack("<16H", cat[:32])) & 0xFFFF == 0 and cat[32] == 0x88
    boot_at = struct.unpack("<I", cat[40:44])[0]
    assert img[boot_at * SECTOR:boot_at * SECTOR + 2] == b"\xeb\xfe"
    if shutil.which("file"):
        assert "ISO 9660" in subprocess.run(["file", str(out)], capture_output=True, text=True).stdout
