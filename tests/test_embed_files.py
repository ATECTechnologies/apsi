"""apsi build: the files a program names beside it are built into the executable (one file to hand over), as an
object of their own (no C text: a 2 MB file costs no compile time), and the files the program writes are not."""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = """let t = read_text("data.txt")
let b = read_bytes("big.bin")
print(t.strip(), len(b), b[0], b[len(b) - 1])
write_text("out.txt", "made")
save_json("state.json", {"a": 1})
print(read_text("out.txt"))
"""


def test_built_in_files_and_not_the_written_ones(tmp_path):
    (tmp_path / "data.txt").write_text("hello\n")
    (tmp_path / "big.bin").write_bytes(bytes([7]) + os.urandom(2 * 1024 * 1024 - 2) + bytes([9]))
    (tmp_path / "out.txt").write_text("old")                  # the program writes it: not built in
    (tmp_path / "state.json").write_text("{}")
    (tmp_path / "p.apsi").write_text(PROG)
    env = dict(os.environ, PYTHONPATH=ROOT)
    t0 = time.time()
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", "--allow-write",
                        str(tmp_path / "p.apsi"), "-o", str(tmp_path / "out")], cwd=ROOT, capture_output=True, text=True,
                       timeout=900, env=env)
    took = time.time() - t0
    assert b.returncode == 0, b.stderr[-2000:]
    assert "files built in: 2 (" in b.stdout + b.stderr, b.stdout + b.stderr
    away = tmp_path / "away"
    away.mkdir()
    exe = tmp_path / "out" / "p"
    r = subprocess.run([str(exe)], cwd=away, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["hello 2097152 7 9", "made"]
    assert (away / "out.txt").read_text() == "made"
    assert took < 300, took
