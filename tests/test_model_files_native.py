"""Model files in native builds: a big checkpoint is mapped (its tensors are views, copy-on-write: a change stays in
memory, never in the file), quantised tensors keep one-byte codes through save and load, files cross between
apsi run and native both ways, and damaged or cut files are refused cleanly."""
import hashlib
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE = """use models
use precision
seed(1)
let p = record(W=randn(512, 1024), b=zeros(1024), Q=quantize(randn(1024, 256), int8), F=quantize(randn(64, 64), fp8))
save_model(args()[0], p)
print(round(float(sum(p.W)), 6), round(float(sum(dequantize(p.Q))), 4), round(float(sum(dequantize(p.F))), 4))
"""
LOAD = """use models
use precision
let p = load_model(args()[0])
print(round(float(sum(p.W)), 6), round(float(sum(dequantize(p.Q))), 4), round(float(sum(dequantize(p.F))), 4))
print(p.Q.codes.dtype, p.Q.codes.shape, p.W.shape)
var w = p.W
w[0, 0] = 12345.0
print(float(w[0, 0]))
let again = load_model(args()[0])
print(float(again.W[0, 0]) != 12345.0)
"""


def _env():
    return dict(os.environ, PYTHONPATH=ROOT)


@pytest.fixture(scope="module")
def bins(tmp_path_factory):
    d = tmp_path_factory.mktemp("mf")
    out = {}
    for name, src in (("save", SAVE), ("load", LOAD)):
        (d / f"{name}.apsi").write_text(src)
        b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", "--allow-write",
                            str(d / f"{name}.apsi"), "-o", str(d / name)], cwd=ROOT, capture_output=True, text=True,
                           timeout=900, env=_env())
        assert b.returncode == 0, b.stderr[-2000:]
        out[name] = str(d / name / name)
        out[name + "_src"] = str(d / f"{name}.apsi")
    return out


def _run(bins, which, engine, *args):
    cmd = [bins[which], *args] if engine == "native" else \
        [sys.executable, "-m", "apsi", "run", "--python", "--allow-read", "--allow-write", bins[which + "_src"], *args]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300, env=_env())


@pytest.mark.parametrize("saver,loader", [("native", "native"), ("run", "native"), ("native", "run")])
def test_round_trip_mapped_and_copy_on_write(bins, tmp_path, saver, loader):
    f = str(tmp_path / "m.apsim")
    s = _run(bins, "save", saver, f)
    assert s.returncode == 0, s.stderr
    assert os.path.getsize(f) > (1 << 20)                     # (big enough to be mapped)
    before = hashlib.sha256(open(f, "rb").read()).hexdigest()
    r = _run(bins, "load", loader, f)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == s.stdout.strip(), (lines, s.stdout)
    assert lines[1] == "uint8 (1024, 256) (512, 1024)"
    assert lines[2] == "12345.0" and lines[3] == "true"
    assert hashlib.sha256(open(f, "rb").read()).hexdigest() == before          # the file is untouched


def test_damaged_and_cut_checkpoints_are_refused(bins, tmp_path):
    f = tmp_path / "m.apsim"
    assert _run(bins, "save", "native", str(f)).returncode == 0
    data = bytearray(f.read_bytes())
    bad = tmp_path / "bad.apsim"
    data2 = bytearray(data)
    data2[len(data2) // 2] ^= 1
    bad.write_bytes(bytes(data2))
    cut = tmp_path / "cut.apsim"
    cut.write_bytes(bytes(data[:len(data) - 4096]))
    for p in (bad, cut):
        r = _run(bins, "load", "native", str(p))
        assert r.returncode != 0 and ("damaged" in r.stderr or "offsets" in r.stderr or "SHA-256" in r.stderr), r.stderr
