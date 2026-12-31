"""`use log`, `use precision`, `use gpu`: modules named as builtin functions. log.info(...) works and log(x) is
still the logarithm; @precision(f32) still decorates; in apsi run, the compiled engine and a native build."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = """use log
use precision
log.info("hello")
print(log(1.0), round(log(e), 6))
let q = precision.quantize(tensor([[1.0, -2.0], [0.5, 4.0]]), "int8")
print(precision.dequantize(q).shape, round(float(precision.dequantize(q)[1, 1]), 3))
@precision(f32)
fn twice(x) = x * 2.0
print(twice(1.5))
fn inner():
    return log(1.0)
print(inner())
"""
WANT = ["0.0 1.0", "(2, 2) 4.0", "3.0", "0.0"]


def _lines(out):
    return [ln for ln in out.splitlines() if "INFO" not in ln]


def test_both_engines_and_native(tmp_path):
    p = tmp_path / "m.apsi"
    p.write_text(SRC)
    env = dict(os.environ, PYTHONPATH=ROOT)
    for engine in (["--python"], ["--python", "--engine", "interp"]):
        r = subprocess.run([sys.executable, "-m", "apsi", "run", *engine, str(p)], cwd=tmp_path, capture_output=True,
                           text=True, timeout=300, env=env)
        assert r.returncode == 0, r.stderr
        assert _lines(r.stdout) == WANT, r.stdout
        assert "hello" in r.stdout + r.stderr
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", str(p), "-o", str(tmp_path / "out")],
                       cwd=tmp_path, capture_output=True, text=True, timeout=900, env=env)
    assert b.returncode == 0, b.stderr[-2000:]
    r = subprocess.run([str(tmp_path / "out" / "m")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert _lines(r.stdout) == WANT and "hello" in r.stdout + r.stderr, r.stdout + r.stderr
