"""precision.qmatmul: products with quantised weights (INT8 / INT4 / FP8 / FP6 / FP4, per tensor, per column, per
row) equal x @ dequantize(w) for every shape (one row, a few, many; sizes not multiples of 4 or 16), in apsi run
and a native build, where the weights stay one byte a number and are widened inside the vector registers."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = """use precision
seed(3)
var worst = 0.0
var n = 0
for fmt in ["int8", "int4", "fp8", "fp8_e5m2", "fp6", "fp4"]:
    for shp in [[1, 7, 5], [1, 64, 1024], [1, 4096, 33], [3, 37, 2050], [5, 4, 3], [16, 33, 17], [20, 129, 70], [1, 1, 1]]:
        for axis in [none, 1, 0]:
            let x = randn(shp[0], shp[1])
            let w = randn(shp[1], shp[2])
            let q = precision.quantize(w, fmt, axis=axis)
            let ref = tensor(x, f32) @ tensor(precision.dequantize(q), f32)
            let got = precision.qmatmul(x, q)
            let scale = max(1.0, float(max(abs(ref))))
            worst = max(worst, float(max(abs(got - ref))) / scale)
            n += 1
let one = precision.qmatmul(randn(8), precision.quantize(randn(8, 3), "int8"))
print(n, worst < 2e-5, shape(one))
let q = precision.quantize(tensor([[1.0, -2.0], [0.5, 4.0]]), "int8")
print(q.codes, precision.nbytes(q))
"""


def _env():
    return dict(os.environ, PYTHONPATH=ROOT)


def test_qmatmul_matches_dequantize(tmp_path):
    p = tmp_path / "q.apsi"
    p.write_text(PROG)
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(p)], cwd=tmp_path, capture_output=True,
                       text=True, timeout=600, env=_env())
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "144 true (3,)", r.stdout
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", str(p), "-o", str(tmp_path / "o")],
                       cwd=tmp_path, capture_output=True, text=True, timeout=900, env=_env())
    assert b.returncode == 0, b.stderr[-2000:]
    n = subprocess.run([str(tmp_path / "o" / "q")], capture_output=True, text=True, timeout=600)
    assert n.returncode == 0, n.stderr
    assert n.stdout == r.stdout, (n.stdout, r.stdout)          # (the codes, one byte each, the same in both)
