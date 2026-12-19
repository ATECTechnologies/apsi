"""BF16 training refined to float64 accuracy (pinn.fit precision=, net.refine, pinn.stages) and BFGS in sci."""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(src):
    p = os.path.join(HERE, "_tmp_pinn_precision.apsi")
    with open(p, "w") as f:
        f.write(src)
    try:
        return subprocess.run([sys.executable, "-m", "apsi", "run", p], cwd=ROOT, capture_output=True, text=True,
                              timeout=600)
    finally:
        os.remove(p)


def test_bfgs_and_lbfgs_rosenbrock():
    r = run("""use sci
fn rosen(p):
    let x = p.x
    return sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
for m in ["lbfgs", "bfgs"]:
    let r = sci.minimize(rosen, record(x=zeros(20)), method=m, steps=2000, tol=1e-12)
    print(m, r.converged, float(max(abs(r.x.x - 1.0))) < 1e-9)
""")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["lbfgs", "true", "true", "bfgs", "true", "true"]


def test_bf16_stages_reach_1e_9():
    r = subprocess.run([sys.executable, "-m", "apsi", "run", os.path.join(ROOT, "examples", "pinn_precision.apsi")],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr
    m = re.search(r"largest error against sin\(pi x\): ([0-9.e+-]+)", r.stdout)
    assert m and float(m.group(1)) < 1e-9, r.stdout
