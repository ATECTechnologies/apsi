"""A program's own module (use NAME): its functions and constants reach machine code from the program's
functions, so mod.fn(i) in a loop costs what a local call costs; an Int past 64 bits still gives the exact answer."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD = "fn sq(x) = x * x\nfn add3(a, b, c) = a + b + c\nlet K = 3\n"
MAIN = """use mathx
fn sq(x) = x * x
fn local_loop(n):
    var s = 0
    for i in range(n):
        s += sq(i) % 7
    return s
fn cross_loop(n):
    var s = 0
    for i in range(n):
        s += mathx.sq(i) % 7 + mathx.K + mathx.add3(i, 1, 2) - i - 6
    return s
fn big(n):
    var s = 0
    for i in range(n):
        s += mathx.sq(i * 100000000)
    return s
var best = [1e9, 1e9]
for r in range(3):
    let t0 = clock()
    let a = local_loop(2000000)
    let t1 = clock()
    let b = cross_loop(2000000)
    let t2 = clock()
    best = [min(best[0], (t1 - t0) / 1[ms]), min(best[1], (t2 - t1) / 1[ms])]
print(local_loop(1000), cross_loop(1000), big(200))
print(best[1] < best[0] * 5 + 30)
"""


def test_module_functions_in_machine_code(tmp_path):
    (tmp_path / "mathx.apsi").write_text(MOD)
    (tmp_path / "main.apsi").write_text(MAIN)
    env = dict(os.environ, PYTHONPATH=ROOT)
    r = subprocess.run([sys.executable, "-m", "apsi", "run", str(tmp_path / "main.apsi")], capture_output=True,
                       text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr
    first, fast = r.stdout.splitlines()
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(tmp_path / "main.apsi")],
                          capture_output=True, text=True, timeout=900, env=env).stdout.splitlines()[0]
    assert first == want == "2001 2001 26467000000000000000000"
    assert fast == "true", "a call to the module's function should cost about what a local call costs"
