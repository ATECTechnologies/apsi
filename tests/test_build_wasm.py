"""apsi build --wasm: an Apsi file's number functions as WebAssembly with an ES-module loader, run in Node.js."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_build_lib import SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node")


def test_wasm_in_node(tmp_path):
    (tmp_path / "phys.apsi").write_text(SRC)
    r = subprocess.run([sys.executable, "-m", "apsi", "build", "--wasm", str(tmp_path / "phys.apsi")],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "phys-wasm"
    assert (d / "phys.wasm").read_bytes()[:4] == b"\0asm"
    (d / "t.mjs").write_text("import { load } from './phys.js';\nconst m = await load();\n"
                             "console.log(m.hyp(3, 4), m.fib(50), m.fib(90), m.is_even(4));\n"
                             "try { m.fib(200) } catch (e) { console.log(e.message) }\n")
    out = subprocess.run(["node", str(d / "t.mjs")], capture_output=True, text=True, timeout=60)
    assert out.stdout == "5 12586269025 2880067194370816120n true\nfib(): an Int past 64 bits (code 2)\n", out.stderr


KERNELS = """fn gcd(a: Int, b: Int) -> Int:
    var x = a
    var y = b
    while y != 0:
        let t = x % y
        x = y
        y = t
    return x
fn primes(n: Int) -> Int:
    var c = 0
    for i in range(2, n):
        var p = true
        var d = 2
        while d * d <= i:
            if i % d == 0:
                p = false
                break
            d += 1
        if p:
            c += 1
    return c
fn sieve(n: Int) -> Int:
    var a = [true] * (n + 1)
    var c = 0
    for i in range(2, n + 1):
        if a[i]:
            c += 1
            var j = i * i
            while j <= n:
                a[j] = false
                j += i
    return c
fn fact(n: Int) -> Int:
    if n <= 1:
        return 1
    return n * fact(n - 1)
fn series(n: Int) -> Float:
    var s = 0.0
    for k in range(n):
        s += (-1.0) ** k / (2.0 * k + 1.0)
    return 4.0 * s
fn mix(x: Float) -> Float = sqrt(abs(x)) + floor(x * 3.7) - x / 7.0
fn divs(a: Int, b: Int) -> Int = a // b + a % b
fn fl(a: Float, b: Float) -> Bool = a < b and not (a == b)
fn lst(n: Int) -> Int:
    var xs = []
    for i in range(n):
        xs.append(i * i % 17)
    var s = 0
    for x in xs:
        s += x
    return s + len(xs)
fn mat(n: Int) -> Float:
    var s = 0.0
    for i in range(n):
        for j in range(n):
            s += float(i * j) / float(i + j + 1)
    return s
"""


def test_wasm_kernels(tmp_path):
    """loops, breaks, recursion, lists, floats and overflow through Apsi's own WebAssembly back end"""
    (tmp_path / "k.apsi").write_text(KERNELS)
    r = subprocess.run([sys.executable, "-m", "apsi", "build", "--wasm", str(tmp_path / "k.apsi")],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "k-wasm"
    (d / "t.mjs").write_text(
        "import { load } from './k.js';\nconst m = await load();\n"
        "console.log(m.gcd(1071, 462), m.primes(5000), m.fact(20), m.series(1000), m.mix(-5.3), m.mix(2.25),"
        " m.divs(-7, 2), m.divs(7, -2), m.fl(1, 2), m.fl(NaN, 1), m.lst(1000), m.mat(50));\n"
        "try { m.fact(21) } catch (e) { console.log(e.message) }\n")
    out = subprocess.run(["node", str(d / "t.mjs")], capture_output=True, text=True, timeout=60)
    assert out.stdout == ("21 669 2432902008176640000n 3.140592653839794 -16.940684256212876 9.178571428571429 -3 -5 "
                          "true false 9010 24341.924130127434\nfact(): an Int past 64 bits (code 2)\n"), out.stderr
