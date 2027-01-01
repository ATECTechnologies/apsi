"""apsi build --lib: an Apsi file's number functions as a shared library, called from C, C++, Python (ctypes)
and, where gfortran is installed, Fortran."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = """fn hyp(x: Float, y: Float) -> Float = sqrt(x * x + y * y)
fn fib(n: Int) -> Int:
    var a = 0
    var b = 1
    for i in range(n):
        let t = a + b
        a = b
        b = t
    return a
fn is_even(n: Int) -> Bool = n % 2 == 0
fn greet(name) = "hi " + name
"""


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    d = tmp_path_factory.mktemp("lib")
    (d / "phys.apsi").write_text(SRC)
    r = subprocess.run([sys.executable, "-m", "apsi", "build", "--lib", str(d / "phys.apsi")], capture_output=True,
                       text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))
    if r.returncode != 0 and "C compiler" in (r.stdout + r.stderr):
        pytest.skip("no C compiler")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "left out greet" in r.stdout
    return d / "phys-lib"


def test_python(lib):
    r = subprocess.run([sys.executable, "-c", "import phys\nprint(phys.hyp(8, 15), phys.fib(90), phys.is_even(4))\n"
                        "try:\n    phys.fib(200)\nexcept phys.ApsiError as e:\n    print(e)"],
                       capture_output=True, text=True, cwd=str(lib))
    assert r.stdout == "17.0 2880067194370816120 True\nfib(): an Int past 64 bits (code 2)\n", r.stderr


@pytest.mark.skipif(shutil.which("gcc") is None and shutil.which("cc") is None, reason="a C compiler")
def test_c_and_cpp(lib):
    cc = shutil.which("gcc") or shutil.which("cc")
    (lib / "t.c").write_text('#include <stdio.h>\n#include "phys.h"\nint main(void) { printf("%g %lld %lld\\n", '
                             'hyp(3, 4), (long long)fib(50), (long long)is_even(7)); fib(200); '
                             'printf("%lld\\n", (long long)phys_last_error()); return 0; }\n')
    subprocess.run([cc, "t.c", "-I.", "-L.", "-lphys", "-Wl,-rpath,.", "-o", "tc"], cwd=str(lib), check=True)
    assert subprocess.run(["./tc"], cwd=str(lib), capture_output=True, text=True).stdout == "5 12586269025 0\n2\n"
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx:
        (lib / "t.cpp").write_text('#include <iostream>\n#include "phys.h"\nint main() { std::cout << hyp(5, 12) '
                                   '<< " " << fib(10) << "\\n"; }\n')
        subprocess.run([cxx, "t.cpp", "-I.", "-L.", "-lphys", "-Wl,-rpath,.", "-o", "tcpp"], cwd=str(lib), check=True)
        assert subprocess.run(["./tcpp"], cwd=str(lib), capture_output=True, text=True).stdout == "13 55\n"


@pytest.mark.skipif(shutil.which("gfortran") is None, reason="gfortran is not installed")
def test_fortran(lib):
    (lib / "t.f90").write_text("program t\n  use phys_mod\n  use iso_c_binding\n  print *, fib(10_c_int64_t)\n"
                               "end program\n")
    subprocess.run(["gfortran", "phys_mod.f90", "t.f90", "-L.", "-lphys", "-Wl,-rpath,.", "-o", "tf"],
                   cwd=str(lib), check=True)
    assert subprocess.run(["./tf"], cwd=str(lib), capture_output=True, text=True).stdout.split() == ["55"]
