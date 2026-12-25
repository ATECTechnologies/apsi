"""Converted Python built as native programs: Python's files, os, signal, sys, str.maketrans, getattr with
__getattr__, generic hints, SystemExit and import cycles behave as in Python (tests/native_pystd)."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "tests", "native_pystd")
ENV = {**os.environ, "PYTHONPATH": ROOT, "APSI_QUIET": "1"}


def apsi(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "-m", "apsi", *args], capture_output=True, text=True, cwd=cwd, env=ENV,
                          timeout=1500)


class NativePyStd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.mkdtemp()
        cls.conv = os.path.join(cls.td, "conv")
        r = apsi("convert", SRC, "-o", cls.conv, "--idiomatic")
        assert r.returncode == 0, r.stdout + r.stderr

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.td, ignore_errors=True)

    def same(self, name):
        py_dir = os.path.join(self.td, "py_" + name)
        ap_dir = os.path.join(self.td, "ap_" + name)
        os.makedirs(py_dir)
        os.makedirs(ap_dir)
        want = subprocess.run([sys.executable, os.path.join(SRC, name + ".py")], capture_output=True, text=True,
                              cwd=py_dir, timeout=60)
        out = os.path.join(self.td, "bin_" + name)
        b = apsi("build", "--native", os.path.join(self.conv, name + ".apsi"), "-o", out, "--allow-all")
        self.assertEqual(b.returncode, 0, b.stdout[-3000:] + b.stderr[-3000:])
        got = subprocess.run([os.path.join(out, name)], capture_output=True, text=True, cwd=ap_dir, timeout=60)
        self.assertEqual(want.stdout, got.stdout, got.stderr[-2000:])
        self.assertEqual(want.returncode, got.returncode, got.stderr[-2000:])

    def test_files_os_sys(self):
        self.same("files_os")

    def test_import_cycle(self):
        self.same("cycle_main")


if __name__ == "__main__":
    unittest.main()
