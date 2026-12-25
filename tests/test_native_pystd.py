"""Converted Python built as native programs: Python's files, os, signal, sys, str.maketrans, getattr with
__getattr__, generic hints, SystemExit, import cycles, zlib / gzip / atexit and `use pytext` behave as in Python
(tests/native_pystd)."""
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

    def same(self, name, env=None, run=False):
        tag = name + ("_own" if env else "")
        py_dir = os.path.join(self.td, "py_" + tag)
        ap_dir = os.path.join(self.td, "ap_" + tag)
        os.makedirs(py_dir)
        os.makedirs(ap_dir)
        want = subprocess.run([sys.executable, os.path.join(SRC, name + ".py")], capture_output=True, text=True,
                              cwd=py_dir, timeout=60)
        out = os.path.join(self.td, "bin_" + name)
        b = apsi("build", "--native", os.path.join(self.conv, name + ".apsi"), "-o", out, "--allow-all")
        self.assertEqual(b.returncode, 0, b.stdout[-3000:] + b.stderr[-3000:])
        got = subprocess.run([os.path.join(out, name)], capture_output=True, text=True, cwd=ap_dir, timeout=60,
                             env={**os.environ, **(env or {})})
        self.assertEqual(want.stdout, got.stdout, got.stderr[-2000:])
        self.assertEqual(want.returncode, got.returncode, got.stderr[-2000:])
        if run:                                           # apsi run too
            r = apsi("run", "--allow-all", os.path.join(self.conv, name + ".apsi"), cwd=ap_dir)
            self.assertEqual(want.stdout, r.stdout, r.stderr[-2000:])

    def test_files_os_sys(self):
        self.same("files_os")

    def test_import_cycle(self):
        self.same("cycle_main")

    def test_zlib_gzip_atexit(self):
        self.same("zlib_gzip")

    def test_zlib_own_deflate(self):                      # without the system's zlib: Apsi's own
        self.same("zlib_gzip", env={"APSI_OWN_ZLIB": "1"})

    def test_text_modules(self):                          # base64, io, textwrap, csv, urllib.parse: Apsi's own
        with open(os.path.join(self.conv, "text_modules.apsi"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("use pycompat", src)
        self.assertIn('b"foobar"', src)                   # bytes stay bytes
        self.same("text_modules")

    def test_text_of_values(self):
        with open(os.path.join(self.conv, "text_of_values.apsi"), encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("use pytext", src)
        self.assertNotIn("use pycompat", src)
        self.assertNotIn('" % ', src)                    # %-formatting became f-strings
        self.same("text_of_values", run=True)


if __name__ == "__main__":
    unittest.main()
