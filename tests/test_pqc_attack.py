"""Attacks on use pqc (tests/pqc_attack/attack.apsi): tampered, truncated, extended and swapped tokens, ciphertexts
and signatures, the wrong associated data, context, key, kind or level of key - all refused, in apsi run and in a
native build, with no crash."""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = os.path.join(ROOT, "tests", "pqc_attack", "attack.apsi")


def _check(out):
    rows = re.findall(r"^(.*): (\d+) tries, (\d+) accepted$", out, re.M)
    assert len(rows) == 10, out
    for name, tries, wrong in rows:
        assert int(tries) > 0 and wrong == "0", f"{name}: {wrong} of {tries} attacks were accepted"


def test_attacks_apsi_run():
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", PROG], capture_output=True, text=True,
                       timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    _check(r.stdout)


def test_attacks_native(tmp_path):
    from apsi.aot.build import build
    exe = build(PROG, str(tmp_path / "attack"), perms=15)
    r = subprocess.run([exe], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    _check(r.stdout)
