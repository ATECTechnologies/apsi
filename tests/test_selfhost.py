"""The self-hosted front-end (selfhost/*.apsi) against the reference (apsi/*.py), on every example and test program.

Step 1, the lexer: selfhost/lexer.apsi built by Apsi's own runtime must give the same tokens as apsi/lexer.py for
every .apsi file of the repository that the reference lexes without an error."""
import glob
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from apsi.lexer import tokenize  # noqa: E402
from apsi.errors import LexError  # noqa: E402


def _files():
    out = []
    for pat in ("examples/**/*.apsi", "tests/**/*.apsi", "selfhost/*.apsi", "apsi/aot/lib/*.apsi", "apsi/aot/prelude.apsi"):
        out += glob.glob(os.path.join(ROOT, pat), recursive=True)
    return sorted(set(out))


def _reference(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    try:
        toks = tokenize(src)
    except LexError:
        return None
    rows = []
    for t in toks:
        v = t.value
        if isinstance(v, bytes):
            v = v.decode("latin-1")
        rows.append([t.type, v, t.line, t.col, t.unit, [list(p) for p in t.pos] if t.pos is not None else None])
    return rows


@pytest.fixture(scope="module")
def lexdump(tmp_path_factory):
    from apsi.aot.build import build
    exe = build(os.path.join(ROOT, "selfhost", "lexdump.apsi"), str(tmp_path_factory.mktemp("sh") / "lexdump"), perms=15)
    return exe


def test_lexer_matches_the_reference_on_every_program(lexdump):
    files = _files()
    assert len(files) > 100
    bad = []
    for path in files:
        ref = _reference(path)
        if ref is None:
            continue
        got = subprocess.run([lexdump, path], capture_output=True, text=True, encoding="utf-8", timeout=120)
        if got.returncode != 0:
            bad.append(f"{os.path.relpath(path, ROOT)}: {got.stderr.strip()[-300:]}")
            continue
        rows = [json.loads(ln) for ln in got.stdout.splitlines()]
        if rows != ref:
            k = next((i for i, (a, b) in enumerate(zip(rows, ref)) if a != b), min(len(rows), len(ref)))
            bad.append(f"{os.path.relpath(path, ROOT)}: token {k}: {rows[k] if k < len(rows) else None} != "
                       f"{ref[k] if k < len(ref) else None}")
    assert not bad, f"{len(bad)} of {len(files)} files differ:\n" + "\n".join(bad[:20])
