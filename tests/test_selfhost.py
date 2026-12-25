"""The self-hosted front-end (selfhost/*.apsi) against the reference (apsi/*.py), on every example and test program.

Step 1, the lexer: apsi/selfhost/lexer.apsi built by Apsi's own runtime must give the same tokens as apsi/lexer.py for
every .apsi file of the repository that the reference lexes without an error.
Step 2, the parser: apsi/selfhost/parser.apsi must build the same tree as apsi/parser.py for every such file, and give the
same error (message, line, column) for programs damaged on purpose (cut short, a few characters dropped or repeated).
Step 3, the checker: apsi/selfhost/checker.apsi must report the same errors (kind, message, line, column, in the same order)
as apsi/checker.py for every program, for apsi/selfhost/testdata/check_errors.apsi (one of every kind of error), and for
programs changed on purpose (a name misspelt, a unit swapped, a line dropped, a number changed).
Step 4, the code generator: apsi/selfhost/cgen.apsi must write the same C, byte for byte, as apsi/aot/cgen.py (without
the LLVM machine-code paths) for every program, for apsi/selfhost/testdata/cgen/features.apsi (the less common
constructs) and give the same error for each program of apsi/selfhost/testdata/cgen/errors. apsic (the whole front-end
in Apsi) compiles its own source to the C the Python front-end writes for it, and builds programs that run."""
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
from apsi.errors import LexError, ApsiError  # noqa: E402
from apsi import ast as A, parser as P  # noqa: E402
import itertools  # noqa: E402
import random  # noqa: E402


def _files():
    out = []
    for pat in ("examples/**/*.apsi", "tests/**/*.apsi", "apsi/selfhost/*.apsi", "apsi/aot/lib/*.apsi", "apsi/aot/prelude.apsi"):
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
    exe = build(os.path.join(ROOT, "apsi", "selfhost", "lexdump.apsi"), str(tmp_path_factory.mktemp("sh") / "lexdump"), perms=15)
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


def _tree(x):
    """apsi/parser.py's tree in apsi/selfhost/parser.apsi's form: [kind, fields..., line, col]; a tuple is ["$t", ...], a
    sequence pattern ["$p", line, col, ...]; a unit is kept as its text (its scale and dimension are not ported)."""
    if isinstance(x, A.AST):
        k = type(x).__name__
        out = [k]
        for f in x._fields:
            v = getattr(x, f)
            if k in ("Num", "As") and f == "unit" and v is not None:
                v = v[0]
            if k == "TUnit" and f in ("scale", "dim"):
                v = None
            out.append(_tree(v))
        return out + [x.line, x.col]
    if isinstance(x, P.PList):
        return ["$p", x.line, x.col] + [_tree(i) for i in x]
    if isinstance(x, tuple):
        return ["$t"] + [_tree(i) for i in x]
    if isinstance(x, list):
        return [_tree(i) for i in x]
    if isinstance(x, bytes):
        return x.decode("latin-1")
    return x


def _parse_reference(src):
    P._QIDS = itertools.count(1)
    P._DESTR_IDS = itertools.count(1)
    try:
        toks = tokenize(src)
    except LexError:
        return None
    try:
        return _tree(P.Parser(toks).parse_program())
    except ApsiError as e:
        return ["$error", f"{e.msg} (line {e.line}, column {e.col})"]


@pytest.fixture(scope="module")
def parsedump(tmp_path_factory):
    from apsi.aot.build import build
    return build(os.path.join(ROOT, "apsi", "selfhost", "parsedump.apsi"), str(tmp_path_factory.mktemp("sh") / "parsedump"),
                 perms=15)


def _first_difference(a, b, path=""):
    if isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_difference(x, y, f"{path}/{i}")
            if d:
                return d
        return None if len(a) == len(b) else f"{path}: {len(a)} items != {len(b)}"
    return None if a == b else f"{path}: {str(a)[:200]} != {str(b)[:200]}"


def _compare(parsedump, path, ref):
    got = subprocess.run([parsedump, path], capture_output=True, text=True, encoding="utf-8", timeout=120)
    if got.returncode != 0:
        return f"exit {got.returncode}: {got.stderr.strip()[-300:]}"
    tree = json.loads(got.stdout)
    return None if tree == ref else _first_difference(tree, ref)


def test_parser_matches_the_reference_on_every_program(parsedump):
    files = _files()
    bad = []
    for path in files:
        with open(path, encoding="utf-8") as fh:
            ref = _parse_reference(fh.read())
        if ref is None:
            continue
        d = _compare(parsedump, path, ref)
        if d:
            bad.append(f"{os.path.relpath(path, ROOT)}: {d}")
    assert not bad, f"{len(bad)} of {len(files)} files differ:\n" + "\n".join(bad[:20])


def test_parser_gives_the_same_errors_on_damaged_programs(parsedump, tmp_path):
    rnd = random.Random(20261204)
    files = [f for f in _files() if "/selfhost/" not in f.replace(os.sep, "/")]
    bad, errors = [], 0
    for k in range(300):
        with open(rnd.choice(files), encoding="utf-8") as fh:
            src = fh.read()
        if len(src) < 20:
            continue
        a = rnd.randrange(len(src))
        b = min(len(src), a + rnd.randrange(1, 6))
        mode = rnd.choice(("cut", "drop", "repeat"))
        src = src[:a] if mode == "cut" else src[:a] + src[b:] if mode == "drop" else src[:b] + src[a:]
        path = tmp_path / f"case{k}.apsi"
        path.write_text(src, encoding="utf-8")
        ref = _parse_reference(src)
        if ref is None:
            continue
        errors += ref[0] == "$error"
        d = _compare(parsedump, str(path), ref)
        if d:
            bad.append(f"case {k} ({mode} at {a}): {d}")
    assert errors > 50
    assert not bad, f"{len(bad)} damaged programs differ:\n" + "\n".join(bad[:20])


def _check_reference(path):
    from apsi.checker import Checker
    from apsi.interpreter import Interpreter
    from apsi.lexer import tokenize as lex
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    P._QIDS = itertools.count(1)
    P._DESTR_IDS = itertools.count(1)
    try:
        prog = P.Parser(lex(src)).parse_program()
    except ApsiError as e:
        return [["SyntaxError", f"{e.msg} (line {e.line}, column {e.col})"]]
    errs = Checker(Interpreter(), os.path.dirname(os.path.abspath(path))).check(prog)
    return [[e.kind, e.msg, e.line, e.col] for e in errs]


@pytest.fixture(scope="module")
def checkdump(tmp_path_factory):
    from apsi.aot.build import build
    return build(os.path.join(ROOT, "apsi", "selfhost", "checkdump.apsi"), str(tmp_path_factory.mktemp("sh") / "checkdump"),
                 perms=15)


def _check_compare(checkdump, path):
    try:
        ref = _check_reference(path)
    except Exception:                                   # noqa: BLE001 - the reference itself fails: nothing to compare
        return None, None
    got = subprocess.run([checkdump, path, os.path.join(ROOT, "apsi", "aot", "lib")], capture_output=True, text=True,
                         encoding="utf-8", timeout=120)
    if got.returncode != 0:
        return ref, f"exit {got.returncode}: {got.stderr.strip()[-300:]}"
    rows = [json.loads(ln) for ln in got.stdout.splitlines()]
    return ref, (None if rows == ref else _first_difference(rows, ref))


def test_checker_matches_the_reference_on_every_program(checkdump):
    files = _files() + [os.path.join(ROOT, "apsi", "selfhost", "testdata", "check_errors.apsi")]
    bad, errors = [], 0
    for path in files:
        ref, d = _check_compare(checkdump, path)
        errors += len(ref or [])
        if d:
            bad.append(f"{os.path.relpath(path, ROOT)}: {d}")
    assert errors > 300
    assert not bad, f"{len(bad)} of {len(files)} files differ:\n" + "\n".join(bad[:20])


def test_checker_matches_the_reference_on_changed_programs(checkdump):
    import re
    rnd = random.Random(4122026)
    files = [f for f in _files() if "/selfhost/" not in f.replace(os.sep, "/") and "/aot/" not in f.replace(os.sep, "/")]
    units = ["m", "s", "kg", "N", "J", "m/s", "m/s^2", "K", "Pa", "W", "Hz", "rad", "1/s", "kg*m^2"]
    bad, with_errors = [], 0
    for k in range(200):
        f = rnd.choice(files)
        with open(f, encoding="utf-8") as fh:
            src = fh.read()
        mode = rnd.choice(("name", "unit", "line", "number"))
        if mode == "name":
            hits = list(re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", src))
            if not hits:
                continue
            m = rnd.choice(hits)
            w = m.group()
            w = rnd.choice([w[:-1] if len(w) > 1 else w + "x", w + "s", w.capitalize(), w[::-1]])
            src = src[:m.start()] + w + src[m.end():]
        elif mode == "unit":
            hits = list(re.finditer(r"\[([A-Za-z/^*0-9 ]+)\]", src))
            if not hits:
                continue
            m = rnd.choice(hits)
            src = src[:m.start(1)] + rnd.choice(units) + src[m.end(1):]
        elif mode == "line":
            lines = src.split("\n")
            del lines[rnd.randrange(len(lines))]
            src = "\n".join(lines)
        else:
            hits = list(re.finditer(r"\b\d+(\.\d+)?\b", src))
            if not hits:
                continue
            m = rnd.choice(hits)
            src = src[:m.start()] + rnd.choice(["0", "2", "1.5", "3[m]", "2[s]"]) + src[m.end():]
        path = os.path.join(os.path.dirname(f), f"__selfhost_case{k}.apsi")      # beside it: its imports still resolve
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(src)
        try:
            ref, d = _check_compare(checkdump, path)
        finally:
            os.remove(path)
        with_errors += bool(ref)
        if d:
            bad.append(f"case {k} ({mode}, {os.path.relpath(f, ROOT)}): {d}")
    assert with_errors > 40
    assert not bad, f"{len(bad)} changed programs differ:\n" + "\n".join(bad[:20])


def _cgen_files():
    out = []
    for pat in ("examples/**/*.apsi", "tests/**/*.apsi", "apsi/selfhost/*.apsi", "apsi/selfhost/testdata/cgen/**/*.apsi",
                "apsi/aot/lib/*.apsi", "apsi/aot/lib/_py/*.apsi", "apsi/aot/prelude.apsi"):
        out += glob.glob(pat, recursive=True)
    return sorted(set(out))


def _cgen_reference(path):
    from apsi.aot.cgen import compile_c
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    try:
        return compile_c(src, path)
    except Exception as e:                              # noqa: BLE001 - NativeError, UnitError, a parse error
        return json.dumps(["NativeError", getattr(e, "msg", None) or str(e)])


@pytest.fixture(scope="module")
def cgendump(tmp_path_factory):
    from apsi.aot.build import build
    return build(os.path.join(ROOT, "apsi", "selfhost", "cgendump.apsi"), str(tmp_path_factory.mktemp("sh") / "cgendump"),
                 perms=15)


def test_cgen_writes_the_same_c_as_the_reference(cgendump, tmp_path, monkeypatch):
    import difflib
    monkeypatch.chdir(ROOT)                             # module paths in the C are relative to the working folder
    files = _cgen_files()
    assert len(files) > 300
    bad, errors = [], 0
    out = str(tmp_path / "out.c")
    for path in files:
        ref = _cgen_reference(path)
        errors += ref.startswith('["NativeError"')
        p = subprocess.run([cgendump, path, os.path.join("apsi", "aot"), out], capture_output=True, text=True,
                           encoding="utf-8", timeout=300)
        if p.returncode != 0:
            bad.append(f"{path}: exit {p.returncode}: {p.stderr.strip()[-300:]}")
            continue
        with open(out, encoding="utf-8") as fh:
            got = fh.read()
        if got != ref:
            d = list(difflib.unified_diff(ref.splitlines(), got.splitlines(), lineterm="", n=0))[2:8]
            bad.append(f"{path}: " + " | ".join(d)[:400])
    assert errors >= 20                                 # every program of testdata/cgen/errors is refused
    assert not bad, f"{len(bad)} of {len(files)} programs differ:\n" + "\n".join(bad[:20])


def test_apsic_compiles_itself_to_the_reference_c(monkeypatch):
    from apsi.aot import selfhost
    monkeypatch.chdir(ROOT)
    same, size = selfhost.bootstrap()
    assert same and size > 100000


def test_build_with_the_self_hosted_front_end_runs(tmp_path, monkeypatch):
    from apsi.aot.build import build, CheckError
    monkeypatch.setenv("APSI_FRONTEND", "selfhost")
    for name in ("02_units.apsi", "04_projectile.apsi", "01_hello.apsi"):
        src = os.path.join(ROOT, "examples", name)
        if not os.path.isfile(src):
            continue
        exe = build(src, str(tmp_path / name[:-5]), perms=15)
        got = subprocess.run([exe], capture_output=True, text=True, timeout=120)
        want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", src], capture_output=True, text=True,
                              timeout=300, cwd=ROOT)
        assert got.returncode == 0 and got.stdout == want.stdout, name
    bad = tmp_path / "bad.apsi"
    bad.write_text("let x = 3[m] + 2[s]\nprint(y)\n", encoding="utf-8")
    with pytest.raises(CheckError) as ei:
        build(str(bad), str(tmp_path / "bad"), perms=15)
    text = str(ei.value)
    assert "cannot add Length [m] and Time [s]" in text and "'y' is not defined" in text


def test_typed_c_runs_like_the_host(tmp_path, monkeypatch):
    """apsic's typed C (typedc.apsi) for functions with Int / Float / Bool parameters: the same output as apsi run
    --python, including the calls it hands back to the ordinary body (Int past 64 bits, division by zero, sqrt of a
    negative number, a deep recursion), and most functions of the file are typed C."""
    from apsi.aot.build import build
    from apsi.aot import selfhost
    monkeypatch.chdir(ROOT)
    src = os.path.join("apsi", "selfhost", "testdata", "typed.apsi")
    out = str(tmp_path / "typed.c")
    p = subprocess.run([selfhost.compiler(), src, os.path.join("apsi", "aot"), out], capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    with open(out, encoding="utf-8") as fh:
        assert fh.read().count("static A_CC AV tcw_") >= 15
    monkeypatch.setenv("APSI_FRONTEND", "selfhost")
    exe = build(src, str(tmp_path / "typed"), perms=15)
    got = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    want = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", src], capture_output=True, text=True,
                          timeout=300)
    assert got.stdout == want.stdout and got.returncode == want.returncode


def test_machine_code_parts_give_the_same_c(tmp_path, monkeypatch):
    """A build's machine code (@native, typed and guessed functions, parallel for, @gpu) with apsic: the C the Python
    front-end writes, the same object files, and the same output."""
    from apsi.aot.cgen import compile_c
    from apsi.aot import selfhost
    from apsi.aot.build import build
    monkeypatch.chdir(ROOT)
    for rel in ("tests/selfhost_machine_code.apsi", "examples/32_gpu.apsi"):
        with open(rel, encoding="utf-8") as fh:
            src = fh.read()
        objs = []
        ref = compile_c(src, rel, objs)
        got, objs2 = selfhost.front(rel, src)
        assert got == ref and objs2 == objs, rel
    plan = selfhost.plan(open("tests/selfhost_machine_code.apsi", encoding="utf-8").read(),
                         "tests/selfhost_machine_code.apsi", [])
    if plan is None:
        pytest.skip("no machine code in this build (no llvmlite)")
    assert {v["kind"] for v in plan["fns"].values()} == {"native"} and plan["loops"]
    src = os.path.join(ROOT, "tests", "selfhost_machine_code.apsi")
    want = subprocess.run([build(src, str(tmp_path / "py"), perms=15)], capture_output=True, text=True, timeout=120)
    monkeypatch.setenv("APSI_FRONTEND", "selfhost")
    got = subprocess.run([build(src, str(tmp_path / "sh"), perms=15)], capture_output=True, text=True, timeout=120)
    assert got.returncode == 0 and got.stdout == want.stdout == "75025 11.0 1498500 1998.0\n"
