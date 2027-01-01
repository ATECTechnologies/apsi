"""apsi_native: Apsi with no Python (tools/native_anx.py --only native). Builds the tool once (long: about half an
hour on the 2-core test machine), or takes one already built: APSI_NATIVE_TOOL=/path/to/bin/apsi_native.
The commands are checked with no Python on the PATH and the Python bridge pointed at nothing, so a step that
still needed Python would fail here."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    exe = os.environ.get("APSI_NATIVE_TOOL")
    if not exe:
        if not os.environ.get("APSI_BUILD_NATIVE_TOOL"):
            pytest.skip("set APSI_NATIVE_TOOL (a built apsi_native) or APSI_BUILD_NATIVE_TOOL=1 (build it: slow)")
        out = str(tmp_path_factory.mktemp("native-anx"))
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "native_anx.py"), "-o", out, "--only", "native"],
                           cwd=ROOT, capture_output=True, text=True, timeout=7200)
        assert r.returncode == 0, r.stdout + r.stderr
        exe = os.path.join(out, "bin", "apsi_native")
    return exe


def no_python_env(tmp):
    """PATH without any Python, the bridge's Python a program that does not exist, a new cache"""
    bindir = os.path.join(tmp, "nobin")
    os.makedirs(bindir, exist_ok=True)
    env = dict(PATH=bindir, HOME=str(tmp), APSI_PYTHON=os.path.join(bindir, "no-python"), LANG="C.UTF-8")
    if os.environ.get("APSI_NATIVE_CACHE"):                # (the runtime's objects kept from an earlier run)
        env["APSI_NATIVE_CACHE"] = os.environ["APSI_NATIVE_CACHE"]
    return env


def sh(tool, args, env, cwd, stdin=None, timeout=900):
    return subprocess.run([tool, *args], env=env, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)


def test_build_run_check_eval_repl(tool, tmp_path):
    env = no_python_env(tmp_path)
    (tmp_path / "helper.apsi").write_text("fn twice(x) = 2 * x\n")
    (tmp_path / "prog.apsi").write_text(
        'use helper\nlet a = args()\nprint("hello", twice(21), a)\n'
        'var t = 0\nfor i in range(1000000):\n    t += i\nprint(t)\nexit(3)\n')
    r = sh(tool, ["run", "prog.apsi", "x", "y"], env, tmp_path)
    assert r.stdout == "hello 42 [\"x\", \"y\"]\n499999500000\n" and r.returncode == 3, r.stdout + r.stderr
    # the second run uses the kept program; a change to a module it uses builds it again
    r = sh(tool, ["run", "prog.apsi"], env, tmp_path)
    assert r.stdout.startswith("hello 42 []") and r.returncode == 3, r.stdout + r.stderr
    (tmp_path / "helper.apsi").write_text("fn twice(x) = 3 * x\n")
    r = sh(tool, ["run", "prog.apsi"], env, tmp_path)
    assert r.stdout.startswith("hello 63 []"), r.stdout + r.stderr
    # build: a static program (no library of anyone else's)
    r = sh(tool, ["build", "prog.apsi", "-o", "prog"], env, tmp_path)
    assert r.returncode == 0 and os.path.isfile(tmp_path / "prog"), r.stdout + r.stderr
    with open(tmp_path / "prog", "rb") as fh:
        elf = fh.read()
    assert b"libc.so" not in elf and b"ld-linux" not in elf
    r = subprocess.run([str(tmp_path / "prog")], capture_output=True, text=True, env=env)
    assert r.stdout.startswith("hello 63 []") and r.returncode == 3
    # check: the errors, with their places
    (tmp_path / "bad.apsi").write_text("let x = 1\nprint(y)\n")
    r = sh(tool, ["check", "bad.apsi"], env, tmp_path)
    assert r.returncode == 1 and "bad.apsi:2:7: NameError" in r.stdout, r.stdout + r.stderr
    r = sh(tool, ["check", "prog.apsi"], env, tmp_path)
    assert r.returncode == 0, r.stdout
    # eval: the value of the last expression
    r = sh(tool, ["eval", "let x = 6; x * 7"], env, tmp_path)
    assert r.stdout == "42\n", r.stdout + r.stderr
    # repl: definitions stay for the entries after them
    r = sh(tool, ["repl"], env, tmp_path, stdin='let k = 5\nfn sq(v):\n    return v * v\n\nsq(k) + 1\n"done"\n:quit\n')
    assert "26" in r.stdout and '"done"' in r.stdout, r.stdout + r.stderr
    # test: the test blocks, as apsi test reports them
    (tmp_path / "t.apsi").write_text('use helper\ntest "thrice":\n    assert twice(2) == 6\n'
                                     'test "wrong":\n    assert twice(2) == 7, "no"\n')
    r = sh(tool, ["test", "t.apsi"], env, tmp_path)
    assert r.returncode == 1 and "\u2713 thrice" in r.stdout and "\u2717 wrong" in r.stdout, r.stdout + r.stderr
    assert "AssertionError: no" in r.stdout and "1 passed, 1 failed" in r.stdout
    # fmt: apsi fmt's layout, the same text as the Python formatter writes
    messy = "let x=1\nfn f(a,b):\n  return a+b\nprint( f(x,2) )\n"
    (tmp_path / "m.apsi").write_text(messy)
    r = sh(tool, ["fmt", "--check", "m.apsi"], env, tmp_path)
    assert r.returncode == 1 and "would reformat m.apsi" in r.stdout, r.stdout + r.stderr
    r = sh(tool, ["fmt", "m.apsi"], env, tmp_path)
    sys.path.insert(0, ROOT)
    from apsi.formatter import format_checked
    assert r.returncode == 0 and (tmp_path / "m.apsi").read_text() == format_checked(messy)[0], r.stdout + r.stderr
    # lsp: a session as an editor has it (diagnostics, symbols, hover, definition, formatting, completion)
    import json

    def msg(o):
        data = json.dumps(o).encode()
        return b"Content-Length: %d\r\n\r\n" % len(data) + data
    uri = (tmp_path / "l s.apsi").as_uri()
    text = "fn add(a, b) = a + b\nlet x=add(1,2)\nprint(y)\n"
    at = {"textDocument": {"uri": uri}, "position": {"line": 1, "character": 9}}
    inp = b"".join(msg(m) for m in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri, "text": text}}},
        {"jsonrpc": "2.0", "id": 2, "method": "textDocument/documentSymbol", "params": {"textDocument": {"uri": uri}}},
        {"jsonrpc": "2.0", "id": 3, "method": "textDocument/hover", "params": at},
        {"jsonrpc": "2.0", "id": 4, "method": "textDocument/definition", "params": at},
        {"jsonrpc": "2.0", "id": 5, "method": "textDocument/formatting", "params": {"textDocument": {"uri": uri}}},
        {"jsonrpc": "2.0", "id": 6, "method": "textDocument/completion", "params": at},
        {"jsonrpc": "2.0", "id": 7, "method": "shutdown"}, {"jsonrpc": "2.0", "method": "exit"}])
    r = subprocess.run([tool, "lsp"], input=inp, capture_output=True, env=env, cwd=tmp_path, timeout=120)
    out, got = r.stdout, {}
    while out:
        head, _, rest = out.partition(b"\r\n\r\n")
        n = int(head.split(b":")[1])
        m = json.loads(rest[:n])
        got[m.get("id", m.get("method"))] = m
        out = rest[n:]
    diags = got["textDocument/publishDiagnostics"]["params"]["diagnostics"]
    assert [d["message"] for d in diags] == ["NameError: 'y' is not defined"] and diags[0]["range"]["start"] == {"line": 2, "character": 6}
    assert got[1]["result"]["capabilities"]["documentFormattingProvider"]
    assert [x["name"] for x in got[2]["result"]] == ["add", "x"]
    assert "fn add(a, b)" in got[3]["result"]["contents"]["value"]
    assert got[4]["result"]["range"]["start"] == {"line": 0, "character": 3}     # (the name)
    assert got[5]["result"][0]["newText"] == format_checked(text)[0]
    labels = [x["label"] for x in got[6]["result"]]
    assert "add" in labels and "while" in labels and "sqrt" in labels
    assert got[7]["result"] is None and r.returncode == 0
    # go to definition in other files: a module used by name, one imported by path (m.f), the standard library
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "geo.apsi").write_text("let k = 2\n\nfn area(w, h) = w * h\n")
    text2 = 'use helper\nimport "sub/geo.apsi" as g\nuse web\nprint(twice(1), g.area(2, 3))\nlet app = server()\n'
    uri2 = (tmp_path / "multi.apsi").as_uri()
    inp = b"".join(msg(m) for m in [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri2, "text": text2}}},
        {"jsonrpc": "2.0", "id": 2, "method": "textDocument/definition",
         "params": {"textDocument": {"uri": uri2}, "position": {"line": 3, "character": 8}}},
        {"jsonrpc": "2.0", "id": 3, "method": "textDocument/definition",
         "params": {"textDocument": {"uri": uri2}, "position": {"line": 3, "character": 20}}},
        {"jsonrpc": "2.0", "id": 4, "method": "textDocument/definition",
         "params": {"textDocument": {"uri": uri2}, "position": {"line": 4, "character": 12}}},
        {"jsonrpc": "2.0", "id": 5, "method": "textDocument/hover",
         "params": {"textDocument": {"uri": uri2}, "position": {"line": 3, "character": 20}}},
        {"jsonrpc": "2.0", "id": 6, "method": "shutdown"}, {"jsonrpc": "2.0", "method": "exit"}])
    r = subprocess.run([tool, "lsp"], input=inp, capture_output=True, env=env, cwd=tmp_path, timeout=120)
    out, got = r.stdout, {}
    while out:
        head, _, rest = out.partition(b"\r\n\r\n")
        n = int(head.split(b":")[1])
        m = json.loads(rest[:n])
        got[m.get("id", m.get("method"))] = m
        out = rest[n:]
    assert got[2]["result"]["uri"].endswith("/helper.apsi") and got[2]["result"]["range"]["start"]["line"] == 0, got[2]
    assert got[3]["result"]["uri"].endswith("/sub/geo.apsi") and got[3]["result"]["range"]["start"]["line"] == 2, got[3]
    assert got[4]["result"]["uri"].endswith("/aot/lib/web.apsi"), got[4]
    assert "fn area(w, h)" in got[5]["result"]["contents"]["value"], got[5]
    # debug: a breakpoint in a function, its variables, the frames, stepping, the globals
    (tmp_path / "d.apsi").write_text("fn sq(v):\n    let w = v * v\n    return w\nvar x = 3\nlet y = sq(x)\nprint(\"y\", y)\n")
    r = sh(tool, ["debug", "d.apsi"], env, tmp_path, stdin="b 2\nc\np v\nn\np w\nw\nl\no\ng\nc\n")
    assert r.stdout == "y 9\n", r.stdout + r.stderr
    e = r.stderr
    assert "d.apsi:1 in <module>" in e and "d.apsi:2 in sq" in e and "v = 3" in e and "d.apsi:3 in sq" in e, e
    assert "w = 9" in e and "d.apsi:5 in <module>" in e and "x = 3" in e, e
    r = sh(tool, ["version"], env, tmp_path)
    assert r.stdout.startswith("Apsi ") and "no Python" in r.stdout


def lsp_session(tool, env, cwd, reqs):
    import json

    def msg(m):
        b = json.dumps(m).encode()
        return b"Content-Length: %d\r\n\r\n" % len(b) + b
    inp = b"".join(msg(m) for m in reqs + [{"jsonrpc": "2.0", "id": 999, "method": "shutdown"},
                                          {"jsonrpc": "2.0", "method": "exit"}])
    r = subprocess.run([tool, "lsp"], input=inp, capture_output=True, env=env, cwd=cwd, timeout=300)
    out, got = r.stdout, {}
    while out:
        head, _, rest = out.partition(b"\r\n\r\n")
        n = int(head.split(b":")[1])
        m = json.loads(rest[:n])
        got[m.get("id", m.get("method"))] = m
        out = rest[n:]
    assert r.returncode == 0, r.stderr
    return got


def test_lsp_project(tool, tmp_path):
    """the language server across a project's files: definitions (of a module's names, a class's members through
    a value of the class, self), references and rename in every file, completion after `x.`, signatures, symbols"""
    env = no_python_env(tmp_path)
    (tmp_path / "sub").mkdir()
    (tmp_path / "helper.apsi").write_text(
        'fn twice(x) = 2 * x\n\nclass Counter:\n    """counts things"""\n    fn __init__(self, start):\n'
        '        self.n = start\n\n    fn bump(self, by=1):\n        self.n += by\n        return self.n\n\n'
        'struct Point:\n    x: Float\n    y: Float\n\n    fn norm(self) = (self.x ** 2 + self.y ** 2) ** 0.5\n')
    (tmp_path / "sub" / "geo.apsi").write_text(
        'let k = 2\n\nfn area(w: Float, h: Float) -> Float:\n    """the area of a box"""\n    return w * h * k\n')
    main = ('use helper\nimport "sub/geo.apsi" as g\nfrom "sub/geo.apsi" import area as ar\n\n'
            'fn total(xs):\n    var s = 0\n    for x in xs:\n        s += twice(x)\n    let ys = [x * 2 for x in xs]\n'
            '    return s + len(ys)\n\nlet c = Counter(3)\nc.bump(2)\nlet p = Point(3.0, 4.0)\n'
            'print(total([1, 2]), g.area(2, 3), ar(1, 1), p.norm(), c.n)\n')
    (tmp_path / "main.apsi").write_text(main)
    (tmp_path / "other.apsi").write_text("use helper\nprint(twice(5))\n")
    uri = (tmp_path / "main.apsi").as_uri()

    def at(i, method, line, ch, **extra):
        p = {"textDocument": {"uri": uri}, "position": {"line": line, "character": ch}}
        p.update(extra)
        return {"jsonrpc": "2.0", "id": i, "method": method, "params": p}
    got = lsp_session(tool, env, tmp_path, [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"rootUri": tmp_path.as_uri()}},
        {"jsonrpc": "2.0", "method": "textDocument/didOpen", "params": {"textDocument": {"uri": uri, "text": main}}},
        at(2, "textDocument/definition", 14, 47),             # p.norm -> helper.apsi struct Point's method
        at(3, "textDocument/hover", 14, 23),                  # g.area
        at(4, "textDocument/references", 7, 14, context={"includeDeclaration": True}),   # twice
        at(5, "textDocument/rename", 7, 14, newName="double"),
        at(6, "textDocument/completion", 14, 58),             # c.|
        at(7, "textDocument/signatureHelp", 14, 32),          # g.area(2, |3)
        {"jsonrpc": "2.0", "id": 8, "method": "workspace/symbol", "params": {"query": "are"}},
        {"jsonrpc": "2.0", "id": 9, "method": "textDocument/documentSymbol", "params": {"textDocument": {"uri": uri}}},
        at(10, "textDocument/typeDefinition", 11, 4),         # c -> class Counter
        at(11, "textDocument/definition", 14, 58),            # c.n -> self.n in Counter.__init__
        at(12, "textDocument/definition", 8, 14),             # x in the comprehension: its own name
        at(13, "textDocument/definition", 14, 36),            # ar -> geo.apsi's area
        at(14, "textDocument/documentHighlight", 6, 8),       # x of the loop
    ])
    r = got[2]["result"]
    assert r["uri"].endswith("/helper.apsi") and r["range"]["start"] == {"line": 15, "character": 7}, r
    h = got[3]["result"]["contents"]["value"]
    assert "fn area(w: Float, h: Float) -> Float" in h and "the area of a box" in h and "sub/geo.apsi" in h, h
    refs = sorted((x["uri"].rsplit("/", 1)[1], x["range"]["start"]["line"]) for x in got[4]["result"])
    assert refs == [("helper.apsi", 0), ("main.apsi", 7), ("other.apsi", 1)], refs
    ch = got[5]["result"]["changes"]
    assert sorted(k.rsplit("/", 1)[1] for k in ch) == ["helper.apsi", "main.apsi", "other.apsi"], ch
    assert all(e["newText"] == "double" for es in ch.values() for e in es)
    labels = {x["label"] for x in got[6]["result"]}
    assert {"bump", "n"} <= labels and "print" not in labels, labels
    sig = got[7]["result"]
    assert sig["signatures"][0]["label"] == "area(w: Float, h: Float)" and sig["activeParameter"] == 1, sig
    names = {(x["name"], x["location"]["uri"].rsplit("/", 1)[1]) for x in got[8]["result"]}
    assert ("area", "geo.apsi") in names, names
    assert [x["name"] for x in got[9]["result"]] == ["total", "c", "p"], got[9]
    assert got[10]["result"]["uri"].endswith("/helper.apsi") and got[10]["result"]["range"]["start"]["line"] == 2
    assert got[11]["result"]["uri"].endswith("/helper.apsi") and got[11]["result"]["range"]["start"]["line"] == 5
    assert got[12]["result"]["uri"] == uri and got[12]["result"]["range"]["start"] == {"line": 8, "character": 24}
    assert got[13]["result"]["uri"].endswith("/sub/geo.apsi") and got[13]["result"]["range"]["start"]["line"] == 2
    assert sorted(x["range"]["start"]["line"] for x in got[14]["result"]) == [6, 7], got[14]


def test_machine_code(tool, tmp_path):
    """@native and typed functions and `parallel for` as machine code, made by apsi_plan (the planner converted
    from Python): the same results as the ordinary compiled code"""
    if not os.path.isfile(os.path.join(os.path.dirname(tool), "apsi_plan")):
        pytest.skip("apsi_plan is not built next to apsi_native (tools/native_anx.py --only plan)")
    env = no_python_env(tmp_path)
    (tmp_path / "mc.apsi").write_text(
        "fn tri(n: Int) -> Int:\n    var s = 0\n    for i in range(n):\n        s += i * i % 7\n    return s\n\n"
        "@native\nfn mix(a: Float, b: Float) -> Float = a * b + 1.0\n\n"
        "fn count(n: Int) -> Int:\n    var c = 0\n    parallel for i in range(n):\n        c += i % 3\n    return c\n\n"
        "print(tri(3000000), mix(2.0, 3.0), count(100000))\n")
    r = sh(tool, ["build", "mc.apsi", "-o", "mc"], env, tmp_path)
    assert r.returncode == 0 and "machine code: " in r.stdout, r.stdout + r.stderr
    line = [x for x in r.stdout.splitlines() if "machine code: " in x][0]
    assert not line.strip().startswith("machine code: 0 functions"), line
    fast = subprocess.run([str(tmp_path / "mc")], capture_output=True, text=True, env=env, timeout=300)
    env0 = dict(env, APSI_NATIVE_LLVM="0")
    r = sh(tool, ["build", "mc.apsi", "-o", "mc0"], env0, tmp_path)
    assert r.returncode == 0 and "machine code: " not in r.stdout, r.stdout + r.stderr
    plain = subprocess.run([str(tmp_path / "mc0")], capture_output=True, text=True, env=env, timeout=300)
    assert fast.stdout == plain.stdout == "5999999 7.0 99999\n", (fast.stdout, plain.stdout, fast.stderr)
