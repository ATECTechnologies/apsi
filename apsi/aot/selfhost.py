"""The self-hosted front-end: Apsi's lexer, parser, checker and C code generator written in Apsi (apsi/selfhost/*.apsi),
built into one executable, apsic, by Apsi's own runtime.

`apsi build --native --selfhost` (or APSI_FRONTEND=selfhost for every native build, apsi run's included) makes the
C code of a program with apsic instead of the Python front-end: no Python runs between the source and the C. Both
front-ends write the same C for every program (tests/test_selfhost.py compares them), so either may build any program.
The machine code of a build (@native and typed functions, @gpu kernels, @kernel shaders, `parallel for` loops) is
made by the Python compilers (cgen.machine_code_parts) and handed to apsic as a plan: the C of every wrapper and
table with its number left open, the names it needs, and the trees of the @gpu bounds helpers. apsic puts them in
where the Python front-end does, so a build writes the same C with either front-end, machine code included.

apsic itself is built the first time it is needed (by the Python front-end, once per Apsi version and runtime) and
kept in the cache. `bootstrap()` builds it a second time with itself and checks that both give the same C."""
import hashlib
import json
import os
import subprocess
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SELFHOST = os.path.join(os.path.dirname(HERE), "selfhost")
ENTRY = os.path.join(SELFHOST, "apsic.apsi")


def _key():
    """Changes when the self-hosted sources, the runtime or the Python front-end that builds apsic change."""
    from .. import __version__
    h = hashlib.sha256(__version__.encode())
    files = [os.path.join(SELFHOST, f) for f in sorted(os.listdir(SELFHOST)) if f.endswith(".apsi")]
    rt = os.path.join(HERE, "rt")
    files += [os.path.join(rt, f) for f in sorted(os.listdir(rt)) if f.endswith((".c", ".h"))]
    files += [os.path.join(HERE, "cgen.py"), os.path.join(HERE, "prelude.apsi")]
    pkg = os.path.dirname(HERE)
    files += [os.path.join(pkg, f) for f in ("lexer.py", "parser.py", "checker.py", "ast.py", "units.py")]
    for f in files:
        h.update(os.path.basename(f).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:24]


def compiler():
    """The path of apsic, built now when it is not in the cache."""
    from ..compile_cache import cache_dir
    from .build import build
    d = os.path.join(cache_dir(), "selfhost", _key())
    exe = os.path.join(d, "apsic" + (".exe" if os.name == "nt" else ""))
    if os.path.isfile(exe):
        return exe
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="apsic-", dir=d)
    os.close(fd)
    os.remove(tmp)
    saved = os.environ.get("APSI_FRONTEND")
    os.environ["APSI_FRONTEND"] = "python"           # apsic is built by the Python front-end
    from . import build as B
    report = list(B.LAST_REPORT)
    t0 = time.perf_counter()
    try:
        built = build(ENTRY, tmp, perms=15)
    finally:
        B.LAST_REPORT[:] = report + [("the self-hosted compiler apsic", "rebuilt", time.perf_counter() - t0)]
        if saved is None:
            os.environ.pop("APSI_FRONTEND", None)
        else:
            os.environ["APSI_FRONTEND"] = saved
    os.replace(built, exe)                           # whole, so a parallel build never runs half a file
    return exe


MARK = "9876543210123"        # a wrapper's number in a plan: apsic writes its own (the count of its C pieces so far)


class _Open(list):
    """The C pieces of a wrapper made on its own: their count is MARK, so the wrapper's names carry it."""
    def __len__(self):
        return int(MARK)


class _Pieces:
    def __init__(self, first=False):
        self.thunks = _Open()
        self.native_support = not first


def _pieces(method, *args, first=False):
    t = _Pieces(first)
    method(t, *args)
    return list.copy(t.thunks)


def tree(x):
    """A tree of apsi/parser.py in apsi/selfhost/parser.apsi's form: [kind, fields..., line, col]; a tuple is
    ["$t", ...], a sequence pattern ["$p", line, col, ...]; a unit is kept as its text."""
    from .. import ast as A
    from .. import parser as P
    if isinstance(x, A.AST):
        k = type(x).__name__
        out = [k]
        for f in x._fields:
            v = getattr(x, f)
            if k in ("Num", "As") and f == "unit" and v is not None:
                v = v[0]
            if k == "TUnit" and f in ("scale", "dim"):
                v = None
            out.append(tree(v))
        return out + [x.line, x.col]
    if isinstance(x, P.PList):
        return ["$p", x.line, x.col] + [tree(i) for i in x]
    if isinstance(x, tuple):
        return ["$t"] + [tree(i) for i in x]
    if isinstance(x, list):
        return [tree(i) for i in x]
    if isinstance(x, bytes):
        return x.decode("latin-1")
    return x


def plan(src, path, sources_out):
    """The machine-code parts of a build for apsic (None: there are none), their object files into sources_out.
    {"fns": {"name:line:col": {"kind": "native" | "gpu" | "vk", ...}}, "loops": {"line:col": {...}},
     "before": {"name:line:col": [trees of functions to put before it]}}"""
    import os as _os
    from .. import ast as A
    from . import cgen as CG
    prog = CG._own_parse(src)
    if _os.environ.get("APSI_HOIST_LOOPS", "1") != "0":
        from .hoist import hoist_loops
        hoist_loops(prog)
    g = CG.CGen(path, src)
    CG.machine_code_parts(prog, g, sources_out)
    key = lambda st: f"{st.name}:{st.line}:{st.col}"     # noqa: E731
    fns, loops, before = {}, {}, {}
    for st in prog.body:
        if not isinstance(st, A.FnDef):
            continue
        vk = g.vk_shaders.get(id(st))
        gk = g.gpu_kernels.get(id(st))
        nat = g.llvm_natives.get(id(st))
        if vk is not None:
            fns[key(st)] = {"kind": "vk", "thunks": _pieces(CG.CGen.vk_wrapper, st, vk)}
        elif gk is not None:
            fns[key(st)] = {"kind": "gpu", "thunks": _pieces(CG.CGen.gpu_wrapper, st, gk),
                            "helpers": [p["helper"].name for p in gk]}
            before[key(st)] = [tree(p["helper"]) for p in gk]
        elif nat is not None:
            fns[key(st)] = {"kind": "native", "thunks": _pieces(CG.CGen.native_wrapper, st, nat),
                            "first": _pieces(CG.CGen.native_wrapper, st, nat, first=True)}
    from .hoist import _walk
    for n in _walk(prog.body):
        nl = g.native_loops.get(id(n)) if isinstance(n, A.For) else None
        if nl is not None:
            loops[f"{n.line}:{n.col}"] = {"thunks": _pieces(CG.CGen.native_loop_table, nl), "names": nl["names"],
                                          "n": len(nl["variants"]), "red": nl["red"]}
    if not fns and not loops:
        return None
    return {"mark": MARK, "fns": fns, "loops": loops, "before": before}


def _errors(rows):
    from ..errors import TypeCheckError, UnitError, NameErr, ParseError
    kinds = {"TypeError": TypeCheckError, "UnitError": UnitError, "NameError": NameErr, "SyntaxError": ParseError}
    return [kinds.get(r[0], TypeCheckError)(r[1], r[2] or None, r[3] or None) for r in rows]


def front(path, src, check=True, machine_code=True):
    """(C code, [C / C++ files to build in]) for a program, made by apsic, with the machine code of a build
    (plan()) unless machine_code is False. Raises build.CheckError for a program with errors and cgen.NativeError
    for one the native compiler cannot take, as the Python front-end does."""
    from .build import CheckError
    from .cgen import NativeError
    from ..interpreter import CheckFailed
    exe = compiler()
    fd, out = tempfile.mkstemp(suffix=".c", prefix="apsic-")
    os.close(fd)
    objs, plan_file = [], None
    if machine_code:
        from ..errors import ApsiError
        try:
            pl = plan(src, path, objs)
        except ApsiError:                            # a program with errors: apsic says which
            pl, objs = None, []
        if pl is not None:
            fd, plan_file = tempfile.mkstemp(suffix=".json", prefix="apsic-plan-")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(pl, fh)
    try:
        cmd = [exe, path, HERE, out] + ([] if check else ["--no-check"]) + \
            (["--plan", plan_file, "--no-typed"] if plan_file else [])
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if p.returncode == 2:
            errs = _errors([json.loads(ln) for ln in lines])
            if len(errs) == 1 and errs[0].kind == "SyntaxError":
                raise CheckError(errs[0], src, path)
            raise CheckError(CheckFailed(errs), src, path)
        if p.returncode == 3:
            raise NativeError(json.loads(lines[-1])[1])
        if p.returncode != 0:
            raise NativeError(f"the self-hosted front-end failed (exit {p.returncode}): "
                              f"{(p.stderr or p.stdout).strip()[-2000:]}")
        with open(out, encoding="utf-8") as fh:
            c = fh.read()
        sources = json.loads(lines[-1])["sources"] if lines else []
        return c, objs + sources
    finally:
        for f in (out, plan_file):
            try:
                if f:
                    os.remove(f)
            except OSError:
                pass


def bootstrap():
    """apsic built by the Python front-end (stage 1) compiles its own source; the C must be the C the Python
    front-end wrote for it, so apsic built from it (stage 2) is the same compiler. Returns (same, C size)."""
    from .cgen import compile_c
    with open(ENTRY, encoding="utf-8") as fh:
        src = fh.read()
    ref = compile_c(src, ENTRY)
    own, _ = front(ENTRY, src)
    return own == ref, len(own)
