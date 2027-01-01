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


from .plan_gen import MARK, tree  # noqa: E402,F401  (the plan's C pieces: aot/plan_gen.py)


def plan(src, path, sources_out):
    """aot/plan_gen.py plan, with this compiler's @kernel shaders"""
    from . import cgen as CG
    from .plan_gen import plan as make
    return make(src, path, sources_out, CG._gpu_shaders, CG.CGen.vk_wrapper)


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
