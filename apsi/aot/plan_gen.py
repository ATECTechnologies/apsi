"""The machine-code parts of a build: @native and typed functions, `parallel for` loops and @gpu kernels as
objects (made by aot/llvm_native.py, aot/native_loops.py, aot/gpu_kernels.py with ANX's x64 back end), and the C
of the wrappers that call them. cgen.CGen uses these while it writes a program's C; plan() hands the same parts to
the self-hosted front-end (apsi/selfhost) as a plan.

This module and what it imports are plain code that tools/native_anx.py also turns into Apsi, so apsi_native (no
Python anywhere) makes the same machine code as `apsi build --native`."""
import os

from .. import ast as A

MARK = "9876543210123"        # a wrapper's number in a plan: apsic writes its own (the count of its C pieces so far)

FFI_NAMES = {"cload", "ptr_f64", "ptr_f32", "ptr_i64", "ptr_i32", "ptr_u8", "ptr_void", "void", "u8", "u16", "u32", "u64",
             "i8", "i16", "i32", "i64", "f32", "f64"}

_AOT_DIR = os.path.dirname(os.path.abspath(__file__))


class NativeError(Exception):
    def __init__(self, msg, node=None):
        line = getattr(node, "line", 0) or 0
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line
NATIVE_MODULE_NAMES = ("collections", "io", "math", "random", "sys")   # (cgen.NATIVE_MODULES: the runtime's own)


def cstr(s):
    b = s.encode("utf-8")
    out = []
    for ch in b:
        c = chr(ch)
        if c in '"\\':
            out.append("\\" + c)
        elif 32 <= ch < 127 and c != "?":
            out.append(c)
        else:
            out.append(f"\\{ch:03o}")
    return '"' + "".join(out) + '"'


def local_module(name, base):
    """as apsil.local_module: NAME.apsi (or NAME/__init__.apsi, NAME/main.apsi) from the importing file's folder"""
    if not base or not name:
        return None
    rest = name.lstrip(".")
    dots = len(name) - len(rest)
    for _ in range(max(0, dots - 1)):
        base = os.path.dirname(base)
    if not rest or not all(p.isidentifier() for p in rest.split(".")):
        return None
    p = os.path.join(base, *rest.split("."))
    for cand in (p + ".apsi", os.path.join(p, "__init__.apsi"), os.path.join(p, "main.apsi")):
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


# ------------------------------------------------------------------------------------------------ source rewrites

def _is_exact_deco(d):
    return (isinstance(d, A.Call) and isinstance(d.func, A.Name) and d.func.id == "precision" and len(d.args) == 1
            and ((isinstance(d.args[0], A.Name) and d.args[0].id == "exact")
                 or (isinstance(d.args[0], A.Str) and d.args[0].value == "exact")))


def _exact_lit(n):
    c = A.Call(A.Name("exact"), [A.Str(str(n.text or n.value).replace("_", ""))], [])
    for x in (c, c.func, c.args[0]):
        x.line, x.col = n.line, n.col
    return c


def _exact_fix(n, keep=False):
    if isinstance(n, A.Num):
        return n if keep or n.unit is not None else _exact_lit(n)
    if isinstance(n, (A.Range, A.Index)):
        for f in n._fields:
            setattr(n, f, _exact_fix(getattr(n, f), True))
        return n
    if isinstance(n, A.FnDef):
        return n
    if isinstance(n, A.AST):
        for f in n._fields:
            setattr(n, f, _exact_fix(getattr(n, f), keep))
    elif isinstance(n, list):
        return [_exact_fix(x, keep) for x in n]
    elif type(n) is tuple:                       # not a Dim (a unit's dimension is a tuple of its own kind)
        return tuple(_exact_fix(x, keep) for x in n)
    return n


def _exact_find(n):
    if isinstance(n, A.FnDef) and any(_is_exact_deco(d) for d in n.decorators or []):
        body = n.body
        if isinstance(body, list):
            n.body = [_exact_fix(x) for x in body]
        else:
            n.body = _exact_fix(body)
    if isinstance(n, A.AST):
        for f in n._fields:
            _exact_find(getattr(n, f))
    elif isinstance(n, list):
        for x in n:
            _exact_find(x)


def exact_rewrite(prog):
    """@precision(exact): every number written in the function is an exact fraction (as apsi run has it), so
    1 / 3 stays 1/3 and 0.1 + 0.2 is 3/10. Range bounds and indexes stay plain integers."""
    _exact_find(prog)
    return prog


def _ffi_aliases(n, aliases):
    if isinstance(n, A.Use) and n.path == "ffi" and not n.py and n.names is None:
        aliases.add(n.alias or "ffi")
    if isinstance(n, A.AST):
        for f in n._fields:
            _ffi_aliases(getattr(n, f), aliases)
    elif isinstance(n, list):
        for x in n:
            _ffi_aliases(x, aliases)


def _ffi_fix(n, aliases):
    if isinstance(n, A.Attr) and isinstance(n.obj, A.Name) and n.obj.id in aliases and n.name in FFI_NAMES:
        r = A.Name(n.name)
        r.line, r.col = n.line, n.col
        return r
    if isinstance(n, A.AST):
        for f in n._fields:
            setattr(n, f, _ffi_fix(getattr(n, f), aliases))
    elif isinstance(n, list):
        return [_ffi_fix(x, aliases) for x in n]
    elif type(n) is tuple:                       # not a Dim (a unit's dimension is a tuple of its own kind)
        return tuple(_ffi_fix(x, aliases) for x in n)
    return n


def ffi_rewrite(prog):
    """`use ffi`: ffi.cload / ffi.f64 / ... are the built-in cload and C type names (cload("x.c") is compiled in)."""
    aliases = set()
    _ffi_aliases(prog, aliases)
    if not aliases:
        return prog
    return _ffi_fix(prog, aliases)


# ------------------------------------------------------------------------------------------------ the wrappers' C

def _nth(t):
    """the number of a wrapper's C: the count of C pieces so far (a plan's: MARK, apsic writes its own)"""
    m = getattr(t, "mark", None)
    return int(m) if m is not None else len(t.thunks)


def native_loop_table(t, nl):
    """The machine-code variants of a `parallel for` (aot/native_loops.py) as a C table: its number."""
    k = _nth(t)
    t.thunks.append("\n".join(f"extern int64_t {sym}(int64_t *);" for sym, _ in nl["variants"]) +
                    f"\nstatic const ANLoopVar nl_{k}[] = {{" +
                    ", ".join(f"{{{sym}, {cstr(code)}}}" for sym, code in nl["variants"]) + "};")
    return k


def gpu_wrapper(t, s, parts):
    """The C function that runs a @gpu function's kernels on the card (a_gpu_kernels_run: every part, in order,
    or none) when the arguments match a variant and there is a card, and the ordinary compiled body (self[0])
    otherwise."""
    k = _nth(t)
    lines = []
    for pi, gk in enumerate(parts):
        for v, (nptx, code) in enumerate(gk["variants"]):
            chunks = [nptx[i:i + 4000] for i in range(0, len(nptx), 4000)]
            lines.append(f"static const char gk_nptx_{k}_{pi}_{v}[] =")
            lines.extend(f"    {cstr(c)}" for c in chunks)
            lines[-1] += ";"
        vars_ = ", ".join(f"{{gk_nptx_{k}_{pi}_{v}, {cstr(code)}}}" for v, (_, code) in enumerate(gk["variants"]))
        lines.append(f"static const AGkVar gk_vars_{k}_{pi}[] = {{{vars_}}};")
        written = "".join("1" if w else "0" for w in gk["written"])
        lines.append(f"static const AGk gk_{k}_{pi} = {{{cstr(s.name)}, {len(s.params)}, {len(gk['variants'])}, "
                     f"gk_vars_{k}_{pi}, {cstr(written)}, {gk['ret_red']}, {len(gk['red_types'])}, "
                     f"{cstr(gk['red_types'])}}};")
    lines.append(f"static const AGk *gk_{k}[] = {{{', '.join(f'&gk_{k}_{pi}' for pi in range(len(parts)))}}};")
    lines.append(f"static A_CC AV gpuw_{k}(int n, AV *a, ADict *kw, AV self) {{")
    lines.append(f"    if (n == {len(s.params)} && !kw) {{ AV r; if (a_gpu_kernels_run(gk_{k}, {len(parts)}, a, self, &r)) return r; }}")
    lines.append("    return a_call(a_getitem(self, a_int(0)), n, a, kw);")
    lines.append("}")
    t.thunks.append("\n".join(lines))
    return f"gpuw_{k}"


_CTY = {"i": "int64_t", "b": "int64_t", "f": "double"}
_RET = {"i": "int64_t", "b": "int64_t", "f": "double", "n": "void"}


def _ct_of(x):
    if x in ("L", "M"):
        return "double *, int64_t"
    if x == "K":
        return "int64_t *, int64_t"
    if x[0] in "DW":
        return ", ".join(["double *"] + ["int64_t"] * int(x[1:]))
    return _CTY[x]


def _arg_of(i, x):
    if x in ("L", "K", "M"):
        return f"L{i}, ((AList *)a[{i}].o)->len"
    if x[0] in "DW":
        return ", ".join([f"T{i}"] + [f"S{i}[{d}]" for d in range(int(x[1:]))])
    return f"a[{i}].{'f' if x == 'f' else 'i'}"


def _test_of(i, x):
    if x in ("L", "K"):
        return f"(a_is(a[{i}], O_LIST) || a_is(a[{i}], O_TUPLE))"
    if x == "M":
        return f"a_is(a[{i}], O_LIST)"
    if x[0] in "DW":
        return f"a_tensor_f64_view(a[{i}], {int(x[1:])}, &T{i}, S{i})"
    return f"a[{i}].t == {'T_INT' if x == 'i' else 'T_FLOAT' if x == 'f' else 'T_BOOL'}"


def native_wrapper(t, s, nat):
    """The C function that calls an @native function's machine code with unboxed numbers when the arguments
    have the annotated types, and the ordinary compiled body (its `self`) otherwise."""
    from .llvm_native import error_codes
    from ..native.compiler import STACK_MARK
    from ..native.types import E_NORETURN
    k = _nth(t)
    lines = []
    if not t.native_support:
        t.native_support = True
        lines.append("extern int64_t apsi_err[8];")
        lines.append("void *malloc(size_t); void free(void *);")
        lines.append("static _Noreturn void a_native_fail(const char *fn) {")
        lines.append("    int64_t code = apsi_err[0], x = apsi_err[3], y = apsi_err[4]; apsi_err[0] = 0;")
        lines.append("    switch (code) {")
        for code, fmt in error_codes().items():
            lines.append(f"    case {code}: a_error(\"RuntimeError\", {cstr(fmt)}, (long long)x, (long long)y);")
        lines.append("    }")
        lines.append("    a_error(\"RuntimeError\", \"native runtime error %lld in %s()\", (long long)code, fn);")
        lines.append("}")
    lines.append(f"static A_CC AV natw_{k}(int n, AV *a, ADict *kw, AV self) {{")
    lines.append(f"    if (n == {len(nat['kinds'])} && !kw) {{")
    for var in [nat] + list(nat.get("alts") or []):     # each compiled variant, in order: the first that fits
        kinds = var["kinds"]
        vret = _RET[var["ret"]]
        vargs = ", ".join(_ct_of(x) for x in kinds) or "void"
        t.thunks.append(f"extern {vret} {var['sym']}({vargs});")
        tests = " && ".join(_test_of(i, x) for i, x in enumerate(kinds))
        call = f"{var['sym']}(" + ", ".join(_arg_of(i, x) for i, x in enumerate(kinds)) + ")"
        for i, x in enumerate(kinds):
            if x[0] in "DW":
                lines.append(f"        double *T{i} = NULL; int64_t S{i}[8];")
        box = {"i": "a_int(r)", "b": "a_bool((int)r)", "f": "a_float(r)", "n": "A_NONE"}[var["ret"]]
        lines.append(f"        if ({tests or '1'}) {{")
        lines.append(f"            int ok = {'!apsi_native_off' if nat.get('auto') else '1'};")
        writ = [i for i, x in enumerate(kinds) if x[0] == "W"]
        for i, x in enumerate(kinds):     # a list read in place: every item of the type (else the next way)
            if x in ("L", "K", "M"):
                ct, tag, fld = ("int64_t", "T_INT", "i") if x == "K" else ("double", "T_FLOAT", "f")
                lines.append(f"            AList *l{i} = (AList *)a[{i}].o; {ct} *L{i} = l{i}->len ? &l{i}->v[0].{fld} : NULL;")
                lines.append(f"            for (int64_t j = 0; ok && j < l{i}->len; j++) if (l{i}->v[j].t != {tag}) ok = 0;")
        lines.append("            if (ok) {")
        for i in [i for i, x in enumerate(kinds) if x == "M"]:   # a list it writes: its numbers kept
            lines.append(f"                int64_t m{i} = l{i}->len; double *B{i} = malloc(m{i} ? m{i} * 8 : 1);")
            lines.append(f"                if (!B{i}) return a_call(self, n, a, kw);")
            lines.append(f"                for (int64_t j = 0; j < m{i}; j++) B{i}[j] = l{i}->v[j].f;")
        for i in writ:                    # a tensor the function writes: kept, so a failure can be undone
            nd = int(kinds[i][1:])
            size = " * ".join(f"S{i}[{d}]" for d in range(nd)) or "1"
            lines.append(f"                size_t nb{i} = (size_t)({size}) * 8; void *B{i} = malloc(nb{i} ? nb{i} : 1);")
            lines.append(f"                if (!B{i}) return a_call(self, n, a, kw);")
            lines.append(f"                memcpy(B{i}, T{i}, nb{i});")
        lines.append("                apsi_err[0] = 0;")
        lines.append(f"                {'' if vret == 'void' else vret + ' r = '}{call};")
        mw = [i for i, x in enumerate(kinds) if x == "M"]
        if writ or mw:
            undo = " ".join(f"memcpy(T{i}, B{i}, nb{i});" for i in writ) + \
                " ".join(f"for (int64_t j = 0; j < m{i}; j++) l{i}->v[j].f = B{i}[j];" for i in mw)
            frees = " ".join(f"free(B{i});" for i in writ + mw)
            lines.append(f"                if (apsi_err[0]) {{ {undo} }}")
            lines.append(f"                {frees}")
        if nat.get("auto"):
            lines.append(f"                if (apsi_err[0] == {E_NORETURN} && apsi_err[3] == {STACK_MARK}) {{ "
                         "apsi_err[0] = 0; apsi_native_off++; AV r = a_call(self, n, a, kw); apsi_native_off--; "
                         "return r; }")
            lines.append("                if (apsi_err[0]) { apsi_err[0] = 0; return a_call(self, n, a, kw); }")
        else:
            lines.append(f"                if (apsi_err[0]) a_native_fail({cstr(s.name)});")
        lines.append(f"                return {box};")
        lines.append("            }")
        lines.append("        }")
    lines.append("    }")
    lines.append("    return a_call(self, n, a, kw);")
    lines.append("}")
    t.thunks.append("\n".join(lines))
    return f"natw_{k}"


def vk_wrapper(tp, s, vk):
    """the C function of a @kernel: its SPIR-V through Vulkan (a_vk_kernel), the body per index otherwise"""
    code, st = vk
    k = _nth(tp)
    words = [int.from_bytes(code[i:i + 4], "little") for i in range(0, len(code), 4)]
    from ..shader.types import size_align_std430
    kinds, offs = [], []
    off = 12
    bufs = {b[0]: b for b in st.buffers}
    for p in s.params[len(st.ids):]:
        if p.name in bufs:
            e = bufs[p.name][1]
            if e.kind not in ("f32", "i32"):
                raise NativeError(f"GPU kernel {s.name}: Buffer[{e!r}] is not passed from Apsi yet", s)
            kinds.append("F" if e.kind == "f32" else "I")
            offs.append(0)
            continue
        t = dict(st.scalars).get(p.name)
        if t is None or t.kind not in ("f32", "i32"):
            raise NativeError(f"GPU kernel {s.name}: parameter {p.name} cannot be passed from Apsi yet", s)
        sz, al = size_align_std430(t)
        off = (off + al - 1) // al * al
        kinds.append("f" if t.kind == "f32" else "i")
        offs.append(off)
        off += sz
    written = "".join("1" if b[2] else "0" for b in st.buffers)
    lines = [f"static const uint32_t vkc_{k}[] = {{" + ", ".join(f"0x{w:08x}u" for w in words) + "};",
             f"static const uint32_t vko_{k}[] = {{" + ", ".join(str(o) for o in offs or [0]) + "};",
             f"static const AVkMeta vkm_{k} = {{{cstr(s.name)}, vkc_{k}, {len(code)}, {len(st.ids)}, "
             f"{{{', '.join(str(x) for x in st.local_size)}}}, {off}, {len(kinds)}, {cstr(''.join(kinds))}, "
             f"vko_{k}, {cstr(written)}}};",
             f"static A_CC AV vkw_{k}(int n, AV *a, ADict *kw, AV self) {{",
             f"    (void)kw; return a_vk_kernel(&vkm_{k}, n, a, a_getitem(self, a_int(0)));",
             "}"]
    tp.thunks.append("\n".join(lines))
    return f"vkw_{k}"


# ------------------------------------------------------------------------------------------------ @kernel shaders

_SHADER_DECOS = ("kernel", "vertex", "fragment")


def _shader_kind(fd):
    for d in fd.decorators or []:
        n = d.func.id if isinstance(d, A.Call) and isinstance(d.func, A.Name) else d.id if isinstance(d, A.Name) else None
        if n in _SHADER_DECOS:
            return n
    return None


def _gpu_shaders(prog):
    """id(FnDef) -> (SPIR-V bytes, Stage) of the program's @kernel / @vertex / @fragment functions (apsi/shader)"""
    fds = [st for st in prog.body if isinstance(st, A.FnDef) and _shader_kind(st)]
    if not fds:
        return {}
    from ..shader import library_source, parse_program
    from ..shader.lang import Front
    from ..shader.spirv import compile_stage
    lib = parse_program(library_source()).body if library_source().strip() else []
    names = {st.name for st in prog.body if isinstance(st, A.FnDef)}
    fr = Front(A.Program([st for st in prog.body if isinstance(st, (A.FnDef, A.StructDef))] +
                         [x for x in lib if not (isinstance(x, A.FnDef) and x.name in names)]))
    out, stages = {}, {}
    for fd in fds:
        try:
            stages[id(fd)] = fr.stage(fd.name)
        except Exception as e:                       # noqa: BLE001 - the error, where the function is
            raise NativeError(f"GPU function {fd.name}: {e}", fd)
    # drawing stages share one resource numbering across the program, so any @vertex goes with any @fragment
    # (gfx.draw pairs them at run time; the same name is the same resource)
    from ..shader.lang import link_numbering
    try:
        link_numbering([st for st in stages.values() if st.kind in ("vertex", "fragment")])
    except Exception as e:                           # noqa: BLE001
        raise NativeError(f"GPU functions: {e}", fds[0])
    for fd in fds:
        try:
            out[id(fd)] = (compile_stage(stages[id(fd)]), stages[id(fd)])
        except Exception as e:                       # noqa: BLE001 - the error, where the function is
            raise NativeError(f"GPU function {fd.name}: {e}", fd)
    return out


# ------------------------------------------------------------------------------------------------ the parts

class ModNS:
    """a module of the program's own (use NAME) as the native compiler sees it: its functions and constants"""

    def __init__(self, entries):
        for k, v in entries.items():
            if not k.startswith("\0"):
                setattr(self, k, v)


def parse_own(text):
    """the tree of a source (a copy: this compiler changes it, the parser's cache keeps its own)"""
    import copy
    from ..parser import parse
    return copy.deepcopy(parse(text))


def module_tables(body, base_dir):
    """{name: ModNS} for each `use NAME` of a module file of the program's own (not Apsi's library)"""
    from .llvm_native import program_table
    out = {}
    lib = os.path.join(_AOT_DIR, "lib")
    for st in body:
        if not isinstance(st, A.Use) or st.names is not None or getattr(st, "py", None) or "." in st.path:
            continue
        path = local_module(st.path, base_dir)
        if st.path in NATIVE_MODULE_NAMES:
            path = None                          # (the runtime's module, even with a file of that name nearby)
        if path is None or os.path.abspath(path).startswith(lib + os.sep):
            continue
        try:
            with open(path, encoding="utf-8-sig") as fh:
                mprog = exact_rewrite(ffi_rewrite(parse_own(fh.read())))
        except Exception:                        # noqa: BLE001 - the ordinary compile reports it
            continue
        out[st.alias or st.path] = ModNS(program_table(mprog.body))
    return out


def add_obj(sources_out, o):
    if o not in sources_out:                 # (the same function in two files: one object, one symbol)
        sources_out.append(o)


def _objects_dir():
    from ..compile_cache import cache_dir
    return os.path.join(cache_dir(), "aot", "native-objects")


def native_fns(body_stmts, g, sources_out, table):
    """machine code for a body's top-level @native functions and functions with number parameters (typed, or
    guessed from the calls): the program's, and those of a module of its own it uses"""
    from .llvm_native import compile_function, guess_kinds, native_options
    objs = _objects_dir()
    for st in body_stmts:                    # top-level functions with Int / Float / Bool parameters
        if not isinstance(st, A.FnDef):
            continue
        explicit = len(st.decorators or []) == 1 and native_options(st) is not None
        auto = not st.decorators and all(getattr(p, "type", None) is not None for p in st.params)   # (no parameters: too)
        guess = None
        if not explicit and not auto and os.environ.get("APSI_NATIVE_GUESS", "1") != "0":
            guess = guess_kinds(st, body_stmts, speculate=True)   # parameters without types: their likely
            auto = guess is not None                                 # types, checked per call
        spec = None
        if guess is not None and "?" in guess:   # parameters with no sign: Floats, and a second variant Ints
            spec = ["i" if x == "?" else x for x in guess]
            guess = ["f" if x == "?" else x for x in guess]
        if explicit or auto:
            # without @native the machine code is only a faster way to the same result: any error in it
            # (an Int past 64 bits, an index) runs the ordinary body instead, which behaves as apsi run
            nat = compile_function(st, objs, auto=not explicit, table=table, guess=guess)
            if spec is not None:
                alt = compile_function(st, objs, auto=True, table=table, guess=spec)
                if alt is not None and nat is None:
                    nat = alt
                elif alt is not None:
                    nat["alts"] = [alt]
                    add_obj(sources_out, alt["obj"])
            if nat is not None and guess is not None and "L" in nat["kinds"]:
                alt = compile_function(st, objs, auto=True, table=table, guess=["K" if x == "L" else x for x in guess])
                if alt is not None:       # the same lists holding Ints
                    nat["alts"] = (nat.get("alts") or []) + [alt]
                    add_obj(sources_out, alt["obj"])
            if nat is not None:
                nat["auto"] = not explicit
                g.llvm_natives[id(st)] = nat
                add_obj(sources_out, nat["obj"])


def machine_code_parts(prog, g, sources_out, shaders=None):
    """The parts of a program that run as machine code in a build (sources_out: the object files they add), into g:
    @kernel SPIR-V (g.vk_shaders, from shaders(prog)), @gpu NPTX with a helper function per kernel for its loop's
    bounds (put before the function in prog.body; g.gpu_kernels), `parallel for` loops (g.native_loops) and
    @native / typed functions (g.llvm_natives). Without a build (sources_out None): none, the ordinary compiled
    code runs."""
    g.vk_shaders = shaders(prog) if sources_out is not None and shaders is not None else {}
    if sources_out is None or os.environ.get("APSI_NATIVE_LLVM", "1") == "0":
        return
    from .llvm_native import program_table
    table = program_table(prog.body)
    body = []
    if os.environ.get("APSI_GPU_KERNELS", "1") != "0":
        from . import gpu_kernels as GK
        for st in prog.body:                 # @gpu functions: their NPTX, and a helper for the loop's bounds
            if isinstance(st, A.FnDef) and GK.gpu_options(st) is not None:
                parts = GK.build_parts(st, table)
                if parts:
                    body.extend(p["helper"] for p in parts)
                    g.gpu_kernels[id(st)] = parts
            body.append(st)
        prog.body[:] = body
    if os.environ.get("APSI_NATIVE_LOOPS", "1") != "0":
        from . import native_loops as NL
        for lp in NL.parallel_loops(prog.body, table):    # parallel for in ordinary code: on every core
            nl = NL.compile_loop(lp, table, _objects_dir())
            if nl is not None:
                g.native_loops[id(lp)] = nl
                sources_out.extend(nl["objs"])
    g._natsrc = sources_out             # (the functions of the program's own modules: local_module)
    if os.environ.get("APSI_NATIVE_MODULES", "1") != "0":
        table.update(module_tables(prog.body, g.base_dir))   # mod.fn(...) and mod.K in machine code
    native_fns(prog.body, g, sources_out, table)


# ------------------------------------------------------------------------------------------------ a plan

class Parts:
    """what machine_code_parts fills in, for a plan (cgen.CGen has the same fields)"""

    def __init__(self, path):
        self.base_dir = os.path.dirname(os.path.abspath(path)) if path and not path.startswith("<") else os.getcwd()
        self.vk_shaders = {}
        self.gpu_kernels = {}
        self.llvm_natives = {}
        self.native_loops = {}
        self._natsrc = None


class Pieces:
    """The C pieces of a wrapper made on its own: its number is MARK, so the wrapper's names carry it."""

    def __init__(self, first=False):
        self.thunks = []
        self.mark = MARK
        self.native_support = not first


def tree(x):
    """A tree of apsi/parser.py in apsi/selfhost/parser.apsi's form: [kind, fields..., line, col]; a tuple is
    ["$t", ...], a sequence pattern ["$p", line, col, ...]; a unit is kept as its text."""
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


def _walk(nodes):
    from .hoist import _walk as w
    return w(nodes)


def plan(src, path, sources_out, shaders=None, vk_wrapper=None):
    """The machine-code parts of a build for apsic (None: there are none), their object files into sources_out.
    {"fns": {"name:line:col": {"kind": "native" | "gpu" | "vk", ...}}, "loops": {"line:col": {...}},
     "before": {"name:line:col": [trees of functions to put before it]}}"""
    prog = parse_own(src)
    if os.environ.get("APSI_HOIST_LOOPS", "1") != "0":
        from .hoist import hoist_loops
        hoist_loops(prog)
    g = Parts(path)
    machine_code_parts(prog, g, sources_out, shaders)
    fns, loops, before = {}, {}, {}
    for st in prog.body:
        if not isinstance(st, A.FnDef):
            continue
        key = f"{st.name}:{st.line}:{st.col}"
        vk = g.vk_shaders.get(id(st))
        gk = g.gpu_kernels.get(id(st))
        nat = g.llvm_natives.get(id(st))
        if vk is not None and vk_wrapper is not None:
            t = Pieces()
            vk_wrapper(t, st, vk)
            fns[key] = {"kind": "vk", "thunks": list(t.thunks)}
        elif gk is not None:
            t = Pieces()
            gpu_wrapper(t, st, gk)
            fns[key] = {"kind": "gpu", "thunks": list(t.thunks), "helpers": [p["helper"].name for p in gk]}
            before[key] = [tree(p["helper"]) for p in gk]
        elif nat is not None:
            t = Pieces()
            native_wrapper(t, st, nat)
            t1 = Pieces(True)
            native_wrapper(t1, st, nat)
            fns[key] = {"kind": "native", "thunks": list(t.thunks), "first": list(t1.thunks)}
    for n in _walk(prog.body):
        nl = g.native_loops.get(id(n)) if isinstance(n, A.For) else None
        if nl is not None:
            t = Pieces()
            native_loop_table(t, nl)
            loops[f"{n.line}:{n.col}"] = {"thunks": list(t.thunks), "names": nl["names"], "n": len(nl["variants"]),
                                          "red": nl["red"]}
    if not fns and not loops:
        return None
    return {"mark": MARK, "fns": fns, "loops": loops, "before": before}
