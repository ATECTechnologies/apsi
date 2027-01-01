"""Build an Apsi program into a native executable: Apsi -> C (cgen) -> machine code (ANX, Apsi's own)."""
import os
import shutil
import subprocess
import sys
import tempfile

from .cgen import compile_c, NativeError

RT = os.path.join(os.path.dirname(__file__), "rt")


def find_cc():
    """(no C compiler is used: ANX builds everything) the name kept for callers that ask"""
    return "anx"


class CheckError(NativeError):
    def __init__(self, err, src, path):
        errs = getattr(err, "errors", None) or [err]
        try:
            text = "\n".join(e.format(src, path) for e in errs)
        except Exception:                                # noqa: BLE001 - the plain message is still useful
            text = str(err)
        super().__init__(text)
        self.err, self.src, self.path = err, src, path


def _check_mark(src, path):
    """where a passed check of this source is noted: the source, Apsi's version, and the name, size and time of
    every .apsi file beside it (what it may import) - any change checks again"""
    import hashlib
    from .. import __version__
    h = hashlib.sha256(src.encode("utf-8", "surrogatepass") + b"\0" + __version__.encode())
    d = os.path.dirname(os.path.abspath(path))
    try:
        for f in sorted(os.listdir(d)):
            if f.endswith(".apsi"):
                st = os.stat(os.path.join(d, f))
                h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}".encode())
    except OSError:
        return None
    return os.path.join(_cache_root(), "checked", h.hexdigest()[:32])


def check(src, path):
    """The checker runs first, as for apsi run: a built program has no check errors. A source that passed before,
    unchanged with the files beside it, is not checked again (the checker loads the interpreter: most of a cached
    build's time)."""
    mark = _check_mark(src, path)
    if mark is not None and os.path.isfile(mark):
        return
    _check(src, path)
    if mark is not None:
        try:
            os.makedirs(os.path.dirname(mark), exist_ok=True)
            open(mark, "w").close()
        except OSError:
            pass


def _check(src, path):
    from ..checker import Checker
    from ..errors import ApsiError
    from ..interpreter import Interpreter, CheckFailed
    from ..parser import parse
    try:
        prog = parse(src)
        errs = Checker(Interpreter(), os.path.dirname(os.path.abspath(path))).check(prog)
    except ApsiError as e:
        raise CheckError(e, src, path)
    if errs:
        raise CheckError(CheckFailed(errs), src, path)


def _cache_root():
    base = os.environ.get("APSI_CACHE") or os.path.join(os.path.expanduser("~"), ".apsi", "cache")
    return os.path.join(base, "rt")


def perms_of_args(args):
    """The permissions an `apsi build --native` command line gives the program by default (as apsi run would):
    files and the network unless --sandbox (or the strict profile); --allow-net / --allow-env / --allow-ffi / --allow-all add theirs. Whoever runs the program
    can add more with the same flags."""
    bits = 0 if getattr(args, "sandbox", False) else 1
    if bits and getattr(args, "profile", None) not in ("strict", "sandbox"):
        bits |= 2                                     # (the internet is open by default, as on the Python host)
    if getattr(args, "allow_all", False) or getattr(args, "profile", None) == "developer":
        return 15
    for name, bit in (("allow_net", 2 | 16), ("allow_env", 4), ("allow_ffi", 8)):   # (16: the local network too)
        if getattr(args, name, None):
            bits |= bit
    return bits


def split_c(c, parts):
    """The program's C as translation units that compile side by side: [common declarations + the globals + main,
    functions …, functions …]. None when the C does not have the plain layout this needs (then it is one unit).
    The functions become external (hidden), the globals G / K / M are defined once and declared everywhere."""
    import re
    lines = c.split("\n")
    try:
        cut = lines.index("#include <stdint.h>")
        mi = lines.index("int main(int argc, char **argv) {")
    except ValueError:
        return None
    emb = "/* files built into the program (apsi build: the files it names) */"
    if emb in lines[cut + 1:mi]:                 # (the built-in files, just before main: they go with main)
        mi = lines.index(emb, cut + 1)
    head, body, main = lines[:cut + 1], lines[cut + 1:mi], lines[mi:]
    # the program's arrays: G K M, and MO (module objects of import "file" as m) - defined once, declared in
    # every unit (a unit of its own MO would give each part other module objects, and only one is a GC root)
    glob = [ln for ln in head if re.match(r"static (AV|char) (G|K|M|MO)\[\d+\];( +/\*.*\*/)?$", ln)]
    if len(glob) not in (3, 4):
        return None
    hid = "__attribute__((visibility(\"hidden\"))) " if os.name != "nt" else ""
    # the top level between the declarations and main: functions (the compiled ones, machine-code glue, helpers)
    # and one-line declarations. Each function becomes external (hidden) with a prototype; each declaration is a
    # prototype too, so a unit carries only the ones it uses
    protos = {re.match(r"static A_CC AV (\w+)\(", ln).group(1): hid + ln[len("static "):]
              for ln in head if ln.startswith("static A_CC AV ")}
    funcs, cur, depth = [], None, 0
    sig = re.compile(r"static ((?:A_CC |_Noreturn |inline )*[\w\* ]*?\b(\w+)\([^)]*\))\s*\{")
    for ln in body:
        if cur is not None:
            cur.append(ln)
            depth += ln.count("{") - ln.count("}")
            if depth <= 0:
                funcs.append(cur)
                cur = None
            continue
        if not ln.strip():
            continue
        if ln[0].isspace():
            return None
        m = sig.match(ln)
        if m:
            name = m.group(2)
            if name not in protos:
                protos[name] = hid + m.group(1) + ";"
            cur, depth = [ln], ln.count("{") - ln.count("}")
            if depth <= 0:
                funcs.append(cur)
                cur = None
            continue
        if ln.endswith(";") and "{" not in ln:
            names = re.findall(r"\b(\w+)\s*(?:\(|\[)", ln)
            key = names[0] if len(names) == 1 else ln
            protos[key] = ln
            continue
        return None                              # something else at the top level: keep one unit
    if cur is not None:
        return None
    # the arrays without their sizes, and in each unit only the prototypes it uses: a change elsewhere in the
    # program leaves a unit's text, and so its cached object, as it was
    base = [("extern " + re.sub(r"\[\d+\];.*$", "[];", ln[len("static "):])) if ln in glob else ln
            for ln in head if not ln.startswith("static A_CC AV ")]

    def with_protos(code_lines):
        text = "\n".join(code_lines)
        used = [p for name, p in protos.items() if (name == p or re.search(r"\b" + name + r"\b", text))]
        return base + used + code_lines

    defs = [ln[len("static "):] for ln in glob]
    unit0 = with_protos(defs + main)
    size = sum(len(f) for f in funcs)
    # at least one part per core, and parts of about 1500 lines: an edit rebuilds only the part it is in
    most = int(os.environ.get("APSI_ANX_PARTS_MAX", "64") or 64)   # (more, smaller parts: less memory each)
    parts = max(parts, min(most, size // 1500))
    per = max(1, size // max(1, parts) + 1)
    units, chunk, n = [], [], 0
    for f in funcs:
        f = [hid + f[0][len("static "):]] + f[1:]       # (hidden: seen by the other units, not outside)
        chunk += f
        n += len(f)
        if n >= per:
            units.append(with_protos(chunk))
            chunk, n = [], 0
    if chunk:
        units.append(with_protos(chunk))
    return ["\n".join(unit0)] + ["\n".join(u) for u in units]


LAST_NEEDS_PYTHON = None   # the last build calls a Python module (pyimport): apsi run uses the host for it
LAST_REPORT = []       # what the last build did: [(part, "rebuilt" | "from the cache", seconds)]


def build_report():
    """The last build in a few lines: what was rebuilt, what came from the cache, how long each part took."""
    if not LAST_REPORT:
        return ""
    w = max(len(p) for p, _, _ in LAST_REPORT)
    return "\n".join(f"  {p.ljust(w)}  {how:15} {sec:6.2f} s" for p, how, sec in LAST_REPORT)


EMBED_LIMIT = 256 * 1024 * 1024


def embed_files(src, path):
    """the files a program names in its string literals that exist beside it (images, data, levels): their
    relative names, as written, and their paths. APSI_EMBED=0 builds none in."""
    import re
    if os.environ.get("APSI_EMBED") == "0":
        return []
    here = os.path.dirname(os.path.abspath(path))
    closed = _closed_to_reading(path)          # never built in what your policy closes to programs, nor secrets
    found, seen, total = [], set(), 0
    for m in re.finditer(r'"([^"\\\n{}]{1,400})"|\'([^\'\\\n{}]{1,400})\'', src):
        name = (m.group(1) or m.group(2) or "").strip()
        if not name or name in seen or name.startswith(("http:", "https:", "/")) or ":" in name[:3]:
            continue
        full = os.path.normpath(os.path.join(here, name))
        if not full.startswith(here) or not os.path.isfile(full) or full == os.path.abspath(path):
            continue
        real = os.path.realpath(full)
        if any(real == r or real.startswith(r.rstrip(os.sep) + os.sep) for r in closed):
            continue
        size = os.path.getsize(full)
        if total + size > EMBED_LIMIT:
            continue
        if _written_by_program(src, name):        # (a file the program saves: its output, not its data)
            continue
        seen.add(name)
        total += size
        found.append((name.replace("\\", "/").lstrip("./") if name.startswith("./") else name.replace("\\", "/"), full))
    return found


_WRITERS = None


def _written_by_program(src, name):
    """the name is given to a function that writes files somewhere in the program (save_model("m.apsim", ...),
    write_text, open(..., "w")): the program makes that file, so it is not built in"""
    import re
    global _WRITERS
    if _WRITERS is None:
        _WRITERS = re.compile(r'(?:\b(?:save\w*|write\w*|export\w*|dump\w*|to_csv|to_json|to_file)\s*\(\s*|'
                              r'open\s*\(\s*)$')
    q = re.escape(name)
    for m in re.finditer(r'["\']' + q + r'["\']', src):
        before = src[max(0, m.start() - 48):m.start()]
        if _WRITERS.search(before):
            if not before.rstrip().endswith("open(") and not re.search(r"open\s*\(\s*$", before):
                return True
            rest = src[m.end():m.end() + 24]                 # open(name, "w" / "a" / "x" ...)
            if re.match(r'\s*,\s*(?:mode\s*=\s*)?["\'][^"\']*[wax+]', rest):
                return True
    return False


def _embed_object(files, windows):
    """the files as one object file of read-only data (symbols apsi_emb0, apsi_emb1, ...): no C text to parse, so
    a large file built in costs the time of copying it"""
    from ..native import x64 as X
    datas = []
    for i, (_name, full) in enumerate(files):
        with open(full, "rb") as fh:
            data = fh.read() + b"\0"
        datas.append((f"apsi_emb{i}", data, 16, False, False, True, [], False))
    return X._coff_full(b"", {}, {}, [], datas) if windows else X._elf_full(b"", {}, {}, [], datas)


def _embed_c_extern(files):
    out = ["/* files built into the program (apsi build: the files it names; the bytes in an object of their own) */"]
    for i, _f in enumerate(files):
        out.append(f"extern const unsigned char apsi_emb{i}[];")
    out.append("static const AEmbed apsi_embedded[] = {")
    for i, (name, full) in enumerate(files):
        esc = name.replace("\\", "\\\\").replace('"', '\\"')
        out.append(f'    {{"{esc}", apsi_emb{i}, {os.path.getsize(full)}}},')
    out.append("};")
    return "\n".join(out) + "\n"


def _closed_to_reading(path):
    """the folders no program may read: the secrets (keys, browser profiles, ...) and your policy's [protect] read"""
    from .. import security as S
    roots = [os.path.realpath(r) for r in S.secret_read_roots()]
    try:
        pol = S.apply_policy_files(S.Policy.profile("standard", os.path.dirname(os.path.abspath(path))), path)
        roots += [os.path.realpath(r) for r, _src in getattr(pol, "no_read", [])]
    except Exception:                             # noqa: BLE001 - a policy file with errors: the run reports it
        pass
    return roots


def _embed_c(files):
    """C for the files: each one a string of octal escapes, and the table a_embed_register gets at start-up"""
    out = ["/* files built into the program (apsi build: the files it names) */"]
    for i, (name, full) in enumerate(files):
        data = open(full, "rb").read()
        out.append(f"static const unsigned char apsi_emb{i}[{len(data) + 1}] =")
        for k in range(0, len(data), 96):
            out.append('    "' + "".join(f"\\{b:03o}" for b in data[k:k + 96]) + '"')
        if not data:
            out.append('    ""')
        out[-1] += ";"
    out.append("static const AEmbed apsi_embedded[] = {")
    for i, (name, full) in enumerate(files):
        esc = name.replace("\\", "\\\\").replace('"', '\\"')
        out.append(f'    {{"{esc}", apsi_emb{i}, {os.path.getsize(full)}}},')
    out.append("};")
    return "\n".join(out) + "\n"


def build(path, out=None, opt="-O3", keep_c=False, target=None, perms=None):
    """an executable of the program at path (its path); target: another system's (a cross build), for this build
    only - the process builds for its own system again afterwards"""
    if not target:
        return _build(path, out, opt, keep_c, target, perms)
    from . import anx_build as AB
    keep_env = {k: os.environ.get(k) for k in ("APSI_TARGET", "APSI_ANX_TARGET", "APSI_ANX_ARCH")}
    keep = (AB.TARGET, AB.ARCH)
    try:
        return _build(path, out, opt, keep_c, target, perms)
    finally:
        AB.set_target(keep[0], keep[1])
        for k, v in keep_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _build(path, out, opt, keep_c, target, perms):
    import time as _t
    LAST_REPORT.clear()
    if target:
        os.environ["APSI_TARGET"] = target       # the machine code of native functions: for the target's processor
        if True:
            from . import anx_build as AB
            if AB.target_os(target):
                AB.set_target(AB.target_os(target), "aarch64" if target.lower().startswith(("aarch64", "arm64"))
                              else "x86_64")          # (their object format too: ELF, or COFF for Windows)
    t0 = _t.perf_counter()
    src = open(path, encoding="utf-8").read()
    extra = []
    if os.environ.get("APSI_FRONTEND", "python") == "selfhost":
        # the self-hosted front-end (apsi/selfhost: Apsi's front-end written in Apsi) checks and writes the C
        from .selfhost import front
        c, extra = front(path, src)
        LAST_REPORT.append(("check + C code (self-hosted)", "rebuilt", _t.perf_counter() - t0))
    else:
        check(src, path)
        LAST_REPORT.append(("check", "rebuilt", _t.perf_counter() - t0))
        t0 = _t.perf_counter()
        c = compile_c(src, path, extra)
    global LAST_NEEDS_PYTHON
    LAST_NEEDS_PYTHON = c[len("/* apsi: needs-python "):c.index(" */")] if c.startswith("/* apsi: needs-python ") \
        else None                       # apsi run gives such a program to the Python host
    if LAST_REPORT[-1][0] == "check":
        LAST_REPORT.append(("C code", "rebuilt", _t.perf_counter() - t0))
    from .csource import with_symbol_table
    c = with_symbol_table(c, extra)                 # cload(): the built-in C functions by name
    # (each rewrite is anchored at a line start: a program's string constants are one-line C literals, and a
    # program can hold C code as text - the self-hosted compiler does)
    init = "\n    a_init(argc, argv);\n"
    if perms is not None:                       # the permissions the program starts with
        c = c.replace(init, f"\n    a_perm = {int(perms)};{init}", 1)
    emb = embed_files(src, path)                # the files it names, built in: one file to hand over
    if emb and init in c and "\nint main(" in c:
        main_at = c.index("\nint main(") + 1
        win_t = ("windows" in target or "mingw" in target) if target else \
            (os.environ["APSI_ANX_TARGET"].lower().startswith("win") if os.environ.get("APSI_ANX_TARGET") else os.name == "nt")
        mac_t = bool(target) and any(w in target.lower() for w in ("darwin", "macos", "apple")) or \
            (not target and not os.environ.get("APSI_ANX_TARGET") and sys.platform == "darwin")
        anx = True
        obj_ok = anx and not mac_t and (not target or not target.lower().startswith(("aarch64", "arm64")))
        if obj_ok:
            import tempfile as _tf
            ed = _tf.mkdtemp(prefix="apsi-embed-")
            eo = os.path.join(ed, "embedded.obj" if win_t else "embedded.o")
            with open(eo, "wb") as fh:
                fh.write(_embed_object(emb, win_t))
            extra.append(eo)
            c = c[:main_at] + _embed_c_extern(emb) + c[main_at:]
        else:
            c = c[:main_at] + _embed_c(emb) + c[main_at:]
        c = c.replace(init, f"\n    a_embed_register(apsi_embedded, {len(emb)});{init}", 1)
        LAST_REPORT.append((f"files built in: {len(emb)} ({sum(os.path.getsize(f) for _, f in emb) // 1024} KB)",
                            "note", 0.0))
    # the system the program is for: the target asked for, else APSI_ANX_TARGET, else this one (a Linux or macOS
    # program built on Windows has no .exe; a Windows program built elsewhere has one)
    if target:
        for_windows = "windows" in target or "mingw" in target
    elif os.environ.get("APSI_ANX_TARGET"):
        for_windows = os.environ["APSI_ANX_TARGET"].lower().startswith("win")
    else:
        for_windows = os.name == "nt"
    if out is None:
        out = os.path.splitext(path)[0] + (".exe" if for_windows else "")
    if for_windows and not out.lower().endswith(".exe"):
        out += ".exe"                       # Windows runs programs by their .exe name
    elif not for_windows and out.lower().endswith(".exe") and os.name == "nt":
        out = out[:-4]
    work = tempfile.mkdtemp(prefix="apsi-native-")
    cfile = os.path.join(work, "program.c")
    with open(cfile, "w", encoding="utf-8") as f:
        f.write(c)
    if keep_c:
        shutil.copy(cfile, os.path.splitext(out)[0] + ".c")
    # Apsi's own tools only: ANX C, ANX x64, ANX's linker (no other compiler, ever)
    if os.environ.get("APSI_GPU_EMU_BUILD"):
        shutil.rmtree(work, ignore_errors=True)
        raise NativeError("the card emulated on host threads (APSI_GPU_EMU_BUILD) is not built by ANX yet")
    if True:
        from . import anx_build as AB
        why = AB.supported(target)
        if why is None and target:
            AB.set_target(AB.target_os(target), "aarch64" if target.lower().startswith(("aarch64", "arm64"))
                          else "x86_64")                    # (a cross build: another system's program)
        if why is None:
            import hashlib
            t0 = _t.perf_counter()
            try:
                rt_objs = AB.runtime_objects(_cache_root(), LAST_REPORT)
                key = hashlib.sha256(c.encode() + opt.encode() + "|".join(rt_objs).encode() + b"".join(
                    open(x, "rb").read() for x in extra if os.path.isfile(x))).hexdigest()[:24]
                cached = os.path.join(_cache_root(), "programs", "anx-" + key)
                if os.path.isfile(cached):
                    shutil.copy2(cached, out)
                    LAST_REPORT.append(("program and link (ANX)", "from the cache", _t.perf_counter() - t0))
                else:
                    # (machine-code objects only; or a program so large that one unit would not fit in memory:
                    # 266k lines of C took more than 8 GB in one piece, under 1 GB in 61)
                    plain = all(x.lower().endswith((".o", ".obj")) for x in extra) or \
                        c.count("\n") > 50000 or os.environ.get("APSI_ANX_SPLIT") == "1"
                    units = None if not plain or c.count("\n") < 2500 else split_c(c, max(2, min(16, os.cpu_count() or 2)))
                    AB.build_exe(cfile, out, extra, _cache_root(), LAST_REPORT, units, quick=opt != "-O3")
                    LAST_REPORT.append(("program and link (ANX)", "rebuilt", _t.perf_counter() - t0))
                    _keep(out, cached)
                shutil.rmtree(work, ignore_errors=True)
                return out
            except AB.AnxUnsupported as e:
                why = str(e)
        shutil.rmtree(work, ignore_errors=True)         # (Apsi's own tools, or nothing: no other compiler instead)
        raise NativeError(f"ANX cannot build this: {why}")
    shutil.rmtree(work, ignore_errors=True)
    raise NativeError(f"ANX cannot build this: {why}")


def _publish(tmp, final):
    """Put a finished file in place. On Windows a file another build is reading cannot be replaced: when it is
    already there (the same content, made by that build) the new copy is dropped; otherwise try again briefly."""
    import time as _time
    for k in range(20):
        try:
            os.replace(tmp, final)
            return
        except PermissionError:
            if os.path.isfile(final):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return
            _time.sleep(0.05 * (k + 1))
    os.replace(tmp, final)


def _keep(path, cached):
    try:
        os.makedirs(os.path.dirname(cached), exist_ok=True)
        tmp = cached + f".{os.getpid()}.tmp"
        shutil.copy2(path, tmp)
        os.replace(tmp, cached)                     # whole or not at all: safe with builds running side by side
    except OSError:
        pass


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="apsi build")
    p.add_argument("file")
    p.add_argument("-o", "--out")
    p.add_argument("--emit-c", action="store_true", help="also write the generated C next to the output")
    p.add_argument("--target", help="a clang target triple, e.g. x86_64-pc-windows-msvc")
    p.add_argument("-O", dest="opt", default="3")
    a = p.parse_args(argv)
    try:
        out = build(a.file, a.out, "-O" + a.opt, a.emit_c, a.target)
    except CheckError as e:
        from ..cli import _report
        _report(e.err, e.src, e.path)
        return 1
    except NativeError as e:
        print(f"apsi build: {e}", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
