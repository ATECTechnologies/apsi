"""apsi build with nothing but Apsi: the generated C goes through ANX C (apsi/anxc), ANX's x86-64 code generator
(apsi/native/x64.py) and ANX's linker (apsi/anxld). No C compiler, no LLVM, no system linker.

    Apsi program -> cgen -> C -> ANX C -> IR -> ANX x64 -> object ----+
    runtime C sources (once, cached) -> ANX C -> ANX x64 -> objects --+-> ANX linker -> executable

The other ways stay available, chosen explicitly: APSI_BACKEND=c (the C compiler, as before) or the LLVM paths.
Where ANX does not reach yet (another operating system or processor, C++ sources) apsi build says so, and uses the
C compiler only when one is there."""
import hashlib
import os
import subprocess
import sys

RT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rt")
ANX = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPPORT = os.path.join(ANX, "anxc", "support", "anx_support.c")
RT_SRC = ["apsi_rt.c", "apsi_tensor.c", "apsi_gpu.c", "apsi_gemm.c", "apsi_gemm_avx.c", "apsi_gemm_avx1.c"]
LIBC = os.path.join(RT, "libc")                       # Apsi's own C library (Linux x86-64): a static program


class AnxUnsupported(Exception):
    """ANX cannot build this here (yet): the reason"""


_ROSETTA = []


def rosetta():
    """an Apple silicon Mac runs x86-64 programs (Rosetta 2 is installed)"""
    if not _ROSETTA:
        ok = os.environ.get("APSI_ANX_ROSETTA") == "1"
        if not ok and sys.platform == "darwin":
            try:
                ok = subprocess.run(["/usr/bin/arch", "-x86_64", "/usr/bin/true"], capture_output=True,
                                    timeout=20).returncode == 0
            except (OSError, subprocess.SubprocessError):
                ok = False
        _ROSETTA.append(ok)
    return _ROSETTA[0]


def supported(target=None):
    """None when ANX builds for this machine, else why not"""
    import platform
    if target:
        if target_os(target) is None:
            return f"target {target}: ANX writes x86-64 Linux, Windows and macOS programs so far (ARM64 is next)"
        return None
    if sys.platform not in ("linux", "win32", "darwin"):
        return f"{sys.platform}: ANX's linkers write ELF (Linux), PE (Windows) and Mach-O (macOS)"
    mach = platform.machine().lower()
    if sys.platform == "darwin" and mach == "arm64":
        if ARCH == "aarch64" or rosetta():
            return None                                     # (arm64 programs; with APSI_ANX_ARCH=x86_64 Rosetta 2's)
        return ("APSI_ANX_ARCH=x86_64 on an arm64 Mac needs Rosetta 2 - install it once with "
                "`softwareupdate --install-rosetta --agree-to-license`")
    if mach in ("aarch64", "arm64") and sys.platform.startswith("linux"):
        return None                                         # (ANX for ARM64: a64.py, elf_a64.py)
    if mach not in ("x86_64", "amd64"):
        return f"{platform.machine()}: ANX writes x86-64 and ARM64 (Linux) programs"
    return None


def _tool_hash():
    """the ANX sources: a change to the compiler rebuilds what it compiled"""
    def same_as_host(k, v):                               # (APSI_ANX_TARGET=linux on Linux is no cross build)
        return (k == "APSI_ANX_TARGET" and v == HOST) or (k == "APSI_ANX_ARCH" and v == _HOST_ARCH)
    h = hashlib.sha256("".join(f"{k}={v};" for k, v in sorted(os.environ.items())
                               if ((k.startswith("APSI_X64_") and k not in ("APSI_X64_FNCACHE", "APSI_X64_JOBS", "APSI_X64_SPAWN")) or k in ("APSI_PORTABLE", "APSI_ANX_TARGET", "APSI_ANX_ARCH"))
                               and not same_as_host(k, v)).encode()
                       + (b"avx" if _avx() else b""))          # (the code generator's knobs, the processor)
    for d in (os.path.join(ANX, "anxc"), os.path.join(ANX, "native"), os.path.join(ANX, "anxld"), os.path.join(ANX, "ir")):
        for root, _, files in sorted(os.walk(d)):
            for f in sorted(files):
                if f.endswith((".py", ".h", ".c")):
                    with open(os.path.join(root, f), "rb") as fh:
                        h.update(f.encode() + fh.read())
    return h.hexdigest()[:16]


HOST = "windows" if sys.platform == "win32" else "macos" if sys.platform == "darwin" else "linux"
TARGET = os.environ.get("APSI_ANX_TARGET", HOST)       # (linux, windows or macos: another one is a cross build)
if TARGET not in ("linux", "windows", "macos"):
    TARGET = HOST
WINDOWS = TARGET == "windows"
MACOS = TARGET == "macos"
import platform as _pf
_HOST_ARCH = {"amd64": "x86_64", "arm64": "aarch64"}.get(_pf.machine().lower(), _pf.machine().lower())
ARCH = os.environ.get("APSI_ANX_ARCH") or _HOST_ARCH   # (Apple silicon: arm64 itself; APSI_ANX_ARCH=x86_64: Rosetta 2)


def target_os(target):
    """apsi build --target NAME -> the operating system ANX builds for (x86-64), or None"""
    t = (target or "").lower()
    if not t:
        return HOST
    if t.startswith(("aarch64", "arm64")):
        return "linux" if "linux" in t else "macos" if any(w in t for w in ("darwin", "macos", "apple")) else None
    if any(w in t for w in ("darwin", "macos", "apple")):
        return "macos"
    if any(w in t for w in ("windows", "mingw", "win64")):
        return "windows"
    if "linux" in t:
        return "linux"
    return None


def set_target(name, arch=None):
    """build for `name` (linux, windows or macos) from here on, this process and the compilers it starts"""
    global TARGET, WINDOWS, MACOS, ARCH
    if arch:
        ARCH = arch
        if arch == _HOST_ARCH:
            os.environ.pop("APSI_ANX_ARCH", None)
        else:
            os.environ["APSI_ANX_ARCH"] = arch
    TARGET = name
    WINDOWS, MACOS = name == "windows", name == "macos"
    if name == HOST:
        os.environ.pop("APSI_ANX_TARGET", None)
    else:
        os.environ["APSI_ANX_TARGET"] = name


def _avx():
    """AVX for this machine's processor, as the C compiler's -march=native; APSI_PORTABLE=1: code for every x86-64"""
    if os.environ.get("APSI_PORTABLE") or os.environ.get("APSI_X64_AVX") == "0" or ARCH != "x86_64":
        return False
    if TARGET != HOST or MACOS:                             # (another machine; a Mac may run it under Rosetta 2)
        return os.environ.get("APSI_X64_AVX") == "1"
    from ..native import x64
    return x64.has_avx()


def compile_c_file(path, out, defines=None, quick=False):
    """one C file to an object (ELF, or COFF on Windows) with ANX C and ANX x64"""
    from ..anxc import compile_file
    from ..anxc.ctype import Target
    from ..native import x64
    d = dict(defines or {})
    if os.environ.get("APSI_GPU_EMU_BUILD") and (os.path.dirname(os.path.abspath(path)) == RT or
                                                 os.path.abspath(path) == SUPPORT):
        d.update(APSI_GPU_EMU_BUILD=1, APSI_EMU=1, APSI_CHECK_DEV=1)   # (tests: the card on host threads)
    if _avx():
        d.setdefault("__AVX__", 1)                          # (what the code is made for, as -march=native says)
    if WINDOWS:
        d.setdefault("APSI_MS_ABI", 1)                      # (the runtime's own functions in Windows' convention)
    if ARCH == "aarch64":                                   # ANX for ARM64 (apsi/native/a64.py)
        from ..native import a64
        m = compile_file(path, target=Target(TARGET, "aarch64"),
                         include_dirs=[RT, os.path.dirname(os.path.abspath(path))], defines=dict(defines or {}))
        exported = {f.name: f.name for f in m.functions if f.blocks and f.linkage not in ("internal", "private")}
        obj = a64.compile_module(m, exported, c_code=True, apple=MACOS)
        tmp = out + f".{os.getpid()}.tmp"
        with open(tmp, "wb") as fh:
            fh.write(obj)
        os.replace(tmp, out)
        return out
    tgt = Target(TARGET) if TARGET != "linux" else None
    inc = [RT, os.path.dirname(os.path.abspath(path))]
    m = compile_file(path, target=tgt, include_dirs=inc, defines=d)
    exported = {f.name: f.name for f in m.functions if f.blocks and f.linkage not in ("internal", "private")}
    old = os.environ.get("APSI_X64_PICK")
    old_big = os.environ.get("APSI_X64_BIG")
    if quick:                                       # the runtime: one code shape per function (compiled once)
        os.environ["APSI_X64_PICK"] = "0"
        # ... but every optimising pass on all but its very longest functions: it is built once per machine and
        # version and runs in every program (word counting 25% faster, sorting 11%, on the 2-core test machine)
        if old_big is None:
            os.environ["APSI_X64_BIG"] = "20000"
    try:
        obj = x64.compile_module(m, exported, fmt="coff" if WINDOWS else "elf", fma=x64.has_fma(), avx=_avx(),
                                 c_code=True, src={"path": path, "target": tgt, "include_dirs": inc, "defines": d})
    finally:
        if quick:
            if old is None:
                os.environ.pop("APSI_X64_PICK", None)
            else:
                os.environ["APSI_X64_PICK"] = old
            if old_big is None:
                os.environ.pop("APSI_X64_BIG", None)
    tmp = out + f".{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(obj)
    os.replace(tmp, out)
    return out


def _runtime_plan(cache_root):
    """(objects, [(source, object) still to compile]) of the runtime for the current target"""
    h = hashlib.sha256(_tool_hash().encode() + (b"gpu-emu" if os.environ.get("APSI_GPU_EMU_BUILD") else b""))
    own_libc = static_target()
    dirs = [RT] + ([LIBC] if own_libc else [])
    for dr in dirs:
        for f in sorted(os.listdir(dr)):
            if f.endswith((".c", ".h")):
                with open(os.path.join(dr, f), "rb") as fh:
                    h.update(f.encode() + fh.read())
    d = os.path.join(cache_root, "anx-rt-" + h.hexdigest()[:16])
    os.makedirs(d, exist_ok=True)
    srcs = [os.path.join(RT, s) for s in RT_SRC] + [SUPPORT]
    if os.environ.get("APSI_GPU_EMU_BUILD"):
        srcs.append(os.path.join(RT, "kernels.c"))            # (the card's kernels, for the processor)
    if own_libc:
        srcs += libc_sources()
    outs = [os.path.join(d, ("libc_" if os.path.dirname(s) == LIBC else "") + os.path.splitext(os.path.basename(s))[0] + ".o")
            for s in srcs]
    return outs, [(s, o) for s, o in zip(srcs, outs) if not os.path.isfile(o)]


def static_target():
    """programs for this target are built with Apsi's own C library: Linux x86-64 (linked statically) and Windows
    x64 (win_crt.c and the portable files: no ucrtbase.dll)"""
    return ARCH == "x86_64" and (WINDOWS or (TARGET == "linux" and not MACOS))


# Apsi's own C library for Windows: the portable files and win_crt.c (the rest of the folder is Linux's)
WIN_LIBC = ("math.c", "string.c", "stdlib.c", "time.c", "win_crt.c")


def libc_sources(windows=None):
    """the C library's files for the target (wasm_rt.c: apsi build --wasm only)"""
    windows = WINDOWS if windows is None else windows
    names = sorted(f for f in os.listdir(LIBC) if f.endswith(".c") and not f.startswith("wasm_"))
    if windows:
        return [os.path.join(LIBC, f) for f in names if f in WIN_LIBC]
    return [os.path.join(LIBC, f) for f in names if not f.startswith("win_")]


# what a program may load from the system while it runs (a GPU driver, zlib, SQLite, ALSA, Vulkan, X11,
# a C library through cload): such a program is linked dynamically, as the system's libraries need its C library
# ("needs-system gpu": cgen.needs_gpu, the program's own code names the GPU; "gpu" and "cuda" are in the prelude of
# every program, so those words in the C said nothing)
_NEEDS_SYSTEM = ("dlopen(", "a_gpu_", "apsi: needs-system", "cload", "a_module(\"gfx\"", "a_module(\"audio\"",
                 "a_module(\"sqlite", "a_module(\"db\"")      # (Vulkan / X11, libasound behind a sound server, SQLite)


def wants_static(c_texts):
    mode = os.environ.get("APSI_LINK", "").lower()
    if mode in ("static", "dynamic"):
        return mode == "static"
    return static_target() and not any(m in t for t in c_texts for m in _NEEDS_SYSTEM)


def prune_cache(cache_root, keep_runtimes=4, max_bytes=2 << 30):
    """The cache stays small: the newest few runtimes (one per ANX version and system) are kept, and of the
    program parts and programs the most recently used up to max_bytes. Run after a new runtime is built."""
    import shutil
    try:
        rts = sorted((os.path.join(cache_root, d) for d in os.listdir(cache_root) if d.startswith("anx-rt-")),
                     key=os.path.getmtime, reverse=True)
    except OSError:
        return
    for d in rts[keep_runtimes:]:
        shutil.rmtree(d, ignore_errors=True)
    files = []
    for sub in ("anx-units", "programs"):
        root = os.path.join(cache_root, sub)
        if os.path.isdir(root):
            for f in os.listdir(root):
                p = os.path.join(root, f)
                try:
                    st = os.stat(p)
                    files.append((st.st_atime if st.st_atime > st.st_mtime else st.st_mtime, st.st_size, p))
                except OSError:
                    pass
    total = sum(sz for _, sz, _ in files)
    for _, sz, p in sorted(files):                          # the least recently used first
        if total <= max_bytes:
            break
        try:
            os.remove(p)
            total -= sz
        except OSError:
            pass


class _FileLock:
    """One process at a time (builds started side by side share one runtime build instead of each compiling it)."""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def __enter__(self):
        self.fh = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                while True:
                    try:
                        msvcrt.locking(self.fh.fileno(), msvcrt.LK_LOCK, 1)
                        break
                    except OSError:                     # LK_LOCK gives up after 10 s: keep waiting
                        continue
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass                                        # no locking here: build anyway (the writes are atomic)
        return self

    def __exit__(self, *exc):
        try:
            if os.name == "nt":
                import msvcrt
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
        except (ImportError, OSError):
            pass
        self.fh.close()
        return False


def runtime_objects(cache_root, report=None):
    """the runtime compiled by ANX once (side by side, one process per file) and kept by its sources and ANX's;
    builds that start at the same time wait for the first one instead of compiling the runtime again"""
    outs, todo = _runtime_plan(cache_root)
    if not todo and report is not None:
        report.append((f"runtime ({len(outs)} objects, ANX)", "from the cache", 0.0))
    if todo:
        with _FileLock(os.path.join(os.path.dirname(outs[0]), ".building")):
            outs, todo = _runtime_plan(cache_root)          # another process may have built it meanwhile
            if todo:
                if report is not None:
                    report.append(("runtime (ANX, once)", "building", 0.0))
                try:
                    _compile_many(todo, quick=True)
                except AnxUnsupported as e:
                    raise AnxUnsupported(f"the runtime does not compile with ANX yet: {e}")
                prune_cache(cache_root)
            elif report is not None:
                report.append((f"runtime ({len(outs)} objects, ANX)", "from the cache", 0.0))
    return outs


def warm(cache_root, targets=None):
    """the runtime for several systems at once (linux, windows, macos), every file of every one side by side: the
    first build for each system is then only the program's own code. Returns {target: seconds or error}"""
    import time as _t
    host_target, host_arch = TARGET, ARCH
    jobs = []
    try:
        for t in targets or [TARGET]:
            set_target(t, host_arch)
            _, todo = _runtime_plan(cache_root)
            env = {k: v for k, v in os.environ.items() if k in ("APSI_ANX_TARGET", "APSI_ANX_ARCH")}
            jobs += [(src, obj, dict(env, APSI_ANX_TARGET=t)) for src, obj in todo]
    finally:
        set_target(host_target, host_arch)
    t0 = _t.time()
    if jobs:
        # the biggest files first: the run ends when the longest one does
        jobs.sort(key=lambda j: -os.path.getsize(j[0]))
        _compile_many(jobs, quick=True)
    return _t.time() - t0, len(jobs)


def _link_outside(tool, objects, out):
    """Link with another program (APSI_ANX_LD): the ANX linker built as a native program reads a JSON file of
    {objects, out, entry, export_all} - the step that lets builds run without Python's linker."""
    import json
    import subprocess
    import tempfile
    from ..anxld import LinkError
    fd, args = tempfile.mkstemp(suffix=".json", prefix="anx-ld-")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump({"objects": list(objects), "out": out, "libs": None, "entry": "main", "export_all": True}, fh)
        r = subprocess.run([tool, args], capture_output=True, text=True)
        if r.returncode != 0:
            raise LinkError(f"{tool}: {(r.stderr or r.stdout).strip()}")
    finally:
        os.unlink(args)


def _compile_many(jobs, quick=False):
    """[(C file, object[, extra environment])] compiled side by side, one process each (as many at once as there
    are cores)"""
    if len(jobs) == 1 and len(jobs[0]) == 2 and os.environ.get("APSI_ANX_INPROC", "1") != "0":
        # one file for this machine: compiled here (a new process would cost a second Python start, ~0.2 s)
        try:
            compile_c_file(jobs[0][0], jobs[0][1], quick=quick)
            return
        except AnxUnsupported:
            raise
        except Exception as e:                              # noqa: BLE001 - reported as the process would
            raise AnxUnsupported(f"{os.path.basename(jobs[0][0])}: {type(e).__name__}: {e}")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(ANX) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    width = max(1, os.cpu_count() or 1)
    if os.environ.get("APSI_ANX_PROCS", "").isdigit() and int(os.environ["APSI_ANX_PROCS"]) > 0:
        width = min(width, int(os.environ["APSI_ANX_PROCS"]))   # (at most this many at once: large programs on
    if "APSI_X64_JOBS" not in os.environ:                        # small memory)                   # (each file's functions side by side too: the
        env["APSI_X64_JOBS"] = str(max(1, width // max(1, min(len(jobs), width))))   # processors shared out)
    import tempfile
    import time
    # the largest files first, and a free processor takes the next file as soon as any one is done (waiting for
    # the oldest instead left a processor idle while the longest file compiled: a 1,000-case program 51 s -> see
    # CHANGELOG)
    def size(job):
        try:
            return os.path.getsize(job[0])
        except OSError:
            return 0
    errs, full, running, todo = [], [], [], sorted(jobs, key=size, reverse=True)
    while todo or running:
        while todo and len(running) < width:
            job = todo.pop(0)
            src, obj = job[0], job[1]
            e = dict(env, **job[2]) if len(job) > 2 else env
            if len(job) > 2 and job[2].get("APSI_ANX_TARGET") == HOST:
                e.pop("APSI_ANX_TARGET", None)
            cmd = [sys.executable, "-m", "apsi.aot.anx_build", "compile", src, obj] + (["quick"] if quick else [])
            log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")   # (a file: a pipe that
            running.append((src, subprocess.Popen(cmd, env=e, stdout=subprocess.DEVNULL, stderr=log), log))   # fills stops it)
        done = next((r for r in running if r[1].poll() is not None), None)
        if done is None:
            time.sleep(0.01)
            continue
        running.remove(done)
        src, p, log = done
        log.seek(0)
        err = log.read()
        log.close()
        if p.returncode != 0:
            lines = [ln for ln in err.strip().splitlines() if ln.strip()]
            errs.append(f"{os.path.basename(src)}: {lines[-1] if lines else 'exit code %d' % p.returncode}")
            full.append(f"== {src}\n{err}")
    if errs:
        log = os.path.join(os.path.dirname(jobs[0][1]) if jobs else ".", "anx-errors.log")
        try:
            with open(log, "w", encoding="utf-8") as fh:
                fh.write("\n".join(full))
            errs.append(f"(the whole reports: {log})")
        except OSError:
            pass
        raise AnxUnsupported("; ".join(errs))


def _is_libc(path):
    return os.path.basename(path).startswith("libc_")


def build_exe(cfile, out, extra, cache_root, report=None, units=None, quick=False):
    """the program's C (and any C files it cload()s) to an executable, ANX only. units: the program's C split
    into translation units (aot/build.split_c): compiled in parallel, each object kept by its text"""
    from ..anxld import link, LinkError
    ready = [f for f in extra if f.lower().endswith((".o", ".obj"))]   # (ANX x64's own: the @native functions)
    extra = [f for f in extra if f not in ready]
    for f in extra:
        if not f.lower().endswith(".c"):
            raise AnxUnsupported(f"{os.path.basename(f)}: ANX C compiles C, not C++ (yet)")
    rt = runtime_objects(cache_root, report)
    work = os.path.dirname(cfile)
    srcs = []
    if units:
        for i, u in enumerate(units):
            p = os.path.join(work, f"unit{i}.c")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(u)
            srcs.append(p)
    else:
        srcs.append(cfile)
    tool = _tool_hash()
    rt_dir = os.path.join(ANX, "aot", "rt")              # (the headers the parts include: part of their text)
    for f in sorted(os.listdir(rt_dir)):
        if f.endswith(".h"):
            with open(os.path.join(rt_dir, f), "rb") as fh:
                tool += hashlib.sha256(fh.read()).hexdigest()[:8]
    root = os.path.join(cache_root, "anx-units")
    os.makedirs(root, exist_ok=True)
    objs, jobs = [], []
    for s_ in srcs + list(extra):
        with open(s_, "rb") as fh:
            key = hashlib.sha256(tool.encode() + (b"q" if quick else b"") + fh.read()).hexdigest()[:24]
        o = os.path.join(root, key + ".o")
        objs.append(o)
        if not os.path.isfile(o):
            jobs.append((s_, o))
    if report is not None and len(srcs) > 1:
        report.append((f"program: {len(srcs)} parts in parallel", f"{len([j for j in jobs if j[0] in srcs])} rebuilt, "
                       f"{len(srcs) - len([j for j in jobs if j[0] in srcs])} cached", 0.0))
    _compile_many(jobs, quick=quick)
    try:
        if ARCH == "aarch64" and not MACOS and not WINDOWS:
            from ..anxld import elf_a64
            elf_a64.link(objs + ready + rt, out)
        elif MACOS:
            from ..anxld import macho
            macho.link(objs + ready + rt, out)
        elif WINDOWS:
            from ..anxld import pe, winobj
            pe.link(objs + ready + rt + [("setjmp.obj", winobj.object_bytes())], out,
                    exports=pe.dll_exports(cache=os.path.join(cache_root, "anx-dll-exports.json")))
        elif os.environ.get("APSI_ANX_LD"):
            _link_outside(os.environ["APSI_ANX_LD"], objs + ready + [o for o in rt if not _is_libc(o)], out)
        else:
            texts = []
            for s_ in srcs + list(extra):
                try:
                    if s_.lower().endswith((".o", ".obj", ".a")):       # (an object that loads a system library:
                        with open(s_, "rb") as fh:                       # Vulkan, X11 ... : a dynamic program)
                            texts.append("dlopen(" if b"dlopen\0" in fh.read() else "")
                        continue
                    with open(s_, encoding="utf-8", errors="replace") as fh:
                        texts.append(fh.read())
                except OSError:
                    pass
            if wants_static(texts):
                from ..anxld import elf_static, startobj
                elf_static.link(objs + ready + rt + [("start.o", startobj.object_bytes())], out)
            else:
                link(objs + ready + [o for o in rt if not _is_libc(o)], out)
    except LinkError as e:
        raise AnxUnsupported(str(e))
    return out


def main(argv):
    if argv[:1] == ["compile"]:
        compile_c_file(argv[1], argv[2], quick=len(argv) > 3 and argv[3] == "quick")
        return 0
    print("usage: python -m apsi.aot.anx_build compile FILE.c OUT.o [quick]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
