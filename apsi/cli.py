"""Command-line interface for the Apsi toolchain.

    apsi                      interactive REPL (or run a program piped on stdin)
    apsi FILE.apsi [ARGS]     run a program (same as `apsi run`)
    apsi -e "CODE"            evaluate code and print the result
    apsi TASK                 run a task from apsi.toml when TASK is not a command

`apsi help` / `apsi COMMAND --help` describe every command.
"""
import argparse
import contextlib
import io
import os
import sys
import time

from . import __version__, __label__
from .errors import ApsiError, CheckFailed

PERMS = ("python", "ffi", "net", "fs", "env")


def _sigpipe():
    try:
        import signal
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)   # `apsi run x | head` exits quietly
    except (AttributeError, ValueError):
        pass


def _utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _read(path):
    if path == "-":
        return sys.stdin.read()
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return fh.read()
    except OSError as e:
        print(f"apsi: cannot open '{path}': {e.strerror}", file=sys.stderr)
        raise SystemExit(2)


_COLOR = None


def _red(s):
    global _COLOR
    if _COLOR is None:
        from .repl import color_supported
        _COLOR = color_supported(sys.stderr)
    if not _COLOR:
        return s
    head, nl, rest = s.partition("\n")
    return f"\x1b[31m{head}\x1b[0m{nl}{rest}"


def _yellow(s):
    _red("")                                                  # (decides _COLOR)
    if not _COLOR:
        return s
    head, nl, rest = s.partition("\n")
    return f"\x1b[33m{head}\x1b[0m{nl}{rest}"


def _report(err, source, filename):
    if isinstance(err, CheckFailed):
        for e in err.errors:
            print(_red(e.format(source, filename)), file=sys.stderr)
        n = len(err.errors)
        print(f"\n{n} error{'s' if n != 1 else ''} found by the checker; nothing was run.", file=sys.stderr)
    else:
        print(_red(err.format(source, filename)), file=sys.stderr)


def _backend():
    try:
        from .aot.llvm_native import backend_choice
        return backend_choice()
    except Exception:                                         # noqa: BLE001
        return os.environ.get("APSI_NATIVE_OBJ", "")


def _project_defaults(args):
    """Fill --profile / --allow-* from apsi.toml [run] when the command line does not set them."""
    if getattr(args, "_project_applied", False):
        return
    args._project_applied = True
    try:
        from .project import load_project, project_run_flags
        root, cfg = load_project()
    except SystemExit:
        return
    if not root:
        return
    profile, allow = project_run_flags(cfg)
    if profile and not getattr(args, "profile", None) and hasattr(args, "profile"):
        args.profile = profile
    for perm in allow:
        attr = "allow_" + perm.replace("-", "_")
        if hasattr(args, attr) and getattr(args, attr) is None:
            setattr(args, attr, "safe" if perm == "python" else ("*" if perm != "ffi" else True))


def _make_interp(args, program=None):
    from .interpreter import Interpreter
    from .security import policy_from_args
    if program and program != "-":
        _project_defaults(args)
    it = Interpreter(policy=policy_from_args(args, program if program != "-" else None))
    it.engine = getattr(args, "engine", None) or "compile"
    return it


def _limits(args):
    from .security import apply_limits
    for note in apply_limits(getattr(args, "max_memory", None), getattr(args, "timeout", None)):
        print(f"apsi: warning: {note}", file=sys.stderr)


def _profile_name(args):
    from .security import load_config
    if getattr(args, "allow_all", False):
        return "developer"
    if getattr(args, "sandbox", False):
        return "sandbox"
    return getattr(args, "profile", None) or load_config().get("profile", "standard")


def _guard(args, src, path):
    """Apsi Guard pre-run scan; returns False when the program must not run."""
    from .parser import parse
    from .guard import gate_program
    try:
        prog = parse(src, cache=path != "<stdin>")
    except ApsiError:
        return True          # syntax errors are reported by the normal run path
    ap = str(getattr(args, "allow_python", "") or "").lower()
    return gate_program(prog, src, path, _profile_name(args), trust=getattr(args, "trust", False),
                        python_all=ap in ("all", "unsafe") or bool(getattr(args, "allow_all", False)))


def _quiet_numpy_warnings():
    """NumPy's RuntimeWarnings name internal files; show each kind once, in Apsi's words."""
    import warnings
    import numpy as _np
    from . import interpreter  # noqa: F401 - its module setup (np.seterr ignore) first, then this thread warns
    _np.seterr(over="warn", divide="warn", invalid="warn", under="ignore")
    seen = set()

    def show(message, category, filename, lineno, file=None, line=None):
        if category is RuntimeWarning:
            msg = str(message).replace(" encountered in ", " in ")
            if msg not in seen:
                seen.add(msg)
                sys.stderr.write(f"apsi: note: {msg} — the result holds inf/nan; run with --fp-check to stop at "
                                 "the line where it happens\n")
            return
        sys.stderr.write(warnings.formatwarning(message, category, filename, lineno, line))
    warnings.showwarning = show


_HOST_ONLY = ("watch", "venv", "env_file", "fp_check", "native", "engine", "no_check", "time", "max_memory")


def _aot_wanted(args):
    """Apsi's own runtime (no Python at run time) is the default; the Python host runs the program with --python or
    APSI_RUN=python, for stdin, and for an option only the host has (--watch, --venv, --env-file, --fp-check,
    --native, --engine, --no-check, --time)."""
    if getattr(args, "python", False) or not args.file or args.file == "-":
        return False
    mode = os.environ.get("APSI_RUN", "").strip().lower()
    if mode in ("python", "host", "py"):
        return False
    if any(getattr(args, k, None) not in (None, False) for k in _HOST_ONLY if k != "engine"):
        return False
    if "@" in str(getattr(args, "allow_ffi", "") or ""):          # pinned libraries (lib@sha256) are checked by the host
        return False
    return getattr(args, "engine", None) is None               # --engine names a host engine: the host runs it


def _aot_key(args, entry, perms):
    import hashlib
    from . import __version__
    h = hashlib.sha256(f"{__version__}|{perms}|{entry}|{os.environ.get('APSI_FRONTEND', 'python')}|{os.environ.get('APSI_NATIVE_FAST', '0')}|{_backend()}".encode())
    pkg = os.path.dirname(os.path.abspath(__file__))
    for root, dirs, files in [w for d in ("aot", "selfhost", "native", "anxc", "anxld")
                                  for w in os.walk(os.path.join(pkg, d))]:
        # a changed runtime or compiler (the Python one or the self-hosted one): rebuild
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith((".c", ".h", ".apsi", ".py")):
                try:
                    st = os.stat(os.path.join(root, f))
                    h.update(f"{f}|{st.st_size}|{st.st_mtime_ns}".encode())
                except OSError:
                    pass
    base = os.path.dirname(entry)
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in ("node_modules", "__pycache__"))
        for f in sorted(files):
            if f.endswith((".apsi", ".c", ".cpp", ".h")):
                fp = os.path.join(root, f)
                h.update(fp.encode())
                with open(fp, "rb") as fh:
                    h.update(fh.read())
        if root.count(os.sep) - base.count(os.sep) >= 2:
            dirs[:] = []
    return h.hexdigest()[:24]


def _aot_explicit(args):
    """the run waits for ANX's build (the default: every run is ANX's machine code, from the first one);
    APSI_RUN=background: a first build longer than APSI_BUILD_WAIT seconds goes on in the background while the
    Python host runs this once"""
    if os.environ.get("APSI_RUN", "").strip().lower() == "background":
        return bool(getattr(args, "aot", False))
    return True


def _spawn(argv):
    import subprocess
    # run from the cache folder, not the program's: on Windows a folder that a process runs in cannot be removed
    # (a test's temporary folder, a project folder the user deletes) while the background build goes on
    exe = argv[2] if len(argv) > 2 else None
    cwd = os.path.dirname(os.path.abspath(exe)) if exe else None
    if cwd and not os.path.isdir(cwd):
        cwd = None
    env = dict(os.environ)
    pkg_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = pkg_parent + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    # a background build gives way to what the user runs now (a lower CPU priority): the full -O3 build of the last
    # program no longer competes with the quick build of the next one
    pre = (lambda: os.nice(10)) if hasattr(os, "nice") else None
    return subprocess.Popen([sys.executable, "-m", "apsi"] + argv, cwd=cwd, env=env, preexec_fn=pre,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True,
                            creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)) if os.name == "nt" else 0)


def _runtime_missing():
    """true when ANX's runtime for this machine is not compiled yet (the first run after an install or update)"""
    try:
        from .aot import anx_build as AB
        from .aot.build import _cache_root
        if AB.supported() is not None:
            return False
        return bool(AB._runtime_plan(_cache_root())[1])
    except Exception:                                  # noqa: BLE001 - then the usual path decides
        return False


def _run_aot(args):
    """Run the program as machine code built with Apsi's own runtime (no Python at run time). The build is cached
    until the program, its modules or Apsi change. The first run of a program builds it quickly (-O1) and runs it;
    a full -O3 build follows in the background and replaces it for the runs after. With APSI_RUN=background the
    first run waits for the build only APSI_BUILD_WAIT seconds (default 3) and is otherwise made on the Python host.
    Programs the native compiler cannot take (pyimport of a Python library, for example) run on the Python host
    (None is returned), and that is remembered until the program changes."""
    import subprocess
    import time
    if not os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "aot", "rt")):
        return None                         # Apsi packed in a zip (apsi build): no runtime sources to compile with
    from .aot.build import build, perms_of_args, CheckError, find_cc
    from .aot.cgen import NativeError
    from .compile_cache import cache_dir
    entry = os.path.abspath(args.file)
    if not os.path.isfile(entry):
        return None
    explicit = _aot_explicit(args)
    from .aot.anx_build import supported
    why = supported()
    if why is not None:                                        # (ANX does not build for this machine)
        if explicit:
            print(f"apsi run: this program needs the Python host ({why[:200]})", file=sys.stderr)
        return None
    perms = perms_of_args(args)
    try:
        key = _aot_key(args, entry, perms)
    except OSError:
        return None
    out_dir = os.path.join(cache_dir(), "aot", key)
    exe = os.path.join(out_dir, "program" + (".exe" if os.name == "nt" else ""))
    host = os.path.join(out_dir, "host")
    if os.path.exists(host):
        if explicit:
            with open(host, encoding="utf-8", errors="replace") as fh:
                why = (fh.read().splitlines() or [""])[0][:200]
            print(f"apsi run: this program needs the Python host ({why})", file=sys.stderr)
        return None
    if not os.path.exists(exe) and explicit and not getattr(args, "aot", False) and \
            os.environ.get("APSI_RUN", "").strip().lower() != "aot" and \
            os.environ.get("APSI_FIRST_RUN", "").lower() != "wait" and _runtime_missing():
        # the very first run after installing (or updating) Apsi: the runtime compiles once (about 15 s on two
        # cores); this run answers at once on the Python host and the build goes on in the background
        os.makedirs(out_dir, exist_ok=True)
        lock = os.path.join(out_dir, "building")
        rt_lock = os.path.join(os.path.dirname(out_dir), "runtime-building")   # one runtime build on the machine:
        try:                                                               # runs of other programs meanwhile
            fresh = any(time.time() - os.path.getmtime(f) < 900 for f in (lock, rt_lock) if os.path.exists(f))
        except OSError:                                                    # start none (each would compile
            fresh = False                                                  # the whole runtime and the memory)
        if not fresh:
            for f in (lock, rt_lock):
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write(str(os.getpid()))
            try:
                _spawn(["_aot_build", entry, exe, str(perms)])
            except OSError:
                pass
        return None
    if not os.path.exists(exe):
        os.makedirs(out_dir, exist_ok=True)
        if explicit:
            quick = exe + ".quick" + (".exe" if os.name == "nt" else "")
            try:
                build(entry, quick, opt="-O1", perms=perms)
                from .aot import build as _b
                if _b.LAST_NEEDS_PYTHON:
                    os.remove(quick)
                    raise NativeError(f"{_b.LAST_NEEDS_PYTHON} uses a Python module")
            except CheckError as e:
                _report(e.err, e.src, args.file)
                return 1
            except (NativeError, OSError) as e:
                with open(host, "w", encoding="utf-8") as fh:        # the Python host runs it from now on
                    fh.write(str(e)[:4000])
                print(f"apsi run: this program needs the Python host ({str(e).splitlines()[0][:200]})",
                      file=sys.stderr)
                return None
            from .aot.build import _publish
            _publish(quick, exe)
            try:                                                   # the full build, for the runs after this one
                _spawn(["_aot_full", entry, exe, str(perms)])
            except OSError:
                pass
        else:
            lock = os.path.join(out_dir, "building")
            proc = None
            try:
                fresh = time.time() - os.path.getmtime(lock) < 900
            except OSError:
                fresh = False
            if not fresh:                                          # one build at a time per program
                with open(lock, "w", encoding="utf-8") as fh:
                    fh.write(str(os.getpid()))
                try:
                    proc = _spawn(["_aot_build", entry, exe, str(perms)])
                except OSError:
                    return None
            try:
                wait = float(os.environ.get("APSI_BUILD_WAIT", "3"))
            except ValueError:
                wait = 3.0
            end = time.monotonic() + wait
            while not os.path.exists(exe):
                if os.path.exists(host) or time.monotonic() > end or (proc is not None and proc.poll() is not None
                                                                      and not os.path.exists(exe)):
                    return None                                    # the host runs it this time
                time.sleep(0.02)
    try:                                                           # run now: the cache keeps it longest
        with open(os.path.join(out_dir, "used"), "w", encoding="utf-8") as fh:
            fh.write("")
    except OSError:
        pass
    from .security import policy_env
    env = dict(os.environ, APSI_SHOW_FILE=entry + "\n" + args.file,   # errors name the program as it was given
               APSI_POLICY=policy_env(args, entry))              # the host's file / net / env rules, enforced natively
    limit = getattr(args, "timeout", None)
    secs = None
    if limit:
        from .security import parse_seconds
        secs = parse_seconds(limit)
    p = subprocess.Popen([exe] + list(args.args or []), env=env)
    _tie_to_this_process(p)
    try:
        import time as _time
        end = None if secs is None else _time.monotonic() + secs
        while True:                      # short waits: a Ctrl-C passed to this thread lands between them
            try:
                return p.wait(timeout=0.2 if end is None else max(0.0, min(0.2, end - _time.monotonic())))
            except subprocess.TimeoutExpired:
                if end is not None and _time.monotonic() >= end:
                    raise
    except subprocess.TimeoutExpired:                          # --timeout, as on the host
        p.kill()
        p.wait()
        sys.stderr.write(f"\napsi: time limit of {secs:g} s exceeded \u2014 program stopped\n")
        sys.stderr.flush()
        return 124
    except KeyboardInterrupt:                                  # Ctrl-C reached apsi: the program gets it too
        import signal as _sig
        try:
            if os.name != "nt":
                p.send_signal(_sig.SIGINT)
            p.wait(timeout=5)
        except (subprocess.TimeoutExpired, OSError):
            p.kill()
            p.wait()
        if p.returncode != 130:
            sys.stderr.write("\napsi: interrupted (Ctrl-C)\n")
            sys.stderr.flush()
        return 130


_JOB = None


def _tie_to_this_process(p):
    """Windows: the program ends when apsi run ends, however it ends (a killed apsi run leaves no program behind
    holding its port and console): a job object that kills what it holds when its last handle closes. POSIX: the
    program stays in apsi run's process group and gets its signals."""
    global _JOB
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        if _JOB is None:
            job = k32.CreateJobObjectW(None, None)

            class _Basic(ctypes.Structure):
                _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("LimitFlags", wintypes.DWORD),
                            ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t),
                            ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
                            ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

            class _Ext(ctypes.Structure):
                _fields_ = [("Basic", _Basic), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                            ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                            ("PeakJobMemoryUsed", ctypes.c_size_t)]
            info = _Ext()
            info.Basic.LimitFlags = 0x2000                         # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if not k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
                return
            _JOB = job
        h = k32.OpenProcess(0x0101, False, p.pid)                  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if h:
            k32.AssignProcessToJobObject(wintypes.HANDLE(_JOB), wintypes.HANDLE(h))
            k32.CloseHandle(wintypes.HANDLE(h))
    except Exception:                                              # noqa: BLE001 - the program still runs
        pass


def _aot_full(argv):
    """apsi _aot_full ENTRY EXE PERMS: the -O3 build that replaces the quick one (run in the background); then the
    cache of built programs is kept under its size limit."""
    from .aot.build import build
    entry, exe, perms = argv[0], argv[1], int(argv[2])
    tmp = exe + ".full" + (".exe" if os.name == "nt" else "")
    try:
        build(entry, tmp, opt="-O3", perms=perms)
        _swap_exe(tmp, exe)
    except Exception:                                              # noqa: BLE001 - the quick build stays
        try:
            os.remove(tmp)
        except OSError:
            pass
    try:
        _aot_prune(os.path.dirname(os.path.dirname(exe)), keep=os.path.dirname(exe))
    except OSError:
        pass
    return 0


def _swap_exe(new, exe):
    """Put the full build in place of the quick one. On Windows a running program cannot be replaced (the first run
    is usually still going when the background build ends), but it can be renamed: it is moved aside (removed by a
    later build once it has stopped) and the new one takes its name. Before, the quick -O1 build stayed for good."""
    try:
        os.replace(new, exe)
        return
    except PermissionError:
        if os.name != "nt":
            raise
    d = os.path.dirname(exe)
    old = exe + f".old{os.getpid()}"
    os.replace(exe, old)
    os.replace(new, exe)
    for f in os.listdir(d):                       # earlier ones that have stopped running
        if ".old" in f:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass


def _dir_size(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n


def _aot_prune(base, keep=None):
    """The built programs apsi run keeps (one folder each) stay under APSI_CACHE_MB (default 2048 MB) and
    APSI_CACHE_PROGRAMS (default 300): the ones run least recently go first. A folder that is being built is left."""
    try:
        limit_mb = float(os.environ.get("APSI_CACHE_MB", "2048"))
        limit_n = int(os.environ.get("APSI_CACHE_PROGRAMS", "300"))
    except ValueError:
        limit_mb, limit_n = 2048.0, 300
    entries = []
    for name in os.listdir(base):
        d = os.path.join(base, name)
        if not os.path.isdir(d) or os.path.abspath(d) == os.path.abspath(keep or ""):
            continue
        if os.path.exists(os.path.join(d, "building")):
            continue
        try:
            used = max(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d)) if os.listdir(d) else os.path.getmtime(d)
        except (OSError, ValueError):
            continue
        entries.append([used, d, _dir_size(d)])
    total = sum(e[2] for e in entries) + (_dir_size(keep) if keep else 0)
    count = len(entries) + (1 if keep else 0)
    entries.sort()
    import shutil
    for used, d, size in entries:
        if total <= limit_mb * 1048576 and count <= limit_n:
            break
        shutil.rmtree(d, ignore_errors=True)
        total -= size
        count -= 1


def _aot_build(argv):
    """apsi _aot_build ENTRY EXE PERMS: apsi run's build in the background: the quick -O1 build (EXE appears when it
    is done), then the full -O3 build that replaces it. A program the native compiler cannot take is marked to run
    on the Python host; a program with check errors is left alone (the host reports them)."""
    from .aot.build import build, CheckError
    from .aot.cgen import NativeError
    entry, exe, perms = argv[0], argv[1], int(argv[2])
    out_dir = os.path.dirname(exe)
    lock = os.path.join(out_dir, "building")
    quick = exe + ".quick" + (".exe" if os.name == "nt" else "")
    try:
        try:
            build(entry, quick, opt="-O1", perms=perms)
            from .aot import build as _b
            if _b.LAST_NEEDS_PYTHON:
                raise NativeError(f"{_b.LAST_NEEDS_PYTHON} uses a Python module")
        except CheckError:
            return 3
        except (NativeError, OSError) as e:
            with open(os.path.join(out_dir, "host"), "w", encoding="utf-8") as fh:
                fh.write(str(e)[:4000])
            return 2
        from .aot.build import _publish
        _publish(quick, exe)
        return _aot_full([entry, exe, str(perms)])
    finally:
        for f in (lock, quick, os.path.join(os.path.dirname(out_dir), "runtime-building")):
            try:
                os.remove(f)
            except OSError:
                pass


def cmd_run(args):
    if getattr(args, "fast", False):
        os.environ["APSI_NATIVE_FAST"] = "1"
    if not args.file:
        from .project import project_main
        root, main = project_main()
        if not main:
            print("apsi run: no file given and no apsi.toml with [project] main here "
                  "(usage: apsi run FILE.apsi, or create a project with `apsi new NAME`)", file=sys.stderr)
            return 2
        args.file = os.path.relpath(main)
    if args.file != "-":
        _project_defaults(args)                               # apsi.toml [run], for every engine
        from .security import policy_from_args, PermissionErr
        try:
            policy_from_args(args, args.file)                 # a bad policy file stops here, on every engine
        except PermissionErr as e:
            print(_red(f"apsi run: {e.msg if hasattr(e, 'msg') else e}"), file=sys.stderr)
            return 2
    if _aot_wanted(args) and os.path.isfile(args.file):
        src = _read(args.file)
        if not _guard(args, src, args.file):                  # Apsi Guard scans first, on every engine
            return 3
        args.guard_done = True
        rc = _run_aot(args)
        if rc is not None:
            return rc
    if args.watch:
        from .tools import cmd_watch
        import argparse
        return cmd_watch(argparse.Namespace(paths=[args.file], do="run", extra=None, ext=None,
                                            interval=0.3, no_clear=False))
    from . import stdlib
    stdlib.PROGRAM_ARGS[:] = list(args.args or [])
    sys.argv[:] = [args.file] + list(args.args or [])         # Python-exact programs read sys.argv
    src = _read(args.file)
    name = "<stdin>" if args.file == "-" else args.file
    if not getattr(args, "guard_done", False) and not _guard(args, src, name):
        return 3
    _limits(args)
    if getattr(args, "fp_check", False):
        import numpy as _np
        _np.seterr(over="raise", divide="raise", invalid="raise", under="ignore")
    else:
        _quiet_numpy_warnings()
    if getattr(args, "native", False):
        os.environ["APSI_NATIVE"] = "auto"          # every function gets a native tier (silent fallback)
    if getattr(args, "threads", None):
        from . import native as _nat
        _nat.set_threads(args.threads)
    it = _make_interp(args, args.file)
    if getattr(args, "env_file", None):
        from .envfile import parse as _parse_env
        from .security import check_path as _cp
        try:
            with open(_cp(it, args.env_file, "read", "--env-file"), encoding="utf-8-sig") as fh:
                vals = _parse_env(fh.read())
        except ApsiError as e:                             # a normal Apsi error and exit code, never a traceback
            print(_red(f"apsi: {e.kind}: {e.msg}"), file=sys.stderr)
            return 1
        except FileNotFoundError:
            print(_red(f"apsi: --env-file: no such file '{args.env_file}'"), file=sys.stderr)
            return 1
        except (OSError, UnicodeDecodeError) as e:
            print(_red(f"apsi: --env-file: cannot read '{args.env_file}': {e}"), file=sys.stderr)
            return 1
        it.env_file_values = vals
        it.modules["env"]["values"].update(vals)
    # a .venv next to the program is not used by itself: `apsi convert` turns the libraries written in Python into
    # Apsi (apsi_packages/), so a converted program runs on Apsi alone; --venv DIR still adds one on request
    venv = getattr(args, "venv", None)
    if venv:
        from .envfile import find_venv_site, venv_mismatch
        why = venv_mismatch(venv)
        site = find_venv_site(venv)
        if why:
            # loading it anyway gives confusing errors ("No module named 'pyarrow.lib'"); say what to do instead
            print(f"apsi: not using the packages of {why}.\n"
                  f"      Install what the program needs for Apsi's own Python:\n"
                  f"      \"{sys.executable}\" -m pip install PACKAGE …\n"
                  f"      or make the venv with Python {sys.version_info.major}.{sys.version_info.minor} "
                  f"(py -{sys.version_info.major}.{sys.version_info.minor} -m venv .venv).", file=sys.stderr)
        elif site and site not in sys.path:
            sys.path.insert(0, site)
    t0 = time.perf_counter()
    try:
        it.run(src, name, check=not args.no_check)
    except (ApsiError, CheckFailed) as e:
        _report(e, src, name)
        return 1
    except KeyboardInterrupt:
        print("\napsi: interrupted", file=sys.stderr)
        return 130
    except SystemExit as e:                                # as Python: None → 0, int → itself, text → stderr, 1
        if e.code is None or isinstance(e.code, int):
            return e.code or 0
        print(e.code, file=sys.stderr)
        return 1
    finally:
        if args.time:
            print(f"apsi: {name} ran in {time.perf_counter() - t0:.3f}s", file=sys.stderr)
    return 0


def cmd_native(args):
    """apsi native info | explain FILE | ir FILE FN | asm FILE FN | clear-cache"""
    import json
    from . import native as nat
    action = args.action
    if action == "warm":                    # the runtime for this system (or all three) built now, side by side
        from .aot import anx_build as AB
        from .aot.build import _cache_root
        names = [args.file] if args.file else []
        if args.function:
            names.append(args.function)
        targets = ["linux", "windows", "macos"] if names[:1] == ["all"] else (names or None)
        secs, n = AB.warm(_cache_root(), targets)
        print(f"apsi native warm: {n} runtime files built in {secs:.1f} s" if n else
              "apsi native warm: the runtime is already built")
        return 0
    if action == "info":
        from .native.gpu import info as ginfo
        out = nat.info()
        out["gpu"] = ginfo()
        if args.json:
            print(json.dumps(out, indent=1, default=str))
            return 0
        if not out["available"]:
            print(f"native compiler: unavailable ({out.get('reason')})")
            return 1
        print(f"native compiler : LLVM {out['llvm']}, target {out['triple']}, CPU {out['cpu']}")
        print(f"SIMD            : {', '.join(out['simd']) or 'none'}")
        print(f"threads         : {out['threads']} (APSI_THREADS or native_threads(n) to change)")
        print(f"machine-code cache: {out['cache_dir']}")
        g = out["gpu"]
        if g["available"]:
            for d in g["devices"]:
                print(f"GPU {d['index']}           : {d['name']}, compute {d['compute_capability']}, "
                      f"{d['multiprocessors']} SMs, {d['memory_gb']} GB")
            from .native import cublas
            if cublas.library() is not None:
                print("cuBLAS          : found: matrix products in @gpu functions use it "
                      "(Tensor Cores for f16 / bf16)")
            else:
                print(f"cuBLAS          : not found ({cublas.reason()}); matrix products use Apsi's own kernels. "
                      f"For Tensor Cores: pip install nvidia-cublas-cu12")
        else:
            print(f"GPU             : none ({g['reason']}); @gpu functions run on all CPU cores")
        print("number formats  : f64, f32, f16, bf16, fp8_e4m3, fp8_e5m2, int8 tensors in @native and @gpu "
              "(16/8-bit storage, 32-bit math)")
        return 0
    if action == "clear-cache":
        import shutil
        from .security import config_dir
        d = os.path.join(config_dir(), "cache", "native")
        shutil.rmtree(d, ignore_errors=True)
        print(f"removed {d}")
        return 0
    if not args.file:
        print(f"apsi native {action}: give the program file", file=sys.stderr)
        return 2
    os.environ["APSI_NATIVE_QUIET"] = "1"
    if args.all:
        os.environ["APSI_NATIVE"] = "auto"
    src = _read(args.file)
    if not _guard(args, src, args.file):
        return 3
    it = _make_interp(args, args.file)
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            it.run(src, args.file)
    except (ApsiError, CheckFailed) as e:
        _report(e, src, args.file)
        return 1
    fns = [f for f in nat.REGISTRY if not f.erased]
    if action == "explain":
        if not fns:
            print("no @native / @gpu functions were called (use --all to try every function)")
            return 0
        for f in fns:
            done = [k for k, v in f.specs.items() if not isinstance(v, nat._Fallback)]
            fell = [v.reason for v in f.specs.values() if isinstance(v, nat._Fallback)]
            fell += [v.reason for v in f._apsi_e.specs.values() if isinstance(v, nat._Fallback)]
            if done:
                sig = "; ".join("(" + ", ".join(_tn(t, d) for t, d in k[0]) + ")" for k in done)
                print(f"  native   {f.name}{'' if not fell else ' (partly)'}  {sig}")
            if fell:
                print(f"  bytecode {f.name}: {fell[0]}")
            if not done and not fell and f.py_calls:
                print(f"  bytecode {f.name}: called with values native code does not take (lists, records, "
                      f"structs, autodiff values ...)")
            elif not done and not fell:
                print(f"  -        {f.name}: not called")
            for name, msg in nat.reports():
                if name == f.name and msg not in fell:
                    print(f"           {msg}")
        return 0
    want = args.function
    match = [f for f in fns if f.name == want] if want else fns[:1]
    if not match:
        print(f"apsi native {action}: no native function named {want!r} was called", file=sys.stderr)
        return 1
    f = match[0]
    specs = [v for v in f.specs.values() if not isinstance(v, nat._Fallback)]
    if not specs:
        print(f"apsi native {action}: {f.name}() did not compile natively", file=sys.stderr)
        return 1
    text = specs[0].ir_text
    if action == "ir":
        print(text)
    else:
        print(nat._eng.engine().assembly(text)[1])
    return 0


def _tn(t, d):
    from .native.compiler import tname
    s = tname(t)
    return s if d.dimensionless else f"{s}[{d}]"


def cmd_check(args):
    from .interpreter import Interpreter
    from .checker import Checker
    from .parser import parse
    status = 0
    files = _collect(args.files or ["."])
    if not files:
        print("apsi check: no .apsi files found", file=sys.stderr)
        return 2
    if getattr(args, "json", False):
        return _check_json(files)
    from .lint import lint
    nwarn = 0
    for f in files:
        src = _read(f)
        try:
            prog = parse(src)
            errs = Checker(Interpreter(), os.path.dirname(os.path.abspath(f))).check(prog)
        except ApsiError as e:
            _report(e, src, f)
            status = 1
            continue
        warns = [] if getattr(args, "no_warn", False) else lint(prog, src)
        for w in warns:
            print(_yellow(w.format(src, f)), file=sys.stderr)
        nwarn += len(warns)
        if errs:
            _report(CheckFailed(errs), src, f)
            status = 1
        elif not args.quiet:
            print(f"✓ {f}: no errors" + (f", {len(warns)} warning{'s' if len(warns) != 1 else ''}" if warns else ""))
        if warns and getattr(args, "strict", False):
            status = 1
        if not args.quiet:
            from .perfhints import lines_for
            for ln in lines_for(f, src):
                print(ln)
    if args.quiet and status == 0:
        print(f"✓ {len(files)} file{'s' if len(files) != 1 else ''}: no errors" +
              (f", {nwarn} warning{'s' if nwarn != 1 else ''}" if nwarn else ""))
    return status


def _diagnostic(e, src, f):
    """one error as data: what an editor or an AI tool needs to show it and fix it"""
    import re as _re
    from .errors import error_hint
    lines = src.splitlines()
    line = e.line or 0
    d = {"file": f, "line": line, "column": e.col or 0, "kind": e.kind, "message": e.msg,
         "source": lines[line - 1] if 0 < line <= len(lines) else None}
    m = _re.search(r"did you mean '([^']+)'", e.msg)
    if m:
        d["suggestion"] = m.group(1)
    m = _re.search(r"write `([^`]+)`", e.msg)
    if m:
        d["fix"] = m.group(1)
    h = error_hint(f"{e.kind}: {e.msg}")
    if h:
        d["hint"] = h
    return d


def _check_json(files):
    import json as _json
    from .interpreter import Interpreter
    from .checker import Checker
    from .parser import parse
    out, status = [], 0
    for f in files:
        src = _read(f)
        from .lint import lint
        warns = []
        try:
            prog = parse(src)
            errs = Checker(Interpreter(), os.path.dirname(os.path.abspath(f))).check(prog)
            warns = lint(prog, src)
        except ApsiError as e:
            errs = [e]
        out += [dict(_diagnostic(e, src, f), severity="error") for e in errs]
        for w in warns:
            d = dict(_diagnostic(w, src, f), severity="warning", code=w.code)
            d["message"] = w.msg.rsplit(" [", 1)[0]
            out.append(d)
        if errs:
            status = 1
    nerr = sum(1 for d in out if d["severity"] == "error")
    print(_json.dumps({"files": len(files), "errors": nerr, "warnings": len(out) - nerr, "diagnostics": out},
                      ensure_ascii=False, indent=1))
    return status


def _collect(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in
                                 ("node_modules", "__pycache__", "dist", "build", "venv"))
                out += [os.path.join(root, f) for f in sorted(files) if f.endswith(".apsi")]
        else:
            out.append(p)
    return out


def cmd_test(args):
    paths = args.paths
    if not paths:
        from .project import find_project
        root = find_project()
        paths = [os.path.relpath(os.path.join(root, "tests"))] if root and os.path.isdir(
            os.path.join(root, "tests")) else ["tests"]
    files = _collect(paths)
    if not files:
        print(f"apsi test: no .apsi files in {', '.join(paths)}", file=sys.stderr)
        return 2
    total_pass, total_fail, skipped = 0, 0, 0
    t0 = time.perf_counter()
    for f in files:
        src = _read(f)
        it = _make_interp(args, f)
        it.testing = True
        print(f"● {f}")
        try:
            import io
            import contextlib
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                it.run(src, f)
        except (ApsiError, CheckFailed) as e:
            if getattr(e, "kind", "") == "PermissionError":
                print(f"  - skipped: {e.msg}")
                skipped += 1
                continue
            print("  ✗ file failed to load")
            _report(e, src, f)
            total_fail += 1
            continue
        p, failed = it.run_tests()
        total_pass += p
        total_fail += len(failed)
        if not it.tests:
            print("  (no tests)")
    dt = time.perf_counter() - t0
    extra = f", {skipped} file(s) skipped (need permissions)" if skipped else ""
    print(f"\n{total_pass} passed, {total_fail} failed{extra} in {dt:.2f}s")
    return 1 if total_fail else 0


def cmd_repl(args):
    from .repl import run_repl
    return run_repl(args, _make_interp)


def cmd_ast(args):
    from .parser import parse
    from . import ast as A
    src = _read(args.file)
    try:
        print(A.dump(parse(src).body))
    except ApsiError as e:
        _report(e, src, args.file)
        return 1
    return 0


def cmd_tokens(args):
    from .lexer import tokenize
    src = _read(args.file)
    try:
        for t in tokenize(src):
            print(t)
    except ApsiError as e:
        _report(e, src, args.file)
        return 1
    return 0


def cmd_fmt(args):
    from .formatter import format_checked
    status = 0
    for f in _collect(args.files):
        src = _read(f)
        try:
            new, changed = format_checked(src)
        except ApsiError as e:
            _report(e, src, f)
            status = 1
            continue
        if not changed:
            continue
        if args.check:
            print(f"would reformat {f}")
            status = 1
        else:
            with open(f, "w", encoding="utf-8") as fh:
                fh.write(new)
            print(f"formatted {f}")
    return status


def cmd_lsp(args):
    from .lsp import main as lsp_main
    return lsp_main()


def cmd_scan(args):
    from .guard import scan_paths, report_json, SEVERITY, worst
    for p in args.paths:
        if not os.path.exists(p):
            print(f"apsi scan: '{p}' does not exist")
            return 2
    results, av = scan_paths(args.paths, with_av=args.av)
    if args.json:
        print(report_json(results, av))
    else:
        icons = {"critical": "✖", "high": "▲", "medium": "●", "low": "·", "info": " "}
        shown = 0
        for f, digest, found in results:
            real = [x for x in found if x.severity != "info"]
            if not real:
                continue
            print(f"\n{f}")
            for x in sorted(real, key=lambda x: (-SEVERITY[x.severity], x.line)):
                print(f"  {icons[x.severity]} {x.severity:<8} line {x.line:<5} {x.rule}: {x.message}")
                shown += 1
        clean = sum(1 for _, _, fs in results if not [x for x in fs if x.severity != "info"])
        print(f"\nScanned {len(results)} files: {clean} clean, {len(results) - clean} with findings ({shown} total).")
        if av:
            eng, ok, detail = av
            if eng:
                print(f"{eng}: {'no threats found' if ok else 'THREATS FOUND'}")
                for d in detail:
                    print("  " + d)
            else:
                print(detail[0])
    level = max((worst(fs) for _, _, fs in results), default=0)
    if av and av[1] is False:
        return 1
    return 1 if level >= SEVERITY[args.fail_on] else 0


_POLICY_TEMPLATE = """# Your rules for every Apsi program (apsi run, on the own runtime and on the Python host alike).
# Relative paths are from your home folder. Remove the # in front of a line to use it.

[grant]            # what every program may do without flags (not under --sandbox)
# read = ["~/data"]
# write = ["~/apsi-out"]
# net = ["api.example.com"]
# env = ["HOME", "LANG"]
# python = "safe"            # or "all"
# ffi = true

[protect]          # closed for good, whatever a flag or a profile grants
# write = ["~/Documents", "~/Pictures"]
# read = ["~/private"]
# net = ["*.ads.example"]

[guard]            # the ransomware / wiper monitor
# max_overwrites = 150       # existing files changed or deleted ...
# window = 20                # ... within this many seconds stop the program
# block_private_net = false  # true: a wildcard --allow-net does not reach private addresses
"""


def cmd_policy(args):
    """apsi policy [show] [FILE] | apsi policy init: the rules a run gets, and your own policy file."""
    from .security import policy_from_args, user_policy_path, PermissionErr, ALL
    if args.action == "init":
        path = user_policy_path()
        if os.path.exists(path):
            print(f"apsi policy: {path} exists already (edit it, or remove it first)", file=sys.stderr)
            return 1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(_POLICY_TEMPLATE)
        print(f"wrote {path}")
        return 0
    prog = args.file
    if prog:
        _project_defaults(args)
    try:
        pol = policy_from_args(args, prog)
    except PermissionErr as e:
        print(_red(f"apsi policy: {e.msg if hasattr(e, 'msg') else e}"), file=sys.stderr)
        return 2
    print(f"policy file: {user_policy_path()}" + ("" if os.path.exists(user_policy_path()) else " (none; apsi policy init)"))
    for k, v in pol.describe().items():
        print(f"  {k:8} {v}")
    for title, items in (("never written", pol.no_write), ("never read", pol.no_read), ("never reached", pol.net_deny)):
        for x, src in items:
            print(f"  {title}: {x}  ({src})")
    from .guard import BehaviourMonitor
    m = BehaviourMonitor(pol.guard_limit, pol.guard_window)
    print(f"  guard    stops a program that changes {m.limit} existing files within {m.window:g} s"
          + ("; a wildcard --allow-net does not reach private addresses" if pol.block_private else ""))
    return 0


def cmd_security(args):
    """apsi security [status] | list | unlock NAME... [--for TIME] [--yes] | lock NAME... : lift Apsi's restrictions on
    programs one by one (or all), for a while or until locked again; every change goes to ~/.apsi/security.log."""
    import time
    from .security import UNLOCKS, FORCE_ONLY, unlocked, set_unlocked, unlock_names, parse_seconds, PermissionErr
    act = args.action
    if act == "list":
        cur = unlocked()
        for k, (what, risk) in UNLOCKS.items():
            print(f"  {'LIFTED ' if k in cur else 'locked '}{k:16} {what}{'  [--force]' if k in FORCE_ONLY else ''}"
                  f"\n  {'':7}{'':16} risk: {risk}")
        print(f"  {'':7}all              every one not marked [--force]; those are lifted only by name with --force")
        return 0
    if act == "log":
        from .security import config_dir
        n = int(args.names[0]) if args.names and args.names[0].isdigit() else 30
        for name, title in (("security.log", "changes (apsi security)"), ("audit.log", "events (refusals, and every "
                                                                          "run while something is lifted)")):
            path = os.path.join(config_dir(), name)
            try:
                with open(path, encoding="utf-8", errors="replace") as fh:
                    lines = fh.readlines()[-n:]
            except OSError:
                lines = []
            print(f"{title}: {path}" + ("" if lines else " (empty)"))
            for ln in lines:
                print("  " + ln.rstrip())
        return 0
    if act == "status":
        cur = unlocked()
        if not cur:
            print("every restriction is in place (apsi security list shows what can be lifted)")
            return 0
        for k, until in sorted(cur.items()):
            left = "until locked again" if until is None else f"for {max(0, int(until - time.time()))} s more"
            print(f"  lifted  {k:16} {left}: {UNLOCKS[k][0]}")
        print("  apsi security lock all  restores them")
        return 0
    if not args.names:
        print(f"apsi security {act}: name what to {act} (apsi security list), or all", file=sys.stderr)
        return 2
    try:
        if act == "lock":
            set_unlocked(args.names, False)
            print("restored: " + ", ".join(UNLOCKS if "all" in args.names else args.names))
            return 0
        names = unlock_names(args.names, True, args.force)
        seconds = parse_seconds(args.duration) if args.duration else None
        print("lifting:")
        for n in names:
            print(f"  {n:16} {UNLOCKS[n][0]}\n  {'':16} risk: {UNLOCKS[n][1]}")
        print("  for " + (f"{int(seconds)} s" if seconds else "every run until `apsi security lock`") +
              ("" if "sandbox" in names else "; --sandbox runs stay sandboxed") + "; ~/.apsi stays closed to programs")
        if not args.yes:
            if not sys.stdin.isatty():
                print("apsi security unlock: confirm with --yes (no terminal to ask)", file=sys.stderr)
                return 2
            try:
                answer = input("type yes to lift these: ")
            except EOFError:                                  # (Windows: a console with nothing to read)
                print("apsi security unlock: confirm with --yes (no terminal to ask)", file=sys.stderr)
                return 2
            if answer.strip().lower() != "yes":
                print("nothing changed")
                return 1
        set_unlocked(names, True, seconds, force=args.force)
        print("lifted (logged in ~/.apsi/security.log)")
        return 0
    except (PermissionErr, ValueError) as e:
        print(_red(f"apsi security: {getattr(e, 'msg', e)}"), file=sys.stderr)
        return 2


def cmd_audit(args):
    """What each program uses and the exact flags it needs to run (beyond the standard profile, which already
    allows reading and writing files); values only known when the program runs are named with their line."""
    from .parser import parse
    from .security import audit_report
    from .interpreter import Interpreter
    apsi_modules = set(Interpreter().modules)
    status = 0
    for f in _collect(args.files):
        src = _read(f)
        try:
            uses, flags, unknown = audit_report(parse(src), apsi_modules)
        except ApsiError as e:
            _report(e, src, f)
            status = 1
            continue
        print(f"● {f}")
        if not uses and not unknown:
            print("  pure computation: runs fine with --sandbox")
            continue
        for line, name, perm, desc in uses:
            print(f"  line {line:4}: {name:28} {perm:24} {desc}")
        for line, text in unknown:
            print(f"  line {line:4}: not known before running: {text}")
        print("  minimal flags: " + (" ".join(flags) if flags else "none (the standard profile is enough)"))
    return status


def cmd_verify(args):
    from .security import verify_installation
    from . import __version__
    ok, problems = verify_installation()
    if ok is None:
        print(f"Apsi {__version__}: {problems[0]}; nothing to verify")
        return 0
    if ok:
        print(f"✓ Apsi {__version__}: all runtime files match the release manifest")
        return 0
    print(f"✗ Apsi {__version__}: installation does not match the release manifest:")
    for p in problems:
        print("   " + p)
    return 1


def cmd_config(args):
    from .security import load_config, save_config, PROFILES, Policy, config_dir
    cfg = load_config()
    changed = False
    if args.profile:
        cfg["profile"] = args.profile
        changed = True
    if changed:
        path = save_config(cfg)
        print(f"saved {path}")
    prof = cfg.get("profile", "standard")
    print(f"config folder : {config_dir()}")
    print(f"profile       : {prof}   (choices: {', '.join(PROFILES)})")
    for k, v in Policy.profile(prof).describe().items():
        print(f"  {k:7}: {v}")
    return 0


def _installed_versions(root):
    """Versions installed side by side in root (each in its own folder), oldest first."""
    import re
    out = []
    try:
        names = os.listdir(root)
    except OSError:
        return out
    for n in names:
        d = os.path.join(root, n)
        if re.fullmatch(r"\d+\.\d+(\.\d+)?([.-]?\w+)?", n) and (
                os.path.exists(os.path.join(d, "bin-apsi")) or os.path.exists(os.path.join(d, "bin", "apsi.cmd"))
                or os.path.exists(os.path.join(d, "bin", "apsi"))):
            out.append(n)

    def key(v):
        return [int(x) if x.isdigit() else x for x in re.split(r"[.-]", v)]
    return sorted(out, key=key)


def cmd_versions(args):
    """The Apsi versions installed side by side, and which one `apsi` runs."""
    from . import __version__
    root = os.environ.get("APSI_INSTALL_ROOT")
    if not root:
        print(f"Apsi {__version__} (not installed by an Apsi installer: no other versions to list)")
        return 0
    try:
        with open(os.path.join(root, "current.txt"), encoding="utf-8") as fh:
            cur = fh.read().strip()
    except OSError:
        cur = ""
    vs = _installed_versions(root)
    cur = cur if cur in vs else (vs[-1] if vs else "")
    for v in vs:
        mark = "*" if v == cur else " "
        print(f"{mark} {v}" + ("   (apsi)" if v == cur else f"   (apsi-{v})"))
    print(f"\nin {root}   ·   switch with: apsi use VERSION")
    return 0


def cmd_use(args):
    """Make `apsi` run another installed version (each stays available as apsi-VERSION)."""
    root = os.environ.get("APSI_INSTALL_ROOT")
    if not root:
        print("apsi use: this Apsi was not installed by an Apsi installer", file=sys.stderr)
        return 1
    vs = _installed_versions(root)
    if args.version not in vs:
        print(f"apsi use: Apsi {args.version} is not installed (installed: {', '.join(vs) or 'none'})",
              file=sys.stderr)
        return 1
    tmp = os.path.join(root, "current.txt.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(args.version + "\n")
    os.replace(tmp, os.path.join(root, "current.txt"))
    print(f"apsi now runs Apsi {args.version} (new terminals and this one)")
    return 0


def cmd_log(args):
    """Show a .log file (text or JSON lines) in colour, filtered; --follow keeps showing new records."""
    import time as _t
    from . import log as L
    if not os.path.exists(args.file):
        print(f"apsi log: no such file: {args.file}", file=sys.stderr)
        return 1
    recs = L.read(args.file, args.level, args.grep, args.tail, args.name, args.older)
    L.show(recs)
    if not args.follow:
        return 0
    seen = os.path.getsize(args.file)
    try:
        while True:
            _t.sleep(0.5)
            size = os.path.getsize(args.file) if os.path.exists(args.file) else 0
            if size < seen:                                # rotated: start the new file from the top
                seen = 0
            if size > seen:
                with open(args.file, encoding="utf-8", errors="replace") as fh:
                    fh.seek(seen)
                    chunk = fh.read()
                seen = size
                import tempfile
                with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False, encoding="utf-8") as tmp:
                    tmp.write(chunk)
                try:
                    L.show(L.read(tmp.name, args.level, args.grep, None, args.name))
                finally:
                    os.remove(tmp.name)
    except KeyboardInterrupt:
        return 0


def cmd_doctor(args):
    from .hardware import doctor, info
    if getattr(args, "json", False):
        import json
        print(json.dumps(info(), default=str))
        return 0
    return doctor(verbose=True)


def cmd_serve(args):
    from .server import serve
    src = _read(args.file)
    if not _guard(args, src, args.file):
        return 3
    _limits(args)
    it = _make_interp(args, args.file)
    try:
        env = it.run(src, args.file)
    except (ApsiError, CheckFailed) as e:
        _report(e, src, args.file)
        return 1
    return serve(it, env, args.host, args.port, args.only)


def cmd_version(args):
    from . import __label__
    print(f"Apsi {__version__}" + (f" ({__label__})" if __label__ else ""))
    return 0


_OPTIONAL_VALUE_FLAGS = {"--allow-read": "*", "--allow-write": "*", "--allow-net": "*", "--allow-env": "*",
                         "--allow-python": "safe"}


def _glue_flag_values(argv):
    """`--allow-python app.apsi` must not take `app.apsi` as the flag's value: a following word is used as the value
    only when it can be one (DIRS / HOSTS / NAMES, or all|safe for --allow-python); otherwise the default applies."""
    out, i = [], 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            return out + argv[i:]
        if tok in _OPTIONAL_VALUE_FLAGS and i + 1 < len(argv):
            nxt = argv[i + 1]
            if tok == "--allow-python":
                is_value = nxt in ("all", "safe", "unsafe")
            else:
                is_value = not nxt.startswith("-") and not nxt.lower().endswith(".apsi") and nxt not in ("-",)
            if not is_value:
                out.append(f"{tok}={_OPTIONAL_VALUE_FLAGS[tok]}")
                i += 1
                continue
        out.append(tok)
        i += 1
    return out


def _parser(light=False):
    """The argument parser of every command (also used by programs built with `apsi build`). light=True builds
    only `run` (and its flags): starting a program does not import the code of the other commands."""
    ap = argparse.ArgumentParser(
        prog="apsi", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="The Apsi language toolchain.",
        epilog="shortcuts:\n"
               "  apsi                     start the REPL (or run a program piped on stdin)\n"
               "  apsi FILE.apsi [ARGS]    run a program\n"
               "  apsi -e \"CODE\"           evaluate code and print the result\n"
               "  apsi TASK                run a task from apsi.toml\n"
               "  apsi editors install     add Apsi to VS Code, Cursor, Windsurf, Sublime, Vim/Neovim, Notepad++\n"
               "  apsi convert app.py      translate Python (numpy, math, torch, …) or C (apsi convert prog.c) into Apsi\n\n"
               "docs: docs/LANGUAGE.md — the complete language reference (chapter 24: every command)")
    ap.add_argument("-V", "--version", action="version", version=f"Apsi {__version__}" + (f" ({__label__})" if __label__ else ""))
    sub = ap.add_subparsers(dest="cmd", metavar="COMMAND")

    def perm_flags(p):
        g = p.add_argument_group("security")
        g.add_argument("--profile", choices=["sandbox", "strict", "standard", "developer"],
                       help="permission profile (default: from 'apsi config', else standard)")
        g.add_argument("--allow-read", nargs="?", const="*", metavar="DIRS", help="allow reading files (optionally only in DIRS)")
        g.add_argument("--allow-write", nargs="?", const="*", metavar="DIRS", help="allow writing files (optionally only in DIRS)")
        g.add_argument("--allow-net", nargs="?", const="*", metavar="HOSTS", help="allow network access (optionally only HOST[:PORT],:PORT)")
        g.add_argument("--allow-env", nargs="?", const="*", metavar="NAMES", help="allow reading environment variables")
        g.add_argument("--allow-python", nargs="?", const="safe", metavar="all",
                       help="allow importing Python libraries (numpy, torch, ...); =all also allows system modules "
                            "such as subprocess and os that bypass Apsi's permissions")
        g.add_argument("--allow-ffi", nargs="?", const=True, metavar="LIB@SHA256",
                       help="allow loading C/C++ shared libraries (optionally pinned: vecmath.so@<sha256>,...)")
        g.add_argument("--trust", action="store_true", help="skip the Apsi Guard pre-run threat scan")
        g.add_argument("--allow-all", action="store_true", help="allow everything (developer profile)")
        g.add_argument("--sandbox", action="store_true", help="deny everything, including files")
        g.add_argument("--max-memory", metavar="SIZE", help="memory cap, e.g. 2GB")
        g.add_argument("--timeout", metavar="TIME", help="stop the program after e.g. 30s or 5min")
        p.add_argument("--engine", choices=["compile", "interp"], default=None,
                       help="the Python host's engine: compile (fast) or interp (reference tree-walker); "
                            "naming one runs the program on the host")

    if light == "build":                          # apsi build: only its own parser (no other command's code)
        from . import build as _build
        _build.register(sub, perm_flags)
        return ap, sub

    p = sub.add_parser("run", help="run a .apsi program (default: the project's main file)")
    p.add_argument("file", nargs="?", help="program to run; '-' reads it from stdin")
    p.add_argument("args", nargs="*", help="arguments for the program (read them with args())")
    p.add_argument("--no-check", action="store_true", help="skip the static checker")
    p.add_argument("--env-file", metavar="FILE", help="load KEY=value settings from a .env file (use env)")
    p.add_argument("--venv", metavar="DIR", help="use the Python packages of a virtual environment for pyimport()")
    p.add_argument("--time", action="store_true", help="print how long the program ran")
    p.add_argument("-w", "--watch", action="store_true", help="run again every time the file changes")
    p.add_argument("--native", action="store_true",
                   help="compile every function to machine code when possible (as if each had @native)")
    p.add_argument("--aot", action="store_true",
                   help="Apsi's own runtime (the default) and wait for the first build however long it takes; say "
                        "why when a program has to run on the Python host")
    p.add_argument("--python", action="store_true",
                   help="run on the Python host (APSI_RUN=python makes that the default). Without it the program is "
                        "compiled to machine code once (cached) and runs with no Python; a first build longer than "
                        "APSI_BUILD_WAIT seconds (3) goes on in the background while this run uses the host")
    p.add_argument("--threads", type=int, metavar="N", help="CPU threads for parallel for (default: all cores)")
    p.add_argument("--fast", action="store_true",
                   help="machine code of functions without @native may reorder float sums (several sums at once, "
                        "SIMD): several times faster loops, the last bits of a sum can change (APSI_NATIVE_FAST=1)")
    p.add_argument("--fp-check", action="store_true",
                   help="stop at the first floating-point overflow, division by zero or NaN in tensor maths "
                        "(instead of carrying inf/nan along) and show the line")
    perm_flags(p)
    p.set_defaults(fn=cmd_run)
    if light:
        return ap, sub

    p = sub.add_parser("debug", help="debug a program in the terminal (breakpoints, stepping, variables)")
    p.add_argument("file")
    p.add_argument("args", nargs="*", help="arguments for the program")
    p.add_argument("-b", "--break", dest="breakpoints", action="append", metavar="LINE",
                   help="a breakpoint: LINE, FILE:LINE or 'LINE if CONDITION' (repeatable)")
    p.set_defaults(fn=lambda a: __import__("apsi.debugger", fromlist=["cmd_debug"]).cmd_debug(a))
    p = sub.add_parser("dap", help="the Debug Adapter Protocol server (VS Code starts it for F5)")
    p.set_defaults(fn=lambda a: __import__("apsi.debugger", fromlist=["cmd_dap"]).cmd_dap(a))
    p = sub.add_parser("native", help="native compiler: info, explain FILE, ir FILE [FN], asm FILE [FN], clear-cache, "
                                      "warm [all | linux windows macos]")
    p.add_argument("action", choices=["info", "explain", "ir", "asm", "clear-cache", "warm"])
    p.add_argument("file", nargs="?", help="program to run (explain / ir / asm); warm: all, or a system")
    p.add_argument("function", nargs="?", help="function name (ir / asm; default: the first one)")
    p.add_argument("--all", action="store_true", help="try every function, as apsi run --native does")
    p.add_argument("--json", action="store_true", help="machine-readable output (info)")
    perm_flags(p)
    p.set_defaults(fn=cmd_native)

    p = sub.add_parser("check", help="statically check files or folders without running them")
    p.add_argument("files", nargs="*", help="files or folders (default: current folder)")
    p.add_argument("-q", "--quiet", action="store_true", help="print only errors and a summary")
    p.add_argument("--json", action="store_true", help="the diagnostics as JSON (editors, CI, AI tools): file, "
                                                       "line, column, kind, message, the line, hint, suggestion")
    p.add_argument("--no-warn", action="store_true", help="errors only, no warnings (apsi guide: the W codes)")
    p.add_argument("--strict", action="store_true", help="warnings fail the check too (exit status 1)")
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("test", help="run test blocks in files or folders")
    p.add_argument("paths", nargs="*")
    perm_flags(p)
    p.set_defaults(fn=cmd_test)

    p = sub.add_parser("repl", help="interactive prompt")
    perm_flags(p)
    p.set_defaults(fn=cmd_repl)

    p = sub.add_parser("fmt", help="format .apsi files in place (safe: syntax tree must stay identical)")
    p.add_argument("files", nargs="*", default=["."], help="files or folders (default: current folder)")
    p.add_argument("--check", action="store_true", help="only report files that would change")
    p.set_defaults(fn=cmd_fmt)

    p = sub.add_parser("audit", help="list the capabilities a program uses and the minimal flags it needs")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("policy", help="show the rules a run gets (profile, flags, your ~/.apsi/policy.toml, the "
                                      "project's apsi.toml [policy]); `apsi policy init` writes a policy file to edit")
    p.add_argument("action", nargs="?", choices=["show", "init"], default="show")
    p.add_argument("file", nargs="?", help="the program (its folder's apsi.toml counts too)")
    p.add_argument("--profile", choices=["sandbox", "strict", "standard", "developer"])
    p.add_argument("--sandbox", action="store_true")
    for f in ("read", "write", "net", "env"):
        p.add_argument(f"--allow-{f}", nargs="?", const="*")
    p.add_argument("--allow-python", nargs="?", const="safe")
    p.add_argument("--allow-ffi", nargs="?", const=True)
    p.add_argument("--allow-all", action="store_true")
    p.set_defaults(fn=cmd_policy)

    p = sub.add_parser("security", help="lift Apsi's restrictions on programs (one, several or all), for a while or "
                                        "until locked again: apsi security list | status | unlock NAME... | lock NAME... | log [N]")
    p.add_argument("action", nargs="?", choices=["status", "list", "unlock", "lock", "log"], default="status")
    p.add_argument("names", nargs="*", help="restrictions (apsi security list), or all")
    p.add_argument("--for", dest="duration", help="lift them only for this long, e.g. 30m, 2h")
    p.add_argument("--yes", action="store_true", help="do not ask (scripts)")
    p.add_argument("--force", action="store_true", help="also lift the restrictions marked [--force] that are named "
                                                        "(secrets, protected, net-guard, overwrite-guard, sandbox)")
    p.set_defaults(fn=cmd_security)

    p = sub.add_parser("scan", help="scan programs, folders and companion files for malware patterns")
    p.add_argument("paths", nargs="+")
    p.add_argument("--av", action="store_true", help="also run Microsoft Defender or ClamAV")
    p.add_argument("--json", action="store_true", help="machine-readable report")
    p.add_argument("--fail-on", choices=["critical", "high", "medium", "low"], default="high",
                   help="exit with status 1 at or above this severity (default high)")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("verify", help="check the installed runtime against its release manifest")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("config", help="show or change settings (security profile)")
    p.add_argument("--profile", choices=["sandbox", "strict", "standard", "developer"])
    p.set_defaults(fn=cmd_config)

    p = sub.add_parser("lsp", help="run the language server (stdio) for editors")
    p.set_defaults(fn=cmd_lsp)

    p = sub.add_parser("versions", help="the Apsi versions installed side by side, and which one apsi runs")
    p.set_defaults(fn=cmd_versions)

    p = sub.add_parser("use", help="make apsi run another installed version")
    p.add_argument("version")
    p.set_defaults(fn=cmd_use)

    p = sub.add_parser("log", help="show a .log file in colour: filter by level, name or text, follow new lines")
    p.add_argument("file")
    p.add_argument("--level", help="debug, info, warn or error: that level and above")
    p.add_argument("--grep", help="only records matching this text (a regular expression)")
    p.add_argument("--name", help="only records from this logger (and its children)")
    p.add_argument("--tail", type=int, help="only the last N records")
    p.add_argument("--older", action="store_true", help="also the rotated files (app.1.log …), oldest first")
    p.add_argument("-f", "--follow", action="store_true", help="keep showing new records (Ctrl+C stops)")
    p.set_defaults(fn=cmd_log)

    p = sub.add_parser("doctor", help="check this machine against Apsi's hardware targets")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("serve", help="expose a program's functions as a JSON HTTP API")
    p.add_argument("file")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--only", nargs="*", help="only expose these function names")
    perm_flags(p)
    p.set_defaults(fn=cmd_serve)

    from . import tunnel as _tunnel
    _tunnel.add_parser(sub)
    from . import webdev as _webdev
    _webdev.add_parser(sub, perm_flags)

    p = sub.add_parser("ast", help="print the syntax tree of a file")
    p.add_argument("file")
    p.set_defaults(fn=cmd_ast)

    p = sub.add_parser("tokens", help="print the tokens of a file")
    p.add_argument("file")
    p.set_defaults(fn=cmd_tokens)

    from . import packages as _packages, editors as _editors, convert as _convert
    from . import scale as _scale
    _scale.add_parser(sub)
    from . import modelio as _modelio
    _modelio.add_parser(sub)
    from . import modelpack as _modelpack
    _modelpack.add_parser(sub)
    from . import ai_server as _ai_server
    _ai_server.add_parser(sub)
    from . import thermal as _thermal
    _thermal.add_parser(sub)
    _packages.add_parser(sub)
    from . import apsil as _apsil
    _apsil.add_parser(sub)
    from . import remote as _remote
    _remote.add_parser(sub)
    _editors.add_parser(sub)
    _convert.add_parser(sub)
    from . import export as _export
    _export.add_parser(sub)
    from . import cachectl as _cachectl
    _cachectl.add_parser(sub)

    p = sub.add_parser("version", help="print the version")
    p.set_defaults(fn=cmd_version)

    # ------------------------------------------------------------ project & developer commands
    from . import project as _project, tools as _tools

    p = sub.add_parser("new", help="create a new project folder (apsi new NAME --template app|lib|physics|ai|game|server)")
    p.add_argument("name")
    p.add_argument("-t", "--template", choices=list(_project.TEMPLATES), default="app")
    p.add_argument("--no-vscode", action="store_true", help="do not write .vscode/ tasks and settings")
    p.add_argument("--force", action="store_true", help="overwrite existing files")
    p.set_defaults(fn=_project.cmd_new)

    p = sub.add_parser("init", help="turn the current (or given) folder into an Apsi project")
    p.add_argument("path", nargs="?")
    p.add_argument("--name")
    p.add_argument("-t", "--template", choices=list(_project.TEMPLATES), default="app")
    p.add_argument("--no-vscode", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=_project.cmd_init)

    p = sub.add_parser("task", help="list or run the [tasks] of apsi.toml")
    p.add_argument("name", nargs="?")
    p.add_argument("args", nargs=argparse.REMAINDER, help="extra arguments passed to the task's last step")
    p.set_defaults(fn=_project.cmd_task)

    p = sub.add_parser("eval", help="evaluate code from the command line and print the result")
    p.add_argument("code", nargs="+", help='code, e.g. "sqrt(2) * 3m"   (use ; or \\n for several statements)')
    perm_flags(p)
    p.set_defaults(fn=lambda a: _tools.cmd_eval(a, _make_interp, _report))

    p = sub.add_parser("play", help="run a game and start it again when its code or assets change (hot reload)")
    p.add_argument("file", nargs="?", help="the game (default: the project's main)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--window", dest="mode", action="store_const", const="window", help="a window with a frame")
    g.add_argument("--borderless", dest="mode", action="store_const", const="borderless", help="a window with no frame")
    g.add_argument("--fullscreen", dest="mode", action="store_const", const="fullscreen", help="the whole screen")
    p.add_argument("--flag", dest="flags", action="append", help="a flag for apsi run (--flag=--allow-read)")
    p.add_argument("--interval", type=float, default=0.25, help="seconds between looks at the files")
    p.add_argument("--once", action="store_true", help="stop when the game ends")
    p.add_argument("--max-restarts", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("extra", nargs="*", help="after --: the game's own arguments")
    p.set_defaults(fn=_tools.cmd_play, mode=None)
    p = sub.add_parser("watch", help="re-run a program, tests or the checker whenever files change")
    p.add_argument("paths", nargs="*", help="files or folders to watch (default: current folder)")
    p.add_argument("--do", choices=["run", "test", "check"], default="run", help="what to run (default: run)")
    p.add_argument("--ext", help="comma-separated extensions to watch (default .apsi,.toml,.csv,.json)")
    p.add_argument("--interval", type=float, default=0.3, help="seconds between checks")
    p.add_argument("--no-clear", action="store_true", help="do not clear the screen between runs")
    p.add_argument("extra", nargs=argparse.REMAINDER, help="extra flags, e.g. -- --allow-net")
    p.set_defaults(fn=_tools.cmd_watch)

    p = sub.add_parser("bench", help="time a program over several runs (output suppressed)")
    p.add_argument("file")
    p.add_argument("-n", "--runs", type=int, default=5)
    p.add_argument("--warmup", type=int, default=1)
    perm_flags(p)
    p.set_defaults(fn=lambda a: _tools.cmd_bench(a, _make_interp, _read, _report))

    p = sub.add_parser("doc", help="documentation for built-ins and modules (apsi doc nn, apsi doc sqrt), or the API "
                                   "of your own code (apsi doc src --out API.md)")
    p.add_argument("name", nargs="?")
    p.add_argument("filter", nargs="?", help="only list names containing this text")
    p.add_argument("--out", help="with a file or folder: write the Markdown here")
    p.set_defaults(fn=_tools.cmd_doc)

    p = sub.add_parser("completion", help="print a shell completion script (bash, zsh, fish, powershell)")
    p.add_argument("shell", choices=["bash", "zsh", "fish", "powershell"])
    p.set_defaults(fn=lambda a: _tools.cmd_completion(a, ap))

    p = sub.add_parser("help", help="show help for a command (apsi help run)")
    p.add_argument("topic", nargs="?")
    p.set_defaults(fn=lambda a: (sub.choices[a.topic].print_help() if a.topic in sub.choices
                                 else ap.print_help()) or 0)
    from . import build as _build
    _build.register(sub, perm_flags)
    from . import loadtest as _loadtest
    _loadtest.register(sub)
    from . import bundle as _bundle
    _bundle.register(sub)
    from .shader import tool as _shtool
    _shtool.register(sub)
    from . import isowriter as _iso
    _iso.register(sub)
    from . import guide as _guide
    _guide.register(sub)
    return ap, sub


def main(argv=None):
    _utf8()
    _sigpipe()
    argv = _glue_flag_values(list(sys.argv[1:] if argv is None else argv))
    if argv[:1] not in (["doctor"], ["--version"], ["-V"], ["--help"], ["-h"], []) and not argv[0].startswith("_aot"):
        from .hardware import require_supported       # (the machines Apsi supports: docs/INSTALL.md)
        why = require_supported()
        if why:
            sys.stderr.write(f"apsi: this machine is not supported: {why}.\n"
                             "  See `apsi doctor` and docs/INSTALL.md (supported processors and graphics cards).\n")
            return 5
    if argv[:1] == ["_aot_full"]:                 # apsi run's background -O3 build
        return _aot_full(argv[1:])
    if argv[:1] == ["_aot_build"]:                # apsi run's background build (quick, then full)
        return _aot_build(argv[1:])
    light = bool(argv) and (argv[0] == "run" or (argv[0].endswith(".apsi") and os.path.isfile(argv[0]))) \
        and not any(a in ("-h", "--help") for a in argv[1:2])
    if not light and argv[:1] == ["build"] and not any(a in ("-h", "--help") for a in argv[1:2]):
        light = "build"
    ap, sub = _parser(light=light)
    if light is True and argv[0] != "run":
        argv = ["run"] + argv
    argv = _shortcut(argv, set(sub.choices), ap)
    if argv is None:
        return 2
    if argv and argv[0] == "run" and "--" in argv[1:]:
        # apsi run app.apsi [apsi flags] -- [program arguments, passed untouched]
        cut = argv.index("--", 1)
        args = sub.choices["run"].parse_intermixed_args(argv[1:cut])
        args.args = list(args.args or []) + argv[cut + 1:]
        args.cmd = "run"
    elif argv and argv[0] == "run" and not any(a in ("-h", "--help") for a in argv[1:]):
        # flags may come before or after the program arguments: apsi run app.apsi a b --allow-net
        args = sub.choices["run"].parse_intermixed_args(argv[1:])
        args.cmd = "run"
    else:
        args = ap.parse_args(argv)
    if not args.cmd:
        ap.print_help()
        return 0
    try:
        if args.cmd in ("run", "test", "eval", "bench"):
            from . import runner
            return runner.call(args.fn, args) or 0
        return args.fn(args) or 0
    except KeyboardInterrupt:
        print("\napsi: interrupted", file=sys.stderr)
        return 130


def _shortcut(argv, commands, ap):
    """Map the short forms (`apsi`, `apsi file.apsi`, `apsi -e`, `apsi TASK`) onto real commands."""
    if not argv:
        return ["repl"] if sys.stdin.isatty() else ["run", "-"]
    first = argv[0]
    if first in ("-e", "-c", "--eval"):
        return ["eval"] + argv[1:]
    if first in ("-i", "--interactive"):
        return ["repl"] + argv[1:]
    if first == "-":
        return ["run"] + argv
    if first.startswith(("--allow-", "--profile", "--sandbox", "--trust", "--engine")):
        # permission flags before -e CODE or a file: `apsi --allow-python app.apsi` = `apsi run --allow-python app.apsi`
        for flag in ("-e", "-c", "--eval"):
            if flag in argv:
                i = argv.index(flag)
                return ["eval"] + argv[:i] + argv[i + 1:]
        if any(t.lower().endswith(".apsi") for t in argv if not t.startswith("-")):
            return ["run"] + argv
    if first.startswith("-") or first in commands:
        return argv
    if first.endswith(".apsi") or os.path.isfile(first):
        return ["run"] + argv
    from .project import load_project, tasks_of
    try:
        root, cfg = load_project()
    except SystemExit:
        root, cfg = None, {}
    if root and first in tasks_of(cfg):
        return ["task"] + argv
    import difflib
    close = difflib.get_close_matches(first, sorted(commands), n=3, cutoff=0.5)
    msg = f"apsi: '{first}' is not a command, a .apsi file or a project task"
    if close:
        msg += f"\n  did you mean: {', '.join(close)}"
    print(msg + "\n  see: apsi --help", file=sys.stderr)
    return None
