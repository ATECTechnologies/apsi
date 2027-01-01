"""Interop with other languages and the outside world, gated by permissions.

  python : pyimport("numpy"), to_torch(x), from_torch(t), to_py(x), from_py(v)
  ffi    : cload("libm.so") -> lib.fn("cos", [f64], f64)  (C / C++ extern "C" / Rust ...)
  net    : http_get(url), http_post_json(url, data)
  fs     : read_text, write_text, load_csv, save_csv, load_json, save_json
"""
import ctypes
import json
import os

import numpy as np

from . import ops
from .errors import RuntimeErr
from .units import Quantity, make, parse_unit
from .values import Record, StructInstance, Dtype


from .security import PermissionErr, need as _need, check_path, check_net, check_env, resolve_checked  # noqa: F401


# ------------------------------------------------------------------ values <-> Python
def to_py(x):
    """to_py(x) -> Python value
    An Apsi value as plain Python data that Python libraries and JSON understand: tensors become lists,
    records become dicts, and a quantity with a unit becomes {"value": …, "unit": "…"}.

    Module: built-in, and python.to_py (use python)
    See also: from_py"""
    if isinstance(x, Quantity):
        v = x.magnitude
        v = v.tolist() if isinstance(v, np.ndarray) else float(v)
        return {"value": v, "unit": x.unit}
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [to_py(i) for i in x]
    if isinstance(x, dict):
        return {str(k): to_py(v) for k, v in x.items()}
    if isinstance(x, Record):
        return {k: to_py(v) for k, v in x.fields.items()}
    if isinstance(x, StructInstance):
        return {k: to_py(v) for k, v in x.fields.items()}
    from fractions import Fraction
    if isinstance(x, Fraction):
        return float(x)
    return x


def from_py(x):
    """from_py(x) -> Apsi value
    Python data (or parsed JSON) as Apsi values: lists, dicts and numbers as they are, and a dict
    {"value": …, "unit": "…"} as a quantity with that unit (the reverse of to_py).

    Module: built-in, and python.from_py (use python)
    See also: to_py"""
    if isinstance(x, dict):
        if set(x) == {"value", "unit"}:
            scale, dim = parse_unit(x["unit"])
            v = np.asarray(x["value"], dtype=float) if isinstance(x["value"], list) else float(x["value"])
            return make(v * scale, dim, (x["unit"], scale))
        return {k: from_py(v) for k, v in x.items()}
    if isinstance(x, list):
        if x and all(isinstance(i, (int, float)) and not isinstance(i, bool) for i in x):
            return np.asarray(x)
        if x and all(isinstance(i, list) for i in x):
            try:
                a = np.asarray(x)
                if a.dtype != object:
                    return a
            except ValueError:
                pass
        return [from_py(i) for i in x]
    return x


def _to_torch(x, device=None):
    import torch
    r = ops.raw(x)
    t = torch.as_tensor(np.asarray(r))
    return t.to(device) if device else t


def _from_torch(t):
    return t.detach().cpu().numpy()


# ------------------------------------------------------------------ C / C++ FFI
_CTYPES = {"f64": ctypes.c_double, "f32": ctypes.c_float, "i32": ctypes.c_int32,
           "i64": ctypes.c_int64, "void": None, "str": ctypes.c_char_p,
           "ptr_f64": ctypes.POINTER(ctypes.c_double), "ptr_f32": ctypes.POINTER(ctypes.c_float),
           "ptr_i32": ctypes.POINTER(ctypes.c_int32), "ptr_i64": ctypes.POINTER(ctypes.c_int64),
           "u8": ctypes.c_uint8, "u16": ctypes.c_uint16, "u32": ctypes.c_uint32, "u64": ctypes.c_uint64,
           "i8": ctypes.c_int8, "i16": ctypes.c_int16,
           "ptr_u8": ctypes.POINTER(ctypes.c_uint8), "ptr_void": ctypes.c_void_p}


def _buffer_ptr(a, t):
    """A writable buffer's address for C (not copied: C writes into it): a bytearray, a NumPy array (uint8 for
    ptr_u8, any type for ptr_void) or a layout view. bytes (read-only) go as a copy."""
    if hasattr(a, "_m") and hasattr(a, "_o"):                  # a layout view: its memory from its offset
        a = np.frombuffer(object.__getattribute__(a, "_m"), np.uint8)[object.__getattribute__(a, "_o"):]
    if isinstance(a, bytes):
        a = np.frombuffer(bytearray(a), np.uint8)
    if isinstance(a, bytearray):
        a = np.frombuffer(a, np.uint8)
    if not isinstance(a, np.ndarray) or not a.flags["C_CONTIGUOUS"]:
        raise RuntimeErr(f"{t} takes a bytearray, a contiguous tensor or a layout view")
    if t == "ptr_u8" and a.dtype != np.uint8:
        a = a.view(np.uint8) if a.dtype.itemsize == 1 else a.reshape(-1).view(np.uint8)
    return a, (a.ctypes.data_as(_CTYPES[t]) if t == "ptr_u8" else ctypes.c_void_p(a.ctypes.data))
_NP_FOR_PTR = {"ptr_f64": np.float64, "ptr_f32": np.float32, "ptr_i32": np.int32, "ptr_i64": np.int64}


def _tname(t):
    if isinstance(t, Dtype):
        return t.name
    if type(t).__name__ == "Scalar" and hasattr(t, "ctype"):      # layout.u8 … layout.f64
        return t.name
    return str(t)


class CFunction:
    def __init__(self, cfn, name, argtypes, restype):
        self.cfn, self.name, self.argtypes, self.restype = cfn, name, argtypes, restype

    def __call__(self, *args):
        if len(args) != len(self.argtypes):
            raise RuntimeErr(f"C function {self.name} takes {len(self.argtypes)} argument(s), got {len(args)}")
        conv, keepalive = [], []
        for a, t in zip(args, self.argtypes):
            if isinstance(a, Quantity):
                raise RuntimeErr(f"pass plain numbers to C ({self.name}); use x.magnitude")
            if t in _NP_FOR_PTR:
                arr = np.ascontiguousarray(a, dtype=_NP_FOR_PTR[t])
                if isinstance(a, np.ndarray) and arr is not a:
                    raise RuntimeErr(f"argument for {t} must be a contiguous {t[4:]} tensor "
                                     f"(use tensor(x, dtype={t[4:]}))")
                conv.append(arr.ctypes.data_as(_CTYPES[t]))
            elif t in ("ptr_u8", "ptr_void"):
                keep, ptr = _buffer_ptr(a, t)
                conv.append(ptr)
                keepalive.append(keep)
            elif t == "str":
                conv.append(str(a).encode())
            else:
                conv.append(a)
        r = self.cfn(*conv)
        if self.restype == "str" and r is not None:
            return r.decode()
        return r


class CLibrary:
    def __init__(self, path, lib=None):
        self.path = path
        self.lib = lib if lib is not None else ctypes.CDLL(path)

    def fn(self, name, argtypes=(), restype="f64"):
        """Declare a C function signature: lib.fn("dot", [ptr_f64, ptr_f64, i64], f64)."""
        args = [_tname(a) for a in argtypes]
        res = _tname(restype)
        for t in args + [res]:
            if t not in _CTYPES:
                raise RuntimeErr(f"unknown C type '{t}'; use one of {', '.join(_CTYPES)}")
        cfn = getattr(self.lib, name)
        cfn.argtypes = [_CTYPES[t] for t in args]
        cfn.restype = _CTYPES[res]
        return CFunction(cfn, name, args, res)


def library_candidates(path):
    """vecmath -> [vecmath.dll, libvecmath.dll] on Windows, [libvecmath.so, vecmath.so] on Linux ..."""
    import sys
    d, base = os.path.split(path)
    if os.path.splitext(base)[1].lower() in (".dll", ".so", ".dylib") or ".so." in base:
        return [path]
    if sys.platform.startswith("win"):
        names = [base + ".dll", "lib" + base + ".dll"]
    elif sys.platform == "darwin":
        names = ["lib" + base + ".dylib", base + ".dylib", "lib" + base + ".so"]
    else:
        names = ["lib" + base + ".so", base + ".so"]
    if base.startswith("lib"):
        names.insert(0, base + (".dll" if sys.platform.startswith("win") else
                                ".dylib" if sys.platform == "darwin" else ".so"))
    return [os.path.join(d, n) for n in names]


def resolve_library(path, base_dir, must_exist=True):
    cands = library_candidates(path)
    for c in cands:
        for full in ([c] if os.path.isabs(c) else [os.path.join(base_dir, c), c]):
            if os.path.exists(full):
                return full
    if not must_exist:
        c = cands[0]
        return c if os.path.isabs(c) else os.path.join(base_dir, c)
    # fall back to the system loader search path (e.g. "m", "kernel32")
    import ctypes.util
    sysname = ctypes.util.find_library(os.path.basename(path))
    return sysname or cands[0]


# ------------------------------------------------------------------ pure Python standard modules
# These modules only compute: they cannot read files, open connections or start programs, so programs may use
# them without --allow-python. Only their public functions, classes and constants are exposed (no submodules), so
# nothing reaches os/sys through them. `apsi convert` relies on this to keep collections, heapq, itertools, re …
PURE_MODULES = {"collections", "heapq", "bisect", "itertools", "functools", "copy", "string", "re", "textwrap",
                "fractions", "decimal", "datetime", "calendar", "enum", "statistics", "cmath", "math", "random",
                "json", "typing", "dataclasses", "array", "numbers", "difflib", "unicodedata", "hashlib", "hmac",
                "base64", "binascii", "zlib", "struct", "secrets", "graphlib", "colorsys", "uuid", "keyword",
                "html", "abc", "contextlib", "pprint", "time", "argparse", "warnings", "operator", "queue",
                "threading", "ipaddress", "shlex", "weakref", "numbers", "zoneinfo", "textwrap"}
_PURE_DROP = {"functools": {"_lru_cache_wrapper"}, "pprint": {"PrettyPrinter"}, "operator": {"attrgetter",
                                                                                              "methodcaller"},
              "contextlib": {"redirect_stdout", "redirect_stderr", "chdir"}, "random": {"SystemRandom"},
              "uuid": {"getnode", "uuid1"}}
_pure_cache = {}


class PyModuleMissing(RuntimeErr, ModuleNotFoundError):
    """A missing Python module: an Apsi error that `except ImportError` in converted code also catches."""


def pure_module(name):
    if name not in _pure_cache:
        import importlib
        import types
        from .values import Namespace
        mod = importlib.import_module(name)
        drop = _PURE_DROP.get(name, set())
        members = {}
        for k in dir(mod):
            if k.startswith("_") or k in drop:
                continue
            v = getattr(mod, k)
            if isinstance(v, types.ModuleType):
                continue
            members[k] = v
        _pure_cache[name] = Namespace(name, members)
    return _pure_cache[name]


# ------------------------------------------------------------------ install
def install(interp):
    g = interp.globals.vars

    def _python_flag(name):
        from .guard import ESCAPE_MODULES, SAFE_SUBMODULES
        root = str(name).split(".")[0]
        return "--allow-python=all" if (root in ESCAPE_MODULES or root.startswith("_")) \
            and str(name) not in SAFE_SUBMODULES else "--allow-python"

    def _need_python(what, flag="--allow-python"):
        if not interp.policy.python:
            raise PermissionErr(f"{what} uses Python and needs {flag} (or --allow-all)")
        if flag.endswith("=all") and interp.policy.python != "all":
            raise PermissionErr(f"{what} would bypass Apsi's permissions; it needs {flag} (or the developer "
                                f"profile)")

    def pyimport(name):
        """pyimport(name) -> Module
    A Python module, by its dotted name. Modules that only compute (math, json, re, collections, datetime …)
    need no permission; any other needs --allow-python, and modules that reach the rest of the computer
    (os, sys, subprocess, socket, pathlib …) need --allow-python=all. asyncio gives Apsi's own event loop.

    Example
      let j = pyimport("json")
      print(j.dumps([1, 2]))                   # [1, 2]

    Module: built-in, and python.pyimport / python.import_ (use python)
    See also: pyfrom, python.eval, python.call"""
        if str(name) in PURE_MODULES:
            return pure_module(str(name))
        if str(name) == "asyncio":                 # Apsi's own asyncio (as in native programs), never Python's
            from .asyncio_host import module as _own_asyncio
            return _own_asyncio()
        _need_python(f"pyimport(\"{name}\")", _python_flag(name))
        from .guard import check_pyimport
        check_pyimport(interp.policy, str(name))
        import importlib, sys as _sys
        # launchers run Python isolated (-I); local modules next to the program are found
        # only for programs that were explicitly granted --allow-python
        # the program's own folder too: a module kept as Python next to a converted program (apsi convert --only)
        here = interp.dir_stack[-1] if getattr(interp, "dir_stack", None) else None
        added = [d for d in dict.fromkeys([os.getcwd(), here]) if d and d not in _sys.path]
        _sys.path.extend(added)
        try:
            return importlib.import_module(name)
        except ImportError as e:
            err = PyModuleMissing(f"Python module '{name}' is not installed ({e})")
            err.name = name
            raise err from None
        finally:
            for d in added:
                if d in _sys.path:
                    _sys.path.remove(d)

    def pymodule(name, source):
        """A Python module made from source text kept in the program (e.g. a raw string r#"..."#): registered under
        `name`, so Python code (and pyimport(name)) imports it like a file. The same source again: the same module."""
        _need(interp, "python", f"pymodule(\"{name}\")")
        import sys as _sys, types as _types, hashlib as _hl
        name, source = str(name), str(source)
        digest = _hl.sha256(source.encode("utf-8")).hexdigest()
        old = _sys.modules.get(name)
        if old is not None and getattr(old, "__apsi_source__", None) == digest:
            return old
        mod = _types.ModuleType(name)
        here = interp.dir_stack[-1] if getattr(interp, "dir_stack", None) else os.getcwd()
        mod.__file__ = os.path.join(here, f"<{name}>")
        mod.__apsi_source__ = digest
        _sys.modules[name] = mod
        try:
            exec(compile(source, f"<{name}>", "exec"), mod.__dict__)
        except BaseException:
            _sys.modules.pop(name, None)
            raise
        return mod

    def to_torch(x, device=None):
        _need(interp, "python", "to_torch()")
        try:
            return _to_torch(x, device)
        except ImportError:
            raise RuntimeErr("PyTorch is not installed (pip install torch)")

    def from_torch(t):
        _need(interp, "python", "from_torch()")
        return _from_torch(t)

    def cload(path):
        _need(interp, "ffi", f"cload(\"{path}\")")
        from .aot.csource import is_source, FORTRAN_SUFFIXES
        if is_source(path) or str(path).lower().endswith(FORTRAN_SUFFIXES):   # a C / C++ / Fortran source: built once
            src = path if os.path.isabs(path) else os.path.join(interp.dir_stack[-1], path)
            from .anxld.inproc import usable
            if src.lower().endswith(".c") and usable():
                from .anxld.inproc import load_c         # ANX: compiled and loaded here, no C compiler
                try:
                    return CLibrary(src, load_c(src))
                except Exception as e:                   # noqa: BLE001 - reported
                    raise RuntimeErr(f"cannot build '{path}' with ANX: {e}")
            if src.lower().endswith(".c"):
                raise RuntimeErr(f"cannot build '{path}' here: ANX compiles C in an x86-64 process")
            raise RuntimeErr(f"cload('{path}'): Apsi builds C itself; C++ and Fortran are converted to Apsi first "
                             f"(apsi convert {os.path.basename(path)})")
        found = resolve_library(path, interp.dir_stack[-1])
        from .guard import check_native
        found = check_native(interp.policy, found) if os.path.exists(found) else found
        try:
            return CLibrary(found)
        except OSError as e:
            raise RuntimeErr(f"cannot load C library '{found}': {e}")

    def library_path(path):
        """The actual file cload() would load (e.g. vecmath -> vecmath.dll on Windows)."""
        return resolve_library(path, interp.dir_stack[-1], must_exist=False)

    def _rpath(p):
        return check_path(interp, p, "read")

    def _wpath(p):
        full = check_path(interp, p, "write")
        os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
        return full

    def exists(path):
        return os.path.exists(_rpath(path))

    def read_text(path):
        with open(_rpath(path), encoding="utf-8-sig") as fh:
            return fh.read()

    def write_text(path, text):
        with open(_wpath(path), "w", encoding="utf-8") as fh:
            fh.write(str(text))

    def read_bytes(path):
        """The whole file as bytes (no decoding, no newline translation)."""
        with open(_rpath(path), "rb") as fh:
            return fh.read()

    def write_bytes(path, data):
        """Write bytes (or a bytearray, or a list of integers 0..255) to a file exactly as given; returns the
        number of bytes written."""
        if isinstance(data, str):
            raise TypeError("write_bytes() takes bytes, a bytearray or a list of integers 0..255, not str "
                          "(use write_text for text, or encode it: s.encode())")
        try:
            raw = bytes(data)
        except (TypeError, ValueError) as e:
            raise TypeError(f"write_bytes() takes bytes, a bytearray or a list of integers 0..255 ({e})") from None
        with open(_wpath(path), "wb") as fh:
            fh.write(raw)
        return len(raw)

    def _npy(path):
        p = str(path)
        return p if p.endswith(".npy") else p + ".npy"

    def save_npy(path, x):
        """Save a tensor as a NumPy .npy file (.npy is added when missing); returns the path written."""
        full = _wpath(_npy(path))
        np.save(full, np.asarray(ops.raw(x)))
        return _npy(path)

    def load_npy(path):
        """Load a NumPy .npy file as a tensor (.npy is added when missing)."""
        with open(_rpath(_npy(path)), "rb") as fh:
            return np.load(fh, allow_pickle=False)

    def load_json(path):
        with open(_rpath(path), encoding="utf-8-sig") as fh:
            return from_py(json.load(fh))

    def save_json(path, value):
        with open(_wpath(path), "w", encoding="utf-8") as fh:
            json.dump(to_py(value), fh, ensure_ascii=False, indent=2)

    def load_csv(path, skip_header=0):
        return np.loadtxt(_rpath(path), delimiter=",", skiprows=int(skip_header), ndmin=1)

    def save_csv(path, data, header=""):
        np.savetxt(_wpath(path), np.asarray(ops.raw(data)), delimiter=",", header=header, comments="")

    def _check_url(url, what):
        from urllib.parse import urlparse
        u = urlparse(str(url))
        if u.scheme not in ("http", "https"):
            raise PermissionErr(f"{what}: only http:// and https:// URLs are allowed")
        if u.username or u.password:
            raise PermissionErr(f"{what}: credentials inside URLs are not allowed (use a header)")
        port = u.port or (443 if u.scheme == "https" else 80)
        check_net(interp, u.hostname or "", port, what)
        resolve_checked(interp, u.hostname or "", port, what)

    MAX_BODY = int(os.environ.get("APSI_HTTP_MAX_BYTES", 64 * 1024 * 1024))

    def _opener(what):
        import urllib.request

        class Guard(urllib.request.HTTPRedirectHandler):
            max_redirections = 5

            def redirect_request(self, req, fp, code, msg, headers, newurl):
                _check_url(newurl, what + " (redirect)")   # every hop must pass the same policy
                return super().redirect_request(req, fp, code, msg, headers, newurl)
        return urllib.request.build_opener(Guard)

    def _read(resp, what):
        data = resp.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise RuntimeErr(f"{what}: response larger than {MAX_BODY} bytes (set APSI_HTTP_MAX_BYTES)")
        return data

    def http_get(url, timeout=30):
        _check_url(url, "http_get()")
        import urllib.request
        req = urllib.request.Request(str(url), headers={"User-Agent": f"apsi/{__import__('apsi').__version__}"})
        with _opener("http_get()").open(req, timeout=timeout) as r:
            return _read(r, "http_get()").decode("utf-8", "replace")

    def http_post_json(url, data, timeout=30):
        _check_url(url, "http_post_json()")
        import urllib.request
        body = json.dumps(to_py(data)).encode()
        req = urllib.request.Request(str(url), body, {"Content-Type": "application/json",
                                                      "User-Agent": f"apsi/{__import__('apsi').__version__}"})
        with _opener("http_post_json()").open(req, timeout=timeout) as r:
            return from_py(json.loads(_read(r, "http_post_json()").decode()))

    def json_parse(text):
        return from_py(json.loads(text))

    def json_str(value, indent=None, sort_keys=False, ensure_ascii=False, separators=None, default=None):
        return json.dumps(to_py(value), ensure_ascii=ensure_ascii, indent=indent, sort_keys=sort_keys,
                          separators=separators, default=default)

    def permissions():
        return sorted(interp.permissions)

    def getenv(name, default=None):
        """Read an environment variable (needs --allow-env); the place for secrets like API keys."""
        check_env(interp, str(name))
        return os.environ.get(str(name), default)

    def drop_permissions(*names):
        """drop_permissions(name, ...) -> List
    Give up permissions for the rest of the run: "read", "write", "net", "env", "python", "ffi", or "all". A
    program can do this after it has read its configuration or opened what it needs, so a bug or a bad input later
    cannot use them. Nothing can give them back. Returns the permissions still held, as permissions() does.

    Example
      drop_permissions("net", "env")
      print(permissions())                    # ["fs"]

    Module: built-in
    See also: permissions, security_policy"""
        known = ("read", "write", "net", "env", "python", "ffi", "all")
        pol = interp.policy
        for n in names:
            n = str(n)
            if n not in known:
                from .errors import did_you_mean
                raise ValueError(f"drop_permissions: unknown permission '{n}' (use one of {', '.join(known)})"
                               + did_you_mean(n, known))
            for k in (("read", "write", "net", "env", "python", "ffi") if n == "all" else (n,)):
                setattr(pol, k, False if k in ("python", "ffi") else [])
        return sorted(interp.permissions)

    def security_policy():
        from .values import Record
        return Record(**interp.policy.describe())

    funcs = dict(exists=exists, library_path=library_path, pyimport=pyimport, pymodule=pymodule, to_torch=to_torch, from_torch=from_torch, to_py=to_py,
                 from_py=from_py, cload=cload, read_text=read_text, write_text=write_text,
                 read_bytes=read_bytes, write_bytes=write_bytes, save_npy=save_npy, load_npy=load_npy,
                 load_json=load_json, save_json=save_json, load_csv=load_csv, save_csv=save_csv,
                 http_get=http_get, http_post_json=http_post_json, json_parse=json_parse,
                 json_str=json_str, permissions=permissions, drop_permissions=drop_permissions, getenv=getenv,
                 security_policy=security_policy)
    g.update(funcs)
    for t in ("ptr_f64", "ptr_f32", "ptr_i32", "ptr_i64", "ptr_u8", "ptr_void", "void"):
        g[t] = Dtype(t, None)
    g["cstr"] = Dtype("str", None)
    interp.modules["io"] = {k: funcs[k] for k in ("exists", "read_text", "write_text", "read_bytes", "write_bytes",
                                                 "save_npy", "load_npy", "load_json", "save_json",
                                                 "load_csv", "save_csv", "json_parse", "json_str")}
    interp.modules["ffi"] = {"cload": cload, "ptr_f64": g["ptr_f64"], "ptr_f32": g["ptr_f32"],
                             "ptr_i32": g["ptr_i32"], "ptr_i64": g["ptr_i64"], "ptr_u8": g["ptr_u8"],
                             "ptr_void": g["ptr_void"], "void": g["void"],
                             **{t: Dtype(t, None) for t in ("u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f32", "f64")}}
    def pyfrom(module, name):
        """pyfrom(module, name) -> value
    One name from a Python module (Python's `from module import name`), with pyimport's permission rules.

    Example
      let Counter = pyfrom("collections", "Counter")
      print(Counter("abca")["a"])              # 2

    Module: built-in, and python.get (use python)
    See also: pyimport"""
        mod = pyimport(module)
        try:
            return getattr(mod, str(name))
        except AttributeError:
            raise RuntimeErr(f"Python module '{module}' has no name '{name}'") from None

    def py_call(module, name, *args, **kwargs):
        """python.call(module, name, *args, **kwargs) -> value
    Call the function `name` of a Python module with the arguments given (Apsi values are passed as they
    are; to_py / from_py convert units and records). Permissions as pyimport.

    Example
      use python
      print(python.call("math", "gcd", 12, 18))   # 6

    Module: python (use python)
    See also: pyimport, python.get"""
        f = pyfrom(module, name)
        if not callable(f):
            raise RuntimeErr(f"python.call: '{module}.{name}' is {type(f).__name__}, not a function")
        return f(*args, **kwargs)

    def py_eval(source):
        """python.eval(source) -> value
    Evaluate one Python expression and return its value. The expression can do anything Python can, so it
    needs --allow-python=all.

    Example (run with --allow-python=all)
      use python
      print(python.eval("2 ** 10"))            # 1024

    Module: python (use python)
    See also: pymodule, pyimport"""
        _need_python("python.eval()", "--allow-python=all")
        import builtins as _b
        return eval(compile(str(source), "<python.eval>", "eval"), {"__builtins__": _b})

    import sys as _sysv
    py_version = ".".join(str(x) for x in _sysv.version_info[:3])
    pymodule.__doc__ = """pymodule(name, source) -> Module
    A Python module made from source text kept in the program (for example a raw string r#"..."#),
    registered under `name` so pyimport(name) finds it. Needs --allow-python.

    Module: built-in, and python.pymodule (use python)
    See also: pyimport, python.eval"""
    to_torch.__doc__ = """to_torch(x, device=none) -> torch.Tensor
    An Apsi tensor as a PyTorch tensor (PyTorch must be installed; needs --allow-python). device: "cpu",
    "cuda" … (none: the CPU).

    Module: built-in, and python.to_torch (use python)
    See also: from_torch"""
    from_torch.__doc__ = """from_torch(t) -> Tensor
    A PyTorch tensor as an Apsi tensor (copied to the CPU). Needs --allow-python.

    Module: built-in, and python.from_torch (use python)
    See also: to_torch"""
    interp.modules["python"] = {"pyimport": pyimport, "import_": pyimport, "pyfrom": pyfrom, "get": pyfrom,
                                "call": py_call, "eval": py_eval, "pymodule": pymodule, "version": py_version,
                                "to_torch": to_torch, "from_torch": from_torch, "to_py": to_py, "from_py": from_py}
    interp.module_docs = getattr(interp, "module_docs", {})
    interp.module_docs["python"] = (
        "Python from Apsi: import Python modules, call their functions and convert values. Modules that only "
        "compute need no permission; others need --allow-python, and those that reach the rest of the computer "
        "(os, subprocess, socket …) and python.eval need --allow-python=all. "
        "Import it with `use python` (or `import python`).")
    class HTTPError(ConnectionError):
        """an answer of 400 or more (as `use net` in native programs): code, reason, headers, body"""

    class Response:
        def __init__(self, status, reason, headers, body, url):
            self.status, self.reason, self.headers, self.body, self.url = status, reason, headers, body, url

        def text(self):
            return self.body.decode("utf-8", "replace")

        def json(self):
            return from_py(json.loads(self.body.decode("utf-8")))

        def __str__(self):
            return f"<Response [{self.status}]>"

    def request(method, url, headers=None, body=None, timeout=30, what="request()"):
        """request(method, url, headers=none, body=none, timeout=30) -> Response (status, reason, headers, body,
    url, text(), json()); redirects followed (at most 5), an answer of 400 or more raises net.HTTPError"""
        import urllib.request
        import urllib.error
        _check_url(url, what)
        data = body.encode() if isinstance(body, str) else (bytes(body) if body is not None else None)
        hs = {"User-Agent": f"apsi/{__import__('apsi').__version__}"}
        for k, v in dict(to_py(headers) or {}).items():
            hs[str(k)] = str(v)
        req = urllib.request.Request(str(url), data, hs, method=str(method).upper())
        try:
            with _opener(what).open(req, timeout=float(timeout)) as r:
                return Response(r.status, r.reason, dict(r.headers.items()), _read(r, what), r.geturl())
        except urllib.error.HTTPError as e:
            err = HTTPError(f"HTTP Error {e.code}: {e.reason}")
            err.code, err.reason, err.headers = e.code, e.reason, dict(e.headers.items())
            err.body = e.read(MAX_BODY) if e.fp is not None else b""
            raise err from None

    def get(url, headers=None, timeout=30):
        return request("GET", url, headers, None, timeout, "get()")

    def post(url, body=None, headers=None, timeout=30):
        return request("POST", url, headers, body, timeout, "post()")

    interp.modules["net"] = {"http_get": http_get, "http_post_json": http_post_json, "request": request,
                             "get": get, "post": post, "HTTPError": HTTPError, "Response": Response}
    from .asyncio_host import MEMBERS as _asyncio_members
    interp.modules["asyncio"] = dict(_asyncio_members)          # use asyncio / import asyncio: Apsi's own
