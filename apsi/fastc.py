"""Small C kernels compiled on first use by ANX, cached per user; everything works without them."""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import threading

_LOCK = threading.Lock()
_LIBS = {}


def _cache_dir():
    base = os.environ.get("APSI_HOME") or os.path.join(os.path.expanduser("~"), ".apsi")
    d = os.path.join(base, "native-c")
    os.makedirs(d, exist_ok=True)
    return d


def load(name):
    """The compiled library for apsi/csrc/<name>.c, or None (no compiler, or it failed)."""
    with _LOCK:
        if name in _LIBS:
            return _LIBS[name]
        lib = None
        if os.environ.get("APSI_NO_C") != "1":
            try:
                lib = _build(name)
            except Exception:                                  # noqa: BLE001 - fall back to NumPy/Python
                lib = None
        _LIBS[name] = lib
        return lib


def _build(name):
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", name + ".c")
    from .anxld.inproc import load_c, usable
    if usable():
        return load_c(src)                                     # (ANX: no C compiler)
    return None                                                # (no ANX in this process: NumPy / Python)
