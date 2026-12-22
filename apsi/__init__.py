"""Apsi — a language for AI and physics with units, shapes and autodiff built in."""
__version__ = "3.12.2"
__label__ = ""                                   # shown after the number when set: Apsi X.Y.Z (label)

import sys as _sys

if _sys.version_info < (3, 11):                   # pragma: no cover - depends on the interpreter
    raise ImportError(f"Apsi {__version__} needs Python 3.11 or newer (this is "
                      f"{_sys.version_info.major}.{_sys.version_info.minor}); install a newer Python or use the "
                      f"Windows installer / portable Linux build, which bring their own")



if _sys.maxsize <= 2 ** 32:                       # pragma: no cover - depends on the interpreter
    raise ImportError(f"Apsi {__version__} runs on 64-bit systems only (x86-64 or ARM64) with a 64-bit Python; "
                      f"this Python is 32-bit")

from . import _optional as _opt                    # NumPy only for the Python host (see _optional.py)
_opt.install()


def __getattr__(name):                            # the interpreter (and NumPy) load only when something uses them:
    if name in ("Interpreter", "run_source", "run_file"):   # apsi build and apsi run on the own runtime start faster
        from . import interpreter
        return getattr(interpreter, name)
    raise AttributeError(f"module 'apsi' has no attribute '{name}'")
