import faulthandler
import os
import sys

# A crash in machine code (a bad pointer in a C library, a driver) prints where it happened instead of ending in
# silence; on Windows it also no longer opens the "Python has stopped working" dialog, which waits for a click
# and stalls scripts and test runs (APSI_CRASH_DIALOG=1 keeps the dialog).
try:
    faulthandler.enable(file=sys.stderr, all_threads=True)
except (RuntimeError, ValueError, AttributeError):   # (no usable stderr, e.g. a windowed program)
    pass
if os.name == "nt" and os.environ.get("APSI_CRASH_DIALOG") != "1":
    try:
        import ctypes
        # SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    except (OSError, AttributeError):
        pass

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
