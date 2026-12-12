"""ANX's own linker: object files to an executable, with no other linker.

elf.link(objects, out)  - x86-64 Linux: a position-independent executable that loads the C library through
                          the system's dynamic loader (ld-linux), as any program on the system does.
"""
from .elf import link, LinkError  # noqa: F401
