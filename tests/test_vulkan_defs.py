"""apsi_vkdefs.h declares the part of Vulkan Apsi uses without the SDK: every struct must have the size and field
offsets of the real vulkan_core.h (checked when the header and a C compiler are installed)."""
import os
import re
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFS = os.path.join(ROOT, "apsi", "aot", "rt", "apsi_vkdefs.h")
REAL = "/usr/include/vulkan/vulkan_core.h"
SKIP = {"VkPhysicalDeviceLimits", "VkPhysicalDeviceSparseProperties", "VkClearValue"}   # size only / a union


def structs():
    src = open(DEFS, encoding="utf-8").read()
    out = []
    for m in re.finditer(r"typedef (struct|union) (\w+) \{(.*?)\}\s*(\w+);", src, re.S):
        name, body = m.group(2), m.group(3)
        if "Win32" in name:                                 # (needs windows.h: checked by its Windows build)
            continue
        fields = []
        for decl in body.split(";"):
            decl = re.sub(r"\[[^\]]*\]", "", decl).strip()
            if not decl or decl.startswith("struct"):
                continue
            head, *rest = decl.split(",")
            names = [head.split()[-1].lstrip("*")] + [r.strip().lstrip("*") for r in rest]
            fields += names
        out.append((name, fields))
    return out


def program(header, items):
    lines = ["#include <stdio.h>", "#include <stddef.h>", f'#include "{header}"']
    if header == REAL:                                     # (the X11 surface struct lives in its own header)
        lines += ["#include <X11/Xlib.h>", "#include <vulkan/vulkan_xlib.h>"]
    lines.append("int main(void) {")
    for name, fields in items:
        lines.append(f'    printf("{name} %zu\\n", sizeof({name}));')
        if name in SKIP:
            continue
        for f in fields:
            lines.append(f'    printf("{name}.{f} %zu\\n", offsetof({name}, {f}));')
    lines.append("    return 0;\n}")
    return "\n".join(lines)


@pytest.mark.skipif(not (os.path.exists(REAL) and os.path.exists("/usr/include/X11/Xlib.h") and shutil.which("cc")),
                    reason="needs vulkan_core.h, Xlib.h and cc")
def test_layouts_match_the_real_header(tmp_path):
    items = structs()
    assert len(items) > 40
    outs = []
    for k, header in enumerate((DEFS, REAL)):
        c = tmp_path / f"p{k}.c"
        c.write_text(program(header, items))
        exe = tmp_path / f"p{k}"
        r = subprocess.run(["cc", str(c), "-o", str(exe)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        outs.append(subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.splitlines())
    diff = [(a, b) for a, b in zip(*outs) if a != b]
    assert not diff, diff[:20]
