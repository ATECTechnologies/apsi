"""Apsi's shader language: SPIR-V checked by Khronos' validator (spirv-val), kernels run through Vulkan (any device,
Mesa's lavapipe on the processor in CI) against the same computation on the processor, and the Vulkan declarations
checked against the real header."""
import array
import ctypes
import os
import re
import shutil
import struct
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from apsi.shader import compile_spirv, ShaderError        # noqa: E402

RT = os.path.join(ROOT, "apsi", "aot", "rt")
SRC = open(os.path.join(HERE, "shader", "kernels.apsi"), encoding="utf-8").read()
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def spv(name, src=SRC):
    return compile_spirv(src, name, with_library=False)


@pytest.mark.skipif(not shutil.which("spirv-val"), reason="no spirv-val")
@pytest.mark.parametrize("name", ["saxpy", "stuff"])
def test_spirv_valid(name, tmp_path):
    code, _ = spv(name)
    p = tmp_path / f"{name}.spv"
    p.write_bytes(code)
    r = subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_errors_are_clear():
    with pytest.raises(ShaderError, match="unknown GPU function"):
        spv("k", "@kernel\nfn k(i: Int, x: Buffer[Float]):\n    x[i] = frobnicate(1.0)\n")
    with pytest.raises(ShaderError, match="needs a type"):
        spv("k", "@kernel\nfn k(i: Int, x):\n    pass\n")


@pytest.fixture(scope="module")
def vk(tmp_path_factory):
    if CC is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("vk")
    lib = d / "libapsivk.so"
    r = subprocess.run([CC, "-O2", "-shared", "-fPIC", "-o", str(lib), os.path.join(RT, "apsi_vk.c"), "-ldl"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    L = ctypes.CDLL(str(lib))
    L.apsi_vk_error.restype = ctypes.c_char_p
    L.apsi_vk_init.restype = ctypes.c_int
    if not L.apsi_vk_init():
        pytest.skip("no Vulkan device: " + L.apsi_vk_error().decode())
    return L


def run(L, name, n, scalars, bufs):
    code, st = spv(name)
    pc = struct.pack("<III", n, 1, 1)
    off = 12
    for (_, t), v in zip(st.scalars, scalars):
        pc += struct.pack("<f" if t.kind == "f32" else "<i", v)
    arrs = [array.array("f" if b[1].kind == "f32" else "i", data) for b, data in zip(st.buffers, bufs)]
    ptrs = (ctypes.c_void_p * len(arrs))(*[a.buffer_info()[0] for a in arrs])
    sizes = (ctypes.c_size_t * len(arrs))(*[a.itemsize * len(a) for a in arrs])
    wr = (ctypes.c_int * len(arrs))(*[1 if b[2] else 0 for b in st.buffers])
    groups = (n + st.local_size[0] - 1) // st.local_size[0]
    cb = ctypes.create_string_buffer(code)
    r = L.apsi_vk_run(cb, ctypes.c_size_t(len(code)), groups, 1, 1, pc, len(pc), len(arrs), ptrs, sizes, wr)
    assert r == 0, L.apsi_vk_error()
    return arrs


def test_vulkan_saxpy(vk):
    n = 1000
    x = [i * 0.5 for i in range(n)]
    out = run(vk, "saxpy", n, [2.0], [x, [1.0] * n])
    assert list(out[1]) == [2.0 * v + 1.0 for v in x]


def test_vulkan_ints_and_loops(vk):
    out = run(vk, "stuff", 300, [7], [[0.0] * 300, [0] * 300])
    for i in range(300):
        k = i
        while k > 10:
            k //= 2
            if k == 13:
                break
        assert out[1][i] == (i * 7) // 3 - i % 4 + k                 # floor division and modulo as Apsi's


@pytest.mark.skipif(CC is None or not os.path.exists("/usr/include/vulkan/vulkan_core.h"),
                    reason="no Vulkan header")
def test_vulkan_declarations_match_header(tmp_path):
    src = open(os.path.join(RT, "apsi_vkdefs.h"), encoding="utf-8").read()
    lines = []
    for name, body, _ in re.findall(r"typedef struct (Vk\w+) \{(.*?)\}\s*(Vk\w+);", src, re.S):
        fields = []
        if name not in ("VkPhysicalDeviceLimits", "VkPhysicalDeviceSparseProperties"):
            for decl in body.split(";"):
                decl = re.sub(r"\[.*?\]", "", decl.strip())
                if decl:
                    fields += [re.findall(r"\w+", part)[-1] for part in decl.split(",")]
        lines.append(f'printf("{name} %zu", sizeof({name}));' +
                     "".join(f'printf(" %zu", offsetof({name}, {f}));' for f in fields) + 'printf("\\n");')
    outs = []
    for k, hdr in enumerate(("#include <vulkan/vulkan_core.h>", f'#include "{os.path.join(RT, "apsi_vkdefs.h")}"')):
        c = tmp_path / f"c{k}.c"
        c.write_text(f"{hdr}\n#include <stdio.h>\n#include <stddef.h>\nint main(void) {{\n" + "\n".join(lines) +
                     "\nreturn 0;\n}\n")
        subprocess.run([CC, "-o", str(tmp_path / f"c{k}"), str(c)], check=True)
        outs.append(subprocess.run([str(tmp_path / f"c{k}")], capture_output=True, text=True).stdout)
    assert outs[0] == outs[1]


SCENE = open(os.path.join(HERE, "shader", "scene.apsi"), encoding="utf-8").read()


@pytest.mark.skipif(not shutil.which("spirv-val"), reason="no spirv-val")
@pytest.mark.parametrize("name", ["vs", "fs"])
def test_lit_scene_spirv_valid(name, tmp_path):
    """PBR, PCSS soft shadows, ACES tone mapping and sRGB from the shader library"""
    code, st = compile_spirv(SCENE, name)
    p = tmp_path / f"{name}.spv"
    p.write_bytes(code)
    r = subprocess.run(["spirv-val", "--target-env", "vulkan1.1", str(p)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.skipif(not shutil.which("glslangValidator"), reason="no glslangValidator")
@pytest.mark.parametrize("flavor", ["vulkan", "gl"])
@pytest.mark.parametrize("src,name", [("kernels", "saxpy"), ("kernels", "stuff"), ("scene", "vs"), ("scene", "fs")])
def test_glsl_compiles(src, name, flavor, tmp_path):
    from apsi.shader import compile_glsl
    text = SRC if src == "kernels" else SCENE
    g, st = compile_glsl(text, name, flavor=flavor)
    p = tmp_path / ("s." + {"kernel": "comp", "vertex": "vert", "fragment": "frag"}[st.kind])
    p.write_text(g)
    cmd = ["glslangValidator", str(p)] + (["-V", "--target-env", "vulkan1.1", "-o", str(tmp_path / "o.spv")]
                                          if flavor == "vulkan" else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + g
