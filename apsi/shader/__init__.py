"""Apsi's shader language: GPU kernels and shaders written in Apsi, compiled by Apsi to SPIR-V (Vulkan, every vendor)
and GLSL (OpenGL). See docs/SHADERS.md."""
import os

from .lang import Front, ShaderError, Stage, parse_program
from .spirv import compile_stage

LIB = os.path.join(os.path.dirname(__file__), "lib")


def library_source():
    """the shader library (lighting, shadows, tone mapping), written in the shader language itself"""
    parts = []
    for n in sorted(os.listdir(LIB)) if os.path.isdir(LIB) else []:
        if n.endswith(".apsi"):
            with open(os.path.join(LIB, n), encoding="utf-8") as fh:
                parts.append(fh.read())
    return "\n\n".join(parts)


def front(src, with_library=True):
    full = src + ("\n\n" + library_source() if with_library else "")
    return Front(parse_program(full))


def compile_spirv(src, name, with_library=True):
    """(SPIR-V bytes, Stage) of the GPU function `name` in src"""
    st = front(src, with_library).stage(name)
    return compile_stage(st), st


def compile_glsl(src, name, with_library=True, flavor="vulkan"):
    """(GLSL 4.50 text, Stage)"""
    from .glsl import emit
    st = front(src, with_library).stage(name)
    return emit(st, flavor), st
