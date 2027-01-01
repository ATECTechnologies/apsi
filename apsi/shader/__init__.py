"""Apsi's shader language: GPU kernels and shaders written in Apsi, compiled by Apsi to SPIR-V (Vulkan, every vendor)
and GLSL (OpenGL). See docs/SHADERS.md."""
import os

from .lang import Front, ShaderError, Stage, parse_program, link_stages
from .spirv import compile_stage

LIB = os.environ.get("APSI_SHADER_LIB") or os.path.join(os.path.dirname(__file__), "lib")   # (apsi_plan: its copy)


def library_source():
    """the shader library (lighting, shadows, tone mapping), written in the shader language itself"""
    parts = []
    if os.path.isdir(LIB):
        for n in sorted(os.listdir(LIB)):
            if n.endswith(".apsi"):
                with open(os.path.join(LIB, n), encoding="utf-8") as fh:
                    parts.append(fh.read())
    else:                                               # inside a built app (a zip): by name
        import pkgutil
        for n in LIB_FILES:
            try:
                parts.append(pkgutil.get_data("apsi", "shader/lib/" + n).decode("utf-8"))
            except (OSError, AttributeError):
                pass
    return "\n\n".join(parts)


LIB_FILES = ("lighting.apsi",)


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


def compile_text(src, name, lang, with_library=True):
    """(HLSL / MSL / WGSL text, Stage) of the GPU function `name` in src: lang "hlsl", "msl" or "wgsl"."""
    from .textlang import emit
    st = front(src, with_library).stage(name)
    return emit(st, lang), st


def front_of_program(prog, with_library=True):
    """the shader front end over an already parsed program (the program's own functions win over the library's)"""
    from .. import ast as A
    body = list(prog.body)
    if with_library:
        body += parse_program(library_source()).body
    return Front(A.Program(body, line=1, col=1))


def compile_pipeline(fr, vs_name, fs_name=None):
    """SPIR-V of a vertex stage and its fragment stage (None: depth only) with one resource numbering:
    (vs bytes, fs bytes or None, vs Stage, fs Stage or None, [(resource name, kind)] in binding order)"""
    vs = fr.stage(vs_name)
    fs = fr.stage(fs_name) if fs_name else None
    if vs.kind != "vertex":
        raise ShaderError(f"{vs_name} is a @{vs.kind} function, not @vertex")
    if fs is not None and fs.kind != "fragment":
        raise ShaderError(f"{fs_name} is a @{fs.kind} function, not @fragment")
    order = link_stages(vs, fs)
    return compile_stage(vs), (compile_stage(fs) if fs is not None else None), vs, fs, order
