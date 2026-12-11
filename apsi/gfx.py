"""use gfx: drawing with @vertex / @fragment stages written in Apsi (docs/SHADERS.md, "Drawing").

    gfx.draw(vs, fs, vertices, resources, width, height, clear=..., cull=false) -> Tensor (height, width, 4)
    gfx.draw_depth(vs, vertices, resources, width, height) -> Tensor (height, width): depth 0..1 (a shadow map)
    gfx.perspective(fov_y_degrees, aspect, near, far), gfx.ortho(...), gfx.look_at(eye, target, up): Mat4 for
        Vulkan's clip space (y up after Apsi's viewport, depth 0..1)

Offscreen, through Vulkan on any vendor's card (or lavapipe on the processor). The C code (apsi_vk.c,
apsi_vkgfx.c) is the same one compiled programs use. Resources are given by name: a uniform as a struct value or a
dict of its fields (packed with std140 here), a texture as an image tensor (height, width, channels 1..4)."""
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys

import numpy as np

from .errors import RuntimeErr

_RT = os.path.join(os.path.dirname(__file__), "aot", "rt")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    from .compile_cache import cache_dir
    import pkgutil
    names = ("apsi_gfxlib.c", "apsi_vk.c", "apsi_vkgfx.c", "apsi_vkdefs.h")
    srcs = {n: pkgutil.get_data("apsi", "aot/rt/" + n) for n in names}     # (also from inside a built app)
    h = hashlib.sha256()
    for n in names:
        h.update(srcs[n])
    d = os.path.join(cache_dir(), "gfx")
    os.makedirs(d, exist_ok=True)
    sd = os.path.join(d, "src-" + h.hexdigest()[:16])
    if not os.path.isdir(sd):
        os.makedirs(sd + ".tmp", exist_ok=True)
        for n in names:
            with open(os.path.join(sd + ".tmp", n), "wb") as fh:
                fh.write(srcs[n])
        try:
            os.replace(sd + ".tmp", sd)
        except OSError:
            pass
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = os.path.join(d, f"apsi_gfx-{h.hexdigest()[:16]}{ext}")
    if not os.path.exists(path):
        cc = os.environ.get("APSI_CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if cc is None:
            raise RuntimeErr("gfx: a C compiler is needed once to build the Vulkan runtime")
        tmp = path + f".{os.getpid()}.tmp"
        cmd = [cc, "-O2", "-shared", "-fPIC", "-o", tmp, os.path.join(sd, "apsi_gfxlib.c")]
        if sys.platform.startswith("linux"):
            cmd.append("-ldl")
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeErr("gfx: building the Vulkan runtime failed: " + r.stderr[-400:])
        os.replace(tmp, path)
    L = ctypes.CDLL(path)
    P, sz, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    L.apsi_vk_draw.argtypes = [P, sz, P, sz, P, u32, u32, ctypes.c_int, P, P, P, P, P, u32, u32, P, ctypes.c_int,
                               P, P, P, P]
    L.apsi_vk_texture.argtypes = [P, u32, u32, ctypes.c_int]
    L.apsi_vk_texture.restype = ctypes.c_int
    L.apsi_vk_texture_free.argtypes = [ctypes.c_int]
    L.apsi_vk_texture_free.restype = None
    L.apsi_vk_draw.restype = ctypes.c_int
    L.apsi_vk_error.restype = ctypes.c_char_p
    L.apsi_vk_draw_device.restype = ctypes.c_char_p
    _lib = L
    return L


# ---------------------------------------------------------------- the stages
_compiled = {}


def _program_of(fn):
    interp = getattr(fn, "interp", None)
    prog = getattr(interp, "_program", None)
    if prog is None:
        from . import interpreter
        prog = interpreter.MAIN_PROGRAM
    if prog is None:
        raise RuntimeErr(f"gfx: cannot find the program that defines {getattr(fn, 'name', fn)}")
    return prog


def _name(fn):
    n = getattr(fn, "name", None)
    if not isinstance(n, str):
        n = getattr(fn, "__name__", None)
    if not isinstance(n, str):
        raise RuntimeErr("gfx.draw takes the @vertex and @fragment functions themselves")
    return n


def pipeline(vs, fs=None):
    """(vs SPIR-V, fs SPIR-V or None, vs Stage, fs Stage, [(name, kind)] in binding order), compiled once"""
    from .shader import ShaderError, compile_pipeline, front_of_program
    prog = _program_of(vs)
    key = (id(prog), _name(vs), _name(fs) if fs is not None else None)
    if key not in _compiled:
        try:
            _compiled[key] = compile_pipeline(front_of_program(prog), key[1], key[2])
        except ShaderError as e:
            raise RuntimeErr(f"gfx: {e}") from None
    return _compiled[key]


# ---------------------------------------------------------------- data
def _arr(x, what):
    if hasattr(x, "data") and hasattr(x, "shape") and not isinstance(x, np.ndarray):
        x = getattr(x, "data")
    try:
        return np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        raise RuntimeErr(f"gfx: {what} must be numbers (a list or a tensor)") from None


def _field(value, name):
    if isinstance(value, dict):
        if name not in value:
            raise RuntimeErr(f"gfx: the uniform has no field {name}")
        return value[name]
    f = getattr(value, "fields", None)
    if isinstance(f, dict):
        if name not in f:
            raise RuntimeErr(f"gfx: the uniform has no field {name}")
        return f[name]
    if hasattr(value, name):
        return getattr(value, name)
    raise RuntimeErr(f"gfx: a uniform is a struct value or a dict of its fields, not {type(value).__name__}")


def pack_std140(st, value, out=None, base=0):
    """the bytes of a uniform block of struct type st (std140), from a struct value or a dict"""
    from .shader.types import field_offsets, size_align_std430
    size = size_align_std430(st, True)[0]
    if out is None:
        out = bytearray(size)
    for name, ft, off in field_offsets(st, True):
        v = _field(value, name)
        at = base + off
        if ft.kind == "struct":
            pack_std140(ft, v, out, at)
        elif ft.kind == "mat":
            m = _arr(v, f"field {name}")
            n = ft.n
            if m.shape != (n, n):
                raise RuntimeErr(f"gfx: field {name} is Mat{n}: give {n} x {n} numbers, not shape {m.shape}")
            for c in range(n):                           # column-major, 16 bytes per column
                out[at + 16 * c: at + 16 * c + 4 * n] = m[:, c].astype("<f4").tobytes()
        elif ft.kind == "vec":
            a = _arr(v, f"field {name}").reshape(-1)
            if a.size != ft.n:
                raise RuntimeErr(f"gfx: field {name} is {ft!r}: give {ft.n} numbers, not {a.size}")
            dt = "<f4" if ft.base == "f32" else "<i4" if ft.base == "i32" else "<u4"
            out[at: at + 4 * ft.n] = a.astype(dt).tobytes()
        else:
            dt = {"f32": "<f4", "i32": "<i4", "u32": "<u4", "bool": "<u4", "f64": "<f8"}[ft.kind]
            out[at: at + np.dtype(dt).itemsize] = np.asarray([v]).astype(dt).tobytes()
    return out


def _texture(x, name):
    a = _arr(x, f"texture {name}")
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or not 1 <= a.shape[2] <= 4:
        raise RuntimeErr(f"gfx: texture {name} must be an image (height, width, 1..4 channels), not shape {a.shape}")
    h, w, c = a.shape
    rgba = np.zeros((h, w, 4), dtype=np.float32)
    rgba[:, :, 3] = 1.0
    rgba[:, :, :c] = a
    if c == 1:
        rgba[:, :, 1] = rgba[:, :, 2] = a[:, :, 0]
    return np.ascontiguousarray(rgba), w, h            # (the runtime stores rows bottom-up: v points up)


class Texture:
    """a texture kept on the card (gfx.texture(image), or a draw with keep=true): drawing with it uploads nothing"""

    def __init__(self, handle, width, height):
        self.handle, self.width, self.height = handle, width, height

    def free(self):
        if self.handle > 0 and _lib is not None:
            _lib.apsi_vk_texture_free(self.handle)
        self.handle = 0

    def __del__(self):
        try:
            self.free()
        except Exception:                                   # noqa: BLE001 - at exit the library may be gone
            pass

    def __repr__(self):
        return f"<texture {self.width}x{self.height} on the card>"


def texture(image):
    """the image (height, width, 1..4 channels) as a texture on the card, uploaded once"""
    t, w, h = _texture(image, "image")
    L = _load()
    k = L.apsi_vk_texture(t.ctypes.data_as(ctypes.c_void_p), w, h, 4)
    if k <= 0:
        raise RuntimeErr("gfx: " + (L.apsi_vk_error() or b"").decode(errors="replace"))
    return Texture(k, w, h)


def _draw(vs, fs, vertices, resources, width, height, clear, cull, want_color, keep=False):
    v_spv, f_spv, vst, fst, order = pipeline(vs, fs)
    verts = _arr(vertices, "the vertices")
    floats = sum(t.n if t.kind == "vec" else 1 for _, t in vst.inputs)
    if verts.ndim == 1:
        if floats == 0 or verts.size % floats:
            raise RuntimeErr(f"gfx: {len(verts)} numbers do not make whole vertices of {floats} floats")
        verts = verts.reshape(-1, floats)
    if verts.ndim != 2 or verts.shape[1] != floats:
        raise RuntimeErr(f"gfx: {vst.name} takes {floats} floats per vertex "
                         f"({', '.join(f'{n}: {t!r}' for n, t in vst.inputs)}), the vertices have shape {verts.shape}")
    if verts.shape[0] % 3:
        raise RuntimeErr(f"gfx: triangles need a multiple of 3 vertices, not {verts.shape[0]}")
    verts = np.ascontiguousarray(verts, dtype=np.float32)
    res = resources if isinstance(resources, dict) else (getattr(resources, "fields", None) or {})
    unis = {n: t for st in (vst, fst) if st is not None for n, t in st.uniforms}
    kinds, datas, sizes, tw, th, alive = [], [], [], [], [], []
    for name, kind in order:
        if kind == "buffers":
            raise RuntimeErr(f"gfx: Buffer parameters ({name}) are for kernels; give drawing a Uniform or Texture")
        if name not in res:
            raise RuntimeErr(f"gfx: no value for {name} (resources is a dict: {{\"{name}\": ...}})")
        if kind == "uniforms":
            b = bytes(res[name]) if isinstance(res[name], (bytes, bytearray)) else bytes(pack_std140(unis[name],
                                                                                              res[name]))
            buf = ctypes.create_string_buffer(b, len(b))
            kinds.append(0), datas.append(ctypes.cast(buf, ctypes.c_void_p)), sizes.append(len(b))
            tw.append(0), th.append(0), alive.append(buf)
        elif isinstance(res[name], Texture):
            if res[name].handle <= 0:
                raise RuntimeErr(f"gfx: texture {name} was freed")
            kinds.append(2), datas.append(None), sizes.append(res[name].handle)
            tw.append(res[name].width), th.append(res[name].height)
        else:
            t, w, h = _texture(res[name], name)
            kinds.append(1), datas.append(t.ctypes.data_as(ctypes.c_void_p)), sizes.append(t.nbytes)
            tw.append(w), th.append(h), alive.append(t)
    n = len(kinds)
    L = _load()
    w, h = int(width), int(height)
    color = np.empty((h, w, 4), dtype=np.float32) if want_color and not keep else None
    depth = np.empty((h, w), dtype=np.float32) if not want_color and not keep else None
    kept = ctypes.c_int(0)
    cl = np.asarray(list(clear) if clear is not None else [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if cl.size != 4:
        raise RuntimeErr("gfx: clear is 4 numbers (red, green, blue, alpha)")
    vsb, fsb = ctypes.create_string_buffer(v_spv, len(v_spv)), \
        (ctypes.create_string_buffer(f_spv, len(f_spv)) if f_spv is not None else None)
    rc = L.apsi_vk_draw(
        vsb, len(v_spv), fsb, len(f_spv) if f_spv is not None else 0, verts.ctypes.data_as(ctypes.c_void_p),
        verts.shape[0], floats, n, (ctypes.c_int * max(n, 1))(*kinds), (ctypes.c_void_p * max(n, 1))(*datas),
        (ctypes.c_size_t * max(n, 1))(*sizes), (ctypes.c_uint32 * max(n, 1))(*tw), (ctypes.c_uint32 * max(n, 1))(*th),
        w, h, cl.ctypes.data_as(ctypes.c_void_p), 1 if cull else 0,
        color.ctypes.data_as(ctypes.c_void_p) if color is not None else None,
        depth.ctypes.data_as(ctypes.c_void_p) if depth is not None else None,
        ctypes.byref(kept) if keep and want_color else None, ctypes.byref(kept) if keep and not want_color else None)
    if rc != 0:
        msg = (L.apsi_vk_error() or b"").decode(errors="replace")
        hint = " (install a GPU driver, or Mesa's lavapipe to draw on the processor)" if "loader" in msg or \
            "no device" in msg else ""
        raise RuntimeErr(f"gfx: {msg}{hint}")
    if keep:
        return Texture(kept.value, w, h)
    return color.astype(np.float64) if want_color else depth.astype(np.float64)


def draw(vs, fs, vertices, resources=None, width=256, height=256, clear=None, cull=False, keep=False):
    """the picture (height, width, 4 floats, HDR kept) of triangles drawn with the stages vs and fs;
    keep=true: a Texture on the card instead (for a next pass), nothing comes back to the processor"""
    return _draw(vs, fs, vertices, resources or {}, width, height, clear, cull, True, keep)


def draw_depth(vs, vertices, resources=None, width=1024, height=1024, cull=False, keep=False):
    """the depth (height, width; 0 near .. 1 far) of the triangles seen through vs: a shadow map;
    keep=true: the shadow map stays on the card as a Texture"""
    return _draw(vs, None, vertices, resources or {}, width, height, None, cull, False, keep)


def device():
    """the card drawing uses, or "" when there is none"""
    return (_load().apsi_vk_draw_device() or b"").decode(errors="replace")


# ---------------------------------------------------------------- matrices (Vulkan clip space: depth 0..1)
def perspective(fov_y_degrees, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_y_degrees) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1] = f / aspect, f
    m[2, 2], m[2, 3] = far / (near - far), far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(left, right, bottom, top, near, far):
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = 2 / (right - left), 2 / (top - bottom), 1 / (near - far)
    m[0, 3], m[1, 3], m[2, 3] = -(right + left) / (right - left), -(top + bottom) / (top - bottom), near / (near - far)
    return m


def look_at(eye, target, up):
    e, t, u = (_arr(x, "look_at").reshape(3) for x in (eye, target, up))
    f = t - e
    f = f / np.linalg.norm(f)
    s = np.cross(f, u)
    s = s / np.linalg.norm(s)
    u2 = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u2, -f
    m[0, 3], m[1, 3], m[2, 3] = -s @ e, -u2 @ e, f @ e
    return m


def module():
    return {"draw": draw, "draw_depth": draw_depth, "texture": texture, "device": device, "perspective": perspective, "ortho": ortho,
            "look_at": look_at}
