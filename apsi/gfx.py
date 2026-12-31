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
    names = ("apsi_gfxlib.c", "apsi_vk.c", "apsi_vkgfx.c", "apsi_vkwin.c", "apsi_vkdefs.h")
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
    from .anxld.inproc import host_library
    L = host_library(os.path.join(sd, "apsi_gfxlib.c"), "gfx")       # (ANX: no C compiler)
    if L is not None:
        return _setup(L)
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
    return _setup(ctypes.CDLL(path))


def _setup(L):
    global _lib
    P, sz, u32 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32
    L.apsi_vk_draw.argtypes = [P, sz, P, sz, P, u32, u32, ctypes.c_int, P, P, P, P, P, u32, u32, P, ctypes.c_int,
                               P, P, P, P]
    L.apsi_vk_texture.argtypes = [P, u32, u32, ctypes.c_int]
    L.apsi_vk_texture.restype = ctypes.c_int
    L.apsi_vk_texture_mips.argtypes = [P, u32, u32, ctypes.c_int, ctypes.c_int]
    L.apsi_vk_texture_mips.restype = ctypes.c_int
    L.apsi_vk_texture_free.argtypes = [ctypes.c_int]
    L.apsi_vk_texture_free.restype = None
    L.apsi_vk_draw.restype = ctypes.c_int
    L.apsi_vk_error.restype = ctypes.c_char_p
    i32, dbl = ctypes.c_int, ctypes.c_double
    L.apsi_win_open.argtypes = [ctypes.c_char_p, i32, i32, i32]
    L.apsi_win_open.restype = i32
    L.apsi_win_poll.argtypes = [i32]
    L.apsi_win_poll.restype = i32
    L.apsi_win_key.argtypes = [i32, ctypes.c_char_p, i32]
    L.apsi_win_key.restype = i32
    L.apsi_win_mouse.argtypes = [i32, P, P, P, P, P]
    L.apsi_win_size.argtypes = [i32, P, P]
    L.apsi_vk_mesh.argtypes = [P, ctypes.c_uint32, ctypes.c_uint32]
    L.apsi_vk_mesh.restype = i32
    L.apsi_vk_mesh_free.argtypes = [i32]
    L.apsi_vk_meshes.argtypes = [P, i32]
    L.apsi_win_refresh.argtypes = [i32]
    L.apsi_win_refresh.restype = i32
    L.apsi_win_title.argtypes = [i32, ctypes.c_char_p]
    L.apsi_win_close.argtypes = [i32]
    L.apsi_win_present.argtypes = [i32, P, sz, P, sz, P, u32, u32, i32, P, P, P, P, P, P, i32]
    L.apsi_win_present.restype = i32
    L.apsi_sdf.argtypes = [P, ctypes.c_int64, ctypes.c_int64, P]
    L.apsi_sdf.restype = ctypes.c_int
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


class _Input:
    def __init__(self, n):
        self.kind, self.n = ("vec", n) if n > 1 else ("float", 1)

    def __repr__(self):
        return f"Vec{self.n}" if self.n > 1 else "Float"


class _SpvStage:
    """what drawing needs of compiled SPIR-V given as bytes (as a library ships its stages): the vertex inputs and
    the resources of its note"""
    def __init__(self, spv, name):
        import struct
        self.name, self.uniforms = name, []
        w = struct.unpack(f"<{len(spv) // 4}I", spv[:len(spv) // 4 * 4])
        if len(w) < 5 or w[0] != 0x07230203:
            raise RuntimeErr(f"gfx: {name} is not SPIR-V")
        loc, ptr_to, ncomp, isf, inputs, self.note = {}, {}, {}, set(), {}, []
        for pas in (0, 1):
            i = 5
            while i < len(w):
                op, wc = w[i] & 0xFFFF, w[i] >> 16
                if not wc or i + wc > len(w):
                    break
                if pas == 0:
                    if op == 71 and wc >= 4 and w[i + 2] == 30:
                        loc[w[i + 1]] = w[i + 3]
                    elif op == 22:
                        isf.add(w[i + 1]), ncomp.__setitem__(w[i + 1], 1)
                    elif op == 23 and w[i + 2] in isf:
                        isf.add(w[i + 1]), ncomp.__setitem__(w[i + 1], w[i + 3])
                    elif op == 32:
                        ptr_to[w[i + 1]] = w[i + 3]
                    elif op == 4:
                        text = bytes(spv[4 * (i + 1):4 * (i + wc)]).split(b"\0")[0].decode(errors="replace")
                        if text.startswith("apsi-resources"):
                            for item in text.split(";")[1:]:
                                parts = item.split()
                                if len(parts) >= 3:
                                    self.note.append((int(parts[2]), parts[1], parts[0]))
                elif op == 59 and wc >= 4 and w[i + 3] == 1 and w[i + 2] in loc:
                    t = ptr_to.get(w[i + 1])
                    inputs[loc[w[i + 2]]] = ncomp.get(t, 1) if t in isf else 1
                i += wc
        self.inputs = [(f"in{k}", _Input(inputs[k])) for k in sorted(inputs)]


def _bytes_pipeline(vs, fs):
    v = bytes(vs)
    f = bytes(fs) if fs is not None else None
    vst = _SpvStage(v, "the vertex stage")
    fst = _SpvStage(f, "the fragment stage") if f is not None else None
    seen = {}
    for st in (vst, fst):
        for b, name, k in (st.note if st is not None else []):
            seen[b] = (name, {"U": "uniforms", "B": "buffers"}.get(k, "textures"))
    return v, f, vst, fst, [seen[b] for b in sorted(seen)]


def pipeline(vs, fs=None):
    """(vs SPIR-V, fs SPIR-V or None, vs Stage, fs Stage, [(name, kind)] in binding order), compiled once"""
    from .shader import ShaderError, compile_pipeline, front_of_program
    if isinstance(vs, (bytes, bytearray)):                 # stages compiled ahead (a library's own)
        return _bytes_pipeline(vs, fs)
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


def image(path):
    """a PNG file as an image (height, width, 4), values 0..1, rows top first (the same reader as compiled programs)"""
    import zlib
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise RuntimeErr(f"gfx.image: {path}: not a PNG file")
    pos, idat, pal, trns, w = 8, b"", None, None, 0
    while pos + 12 <= len(data):
        n = int.from_bytes(data[pos:pos + 4], "big"); kind = data[pos + 4:pos + 8]; d = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h = int.from_bytes(d[0:4], "big"), int.from_bytes(d[4:8], "big"); depth, ctype, inter = d[8], d[9], d[12]
        elif kind == b"PLTE":
            pal = np.frombuffer(d, np.uint8).reshape(-1, 3)
        elif kind == b"tRNS":
            trns = d
        elif kind == b"IDAT":
            idat += d
        elif kind == b"IEND":
            break
        pos += 12 + n
    if not w:
        raise RuntimeErr(f"gfx.image: {path}: a PNG without a valid size")
    if inter:
        raise RuntimeErr(f"gfx.image: {path}: interlaced PNG files are not read (save it without interlacing)")
    ch = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[ctype]
    stride, bpp = (w * ch * depth + 7) // 8, max(1, ch * depth // 8)
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, stride + 1).astype(np.int32)
    out = np.zeros((h, stride), np.int32)
    for y in range(h):
        ft, c = raw[y, 0], raw[y, 1:].copy()
        up = out[y - 1] if y else np.zeros(stride, np.int32)
        if ft == 2:
            c = (c + up) & 255
        elif ft in (1, 3, 4):
            for i in range(stride):
                a = c[i - bpp] if i >= bpp else 0
                b = up[i]
                cc = up[i - bpp] if i >= bpp else 0
                if ft == 1:
                    c[i] = (c[i] + a) & 255
                elif ft == 3:
                    c[i] = (c[i] + ((a + b) >> 1)) & 255
                else:
                    p = a + b - cc; pa, pb, pc = abs(p - a), abs(p - b), abs(p - cc)
                    c[i] = (c[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else cc)) & 255
        out[y] = c
    if depth == 16:
        v = (out[:, 0::2] << 8 | out[:, 1::2]).reshape(h, w, ch) >> 8
    elif depth == 8:
        v = out.reshape(h, w, ch)
    else:
        bits = np.unpackbits(out.astype(np.uint8), axis=1).reshape(h, -1)
        idx = np.arange(w * ch) * depth
        v = np.zeros((h, w * ch), np.int32)
        for k in range(depth):
            v = v << 1 | bits[:, idx + k]
        v = v.reshape(h, w, ch)
        if ctype != 3:
            v = v * 255 // ((1 << depth) - 1)
    rgba = np.full((h, w, 4), 255, np.int32)
    if ctype == 3:
        p4 = np.full((256, 4), 255, np.int32); p4[:len(pal), :3] = pal
        if trns:
            p4[:len(trns), 3] = np.frombuffer(trns, np.uint8)
        rgba = p4[v[:, :, 0]]
    elif ctype in (0, 4):
        rgba[:, :, :3] = v[:, :, :1]
        if ctype == 4:
            rgba[:, :, 3] = v[:, :, 1]
    else:
        rgba[:, :, :ch] = v
    return rgba.astype(np.float64) / 255.0


def transform(vertices, m, pos=0, normal=3):
    """the vertices (rows of floats) with their position (3 floats from column pos) moved by the 4 x 4 matrix m and
    their normal (from column normal; -1: none) turned by it, the rest as it was (float32)"""
    v = np.array(vertices, dtype=np.float32, copy=True)
    m = np.asarray(m, dtype=np.float32).reshape(4, 4)
    if v.ndim != 2 or v.shape[1] < pos + 3 or v.shape[1] < normal + 3:
        raise RuntimeErr("gfx.transform: vertices are rows of floats, with room for the position and normal")
    p = v[:, pos:pos + 3].copy()
    v[:, pos:pos + 3] = p @ m[:3, :3].T + m[:3, 3]
    if normal >= 0:
        v[:, normal:normal + 3] = v[:, normal:normal + 3] @ m[:3, :3].T
    return v


def place(vertices, at=(0.0, 0.0, 0.0), axis=(0.0, 1.0, 0.0), degrees=0.0, scale=1.0):
    """the vertices (position in columns 0-2, normal in 3-5) scaled, turned degrees about axis and moved to at"""
    s = scale if isinstance(scale, (list, tuple)) else (scale, scale, scale)
    ax = np.asarray(axis, float); n = np.linalg.norm(ax); h = math.radians(float(degrees)) / 2.0
    x = y = z = 0.0; w = 1.0
    if n > 0:
        x, y, z = ax * (math.sin(h) / n); w = math.cos(h)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.asarray(s, float)
    m = np.eye(4); m[:3, :3] = r; m[:3, 3] = [float(at[0]), float(at[1]), float(at[2])]
    return transform(vertices, m)


def texture(image, repeat=False, mipmaps=True, bits=32):
    """the image (height, width, 1..4 channels) as a texture on the card, uploaded once. repeat: uv wraps round;
    mipmaps (on unless False): the chain of smaller copies, sampled trilinearly (and anisotropically when the card
    can): no shimmer far away; bits=8:
    8 bits a channel (values 0..1)"""
    if bits not in (8, 32):
        raise ValueError(f"gfx.texture: bits is 8 or 32, not {bits}")
    t, w, h = _texture(image, "image")
    L = _load()
    if repeat or mipmaps or bits == 8:
        k = L.apsi_vk_texture_mips(t.ctypes.data_as(ctypes.c_void_p), w, h, 1 if bits == 8 else 0, 1 if repeat else 0)
    else:
        k = L.apsi_vk_texture(t.ctypes.data_as(ctypes.c_void_p), w, h, 4)
    if k <= 0:
        raise RuntimeErr("gfx: " + (L.apsi_vk_error() or b"").decode(errors="replace"))
    return Texture(k, w, h)


def save(image, path):
    """an image (height, width, 1..4 channels, values 0..1, rows top first) as a PNG file (RGBA, 8 bits)"""
    import struct
    import zlib
    a = _arr(image, "gfx.save image")
    if a.ndim == 2:
        a = a[:, :, None]
    h, w, c = a.shape
    rgba = np.ones((h, w, 4))
    rgba[:, :, :c] = a
    if c < 3:
        rgba[:, :, 1] = rgba[:, :, 2] = a[:, :, 0]
    if c == 2:
        rgba[:, :, 3] = a[:, :, 1]
    px = (np.clip(rgba, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    raw = b"".join(b"\x00" + px[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    with open(str(path), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def surface(image):
    """a texture for a surface in a 3D scene: tiled, mipmapped, 8 bits a channel"""
    return texture(image, repeat=True, mipmaps=True, bits=8)


GFX_CULL, GFX_REVERSE_Z, GFX_BLEND, GFX_ADD, GFX_NO_DEPTH, GFX_MSAA = 1, 2, 4, 8, 16, 32


def _flags(cull, reverse_z, blend, depth, aa=1):
    n = 4 if aa is True else 1 if aa is None or aa is False else aa     # (1 == True in Python: aa=1 is off)
    if n not in (1, 2, 4, 8, 16):
        raise RuntimeErr(f"gfx: aa is 1 (off), 2, 4, 8 or 16 samples a pixel (the card's most if fewer), not {aa!r}")
    f = (GFX_CULL if cull else 0) | (GFX_REVERSE_Z if reverse_z else 0) | (0 if depth else GFX_NO_DEPTH) | \
        ((GFX_MSAA | (n << 8)) if n > 1 else 0)
    if blend in (None, False, "none"):
        return f
    if blend in ("alpha", True):
        return f | GFX_BLEND
    if blend == "add":
        return f | GFX_ADD
    raise RuntimeErr(f'gfx: blend is "alpha", "add" or none, not {blend!r}')


class Mesh:
    """triangles kept on the card (gfx.mesh(vertices)): drawn every frame without being sent again. Give it to draw /
    present / draw_depth as the vertices, or in a list with other meshes and vertex arrays"""

    def __init__(self, handle, nverts, floats):
        self.handle, self.nverts, self.floats = handle, nverts, floats

    def free(self):
        if self.handle > 0 and _lib is not None:
            _lib.apsi_vk_mesh_free(self.handle)
        self.handle = 0

    def __repr__(self):
        return f"<mesh of {self.nverts} vertices on the card>"


def mesh(vertices):
    """the vertices (n x floats a vertex, whole triangles) uploaded once to the card's own memory: a Mesh"""
    v = np.ascontiguousarray(_arr(vertices, "the mesh's vertices"), dtype=np.float32)
    if v.ndim != 2 or v.shape[0] == 0 or v.shape[0] % 3:
        raise RuntimeErr(f"gfx.mesh: vertices are rows of floats, whole triangles (a multiple of 3), not shape {v.shape}")
    L = _load()
    h = L.apsi_vk_mesh(v.ctypes.data_as(ctypes.c_void_p), v.shape[0], v.shape[1])
    if h <= 0:
        raise RuntimeErr("gfx.mesh: " + (L.apsi_vk_error() or b"").decode(errors="replace"))
    return Mesh(h, v.shape[0], v.shape[1])


def _split_meshes(vertices, floats):
    """(the vertex arrays joined, [mesh handles]) of a draw's vertices: a Mesh, an array, or a list of both"""
    if isinstance(vertices, Mesh):
        return np.zeros((0, floats), np.float32), [vertices]
    if isinstance(vertices, (list, tuple)) and any(isinstance(x, Mesh) for x in vertices):
        ms = [x for x in vertices if isinstance(x, Mesh)]
        arrs = [np.asarray(_arr(x, "the vertices"), dtype=np.float32).reshape(-1, floats) for x in vertices
                if not isinstance(x, Mesh)]
        return (np.concatenate(arrs, 0) if arrs else np.zeros((0, floats), np.float32)), ms
    return vertices, []


def _draw(vs, fs, vertices, resources, width, height, clear, cull, want_color, keep=False, window=0):
    v_spv, f_spv, vst, fst, order = pipeline(vs, fs)
    floats = sum(t.n if t.kind == "vec" else 1 for _, t in vst.inputs)
    vertices, meshes = _split_meshes(vertices, floats)
    for m_ in meshes:
        if m_.handle <= 0:
            raise RuntimeErr("gfx: a mesh in the draw was freed")
        if m_.floats != floats:
            raise RuntimeErr(f"gfx: a mesh has {m_.floats} floats a vertex, {vst.name} takes {floats}")
    mids = (ctypes.c_int * max(len(meshes), 1))(*[m_.handle for m_ in meshes])
    verts = _arr(vertices, "the vertices")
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
            if not isinstance(res[name], (bytes, bytearray)) and name not in unis:
                raise RuntimeErr(f"gfx: give the uniform {name} of compiled stages as its std140 bytes")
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
    if window:
        cl = np.asarray(list(clear) if clear is not None else [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        vsb, fsb = ctypes.create_string_buffer(v_spv, len(v_spv)), ctypes.create_string_buffer(f_spv, len(f_spv))
        L.apsi_vk_meshes(mids, len(meshes))
        rc = L.apsi_win_present(
            window, vsb, len(v_spv), fsb, len(f_spv), verts.ctypes.data_as(ctypes.c_void_p), verts.shape[0], floats, n,
            (ctypes.c_int * max(n, 1))(*kinds), (ctypes.c_void_p * max(n, 1))(*datas),
            (ctypes.c_size_t * max(n, 1))(*sizes), (ctypes.c_uint32 * max(n, 1))(*tw),
            (ctypes.c_uint32 * max(n, 1))(*th), cl.ctypes.data_as(ctypes.c_void_p), int(cull))
        if rc != 0:
            raise RuntimeErr("gfx: " + (L.apsi_vk_error() or b"").decode(errors="replace"))
        return None
    w, h = int(width), int(height)
    color = np.empty((h, w, 4), dtype=np.float32) if want_color and not keep else None
    depth = np.empty((h, w), dtype=np.float32) if not want_color and not keep else None
    again = isinstance(keep, Texture)
    if again and keep.handle <= 0:
        raise RuntimeErr("gfx: keep= names a texture that was freed")
    kept = ctypes.c_int(keep.handle if again else 0)          # (a texture of the same size: drawn into again)
    cl = np.asarray(list(clear) if clear is not None else [0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if cl.size != 4:
        raise RuntimeErr("gfx: clear is 4 numbers (red, green, blue, alpha)")
    vsb, fsb = ctypes.create_string_buffer(v_spv, len(v_spv)), \
        (ctypes.create_string_buffer(f_spv, len(f_spv)) if f_spv is not None else None)
    L.apsi_vk_meshes(mids, len(meshes))
    rc = L.apsi_vk_draw(
        vsb, len(v_spv), fsb, len(f_spv) if f_spv is not None else 0, verts.ctypes.data_as(ctypes.c_void_p),
        verts.shape[0], floats, n, (ctypes.c_int * max(n, 1))(*kinds), (ctypes.c_void_p * max(n, 1))(*datas),
        (ctypes.c_size_t * max(n, 1))(*sizes), (ctypes.c_uint32 * max(n, 1))(*tw), (ctypes.c_uint32 * max(n, 1))(*th),
        w, h, cl.ctypes.data_as(ctypes.c_void_p), int(cull),
        color.ctypes.data_as(ctypes.c_void_p) if color is not None else None,
        depth.ctypes.data_as(ctypes.c_void_p) if depth is not None else None,
        ctypes.byref(kept) if keep and want_color else None, ctypes.byref(kept) if keep and not want_color else None)
    if rc != 0:
        msg = (L.apsi_vk_error() or b"").decode(errors="replace")
        hint = " (install a GPU driver, or Mesa's lavapipe to draw on the processor)" if "loader" in msg or \
            "no device" in msg else ""
        raise RuntimeErr(f"gfx: {msg}{hint}")
    if again:
        keep.handle = kept.value
        return keep
    if keep:
        return Texture(kept.value, w, h)
    return color.astype(np.float64) if want_color else depth.astype(np.float64)


def draw(vs, fs, vertices, resources=None, width=256, height=256, clear=None, cull=False, keep=False,
         reverse_z=False, blend=None, depth=True, aa=1):
    """the picture (height, width, 4 floats, HDR kept) of triangles drawn with the stages vs and fs;
    keep=true: a Texture on the card instead (for a next pass), nothing comes back to the processor;
    reverse_z=true: with perspective_reverse_z (depth 1 near .. 0 far); blend="alpha" / "add"; depth=false: 2D,
    in drawing order; aa=4: anti-aliasing, 4 samples a pixel (smooth edges; the card averages them)"""
    return _draw(vs, fs, vertices, resources or {}, width, height, clear, _flags(cull, reverse_z, blend, depth, aa),
                 True, keep)


def draw_depth(vs, vertices, resources=None, width=1024, height=1024, cull=False, keep=False, reverse_z=False):
    """the depth (height, width; 0 near .. 1 far) of the triangles seen through vs: a shadow map;
    keep=true: the shadow map stays on the card as a Texture; keep=that Texture: drawn into again (each frame: nothing
    made or freed, nothing waited for)"""
    return _draw(vs, None, vertices, resources or {}, width, height, None, _flags(cull, reverse_z, None, True),
                 False, keep)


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


# ---------------------------------------------------------------- steady 3D: precision far away, big worlds
def perspective_reverse_z(fov_y_degrees, aspect, near):
    """an infinite perspective with depth 1 at near and 0 at infinity (draw with reverse_z=true): float depth keeps
    its precision where it is needed, so far surfaces do not flicker (no z-fighting) and there is no far plane"""
    f = 1.0 / math.tan(math.radians(fov_y_degrees) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0], m[1, 1], m[2, 3], m[3, 2] = f / aspect, f, near, -1.0
    return m


def translate(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def normal_matrix(model):
    """the matrix that carries normals with a model matrix (the inverse transpose of its 3 x 3 part, as a 4 x 4):
    normals stay at right angles to the surface under non-uniform scale"""
    m = np.asarray(model, dtype=np.float64)[:3, :3]
    c = np.array([[m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1], m[1, 2] * m[2, 0] - m[1, 0] * m[2, 2],
                   m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]],
                  [m[0, 2] * m[2, 1] - m[0, 1] * m[2, 2], m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0],
                   m[0, 1] * m[2, 0] - m[0, 0] * m[2, 1]],
                  [m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1], m[0, 2] * m[1, 0] - m[0, 0] * m[1, 2],
                   m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]]])          # the cofactors = det * inverse transpose
    det = float(m[0] @ c[0])
    if abs(det) < 1e-300:
        raise RuntimeErr("gfx.normal_matrix: the model matrix squashes space flat (determinant 0)")
    out = np.eye(4)
    out[:3, :3] = c / det
    return out


def scale(x, y=None, z=None):
    y = x if y is None else y
    z = x if z is None else z
    return np.diag([float(x), float(y), float(z), 1.0])


def quat(axis, degrees):
    """the rotation by degrees about axis, as a quaternion [x, y, z, w] (no gimbal lock, smooth slerp)"""
    a = _arr(axis, "quat").reshape(3)
    n = np.linalg.norm(a)
    if n == 0:
        raise RuntimeErr("gfx.quat: the axis is the zero vector")
    h = math.radians(degrees) / 2.0
    return np.concatenate([a / n * math.sin(h), [math.cos(h)]])


def quat_mul(a, b):
    """the product a * b: the rotation b, then a"""
    x1, y1, z1, w1 = _arr(a, "quat_mul").reshape(4)
    x2, y2, z2, w2 = _arr(b, "quat_mul").reshape(4)
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def quat_normalize(q):
    q = _arr(q, "quat_normalize").reshape(4)
    return q / np.linalg.norm(q)


def quat_rotate(q, v):
    x, y, z, w = _arr(q, "quat_rotate").reshape(4)
    u, p = np.array([x, y, z]), _arr(v, "quat_rotate").reshape(3)
    t = 2.0 * np.cross(u, p)
    return p + w * t + np.cross(u, t)


def quat_matrix(q):
    x, y, z, w = quat_normalize(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
                     [0.0, 0.0, 0.0, 1.0]])


def slerp(a, b, t):
    """the rotation t of the way from a to b along the shortest arc"""
    a, b = quat_normalize(a), quat_normalize(b)
    d = float(a @ b)
    if d < 0.0:
        b, d = -b, -d
    if d > 0.9995:
        return quat_normalize(a + t * (b - a))
    th = math.acos(d)
    return (math.sin((1 - t) * th) * a + math.sin(t * th) * b) / math.sin(th)


def rotate(axis, degrees):
    return quat_matrix(quat(axis, degrees))


def relative(vertices, origin):
    """the vertices with origin (usually the camera) subtracted from their first three numbers, in Float (64-bit)
    before the card's 32-bit floats: a world thousands of kilometres wide draws without shaking"""
    v = np.array(_arr(vertices, "relative"), dtype=np.float64)
    o = _arr(origin, "relative").reshape(3)
    if v.ndim != 2 or v.shape[1] < 3:
        raise RuntimeErr("gfx.relative: vertices are rows of at least 3 numbers (x, y, z first)")
    v[:, :3] -= o
    return v


def look_at_relative(eye, target, up):
    """look_at for vertices made with relative(vertices, eye): the camera at the origin"""
    e = _arr(eye, "look_at_relative").reshape(3)
    return look_at([0.0, 0.0, 0.0], _arr(target, "look_at_relative").reshape(3) - e, up)


# ---------------------------------------------------------------- windows
class Window:
    """a window drawn with Vulkan: `while win.open():` ... `win.present(vs, fs, vertices, resources)`"""

    def __init__(self, title="Apsi", width=1280, height=720, vsync=True, aa=4, max_fps=0, scale=1.0, fullscreen=False,
                 borderless=False):
        self.aa = aa
        self.scale = _scale_bits(scale)
        self._max_fps_arg = max_fps
        self.max_fps = 0.0 if max_fps in ("screen", "display") else float(max_fps or 0)
        self._t_last = self._t_next = 0
        self._dt = 0.0
        self._ms = 0.0
        L = _load()
        self.id = L.apsi_win_open(str(title).encode(), int(width), int(height),
                                  (1 if vsync else 0) | (2 if fullscreen else 0) | (4 if borderless else 0))
        if self.id <= 0:
            msg = (L.apsi_vk_error() or b"").decode(errors="replace")
            raise RuntimeErr(f"gfx.window: {msg}")
        self._frames = 0
        if self._max_fps_arg in ("screen", "display"):         # paced to the screen's own rate, whatever it is
            self.max_fps = float(self.refresh_rate())

    def open(self):
        """handles the window's events; false once it was closed"""
        return self.id > 0 and bool(_lib.apsi_win_poll(self.id))

    def key(self, name):
        """held down: "a".."z", "0".."9", "space", "enter", "escape", "left", "right", "up", "down", "shift", ..."""
        return self._key(name, 0)

    def pressed(self, name):
        """went down this frame"""
        return self._key(name, 1)

    def released(self, name):
        return self._key(name, 2)

    def _key(self, name, mode):
        r = _lib.apsi_win_key(self.id, str(name).lower().encode(), mode)
        if r < 0:
            raise RuntimeErr(f'gfx: no key named "{name}" (letters, digits, space, enter, escape, tab, backspace, '
                             'left, right, up, down, shift, ctrl, alt, f1..f12, delete, home, end, pageup, pagedown)')
        return bool(r)

    def mouse(self):
        """(x, y) in pixels from the top-left corner"""
        x, y, b, p, wh = ctypes.c_double(), ctypes.c_double(), ctypes.c_int(), ctypes.c_int(), ctypes.c_double()
        _lib.apsi_win_mouse(self.id, ctypes.byref(x), ctypes.byref(y), ctypes.byref(b), ctypes.byref(p),
                            ctypes.byref(wh))
        self._b, self._p, self._wheel = b.value, p.value, wh.value
        return (x.value, y.value)

    def button(self, n=1):
        """mouse button n (1 left, 2 right, 3 middle) held down"""
        self.mouse()
        return bool(self._b & (1 << (n - 1)))

    def clicked(self, n=1):
        self.mouse()
        return bool(self._p & (1 << (n - 1)))

    def wheel(self):
        self.mouse()
        return self._wheel

    def size(self):
        w, h = ctypes.c_int(), ctypes.c_int()
        _lib.apsi_win_size(self.id, ctypes.byref(w), ctypes.byref(h))
        return (w.value, h.value)

    def refresh_rate(self):
        """the Hz of the screen the window is on (30, 60, 90, 120, 144, 165, 240, ...); 60 when the system does
        not say"""
        hz = _lib.apsi_win_refresh(self.id)
        return hz if hz > 0 else 60

    def title(self, text):
        _lib.apsi_win_title(self.id, str(text).encode())

    def present(self, vs, fs, vertices, resources=None, clear=None, cull=False, reverse_z=False, blend=None,
                depth=True, aa=None, scale=None):
        """draw a frame at the window's size and show it (aa=4: anti-aliased; the window's own aa otherwise)"""
        _draw(vs, fs, vertices, resources or {}, 0, 0, clear,
              _flags(cull, reverse_z, blend, depth, self.aa if aa is None else aa) |
              (self.scale if scale is None else _scale_bits(scale)), True, window=self.id)
        self._frames += 1
        self._pace()

    def _pace(self):
        """frame pacing: with max_fps the frames start on a steady clock (a sleep, then a short spin: even frame
        times, no drift); dt() is the time a game step should cover, clamped so a hitch does not jump the world"""
        import time
        from .rt import _wait_until
        now = time.perf_counter_ns()
        if self.max_fps > 0:
            period = int(1e9 / self.max_fps)
            if self._t_next == 0 or now - self._t_next > 4 * period:
                self._t_next = now                             # (first frame, or a long stall: start afresh)
            self._t_next += period
            _wait_until(self._t_next)
            now = time.perf_counter_ns()
        if self._t_last:
            ms = (now - self._t_last) / 1e6
            self._dt = min(ms / 1000.0, 0.1)
            if self.max_fps > 0 and abs(ms - 1000.0 / self.max_fps) < 0.25 * 1000.0 / self.max_fps:
                self._dt = 1.0 / self.max_fps          # (on the beat: the exact period, so motion has no jitter)
            self._ms = ms if self._ms == 0.0 else self._ms * 0.9 + ms * 0.1
        self._t_last = now

    def dt(self):
        """seconds the last frame took (at most 0.1: a sudden load slows the game instead of teleporting it)"""
        return self._dt

    def frame_ms(self):
        """milliseconds a frame takes, smoothed over the last frames"""
        return self._ms

    def fps(self):
        """frames a second, smoothed"""
        return 1000.0 / self._ms if self._ms > 0 else 0.0

    def close(self):
        if self.id > 0 and _lib is not None:
            _lib.apsi_win_close(self.id)
        self.id = 0

    def __del__(self):
        try:
            self.close()
        except Exception:                                   # noqa: BLE001
            pass


def _scale_bits(scale):
    """render scale 1..4 (supersampling: 1.5 or 2 draws that many more pixels each way, filtered down) as draw flags"""
    q = int(round(float(scale or 1.0) * 4))
    if not 4 <= q <= 16:
        raise RuntimeErr(f"gfx: scale is 1 .. 4 (1.5 or 2: supersampling for finer detail), not {scale!r}")
    return (q << 13) if q > 4 else 0


def window(title="Apsi", width=1280, height=720, vsync=True, aa=4, max_fps=0, scale=1.0, fullscreen=False,
           borderless=False):
    """aa=2/4/8/16: every frame anti-aliased (samples a pixel; the card's most if fewer); max_fps: frames paced to
    at most this rate (30, 60, 120, 144, 165, 240, ... steady frame times without vsync), or "screen": the screen's
    own rate (win.refresh_rate()); vsync=true follows the screen at any rate; win.dt() / win.fps() / win.frame_ms()
    measure it. The size is in 96-DPI units: sharp on a scaled (high-DPI) screen, win.size() gives the pixels.
    scale=1.5 or 2: supersampling, the picture drawn with that many more pixels each way and filtered down (finer
    detail, shimmer-free thin lines and textures; costs scale squared in pixels). fullscreen=true: borderless over
    the whole screen at its own pixels (1920 x 1080 on a 1080p screen); borderless=true: a window with no frame.
    APSI_WINDOW=window / borderless / fullscreen (apsi play --window ...) chooses for every window of the program."""
    return Window(title, width, height, vsync, aa, max_fps, scale, fullscreen, borderless)


# ---------------------------------------------------------------- 2D
def ortho2d(width, height):
    """pixel coordinates for 2D: (0, 0) the top-left corner, (width, height) the bottom-right, y down"""
    return ortho(0.0, float(width), float(height), 0.0, -1.0, 1.0)



# ---- text for on-screen displays: a 5 x 7 pixel font drawn as rectangles (no texture, sharp at any size; a run of
# lit pixels in a row is one rectangle). Lower case is drawn in capitals.
_FONT = {" ": [0, 0, 0, 0, 0, 0, 0], "0": [14, 17, 19, 21, 25, 17, 14], "1": [4, 12, 4, 4, 4, 4, 14], "2": [14, 17, 1, 2, 4, 8, 31], "3": [31, 2, 4, 2, 1, 17, 14], "4": [2, 6, 10, 18, 31, 2, 2], "5": [31, 16, 30, 1, 1, 17, 14], "6": [6, 8, 16, 30, 17, 17, 14], "7": [31, 1, 2, 4, 8, 8, 8], "8": [14, 17, 17, 14, 17, 17, 14], "9": [14, 17, 17, 15, 1, 2, 12], "A": [14, 17, 17, 31, 17, 17, 17], "B": [30, 17, 17, 30, 17, 17, 30], "C": [14, 17, 16, 16, 16, 17, 14], "D": [30, 17, 17, 17, 17, 17, 30], "E": [31, 16, 16, 30, 16, 16, 31], "F": [31, 16, 16, 30, 16, 16, 16], "G": [14, 17, 16, 23, 17, 17, 15], "H": [17, 17, 17, 31, 17, 17, 17], "I": [14, 4, 4, 4, 4, 4, 14], "J": [7, 2, 2, 2, 2, 18, 12], "K": [17, 18, 20, 24, 20, 18, 17], "L": [16, 16, 16, 16, 16, 16, 31], "M": [17, 27, 21, 21, 17, 17, 17], "N": [17, 17, 25, 21, 19, 17, 17], "O": [14, 17, 17, 17, 17, 17, 14], "P": [30, 17, 17, 30, 16, 16, 16], "Q": [14, 17, 17, 17, 21, 18, 13], "R": [30, 17, 17, 30, 20, 18, 17], "S": [15, 16, 16, 14, 1, 1, 30], "T": [31, 4, 4, 4, 4, 4, 4], "U": [17, 17, 17, 17, 17, 17, 14], "V": [17, 17, 17, 17, 17, 10, 4], "W": [17, 17, 17, 21, 21, 21, 10], "X": [17, 17, 10, 4, 10, 17, 17], "Y": [17, 17, 10, 4, 4, 4, 4], "Z": [31, 1, 2, 4, 8, 16, 31], ".": [0, 0, 0, 0, 0, 12, 12], ",": [0, 0, 0, 0, 12, 4, 8], ":": [0, 12, 12, 0, 12, 12, 0], "-": [0, 0, 0, 31, 0, 0, 0], "+": [0, 4, 4, 31, 4, 4, 0], "/": [1, 1, 2, 4, 8, 16, 16], "%": [24, 25, 2, 4, 8, 19, 3], "!": [4, 4, 4, 4, 4, 0, 4], "?": [14, 17, 1, 2, 4, 0, 4], "(": [2, 4, 8, 8, 8, 4, 2], ")": [8, 4, 2, 2, 2, 4, 8], "=": [0, 0, 31, 0, 31, 0, 0], "x": [0, 0, 17, 10, 4, 10, 17], "'": [4, 4, 8, 0, 0, 0, 0], "_": [0, 0, 0, 0, 0, 0, 31], "<": [2, 4, 8, 16, 8, 4, 2], ">": [8, 4, 2, 1, 2, 4, 8], "#": [10, 10, 31, 10, 31, 10, 10], "*": [0, 4, 21, 14, 21, 4, 0]}


def text_rects(text, x, y, height, aspect=1.0):
    """[x0, y0, x1, y1] rectangles (screen -1..1, y up) of text whose top-left corner is (x, y) and whose letters
    are height tall; aspect = the screen's width / height (so the letters keep their shape)"""
    px = float(height) / 7.0
    pw = px / float(aspect)
    out = []
    cx = float(x)
    for ch in str(text):
        rows = _FONT.get(ch) or _FONT.get(ch.upper()) or _FONT["?"]
        for r, bits in enumerate(rows):
            c = 0
            while c < 5:
                if bits & (16 >> c):
                    c0 = c
                    while c < 5 and bits & (16 >> c):
                        c += 1
                    out.append([cx + c0 * pw, y - (r + 1) * px, cx + c * pw, y - r * px])
                else:
                    c += 1
        cx += 6 * pw
    return out


def text_width(text, height, aspect=1.0):
    """the width (screen units) text_rects takes for this text"""
    return len(str(text)) * 6 * (float(height) / 7.0) / float(aspect)


def sprite(x, y, w, h, u0=0.0, v0=0.0, u1=1.0, v1=1.0, *extra):
    """the 6 vertices (2 triangles) of a w x h rectangle at pixel (x, y), each [x, y, u, v, extra...]; the texture
    part from (u0, v0) to (u1, v1) with v = 0 the image's top row, as images are written (atlases, sprite sheets)"""
    e = [float(a) for a in extra]
    a, b = [x, y, u0, v0] + e, [x + w, y, u1, v0] + e
    c, d = [x + w, y + h, u1, v1] + e, [x, y + h, u0, v1] + e
    rows = [a, d, c, a, c, b]
    out = np.array(rows, dtype=np.float64)
    out[:, 3] = 1.0 - out[:, 3]                     # (the card's v points up)
    return out


def sdf(mask):
    """the signed distance field (pixels; positive outside, negative inside) of a mask (height, width): occluders
    where it is above 0.5. Exact Euclidean distances; give it to shadow_2d as a texture"""
    m = np.ascontiguousarray(_arr(mask, "sdf"), dtype=np.float32)
    if m.ndim == 3:
        m = np.ascontiguousarray(m[:, :, -1] if m.shape[2] in (2, 4) else m[:, :, 0])
    if m.ndim != 2:
        raise RuntimeErr("gfx.sdf: a mask is (height, width) numbers")
    out = np.empty_like(m)
    if _load().apsi_sdf(m.ctypes.data_as(ctypes.c_void_p), m.shape[1], m.shape[0],
                        out.ctypes.data_as(ctypes.c_void_p)) != 0:
        raise RuntimeErr("gfx.sdf: out of memory")
    return out.astype(np.float64)


def module():
    return {"draw": draw, "draw_depth": draw_depth, "texture": texture, "surface": surface, "save": save, "image": image, "transform": transform, "place": place, "device": device, "perspective": perspective,
            "ortho": ortho, "look_at": look_at, "perspective_reverse_z": perspective_reverse_z,
            "translate": translate, "scale": scale, "normal_matrix": normal_matrix, "rotate": rotate, "quat": quat, "quat_mul": quat_mul,
            "quat_normalize": quat_normalize, "quat_rotate": quat_rotate, "quat_matrix": quat_matrix,
            "slerp": slerp, "relative": relative, "look_at_relative": look_at_relative, "ortho2d": ortho2d,
            "sprite": sprite, "sdf": sdf, "window": window, "mesh": mesh, "text_rects": text_rects,
            "text_width": text_width}
