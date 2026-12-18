"""use assets: 3D models into tensors, with no other library.

    let scene = assets.load("hero.pmx")          # .obj .stl .ply .gltf .glb .vrm .pmx .fbx
    for m in scene.meshes:
        print(m.name, m.positions.shape, m.indices.shape)
    let v = assets.vertices(scene.meshes[0])      # one row per triangle corner: x y z nx ny nz u v (for gfx.draw)

A scene: meshes, materials, textures (file paths, beside the model), bones (a skeleton when the file has one),
format. A mesh: name, positions (n, 3), normals (n, 3) or None, uvs (n, 2) or None, indices (triangles, 3),
material (an index into materials, -1 for none), joints / weights (n, 4) for skinned meshes or None.
A material: name, color (r, g, b, a), texture (an index into textures, -1 for none).
A bone: name, parent (index, -1 for the root), position (x, y, z).

Formats: Wavefront OBJ (+ MTL), STL (text and binary), PLY (text and binary), glTF 2.0 (.gltf with its .bin or
data: URIs, .glb) and VRM (glTF 2.0 with its humanoid extension: avatars made in VRoid and by many studios),
PMX 2.0 / 2.1 (MikuMikuDance models: many free character models come in it), FBX binary 7.x (geometry,
normals, UVs, materials' names). Polygons are cut into triangles (fans). Text FBX and FBX animation are not read.
"""
import json
import os
import re
import struct
import zlib

import numpy as np

from .errors import RuntimeErr
from .values import Record


def _err(msg):
    return RuntimeErr(f"assets: {msg}")


def _mesh(name, positions, indices, normals=None, uvs=None, material=-1, joints=None, weights=None):
    p = np.ascontiguousarray(np.asarray(positions, dtype=np.float32).reshape(-1, 3))
    i = np.ascontiguousarray(np.asarray(indices, dtype=np.int32).reshape(-1, 3))
    if i.size and (i.min() < 0 or i.max() >= len(p)):
        raise _err(f"mesh {name}: a triangle names a vertex that is not there")
    n = None if normals is None else np.ascontiguousarray(np.asarray(normals, dtype=np.float32).reshape(-1, 3))
    t = None if uvs is None else np.ascontiguousarray(np.asarray(uvs, dtype=np.float32).reshape(-1, 2))
    j = None if joints is None else np.asarray(joints, dtype=np.int32).reshape(-1, 4)
    w = None if weights is None else np.asarray(weights, dtype=np.float32).reshape(-1, 4)
    return Record(name=name, positions=p, normals=n, uvs=t, indices=i, material=int(material), joints=j, weights=w)


def _material(name, color=(1.0, 1.0, 1.0, 1.0), texture=-1):
    return Record(name=name, color=tuple(float(c) for c in color), texture=int(texture))


def _scene(fmt, meshes, materials=(), textures=(), bones=()):
    return Record(format=fmt, meshes=list(meshes), materials=list(materials), textures=list(textures),
                  bones=list(bones))


def _fan(poly):
    return [(poly[0], poly[k], poly[k + 1]) for k in range(1, len(poly) - 1)]


# ------------------------------------------------------------------ OBJ (+ MTL)
def _obj(path, data):
    text = data.decode("utf-8", "replace")
    vs, vts, vns = [], [], []
    groups = {}                                          # (object name, material) -> (positions, uvs, normals, idx)
    order = []
    name, mat = os.path.splitext(os.path.basename(path))[0], None
    mtllibs = []
    for line in text.splitlines():
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        k = p[0]
        if k == "v":
            vs.append([float(x) for x in p[1:4]])
        elif k == "vt":
            vts.append([float(p[1]), float(p[2]) if len(p) > 2 else 0.0])
        elif k == "vn":
            vns.append([float(x) for x in p[1:4]])
        elif k in ("o", "g"):
            name = " ".join(p[1:]) or name
        elif k == "usemtl":
            mat = " ".join(p[1:])
        elif k == "mtllib":
            mtllibs.append(" ".join(p[1:]))
        elif k == "f":
            key = (name, mat)
            if key not in groups:
                groups[key] = ([], [], [], [], {})
                order.append(key)
            gp, gt, gn, gi, seen = groups[key]
            corners = []
            for c in p[1:]:
                parts = (c.split("/") + ["", ""])[:3]

                def ix(s, n):
                    if not s:
                        return None
                    v = int(s)
                    return v - 1 if v > 0 else n + v
                tri = (ix(parts[0], len(vs)), ix(parts[1], len(vts)), ix(parts[2], len(vns)))
                if tri not in seen:
                    seen[tri] = len(gp)
                    gp.append(vs[tri[0]])
                    gt.append(vts[tri[1]] if tri[1] is not None else [0.0, 0.0])
                    gn.append(vns[tri[2]] if tri[2] is not None else [0.0, 0.0, 0.0])
                corners.append(seen[tri])
            gi.extend(_fan(corners))
    materials, mindex, textures = [], {}, []
    base = os.path.dirname(path)
    for lib in mtllibs:
        mp = os.path.join(base, lib)
        if not os.path.exists(mp):
            continue
        cur = None
        for line in open(mp, encoding="utf-8", errors="replace"):
            p = line.split()
            if not p:
                continue
            if p[0] == "newmtl":
                cur = " ".join(p[1:])
                mindex[cur] = len(materials)
                materials.append(_material(cur))
            elif cur is not None and p[0] == "Kd":
                m = materials[mindex[cur]]
                m.fields["color"] = (float(p[1]), float(p[2]), float(p[3]), m.color[3])
            elif cur is not None and p[0] == "d":
                m = materials[mindex[cur]]
                m.fields["color"] = m.color[:3] + (float(p[1]),)
            elif cur is not None and p[0] == "map_Kd":
                tp = os.path.join(base, p[-1])
                materials[mindex[cur]].fields["texture"] = len(textures)
                textures.append(tp)
    meshes = []
    for key in order:
        gp, gt, gn, gi, _ = groups[key]
        has_t = any(v != [0.0, 0.0] for v in gt) and bool(vts)
        has_n = bool(vns)
        meshes.append(_mesh(key[0], gp, gi, gn if has_n else None, gt if has_t else None,
                            mindex.get(key[1], -1)))
    return _scene("obj", meshes, materials, textures)


# ------------------------------------------------------------------ STL
def _stl(path, data):
    name = os.path.splitext(os.path.basename(path))[0]
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):                     # binary
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                count=n, offset=84)
            pos = rec["v"].reshape(-1, 3)
            nor = np.repeat(rec["n"], 3, axis=0)
            return _scene("stl", [_mesh(name, pos, np.arange(3 * n).reshape(-1, 3), nor)])
    text = data.decode("ascii", "replace")
    if not text.lstrip().startswith("solid"):
        raise _err(f"{path}: not an STL file")
    nums = re.findall(r"vertex\s+(\S+)\s+(\S+)\s+(\S+)", text)
    norms = re.findall(r"facet\s+normal\s+(\S+)\s+(\S+)\s+(\S+)", text)
    pos = np.array(nums, dtype=np.float32)
    nor = np.repeat(np.array(norms, dtype=np.float32), 3, axis=0) if len(norms) * 3 == len(pos) else None
    return _scene("stl", [_mesh(name, pos, np.arange(len(pos)).reshape(-1, 3), nor)])


# ------------------------------------------------------------------ PLY
_PLY_T = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "i2", "int16": "i2", "ushort": "u2",
          "uint16": "u2", "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4", "float": "f4", "float32": "f4",
          "double": "f8", "float64": "f8"}


def _ply(path, data):
    end = data.find(b"end_header")
    if not data.startswith(b"ply") or end < 0:
        raise _err(f"{path}: not a PLY file")
    head = data[:end].decode("ascii", "replace").splitlines()
    body = data[data.index(b"\n", end) + 1:]
    fmt = "ascii"
    elems = []
    for line in head:
        p = line.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elems.append([p[1], int(p[2]), []])
        elif p[0] == "property":
            elems[-1][2].append(("list", p[2], p[3], p[4]) if p[1] == "list" else (p[1], p[2]))
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise _err(f"{path}: PLY format {fmt}")
    end_ch = "<" if fmt == "binary_little_endian" else ">"
    tokens = body.decode("ascii", "replace").split() if fmt == "ascii" else None
    ti = 0
    off = 0
    out = {}
    for name, count, props in elems:
        rows = []
        for _ in range(count):
            row = {}
            for pr in props:
                if pr[0] == "list":
                    if tokens is not None:
                        n = int(tokens[ti])
                        ti += 1
                        row[pr[3]] = [float(x) for x in tokens[ti:ti + n]]
                        ti += n
                    else:
                        ct = end_ch + np.dtype(_PLY_T[pr[1]]).char
                        n = struct.unpack_from(ct, body, off)[0]
                        off += struct.calcsize(ct)
                        it = end_ch + f"{n}" + np.dtype(_PLY_T[pr[2]]).char
                        row[pr[3]] = list(struct.unpack_from(it, body, off))
                        off += struct.calcsize(it)
                else:
                    if tokens is not None:
                        row[pr[1]] = float(tokens[ti])
                        ti += 1
                    else:
                        t = end_ch + np.dtype(_PLY_T[pr[0]]).char
                        row[pr[1]] = struct.unpack_from(t, body, off)[0]
                        off += struct.calcsize(t)
            rows.append(row)
        out[name] = rows
    vs = out.get("vertex", [])
    pos = [[r["x"], r["y"], r["z"]] for r in vs]
    nor = [[r["nx"], r["ny"], r["nz"]] for r in vs] if vs and "nx" in vs[0] else None
    uv = None
    if vs and ("u" in vs[0] or "s" in vs[0]):
        a, b = ("u", "v") if "u" in vs[0] else ("s", "t")
        uv = [[r[a], r[b]] for r in vs]
    tris = []
    for f in out.get("face", []):
        idx = f.get("vertex_indices", f.get("vertex_index", []))
        tris.extend(_fan([int(x) for x in idx]))
    return _scene("ply", [_mesh(os.path.splitext(os.path.basename(path))[0], pos, tris, nor, uv)])


# ------------------------------------------------------------------ glTF 2.0 / GLB / VRM
_GL_COMP = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_GL_N = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _gltf(path, data):
    base = os.path.dirname(path)
    bins = []
    if data[:4] == b"glTF":                               # GLB: JSON chunk, then BIN chunk
        _, _, total = struct.unpack_from("<III", data, 0)
        off, doc = 12, None
        while off < total:
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8:off + 8 + clen]
            if ctype == 0x4E4F534A:
                doc = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:
                bins.append(chunk)
            off += 8 + clen
        if doc is None:
            raise _err(f"{path}: a GLB without its JSON")
    else:
        doc = json.loads(data.decode("utf-8"))
    buffers = []
    for k, b in enumerate(doc.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            buffers.append(bins[0] if bins else b"")
        elif uri.startswith("data:"):
            import base64
            buffers.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            with open(os.path.join(base, uri), "rb") as fh:
                buffers.append(fh.read())

    def accessor(i):
        a = doc["accessors"][i]
        n, comp = _GL_N[a["type"]], _GL_COMP[a["componentType"]]
        dt = np.dtype(comp)
        count = a["count"]
        if "bufferView" not in a:
            out = np.zeros((count, n), dtype=dt)
        else:
            bv = doc["bufferViews"][a["bufferView"]]
            buf = buffers[bv["buffer"]]
            start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
            stride = bv.get("byteStride", 0) or dt.itemsize * n
            if stride == dt.itemsize * n:
                out = np.frombuffer(buf, dtype=dt, count=count * n, offset=start).reshape(count, n)
            else:
                out = np.stack([np.frombuffer(buf, dtype=dt, count=n, offset=start + k * stride)
                                for k in range(count)]) if count else np.zeros((0, n), dtype=dt)
        if a.get("normalized") and dt.kind in "iu":
            out = out.astype(np.float32) / float(np.iinfo(dt).max)
        sp = a.get("sparse")
        if sp:
            out = np.array(out)
            ib, vb = sp["indices"], sp["values"]
            ibv, vbv = doc["bufferViews"][ib["bufferView"]], doc["bufferViews"][vb["bufferView"]]
            idx = np.frombuffer(buffers[ibv["buffer"]], dtype=np.dtype(_GL_COMP[ib["componentType"]]),
                                count=sp["count"], offset=ibv.get("byteOffset", 0) + ib.get("byteOffset", 0))
            val = np.frombuffer(buffers[vbv["buffer"]], dtype=dt, count=sp["count"] * n,
                                offset=vbv.get("byteOffset", 0) + vb.get("byteOffset", 0)).reshape(-1, n)
            out[idx] = val
        return out
    textures = []
    for t in doc.get("textures", []):
        src = t.get("source")
        img = doc.get("images", [])[src] if src is not None and src < len(doc.get("images", [])) else {}
        uri = img.get("uri")
        if uri and not uri.startswith("data:"):
            textures.append(os.path.join(base, uri))
        elif "bufferView" in img:                         # an image inside the file: its bytes
            bv = doc["bufferViews"][img["bufferView"]]
            off = bv.get("byteOffset", 0)
            textures.append(buffers[bv["buffer"]][off:off + bv["byteLength"]])
        else:
            textures.append(uri or "")
    materials = []
    for k, m in enumerate(doc.get("materials", [])):
        pbr = m.get("pbrMetallicRoughness", {})
        tex = pbr.get("baseColorTexture", {}).get("index", -1)
        materials.append(_material(m.get("name", f"material{k}"), pbr.get("baseColorFactor", (1, 1, 1, 1)), tex))
    meshes = []
    for mi, m in enumerate(doc.get("meshes", [])):
        for pi, p in enumerate(m.get("primitives", [])):
            if p.get("mode", 4) != 4:
                continue                                  # (triangles only: points and lines are left out)
            at = p["attributes"]
            pos = accessor(at["POSITION"])
            idx = accessor(p["indices"]).reshape(-1) if "indices" in p else np.arange(len(pos))
            name = m.get("name", f"mesh{mi}") + (f".{pi}" if len(m["primitives"]) > 1 else "")
            meshes.append(_mesh(name, pos, idx,
                                accessor(at["NORMAL"]) if "NORMAL" in at else None,
                                accessor(at["TEXCOORD_0"]) if "TEXCOORD_0" in at else None,
                                p.get("material", -1),
                                accessor(at["JOINTS_0"]) if "JOINTS_0" in at else None,
                                accessor(at["WEIGHTS_0"]) if "WEIGHTS_0" in at else None))
    bones = []
    nodes = doc.get("nodes", [])
    skins = doc.get("skins", [])
    if skins:
        joints = skins[0]["joints"]
        parent = {}
        for k, nd in enumerate(nodes):
            for c in nd.get("children", []):
                parent[c] = k
        jindex = {n: k for k, n in enumerate(joints)}
        for n in joints:
            nd = nodes[n]
            bones.append(Record(name=nd.get("name", f"joint{n}"), parent=jindex.get(parent.get(n), -1),
                                position=tuple(float(x) for x in nd.get("translation", (0, 0, 0)))))
    ext = doc.get("extensions", {})
    fmt = "vrm" if ("VRM" in ext or "VRMC_vrm" in ext) else "glb" if data[:4] == b"glTF" else "gltf"
    sc = _scene(fmt, meshes, materials, textures, bones)
    if fmt == "vrm":                                      # the avatar's name, author and humanoid bone map
        v = ext.get("VRMC_vrm") or ext.get("VRM")
        meta = v.get("meta", {})
        human = v.get("humanoid", {}).get("humanBones", {})
        if isinstance(human, list):                       # (VRM 0.x)
            human = {h["bone"]: {"node": h["node"]} for h in human}
        sc.fields["avatar"] = Record(name=meta.get("name", meta.get("title", "")),
                                     authors=meta.get("authors", [meta.get("author", "")]),
                                     humanoid={k: nodes[v["node"]].get("name", str(v["node"])) for k, v in
                                               human.items() if v.get("node") is not None and
                                               v["node"] < len(nodes)})
    return sc


# ------------------------------------------------------------------ PMX 2.0 / 2.1 (MikuMikuDance)
def _pmx(path, data):
    if data[:4] != b"PMX ":
        raise _err(f"{path}: not a PMX file (PMD, the older MMD format, is not read)")
    ver = struct.unpack_from("<f", data, 4)[0]
    n = data[8]
    g = list(data[9:9 + n])
    enc, add_uv, vsz, tsz, msz, bsz = g[0], g[1], g[2], g[3], g[4], g[5]
    off = 9 + n
    isig = {1: "b", 2: "h", 4: "i"}
    vsig = {1: "B", 2: "H", 4: "i"}

    def take(fmt):
        nonlocal off
        v = struct.unpack_from("<" + fmt, data, off)
        off += struct.calcsize("<" + fmt)
        return v

    def text():
        nonlocal off
        ln = take("i")[0]
        s = data[off:off + ln]
        off += ln
        return s.decode("utf-16-le" if enc == 0 else "utf-8", "replace")
    name = text()
    text()                                                # (English name)
    text()
    text()                                                # (comments)
    nv = take("i")[0]
    pos = np.empty((nv, 3), np.float32)
    nor = np.empty((nv, 3), np.float32)
    uv = np.empty((nv, 2), np.float32)
    joints = np.zeros((nv, 4), np.int32)
    weights = np.zeros((nv, 4), np.float32)
    bi = isig[bsz]
    for k in range(nv):
        v = take("8f")
        pos[k], nor[k], uv[k] = v[0:3], v[3:6], v[6:8]
        if add_uv:
            take(f"{4 * add_uv}f")
        kind = take("B")[0]
        if kind == 0:
            joints[k, 0] = take(bi)[0]
            weights[k, 0] = 1.0
        elif kind in (1, 3):                              # BDEF2, SDEF
            b = take(bi * 2)
            w = take("f")[0]
            joints[k, :2], weights[k, :2] = b, (w, 1.0 - w)
            if kind == 3:
                take("9f")
        elif kind in (2, 4):                              # BDEF4, QDEF
            joints[k] = take(bi * 4)
            weights[k] = take("4f")
        else:
            raise _err(f"{path}: vertex weight kind {kind}")
        take("f")                                         # (edge scale)
    nidx = take("i")[0]
    idx = np.array(take(f"{nidx}{vsig[vsz]}"), dtype=np.int64).reshape(-1, 3)
    nt = take("i")[0]
    base = os.path.dirname(path)
    textures = [os.path.join(base, text().replace("\\", "/")) for _ in range(nt)]
    nm = take("i")[0]
    materials, counts = [], []
    ti = isig[tsz]
    for _ in range(nm):
        mname = text()
        text()
        diffuse = take("4f")
        take("3f f 3f B 4f f")                            # specular, power, ambient, flags, edge colour, size
        tex = take(ti)[0]
        take(ti)                                          # (sphere texture)
        take("B")
        toon_shared = take("B")[0]
        take("B" if toon_shared else ti)
        text()                                            # (memo)
        counts.append(take("i")[0] // 3)
        materials.append(_material(mname, diffuse, tex))
    nb = take("i")[0]
    bones = []
    for _ in range(nb):
        bname = text()
        text()
        p = take("3f")
        parent = take(bi)[0]
        take("i")                                         # (transform level)
        flags = take("H")[0]
        take(bi if flags & 0x1 else "3f")                 # tail
        if flags & 0x300:
            take(bi + "f")                                # (inherit rotation / translation)
        if flags & 0x400:
            take("3f")                                    # (fixed axis)
        if flags & 0x800:
            take("6f")                                    # (local axes)
        if flags & 0x2000:
            take("i")                                     # (external parent)
        if flags & 0x20:                                  # IK
            take(bi + "i f")
            for _ in range(take("i")[0]):
                take(bi)
                if take("B")[0]:
                    take("6f")
        bones.append(Record(name=bname, parent=parent, position=tuple(float(x) for x in p)))
    meshes, start = [], 0
    for k, c in enumerate(counts):                        # one mesh per material: its triangles
        tri = idx[start:start + c]
        start += c
        if not len(tri):
            continue
        used, inv = np.unique(tri.reshape(-1), return_inverse=True)
        meshes.append(_mesh(materials[k].name or f"{name}.{k}", pos[used], inv.reshape(-1, 3), nor[used],
                            uv[used], k, joints[used], weights[used]))
    sc = _scene("pmx", meshes, materials, textures, bones)
    sc.fields["model_name"] = name
    sc.fields["version"] = round(ver, 1)
    return sc


# ------------------------------------------------------------------ FBX binary 7.x
def _fbx_nodes(data, off, end, wide):
    out = []
    while off < end:
        if wide:
            e, nprops, plen = struct.unpack_from("<QQQ", data, off)
            off += 24
        else:
            e, nprops, plen = struct.unpack_from("<III", data, off)
            off += 12
        nlen = data[off]
        off += 1
        if e == 0:
            break
        name = data[off:off + nlen].decode("ascii", "replace")
        off += nlen
        props = []
        for _ in range(nprops):
            t = chr(data[off])
            off += 1
            if t in "YCILFD":
                f = {"Y": "<h", "C": "<?", "I": "<i", "L": "<q", "F": "<f", "D": "<d"}[t]
                props.append(struct.unpack_from(f, data, off)[0])
                off += struct.calcsize(f)
            elif t in "fdlibc":
                n, enc, clen = struct.unpack_from("<III", data, off)
                off += 12
                raw = data[off:off + clen]
                off += clen
                if enc == 1:
                    raw = zlib.decompress(raw)
                dt = {"f": "<f4", "d": "<f8", "l": "<i8", "i": "<i4", "b": "?", "c": "u1"}[t]
                props.append(np.frombuffer(raw, dtype=dt, count=n))
            elif t in "SR":
                n = struct.unpack_from("<I", data, off)[0]
                off += 4
                raw = data[off:off + n]
                off += n
                props.append(raw.decode("utf-8", "replace") if t == "S" else raw)
            else:
                raise _err(f"FBX property type {t!r}")
        children = _fbx_nodes(data, off, e, wide) if off < e else []
        out.append((name, props, children))
        off = e
    return out


def _fbx_child(node, name):
    for c in node[2]:
        if c[0] == name:
            return c
    return None


def _fbx(path, data):
    if not data.startswith(b"Kaydara FBX Binary"):
        raise _err(f"{path}: a text FBX (only binary FBX is read; export binary, or glTF)")
    ver = struct.unpack_from("<I", data, 23)[0]
    nodes = _fbx_nodes(data, 27, len(data), ver >= 7500)
    objects = next((n for n in nodes if n[0] == "Objects"), None)
    conns = next((n for n in nodes if n[0] == "Connections"), None)
    if objects is None:
        return _scene("fbx", [])
    names, mats, matidx = {}, [], {}
    for o in objects[2]:
        if o[0] in ("Model", "Material") and len(o[1]) >= 2:
            names[o[1][0]] = str(o[1][1]).split("\x00")[0]
        if o[0] == "Material":
            color = (1.0, 1.0, 1.0, 1.0)
            p70 = _fbx_child(o, "Properties70")
            for p in (p70[2] if p70 else []):
                if p[1] and p[1][0] in ("DiffuseColor", "Diffuse") and len(p[1]) >= 7:
                    color = (p[1][4], p[1][5], p[1][6], 1.0)
            matidx[o[1][0]] = len(mats)
            mats.append(_material(names[o[1][0]], color))
    parents = {}                                          # child id -> parent ids ("OO" connections)
    for c in (conns[2] if conns else []):
        if c[1] and c[1][0] == "OO":
            parents.setdefault(c[1][1], []).append(c[1][2])
    meshes = []
    for o in objects[2]:
        if o[0] != "Geometry" or (len(o[1]) > 2 and o[1][2] != "Mesh"):
            continue
        vtx = _fbx_child(o, "Vertices")
        pvi = _fbx_child(o, "PolygonVertexIndex")
        if vtx is None or pvi is None:
            continue
        pos = np.asarray(vtx[1][0], dtype=np.float64).reshape(-1, 3)
        poly = np.asarray(pvi[1][0], dtype=np.int64)

        def layer(name, key, n):
            le = _fbx_child(o, name)
            if le is None:
                return None
            vals = _fbx_child(le, key)
            if vals is None:
                return None
            vals = np.asarray(vals[1][0], dtype=np.float64).reshape(-1, n)
            mapping = (_fbx_child(le, "MappingInformationType") or (0, ["ByPolygonVertex"]))[1][0]
            ref = (_fbx_child(le, "ReferenceInformationType") or (0, ["Direct"]))[1][0]
            ix = _fbx_child(le, key.rstrip("s") + "Index") or _fbx_child(le, "UVIndex") \
                if ref == "IndexToDirect" else None
            return vals, mapping, (np.asarray(ix[1][0], dtype=np.int64) if ix is not None else None)
        nl = layer("LayerElementNormal", "Normals", 3)
        ul = layer("LayerElementUV", "UV", 2)
        out_p, out_n, out_u, tris = [], [], [], []
        corner, cur = 0, []
        for v in poly:
            last = v < 0
            vi = int(~v if last else v)

            def pick(lay, vi=vi, corner=corner):
                vals, mapping, ix = lay
                k = corner if mapping == "ByPolygonVertex" else vi
                if ix is not None:
                    k = int(ix[k])
                return vals[k]
            out_p.append(pos[vi])
            out_n.append(pick(nl) if nl else (0.0, 0.0, 0.0))
            out_u.append(pick(ul) if ul else (0.0, 0.0))
            cur.append(len(out_p) - 1)
            corner += 1
            if last:
                tris.extend(_fan(cur))
                cur = []
        model = next((m for m in parents.get(o[1][0], []) if m in names), None)
        mat = next((matidx[m] for m, ps in parents.items() if m in matidx and model in ps), -1)
        meshes.append(_mesh(names.get(model, "mesh"), out_p, tris,
                            out_n if nl else None, out_u if ul else None, mat))
    return _scene("fbx", meshes, mats)


_READERS = {".obj": _obj, ".stl": _stl, ".ply": _ply, ".gltf": _gltf, ".glb": _gltf, ".vrm": _gltf,
            ".pmx": _pmx, ".fbx": _fbx}


def load(path):
    """a model file -> scene (meshes, materials, textures, bones, format)"""
    path = str(path)
    ext = os.path.splitext(path)[1].lower()
    if ext not in _READERS:
        raise _err(f"{path}: {ext or 'no extension'} is not a model format read here "
                   f"({' '.join(sorted(_READERS))})")
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError as e:
        raise _err(f"cannot read {path}: {e.strerror}") from None
    try:
        return _READERS[ext](path, data)
    except (struct.error, IndexError, KeyError, ValueError, zlib.error) as e:
        raise _err(f"{path}: a damaged or unusual file ({type(e).__name__}: {e})") from None


def vertices(mesh, flat_normals=False):
    """(triangles * 3, 8) float32: x y z nx ny nz u v at each triangle corner, ready for gfx.draw; normals are
    the face's when the mesh has none (or flat_normals)"""
    p = mesh.positions[mesh.indices.reshape(-1)]
    if mesh.normals is None or flat_normals:
        tri = p.reshape(-1, 3, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = np.repeat(n / np.where(ln > 0, ln, 1), 3, axis=0)
    else:
        n = mesh.normals[mesh.indices.reshape(-1)]
    t = mesh.uvs[mesh.indices.reshape(-1)] if mesh.uvs is not None else np.zeros((len(p), 2), np.float32)
    return np.ascontiguousarray(np.hstack([p, n, t]).astype(np.float32))


def bounds(scene):
    """((min x, y, z), (max x, y, z)) over every mesh"""
    ps = [m.positions for m in scene.meshes if len(m.positions)]
    if not ps:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    a = np.vstack(ps)
    return (tuple(float(x) for x in a.min(0)), tuple(float(x) for x in a.max(0)))


def module():
    return {"load": load, "vertices": vertices, "bounds": bounds, "formats": sorted(_READERS)}
