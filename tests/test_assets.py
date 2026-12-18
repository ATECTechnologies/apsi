"""use assets: every model format read from a small file written here (the same cube in each), and from Apsi."""
import base64
import json
import os
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest

from apsi import assets

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
QUAD = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]


def test_obj_with_mtl(tmp_path):
    (tmp_path / "m.mtl").write_text("newmtl red\nKd 1 0 0\nd 0.5\nmap_Kd red.png\n")
    (tmp_path / "q.obj").write_text("mtllib m.mtl\no quad\n" + "".join(f"v {x} {y} {z}\n" for x, y, z in QUAD) +
                                    "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nusemtl red\nf 1/1/1 2/2/1 3/3/1 4/4/1\n")
    s = assets.load(str(tmp_path / "q.obj"))
    m = s.meshes[0]
    assert (s.format, m.name, m.indices.shape, m.positions.shape) == ("obj", "quad", (2, 3), (4, 3))
    assert m.uvs is not None and m.normals[0].tolist() == [0, 0, 1]
    assert s.materials[m.material].color == (1.0, 0.0, 0.0, 0.5)
    assert s.textures[0].endswith("red.png")
    v = assets.vertices(m)
    assert v.shape == (6, 8) and v.dtype == np.float32


def test_stl_text_and_binary(tmp_path):
    (tmp_path / "a.stl").write_text("solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
                                    "vertex 0 1 0\nendloop\nendfacet\nendsolid t\n")
    b = bytes(80) + struct.pack("<I", 1) + struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0)
    (tmp_path / "b.stl").write_bytes(b)
    for f in ("a.stl", "b.stl"):
        m = assets.load(str(tmp_path / f)).meshes[0]
        assert m.indices.tolist() == [[0, 1, 2]] and m.normals[0].tolist() == [0, 0, 1]


def test_ply_text_and_binary(tmp_path):
    head = "ply\nformat {}\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n" \
           "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
    (tmp_path / "a.ply").write_text(head.format("ascii 1.0") + "".join(f"{x} {y} {z}\n" for x, y, z in QUAD) +
                                    "4 0 1 2 3\n")
    body = b"".join(struct.pack("<3f", *p) for p in QUAD) + struct.pack("<B4i", 4, 0, 1, 2, 3)
    (tmp_path / "b.ply").write_bytes(head.format("binary_little_endian 1.0").encode() + body)
    for f in ("a.ply", "b.ply"):
        m = assets.load(str(tmp_path / f)).meshes[0]
        assert m.indices.tolist() == [[0, 1, 2], [0, 2, 3]] and m.positions[2].tolist() == [1, 1, 0]


def _gltf_doc(binlen, uri=None, vrm=False):
    doc = {"asset": {"version": "2.0"},
           "buffers": [{"byteLength": binlen} | ({"uri": uri} if uri else {})],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48},
                           {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
                         {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
           "materials": [{"name": "skin", "pbrMetallicRoughness": {"baseColorFactor": [1, 0.8, 0.7, 1]}}],
           "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0}, "indices": 1,
                                                       "material": 0}]}],
           "nodes": [{"name": "hips", "children": [1]}, {"name": "head", "translation": [0, 1.5, 0]},
                     {"mesh": 0, "skin": 0}],
           "skins": [{"joints": [0, 1]}]}
    if vrm:
        doc["extensionsUsed"] = ["VRMC_vrm"]
        doc["extensions"] = {"VRMC_vrm": {"meta": {"name": "Aiko", "authors": ["someone"]},
                                          "humanoid": {"humanBones": {"hips": {"node": 0}, "head": {"node": 1}}}}}
    return doc


def _bin():
    return b"".join(struct.pack("<3f", *p) for p in QUAD) + struct.pack("<6H", 0, 1, 2, 0, 2, 3)


def _glb(doc, b):
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    b += b"\0" * (-len(b) % 4)
    body = struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(b), 0x004E4942) + b
    return struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body


def test_gltf_glb_vrm(tmp_path):
    b = _bin()
    uri = "data:application/octet-stream;base64," + base64.b64encode(b).decode()
    (tmp_path / "a.gltf").write_text(json.dumps(_gltf_doc(len(b), uri)))
    (tmp_path / "b.glb").write_bytes(_glb(_gltf_doc(len(b)), b))
    (tmp_path / "c.vrm").write_bytes(_glb(_gltf_doc(len(b), vrm=True), b))
    for f, fmt in (("a.gltf", "gltf"), ("b.glb", "glb"), ("c.vrm", "vrm")):
        s = assets.load(str(tmp_path / f))
        m = s.meshes[0]
        assert (s.format, m.name, m.indices.tolist()) == (fmt, "body", [[0, 1, 2], [0, 2, 3]])
        assert s.materials[0].color == (1.0, 0.8, 0.7, 1.0)
        assert [x.name for x in s.bones] == ["hips", "head"] and s.bones[1].parent == 0
        assert s.bones[1].position == (0.0, 1.5, 0.0)
    s = assets.load(str(tmp_path / "c.vrm"))
    assert s.avatar.name == "Aiko" and s.avatar.humanoid == {"hips": "hips", "head": "head"}


def _pmx():
    def t(s):
        b = s.encode("utf-16-le")
        return struct.pack("<i", len(b)) + b
    out = b"PMX " + struct.pack("<f", 2.0) + bytes([8, 0, 0, 1, 1, 1, 1, 1, 1])
    out += t("ミク") + t("Miku") + t("") + t("")
    out += struct.pack("<i", 4)
    for k, p in enumerate(QUAD):
        out += struct.pack("<8f", *p, 0, 0, 1, p[0], p[1]) + bytes([0]) + struct.pack("<b", 0) + struct.pack("<f", 1)
    out += struct.pack("<i", 6) + struct.pack("<6B", 0, 1, 2, 0, 2, 3)
    out += struct.pack("<i", 1) + t("tex\\face.png")
    out += struct.pack("<i", 1) + t("face") + t("") + struct.pack("<4f", 1, 1, 1, 1)
    out += struct.pack("<3ff3fB4ff", 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 1, 1)
    out += struct.pack("<bb", 0, -1) + bytes([0]) + bytes([1, 0]) + t("") + struct.pack("<i", 6)
    out += struct.pack("<i", 1) + t("センター") + t("center") + struct.pack("<3f", 0, 0.8, 0) + struct.pack("<b", -1)
    out += struct.pack("<i", 0) + struct.pack("<H", 0) + struct.pack("<3f", 0, 1, 0)
    return out


def test_pmx(tmp_path):
    (tmp_path / "m.pmx").write_bytes(_pmx())
    s = assets.load(str(tmp_path / "m.pmx"))
    m = s.meshes[0]
    assert (s.format, s.model_name, m.name, m.indices.tolist()) == ("pmx", "ミク", "face", [[0, 1, 2], [0, 2, 3]])
    assert s.textures[0].endswith("tex/face.png") and s.materials[0].texture == 0
    assert s.bones[0].name == "センター" and s.bones[0].position == pytest.approx((0, 0.8, 0))
    assert m.weights[:, 0].tolist() == [1, 1, 1, 1]


def _fbx_node(name, props, children=()):
    p = b""
    for v in props:
        if isinstance(v, str):
            b = v.encode()
            p += b"S" + struct.pack("<I", len(b)) + b
        elif isinstance(v, int):
            p += b"L" + struct.pack("<q", v)
        elif isinstance(v, tuple):                         # (type, values) an array, compressed
            t, vals = v
            raw = np.asarray(vals, dtype={"d": "<f8", "i": "<i4"}[t]).tobytes()
            z = zlib.compress(raw)
            p += t.encode() + struct.pack("<III", len(vals), 1, len(z)) + z
    kids = b"".join(children)
    nb = name.encode()
    body_len = 13 + len(nb) + len(p) + len(kids) + (13 if children else 0)
    return ("__END__", struct.pack("<III", 0, len(props), len(p)) + bytes([len(nb)]) + nb + p, kids,
            bool(children))


def _fbx_bytes():
    def emit(node, off):
        _, head, kids, has = node
        start = off
        inner_off = start + len(head)
        out_kids = b""
        for k in kids:
            b = emit(k, inner_off + len(out_kids))
            out_kids += b
        tail = bytes(13) if has else b""
        end = start + len(head) + len(out_kids) + len(tail)
        return struct.pack("<I", end) + head[4:] + out_kids + tail

    def n(name, props, children=()):
        _, head, _, _ = _fbx_node(name, props)
        return (name, head, list(children), bool(children))
    geom = n("Geometry", [100, "Quad\x00\x01Geometry", "Mesh"], [
        n("Vertices", [("d", [c for p in QUAD for c in p])]),
        n("PolygonVertexIndex", [("i", [0, 1, 2, -4])]),
        n("LayerElementNormal", [0], [n("MappingInformationType", ["ByVertice"]),
                                      n("ReferenceInformationType", ["Direct"]),
                                      n("Normals", [("d", [0, 0, 1] * 4)])])])
    model = n("Model", [200, "Quad\x00\x01Model", "Mesh"])
    objects = n("Objects", [], [geom, model])
    conns = n("Connections", [], [n("C", ["OO", 100, 200])])
    out = b"Kaydara FBX Binary  \x00\x1a\x00" + struct.pack("<I", 7400)
    for top in (objects, conns):
        out += emit(top, len(out))
    return out + bytes(13)


def test_fbx_binary(tmp_path):
    (tmp_path / "q.fbx").write_bytes(_fbx_bytes())
    s = assets.load(str(tmp_path / "q.fbx"))
    m = s.meshes[0]
    assert (s.format, m.name, m.indices.tolist()) == ("fbx", "Quad", [[0, 1, 2], [0, 2, 3]])
    assert m.normals[0].tolist() == [0, 0, 1]


def test_errors_and_apsi(tmp_path):
    with pytest.raises(Exception, match="not a model format"):
        assets.load(str(tmp_path / "x.blend"))
    (tmp_path / "q.obj").write_text("".join(f"v {x} {y} {z}\n" for x, y, z in QUAD) + "f 1 2 3 4\n")
    prog = tmp_path / "p.apsi"
    prog.write_text(f'use assets\nlet s = assets.load("{(tmp_path / "q.obj").as_posix()}")\n'
                    'print(s.format, len(s.meshes), s.meshes[0].indices.shape, assets.vertices(s.meshes[0]).shape)\n'
                    'print(assets.bounds(s))\n', encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(prog)], capture_output=True, text=True,
                       cwd=ROOT)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0] == "obj 1 (2, 3) (6, 8)"
