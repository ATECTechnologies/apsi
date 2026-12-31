"""geometry.gltf: glTF 2.0 models (.gltf + .bin, data: URIs, .glb) - interleaved and strided buffers, integer
indices, sparse accessors, the node tree, materials, step / linear / slerp / cubic-spline animation and skinning,
checked against numbers worked out here; the same in apsi run and a native build."""
import base64
import json
import math
import os
import struct
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _model():
    """one triangle (interleaved position + normal, uint16 indices) on a child node of a turned parent; a skinned
    quad on two joints; a sparse accessor; four animation channels"""
    b = bytearray()

    def put(data):
        while len(b) % 4:
            b.append(0)
        at = len(b)
        b.extend(data)
        return at

    views, accs = [], []

    def view(data, stride=None, target=None):
        v = {"buffer": 0, "byteOffset": put(data), "byteLength": len(data)}
        if stride:
            v["byteStride"] = stride
        views.append(v)
        return len(views) - 1

    def acc(view_i, ct, count, typ, offset=0, **kw):
        a = {"bufferView": view_i, "componentType": ct, "count": count, "type": typ, "byteOffset": offset}
        a.update(kw)
        accs.append(a)
        return len(accs) - 1

    tri = [((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (0, 0, 1)), ((0, 1, 0), (0, 0, 1))]
    inter = view(b"".join(struct.pack("<6f", *p, *n) for p, n in tri), stride=24)
    a_pos = acc(inter, 5126, 3, "VEC3", 0, min=[0, 0, 0], max=[1, 1, 0])
    a_nrm = acc(inter, 5126, 3, "VEC3", 12)
    a_idx = acc(view(struct.pack("<3H", 0, 1, 2)), 5123, 3, "SCALAR")
    # the skinned quad: x in -1..1, y 0..2; the top two vertices follow joint 1, the middle mix, the bottom joint 0
    qpos = [(-1, 0, 0), (1, 0, 0), (1, 2, 0), (-1, 2, 0)]
    a_qpos = acc(view(struct.pack("<12f", *[c for p in qpos for c in p])), 5126, 4, "VEC3")
    a_qj = acc(view(struct.pack("<16B", 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)), 5121, 4, "VEC4")
    a_qw = acc(view(struct.pack("<16f", 1, 0, 0, 0, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)), 5126, 4, "VEC4")
    a_qi = acc(view(struct.pack("<6B", 0, 1, 2, 0, 2, 3)), 5121, 6, "SCALAR")
    inv = struct.pack("<16f", *[1 if i % 5 == 0 else 0 for i in range(16)]) * 2
    a_inv = acc(view(inv), 5126, 2, "MAT4")
    # a sparse accessor: three zeros with value 7 at index 1
    a_sp = len(accs)
    accs.append({"componentType": 5126, "count": 3, "type": "SCALAR",
                 "sparse": {"count": 1, "indices": {"bufferView": view(struct.pack("<H", 1)), "componentType": 5123},
                            "values": {"bufferView": view(struct.pack("<f", 7.0))}}})
    # animation: node 1 moves x 0 -> 2 (linear), node 2 turns 0 -> 90 degrees about z (slerp), node 1's scale steps,
    # joint 3 goes up 0 -> 2 (cubic spline, flat tangents)
    a_t = acc(view(struct.pack("<2f", 0, 1)), 5126, 2, "SCALAR")
    a_tr = acc(view(struct.pack("<6f", 0, 0, 0, 2, 0, 0)), 5126, 2, "VEC3")
    s = math.sqrt(0.5)
    a_rot = acc(view(struct.pack("<8f", 0, 0, 0, 1, 0, 0, s, s)), 5126, 2, "VEC4")
    a_sc = acc(view(struct.pack("<6f", 1, 1, 1, 3, 3, 3)), 5126, 2, "VEC3")
    a_cu = acc(view(struct.pack("<18f", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0)), 5126, 6, "VEC3")
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 4]}],
        "nodes": [
            {"name": "parent", "rotation": [0, s, 0, s], "children": [1]},            # 90 degrees about y
            {"name": "tri", "translation": [1, 2, 3], "scale": [2, 2, 2], "mesh": 0, "children": [2]},
            {"name": "spin"},
            {"name": "joint1", "translation": [0, 0, 0]},
            {"name": "rig", "children": [5, 6]},
            {"name": "joint0"},
            {"name": "quad", "mesh": 1, "skin": 0, "children": [3]},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": a_pos, "NORMAL": a_nrm}, "indices": a_idx, "material": 0}]},
                   {"primitives": [{"attributes": {"POSITION": a_qpos, "JOINTS_0": a_qj, "WEIGHTS_0": a_qw},
                                    "indices": a_qi}]}],
        "materials": [{"name": "red", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1], "metallicFactor": 0.25,
                                                               "roughnessFactor": 0.5}}],
        "skins": [{"joints": [5, 3], "inverseBindMatrices": a_inv}],
        "animations": [{"name": "move", "samplers": [
            {"input": a_t, "output": a_tr}, {"input": a_t, "output": a_rot},
            {"input": a_t, "output": a_sc, "interpolation": "STEP"},
            {"input": a_t, "output": a_cu, "interpolation": "CUBICSPLINE"}],
            "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}},
                         {"sampler": 1, "target": {"node": 2, "path": "rotation"}},
                         {"sampler": 2, "target": {"node": 1, "path": "scale"}},
                         {"sampler": 3, "target": {"node": 3, "path": "translation"}}]}],
        "accessors": accs, "bufferViews": views,
    }
    while len(b) % 4:
        b.append(0)
    return doc, bytes(b), a_sp


PROG = """use geometry
let m = geometry.gltf(args()[0])
print("animations", m.animations, round(m.duration("move"), 3), m.materials[0]["name"], m.materials[0]["color"], m.materials[0]["metallic"])
print("sparse", m.accessor(SPARSE))
let v = m.vertices()
print("rows", v.shape)
fn r3(x) = [round(float(x[0]), 4), round(float(x[1]), 4), round(float(x[2]), 4)]
print("static", r3(v[0]), r3(v[1]), r3(v[2]), "normal", r3([v[0, 3], v[0, 4], v[0, 5]]))
let p = m.pose("move", 0.5)
print("pose", r3(p[1][0]), [round(float(x), 4) for x in p[2][1]], r3(p[1][2]), r3(p[3][0]))
let w = m.vertices("move", 0.5)
print("moved", r3(w[0]), r3(w[1]))
print("skinned", r3(w[3]), r3(w[4]), r3(w[5]), r3(w[8]))
let e = m.vertices("move", 1.0, loop=false)
print("end", r3(e[1]), r3(e[5]))
print("loop", r3(m.vertices("move", 1.5)[1]))
"""


def _write(tmp_path, kind):
    doc, blob, sp = _model()
    doc = json.loads(json.dumps(doc))
    if kind == "files":
        doc["buffers"] = [{"uri": "model.bin", "byteLength": len(blob)}]
        (tmp_path / "model.bin").write_bytes(blob)
        path = tmp_path / "model.gltf"
        path.write_text(json.dumps(doc))
    elif kind == "data":
        doc["buffers"] = [{"uri": "data:application/octet-stream;base64," + base64.b64encode(blob).decode(),
                           "byteLength": len(blob)}]
        path = tmp_path / "model.gltf"
        path.write_text(json.dumps(doc))
    else:
        doc["buffers"] = [{"byteLength": len(blob)}]
        js = json.dumps(doc).encode()
        js += b" " * (-len(js) % 4)
        body = struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob
        path = tmp_path / "model.glb"
        path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    prog = tmp_path / "show.apsi"
    prog.write_text(PROG.replace("SPARSE", str(sp)))
    return path, prog


def _expected():
    # the triangle: parent turns 90 degrees about y (x -> -z, z -> x), the child at (1, 2, 3) scaled 2
    def place(p, t=(1, 2, 3), s=2.0):
        x, y, z = t[0] + s * p[0], t[1] + s * p[1], t[2] + s * p[2]
        return [round(z, 4), round(y, 4), round(-x, 4)]
    st = [place((0, 0, 0)), place((1, 0, 0)), place((0, 1, 0))]
    # at t = 0.5: the child moved to x = 2 (1 + 0 -> 2 linear: 1.0 offset ... the animation replaces translation)
    mv = [place((0, 0, 0), (1.0, 0.0, 0.0), 1.0), place((1, 0, 0), (1.0, 0.0, 0.0), 1.0)]
    return st, mv


def _run(prog, model, native=None):
    if native:
        return subprocess.run([native, str(model)], capture_output=True, text=True, timeout=300)
    return subprocess.run([sys.executable, "-m", "apsi", "run", "--python", "--allow-read", str(prog), str(model)],
                          cwd=ROOT, capture_output=True, text=True, timeout=300, env=dict(os.environ, PYTHONPATH=ROOT))


def _check(out):
    lines = out.splitlines()
    st, mv = _expected()
    assert lines[0] == 'animations ["move"] 1.0 red [1.0, 0.0, 0.0, 1.0] 0.25', out
    assert lines[1] == "sparse [0.0, 7.0, 0.0]", out
    assert lines[2] == "rows (9, 12)", out
    got = lines[3].replace("-0.0", "0.0")
    assert got == f"static {st[0]} {st[1]} {st[2]} normal [1.0, 0.0, 0.0]".replace("-0.0", "0.0"), out
    # pose at 0.5: translation (1, 0, 0), rotation 45 degrees about z, scale still 1 (step), joint1 y = 1 (cubic)
    c = round(math.sin(math.pi / 8), 4), round(math.cos(math.pi / 8), 4)
    assert lines[4] == f"pose [1.0, 0.0, 0.0] [0.0, 0.0, {c[0]}, {c[1]}] [1.0, 1.0, 1.0] [0.0, 1.0, 0.0]", out
    assert lines[5].replace("-0.0", "0.0") == f"moved {mv[0]} {mv[1]}".replace("-0.0", "0.0"), out
    # the quad's triangles: (0, 1, 2), (0, 2, 3); vertex 1 is half on joint 1 (up 1 at t=0.5): y 0.5
    assert lines[6] == "skinned [-1.0, 0.0, 0.0] [1.0, 0.5, 0.0] [1.0, 3.0, 0.0] [-1.0, 3.0, 0.0]", out
    # t = 1 (not looped): translation (2, 0, 0) and scale 3 for the child: (1, 0, 0) -> (2 + 3, 0, 0) turned
    # (the quad's vertex 2, on joint 1, went up 2)
    assert lines[7].replace("-0.0", "0.0") == "end [0.0, 0.0, -5.0] [1.0, 4.0, 0.0]", out
    assert lines[8].replace("-0.0", "0.0") == f"loop {mv[1]}".replace("-0.0", "0.0"), out      # 1.5 s = 0.5 s again


@pytest.mark.parametrize("kind", ["files", "data", "glb"])
def test_gltf_read_posed_and_skinned(tmp_path, kind):
    model, prog = _write(tmp_path, kind)
    r = _run(prog, model)
    assert r.returncode == 0, r.stderr
    _check(r.stdout)


def test_gltf_native_build_reads_the_same(tmp_path):
    model, prog = _write(tmp_path, "glb")
    want = _run(prog, model)
    assert want.returncode == 0, want.stderr
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", str(prog), "-o",
                        str(tmp_path / "out")], cwd=ROOT, capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=ROOT))
    assert b.returncode == 0, b.stderr[-2000:]
    got = _run(prog, model, str(tmp_path / "out" / "show"))
    assert got.returncode == 0, got.stderr
    assert got.stdout == want.stdout


def test_not_gltf_2_is_refused(tmp_path):
    (tmp_path / "old.gltf").write_text(json.dumps({"asset": {"version": "1.0"}}))
    (tmp_path / "p.apsi").write_text('use geometry\ngeometry.gltf(args()[0])\n')
    r = _run(tmp_path / "p.apsi", tmp_path / "old.gltf")
    assert r.returncode != 0 and "version 2 is read" in r.stderr


def test_obj_parts_by_material(tmp_path):
    (tmp_path / "m.mtl").write_text("newmtl red\nKd 1 0 0\nNs 32\nd 0.5\nmap_Kd bricks.png\nnewmtl blue\nKd 0 0 1\n")
    (tmp_path / "m.obj").write_text("mtllib m.mtl\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl red\nf 1 2 3\n"
                                    "usemtl blue\nf 1 3 4\nf 1 2 4\nusemtl red\nf 2 3 4\n")
    (tmp_path / "p.apsi").write_text("""use geometry
let m = geometry.obj(args()[0], by_material=true)
print(sorted(m["parts"].keys()), m["parts"]["red"].shape, m["parts"]["blue"].shape)
let red = m["materials"]["red"]
print(red["color"], red["shininess"], red["opacity"], red["texture"].endswith("bricks.png"), m["materials"]["blue"]["texture"])
print(geometry.obj(args()[0]).shape)
""")
    r = _run(tmp_path / "p.apsi", tmp_path / "m.obj")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ['["blue", "red"] (6, 12) (6, 12)', "[1.0, 0.0, 0.0] 32.0 0.5 true none", "(12, 12)"]
