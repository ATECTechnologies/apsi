"""Drawing with @vertex / @fragment stages through Vulkan (apsi/gfx.py, apsi_vkgfx.c): run when a Vulkan device is
present (Mesa's lavapipe draws on the processor)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests", "gfx")


def run(src_or_file, tmp_path=None):
    path = src_or_file
    if tmp_path is not None:
        path = tmp_path / "p.apsi"
        path.write_text(src_or_file)
    return subprocess.run([sys.executable, "-m", "apsi", "run", "--python", str(path)], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def _vulkan():
    try:
        sys.path.insert(0, ROOT)
        from apsi import gfx
        return bool(gfx.device())
    except Exception:                                       # noqa: BLE001 - no compiler / loader / device
        return False


pytestmark = pytest.mark.skipif(not _vulkan(), reason="no Vulkan device (install Mesa's lavapipe)")


def test_triangle_colors_and_orientation():
    r = run(os.path.join(HERE, "triangle.apsi"))
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == "(48, 64, 4)"
    assert lines[1].replace(" ", "") == "[0.1,0.2,0.3,1.]"           # clear color outside
    near_bottom = [float(x) for x in lines[2].strip("[]").split(",")]
    assert near_bottom[0] > 0.7 and near_bottom[1] > 0.7 and near_bottom[2] < 0.3   # red + green corners, y up
    assert lines[3].replace(" ", "") == "[0.1,0.2,0.3,1.]"           # above the apex
    assert lines[4] == "true"


def test_shadow_map_pass_then_lit_pass():
    r = run(os.path.join(HERE, "shadow.apsi"))
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "depth center 0.3939" in out and "corner 1.0" in out
    assert "shadow on the ground true" in out and "occluder lit true" in out and "ground lit true" in out


def test_errors_explain(tmp_path):
    src = '''use gfx
@vertex
fn vs(pos: Vec2):
    return (vec4(pos, 0.0, 1.0))
@fragment
fn fs(t: Uniform[T]) -> Vec4:
    return vec4(t.c, 1.0)
struct T:
    c: Vec3
'''
    r = run(src + 'gfx.draw(vs, fs, [[0.0, 0.0, 1.0]], {"t": {"c": [1.0, 1.0, 1.0]}}, 8, 8)\n', tmp_path)
    assert "vs takes 2 floats per vertex (pos: Vec2), the vertices have shape (1, 3)" in r.stderr
    r = run(src + 'gfx.draw(vs, fs, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], {}, 8, 8)\n', tmp_path)
    assert "no value for t" in r.stderr
    r = run(src + 'gfx.draw(vs, fs, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], {"t": {"c": [1.0, 1.0]}}, 8, 8)\n',
            tmp_path)
    assert "field c is Vec3: give 3 numbers, not 2" in r.stderr
    r = run(src + 'gfx.draw(vs, fs, [[0.0, 0.0], [1.0, 0.0]], {"t": {"c": [1.0, 1.0, 1.0]}}, 8, 8)\n', tmp_path)
    assert "multiple of 3 vertices" in r.stderr


def test_stage_interfaces_must_match(tmp_path):
    src = '''use gfx
@vertex
fn vs(pos: Vec2):
    return (vec4(pos, 0.0, 1.0), pos)
@fragment
fn fs(c: Vec3) -> Vec4:
    return vec4(c, 1.0)
gfx.draw(vs, fs, [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], {}, 8, 8)
'''
    r = run(src, tmp_path)
    assert "value 1 from vs is Vec2 but fs takes c: Vec3" in r.stderr


def test_textures_keep_their_orientation_from_the_processor_and_the_card():
    r = run(os.path.join(HERE, "texture.apsi"))
    assert r.returncode == 0, r.stderr
    want = "[1., 0., 0., 1.] [0., 1., 0., 1.] [0., 0., 1., 1.] [1., 1., 1., 1.]"
    assert r.stdout.splitlines() == [want, want]


def test_kept_shadow_map_matches_the_read_back_one():
    r = run(os.path.join(HERE, "shadow.apsi"))
    assert "kept shadow map gives the same picture true" in r.stdout and "kept picture 128 128" in r.stdout


def test_reverse_z_keeps_far_surfaces_apart():
    r = run(os.path.join(HERE, "zfight.apsi"))
    assert r.returncode == 0, r.stderr
    assert "reverse-z: wrong pixels 0" in r.stdout, r.stdout             # (how wrong standard depth is varies by card)


def test_3d_math():
    r = run(os.path.join(HERE, "m3d.apsi"))
    assert r.returncode == 0, r.stderr
    out = r.stdout.replace("-0.,", "0.,").replace("[-0.", "[0.").replace(" -0.]", " 0.]").splitlines()   # (-0 = 0)
    assert out[0] == "[0., 1., 0.]" and out[1] == "[0., 0., 1.]" and out[4] == "[5., 4., -3., 1.]"
    assert out[5] == "1.0 1e-06"


def test_2d_light_with_soft_shadows_from_a_distance_field():
    r = run(os.path.join(HERE, "light2d.apsi"))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["sdf -3.5 9.5 29.5", "lit in front true", "dark behind the wall true",
                                     "open side lit true", "soft penumbra true"]


def test_fog_tone_mapping_post_effects_and_particles():
    """height fog against a numeric integral, filmic tone mapping, motion blur, god rays, TAA, bloom, particles"""
    r = run(os.path.join(HERE, "effects.apsi"))
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert len(lines) == 11 and not any("false" in ln for ln in lines), r.stdout
    assert "height 4.95 100" in lines and "expired 0" in lines and "quads (3000, 10)" in lines


@pytest.mark.parametrize("prog", ["triangle", "shadow", "texture", "zfight", "m3d", "light2d", "aa", "fxaa", "mesh",
                                  "effects"])
def test_compiled_programs_draw_the_same(tmp_path, prog):
    """apsi build --native: the C runtime reads each binding from Apsi's SPIR-V; same output as apsi run"""
    want = run(os.path.join(HERE, f"{prog}.apsi"))
    out = tmp_path / "out"
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", os.path.join(HERE, f"{prog}.apsi"),
                        "-o", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert b.returncode == 0, b.stderr[-2000:]
    got = subprocess.run([str(out / prog)], capture_output=True, text=True, timeout=300)
    assert got.returncode == 0, got.stderr
    assert got.stdout == want.stdout


AA = """use gfx
@vertex
fn vs(pos: Vec2):
    return vec4(pos, 0.5, 1.0)
@fragment
fn fs() -> Vec4:
    return vec4(1.0, 1.0, 1.0, 1.0)
let tri = [[-0.9, -0.7], [0.8, -0.9], [0.1, 0.85]]
for aa in [1, 4]:
    let img = gfx.draw(vs, fs, tri, {}, 64, 64, clear=[0.0, 0.0, 0.0, 1.0], aa=aa)
    var part = 0
    var levels = {}
    for y in range(64):
        for x in range(64):
            let r = img[y, x, 0]
            if r > 0.01 and r < 0.99:
                part += 1
                levels[round(r * 4)] = 1
    print(aa, part > 0, sorted(levels.keys()))
"""


def test_anti_aliasing_smooths_edges(tmp_path):
    r = run(AA, tmp_path)
    assert r.returncode == 0, r.stderr
    off, on = r.stdout.splitlines()
    assert off == "1 false []"                                     # every pixel in or out
    assert on.startswith("4 true") and set(eval(on.split(" ", 2)[2])) <= {1, 2, 3}   # 1/4, 2/4, 3/4 covered


def test_repeating_mipmapped_texture_and_png_save(tmp_path):
    # a 2 x 2 texture tiled 4 times across a full-screen quad: wraps round (repeat), its mip chain averages to grey;
    # gfx.save writes a PNG that gfx.image reads back the same
    png = str(tmp_path / "out.png").replace("\\", "/")     # (inside an Apsi string: no backslashes)
    src = f'''use gfx
@vertex
fn vs(pos: Vec2, uv: Vec2):
    return (vec4(pos, 0.0, 1.0), uv)
@fragment
fn fs(uv: Vec2, tex: Texture) -> Vec4:
    return vec4(sample_lod(tex, uv * 4.0, 0.0).xyz, 1.0)
@fragment
fn fs_far(uv: Vec2, tex: Texture) -> Vec4:
    return vec4(sample_lod(tex, uv, 5.0).xyz, 1.0)
let img = tensor([[[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]])
let t = gfx.surface(img)
let quad = tensor([[-1.0, -1.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0],
                   [-1.0, -1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0], [-1.0, 1.0, 0.0, 1.0]])
let a = gfx.draw(vs, fs, quad, {{"tex": t}}, 64, 64)
var flips = 0
for x in range(63):
    if (float(a[32, x, 0]) - 0.5) * (float(a[32, x + 1, 0]) - 0.5) < 0.0:
        flips = flips + 1
print("flips", flips)
let b = gfx.draw(vs, fs_far, quad, {{"tex": t}}, 16, 16)
print("grey", abs(float(b[8, 8, 0]) - 0.5) < 0.02)
gfx.save(a, "{png}")
let back = gfx.image("{png}")
print("same", float(max(abs(back - a))) < 0.003)
'''
    r = run(src, tmp_path)
    assert r.returncode == 0, r.stderr
    flips = int(r.stdout.split("flips")[1].split()[0])
    assert flips >= 7, r.stdout                     # (4 repeats of 2 texels: the value crosses 0.5 at least 7 times)
    assert "grey true" in r.stdout and "same true" in r.stdout, r.stdout


def test_geometry_shapes_and_materials_example(tmp_path):
    png = str(tmp_path / "shot.png")
    r = subprocess.run([sys.executable, "-m", "apsi", "run", os.path.join(ROOT, "examples", "gfx_materials.apsi"), png],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr
    assert "saved" in r.stdout and os.path.getsize(png) > 100000
