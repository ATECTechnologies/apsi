"""use canvas (apsi/aot/lib/canvas.apsi): 2D drawing with no shader of one's own; its compiled stages in step with
tools/canvas_stages.apsi; the same picture in apsi run and a native build."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROG = os.path.join(ROOT, "tests", "gfx", "canvas2d.apsi")
WANT = """shape (48, 64, 4)
rect 1.0 0.0 0.0 top-left origin 0.0
circle 1.0 0.0 0.0
smooth edge true
line 1.0 1.0 0.0 round end true
outline 1.0 0.0 1.0
polygon 1.0 0.0 1.0 3
turned 1.0 0.0 scaled edge 1.0
scaled 1.0 1.0 0.0
images 0.2 0.4 0.6 0.8 passes 2
top-left of the image 1.0 0.0
part of an image 0.903 0.0
text true 0.0 12.0
"""


def _vulkan():
    try:
        sys.path.insert(0, ROOT)
        from apsi import gfx
        return bool(gfx.device())
    except Exception:                                       # noqa: BLE001
        return False


def test_compiled_stages_are_up_to_date():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_canvas.py"), "--check"], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr


def test_triangulate_any_simple_polygon():
    sys.path.insert(0, ROOT)
    src = "use canvas\nprint(len(canvas.triangulate([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]])), " \
          "len(canvas.triangulate([[0, 0], [0, 4], [4, 4], [4, 0]])), len(canvas.triangulate([[0, 0], [1, 1]])))\n"
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", "-"], input=src, cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert r.stdout.split() == ["3", "2", "0"], r.stderr


@pytest.mark.skipif(not _vulkan(), reason="no Vulkan device (install Mesa's lavapipe)")
def test_shapes_images_text_transforms(tmp_path):
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "--python", PROG], cwd=ROOT, capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert r.stdout == WANT
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", PROG, "-o", str(tmp_path / "out")], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    assert b.returncode == 0, b.stderr[-2000:]
    got = subprocess.run([str(tmp_path / "out" / "canvas2d")], capture_output=True, text=True, timeout=300)
    assert got.stdout == WANT, got.stderr
