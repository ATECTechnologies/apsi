"""gfx.window: a real window under a virtual X server (Xvfb) presented through Vulkan (lavapipe), in both engines,
checked by a screenshot; and Apsi's copies of the Xlib event structs against Xlib.h."""
import os
import re
import shutil
import socket
import subprocess
import sys
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WIN_C = os.path.join(ROOT, "apsi", "aot", "rt", "apsi_vkwin.c")

PROG = '''use gfx

@vertex
fn vs(pos: Vec2, rgb: Vec3):
    return (vec4(pos, 0.0, 1.0), rgb)

@fragment
fn fs(rgb: Vec3) -> Vec4:
    return vec4(rgb, 1.0)

let verts = [[-0.8, -0.8, 1.0, 0.0, 0.0], [0.8, -0.8, 0.0, 1.0, 0.0], [0.0, 0.8, 0.0, 0.0, 1.0]]
let win = gfx.window("Apsi window test", 320, 240, vsync=false)
var frames = 0
while win.open() and frames < FRAMES:
    win.present(vs, fs, verts, {}, clear=[0.0, 0.0, 0.2, 1.0])
    frames += 1
print("frames", frames, "size", win.size(), "escape", win.key("escape"), "mouse", win.mouse())
win.close()
'''


def test_xlib_event_structs_match_xlib_h(tmp_path):
    if not (os.path.exists("/usr/include/X11/Xlib.h") and shutil.which("cc")):
        pytest.skip("needs Xlib.h and cc")
    src = open(WIN_C, encoding="utf-8").read()
    defs = "\n".join(m.group(0) for m in re.finditer(r"typedef (struct|union) \{[^{}]*\} AX\w+;", src))
    checks = [("AXInput", "XKeyEvent", "x"), ("AXInput", "XKeyEvent", "y"), ("AXInput", "XKeyEvent", "state"),
              ("AXInput", "XKeyEvent", "code:keycode"), ("AXInput", "XButtonEvent", "code:button"),
              ("AXInput", "XMotionEvent", "x"), ("AXConfigure", "XConfigureEvent", "width"),
              ("AXConfigure", "XConfigureEvent", "height"), ("AXClient", "XClientMessageEvent", "message_type"),
              ("AXClient", "XClientMessageEvent", "l:data.l")]
    lines = ["#include <stdio.h>", "#include <stddef.h>", "#include <X11/Xlib.h>", defs, "int main(void) {"]
    for ours, theirs, f in checks:
        a, _, b = f.partition(":")
        b = b or a
        lines.append(f'    if (offsetof({ours}, {a}) != offsetof({theirs}, {b})) {{ printf("{ours}.{a}\\n"); return 1; }}')
    lines.append('    if (sizeof(AXEvent) < sizeof(XEvent)) { printf("size\\n"); return 1; }')
    lines.append("    return 0;\n}")
    c = tmp_path / "x.c"
    c.write_text("\n".join(lines))
    r = subprocess.run(["cc", str(c), "-o", str(tmp_path / "x")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([str(tmp_path / "x")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def _free_display():
    for n in range(91, 140):
        if not os.path.exists(f"/tmp/.X11-unix/X{n}") and not os.path.exists(f"/tmp/.X{n}-lock"):
            return n
    return None


@pytest.fixture(scope="module")
def xserver():
    if not (shutil.which("Xvfb") and shutil.which("import")):
        pytest.skip("needs Xvfb and ImageMagick's import")
    sys.path.insert(0, ROOT)
    try:
        from apsi import gfx
        if not gfx.device():
            pytest.skip("no Vulkan device")
    except Exception:                                       # noqa: BLE001
        pytest.skip("no Vulkan device")
    n = _free_display()
    p = subprocess.Popen(["Xvfb", f":{n}", "-screen", "0", "640x480x24"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    for _ in range(50):
        if os.path.exists(f"/tmp/.X11-unix/X{n}"):
            break
        time.sleep(0.1)
    yield f":{n}"
    p.terminate()
    p.wait()


def _shot(display, path):
    subprocess.run(["import", "-display", display, "-window", "root", str(path)], check=True, timeout=60)
    from PIL import Image
    return Image.open(path).convert("RGB")


@pytest.mark.parametrize("engine", ["python", "native"])
def test_window_shows_the_frames(tmp_path, xserver, engine):
    prog = tmp_path / "win.apsi"
    prog.write_text(PROG.replace("FRAMES", "100000"))
    env = dict(os.environ, DISPLAY=xserver)
    if engine == "python":
        cmd = [sys.executable, "-m", "apsi", "run", "--python", str(prog)]
    else:
        out = tmp_path / "out"
        b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", str(prog), "-o", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        assert b.returncode == 0, b.stderr[-2000:]
        cmd = [str(out / "win")]
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        im = None
        for _ in range(60):                                  # until the first frames are on the screen
            time.sleep(0.5)
            im = _shot(xserver, tmp_path / "shot.png")
            if im.getpixel((5, 5)) != (0, 0, 0):
                break
        assert im.getpixel((5, 5)) == (0, 0, 124)            # the clear colour 0.2, converted to sRGB
        r, g, b = im.getpixel((160, 200))                    # near the bottom: the red and green corners (y up)
        assert r > 120 and g > 120 and b < 120
        assert im.getpixel((160, 20)) == (0, 0, 124)         # above the apex
    finally:
        p.kill()
        p.communicate()


@pytest.mark.parametrize("engine", ["python", "native"])
def test_keyboard_and_mouse(tmp_path, xserver, engine):
    """keys and the mouse through the X server (XTest, as a person typing and clicking)"""
    pytest.importorskip("Xlib")
    prog = os.path.join(ROOT, "tests", "gfx", "input.apsi")
    env = dict(os.environ, DISPLAY=xserver)
    if engine == "python":
        cmd = [sys.executable, "-m", "apsi", "run", "--python", prog]
    else:
        out = tmp_path / "out"
        b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", prog, "-o", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        assert b.returncode == 0, b.stderr[-2000:]
        cmd = [str(out / "input")]
    p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run([sys.executable, os.path.join(ROOT, "tests", "gfx", "xinput.py"), xserver], timeout=120, check=True)
    out, err = p.communicate(timeout=120)
    assert p.returncode == 0, err
    assert out.strip() == '["a pressed", "a released", "click at 100,50", "escape"]'


PACED = '''use gfx

@vertex
fn vs(pos: Vec2):
    return vec4(pos, 0.0, 1.0)

@fragment
fn fs() -> Vec4:
    return vec4(1.0, 1.0, 1.0, 1.0)

let win = gfx.window("paced", 160, 120, vsync=false, aa=4, max_fps=50, scale=1.5)
let tri = [[-0.8, -0.8], [0.8, -0.8], [0.0, 0.8]]
var frames = 0
while win.open() and frames < 40:
    win.present(vs, fs, tri, {})
    frames += 1
print(frames, round(win.fps()), win.dt() <= 0.1)
win.close()
'''


@pytest.mark.parametrize("engine", ["python", "native"])
def test_max_fps_paces_frames_with_aa(tmp_path, xserver, engine):
    """max_fps=50: frames on a steady 20 ms clock (fps() 48..52), anti-aliased frames shown"""
    prog = tmp_path / "paced.apsi"
    prog.write_text(PACED)
    env = dict(os.environ, DISPLAY=xserver)
    if engine == "python":
        cmd = [sys.executable, "-m", "apsi", "run", "--python", str(prog)]
    else:
        out = tmp_path / "out"
        b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", str(prog), "-o", str(out)], cwd=ROOT,
                           capture_output=True, text=True, timeout=900)
        assert b.returncode == 0, b.stderr[-2000:]
        cmd = [str(out / "paced")]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    frames, fps, ok = r.stdout.split()
    assert frames == "40" and 48 <= int(fps) <= 52 and ok == "true", r.stdout
