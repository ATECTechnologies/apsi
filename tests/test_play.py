"""apsi play: the game starts again when its code changes, a change that does not pass the checker leaves it
running, and the window mode reaches the game (APSI_WINDOW, read by every gfx window)."""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

GAME = """use sys
use env
print("version {v}", env.get("APSI_WINDOW", "none"), flush=true)
while true:
    sys.sleep(0.05)
"""


def test_hot_reload_and_window_mode(tmp_path):
    g = tmp_path / "game.apsi"
    g.write_text(GAME.format(v=1))
    env = dict(os.environ, PYTHONPATH=ROOT)
    p = subprocess.Popen([sys.executable, "-m", "apsi", "play", str(g), "--borderless", "--flag=--python",
                          "--flag=--allow-env", "--interval", "0.1", "--max-restarts", "1"], cwd=tmp_path, env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        lines = []
        t0 = time.time()
        while time.time() - t0 < 60:
            ln = p.stdout.readline()
            lines.append(ln)
            if "version 1" in ln:
                break
        assert "version 1 borderless\n" in lines, "".join(lines)
        time.sleep(0.3)
        g.write_text("print(\"broken\" +\n")                     # does not pass the checker: the game keeps running
        t0 = time.time()
        while time.time() - t0 < 60:
            ln = p.stdout.readline()
            lines.append(ln)
            if "not reloaded" in ln:
                break
        assert any("not reloaded" in x for x in lines), "".join(lines)
        assert p.poll() is None
        time.sleep(0.3)
        g.write_text(GAME.format(v=2))
        t0 = time.time()
        while time.time() - t0 < 60:
            ln = p.stdout.readline()
            lines.append(ln)
            if "version 2" in ln:
                break
        assert "version 2 borderless\n" in lines, "".join(lines)
    finally:
        p.terminate()                                          # (apsi play stops the game it started)
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def test_play_needs_a_file(tmp_path):
    r = subprocess.run([sys.executable, "-m", "apsi", "play", str(tmp_path / "nope.apsi")], cwd=tmp_path,
                       capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=ROOT), timeout=60)
    assert r.returncode == 2 and "give the game's file" in r.stderr
