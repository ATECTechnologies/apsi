"""Every recipe of docs/COOKBOOK.md runs and prints what the page says (examples/cookbook)."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BOOK = os.path.join(ROOT, "examples", "cookbook")
EXPECT = {
    "01_basics.apsi": "could not parse:",
    "02_files_json.apsi": "probe 6.75",
    "03_units.apsi": "20.0 m/s",
    "04_tensors_grad.apsi": "[-14., -20.]",
    "05_train.apsi": "[0.0, 1.0, 1.0, 0.0]",
    "06_llm.apsi": "The planet orbits the star",
    "07_physics.apsi": "lands after",
    "09_sqlite.apsi": "lamp 30.0",
    "10_table.apsi": "Bangkok",
    "11_track.apsi": "pixels per frame",
    "12_native_c.apsi": "32.0",
    "13_async.apsi": '["a done", "b done"]',
    "14_tests.apsi": "2",
    "15_pinn.apsi": "against",
}


@pytest.mark.parametrize("name", sorted(EXPECT))
def test_recipe(name, tmp_path):
    for f in os.listdir(BOOK):
        shutil.copy(os.path.join(BOOK, f), tmp_path / f)
    flags = ["--allow-all"] + (["--allow-python=all"] if name == "13_async.apsi" else [])
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "apsi", "run", name] + flags, cwd=tmp_path, capture_output=True,
                       text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stderr[-2000:]
    assert EXPECT[name] in r.stdout, r.stdout[-2000:]


def test_server_recipe_checks():
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "apsi", "check", os.path.join(BOOK, "08_server.apsi")],
                       capture_output=True, text=True, timeout=120, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
