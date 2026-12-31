"""apsi build with no file (the project's programs) or a folder (its programs: the files nothing else uses): every
executable into one new folder, nothing among the sources."""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _proj(d):
    (d / "tools").mkdir(parents=True)
    (d / "apsi.toml").write_text('[project]\nname = "game"\nversion = "0.1.0"\nmain = "main.apsi"\n\n'
                                 '[build]\nprograms = ["tools/editor.apsi"]\n')
    (d / "main.apsi").write_text("use helpers\nprint(twice(21))\n")
    (d / "helpers.apsi").write_text("fn twice(x) = 2 * x\n")
    (d / "tools" / "editor.apsi").write_text('print("editor")\n')


def _build(cwd, *a):
    return subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "-q", *a], cwd=cwd, capture_output=True,
                          text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))


def _exe(p):
    return str(p) + (".exe" if os.name == "nt" else "")


def test_project_and_folder_builds(tmp_path):
    g = tmp_path / "game"
    _proj(g)
    before = sorted(os.listdir(g))
    r = _build(g)
    assert r.returncode == 0, r.stderr
    out = g / "dist" / "game"
    assert subprocess.run([_exe(out / "main")], capture_output=True, text=True).stdout == "42\n"
    assert subprocess.run([_exe(out / "editor")], capture_output=True, text=True).stdout == "editor\n"
    assert sorted(os.listdir(g)) == sorted(before + ["dist"])            # nothing else among the sources
    r = _build(tmp_path, "game")
    assert r.returncode == 0, r.stderr
    names = sorted(os.listdir(tmp_path / "game-build"))
    assert [n for n in names if n.startswith(("main", "editor"))] == sorted([os.path.basename(_exe("editor")),
                                                                            os.path.basename(_exe("main"))])
    assert not any(n.startswith("helpers") for n in names)              # (a module the program uses)
