"""apsi bundle: a native program as a .deb (checked with dpkg-deb where installed), a .tar.gz, a Windows .zip and a
macOS .app, made without packaging tools."""
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _bundle(tmp_path, *a):
    r = subprocess.run([sys.executable, "-m", "apsi", "bundle", "hello.apsi", *a, "-o", str(tmp_path / "dist")],
                       cwd=str(tmp_path), capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout.split()[0]


@pytest.fixture
def app(tmp_path):
    (tmp_path / "hello.apsi").write_text('print("hello from a package")\n')
    (tmp_path / "notes.txt").write_text("notes\n")
    return tmp_path


def test_deb(app):
    deb = _bundle(app, "--format", "deb", "--add", "notes.txt", "--version", "2.1.0")
    assert deb.endswith("hello_2.1.0_amd64.deb")
    if shutil.which("dpkg-deb"):
        info = subprocess.run(["dpkg-deb", "-I", deb], capture_output=True, text=True).stdout
        assert "Package: hello" in info and "Version: 2.1.0" in info
        subprocess.run(["dpkg-deb", "-x", deb, str(app / "x")], check=True)
        out = subprocess.run([str(app / "x/usr/lib/hello/hello")], capture_output=True, text=True).stdout
        assert out == "hello from a package\n"
        assert (app / "x/usr/lib/hello/notes.txt").read_text() == "notes\n"
    with open(deb, "rb") as fh:
        assert fh.read(8) == b"!<arch>\n"


def test_tar_zip_app(app):
    t = _bundle(app, "--format", "tar")
    with tarfile.open(t) as tf:
        names = tf.getnames()
        assert "hello-1.0.0/hello" in names and "hello-1.0.0/README.txt" in names
        assert tf.getmember("hello-1.0.0/hello").mode & 0o111
    z = _bundle(app, "--format", "zip", "--target", "x86_64-pc-windows-gnu")
    with zipfile.ZipFile(z) as zf:
        assert zf.namelist() == ["hello-1.0.0/hello.exe"] and zf.read("hello-1.0.0/hello.exe")[:2] == b"MZ"
    m = _bundle(app, "--format", "app", "--target", "x86_64-apple-darwin")
    with zipfile.ZipFile(m) as zf:
        assert "Hello.app/Contents/Info.plist" in zf.namelist()
        assert zf.read("Hello.app/Contents/MacOS/hello")[:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")


def test_sh(app):
    s = _bundle(app, "--format", "sh", "--add", "notes.txt")
    assert s.endswith("hello-1.0.0.sh")
    env = dict(os.environ, XDG_CACHE_HOME=str(app / "cache"))
    r = subprocess.run(["sh", s], capture_output=True, text=True, env=env)
    assert r.stdout == "hello from a package\n", r.stderr
    r = subprocess.run(["sh", s, "--install", str(app / "inst")], capture_output=True, text=True)
    assert (app / "inst/hello-1.0.0/notes.txt").read_text() == "notes\n"
    assert subprocess.run([str(app / "inst/hello-1.0.0/hello")], capture_output=True, text=True).stdout == "hello from a package\n"


def test_setup_and_dmg(app):
    s = _bundle(app, "--format", "setup", "--add", "notes.txt")
    assert s.endswith("hello-1.0.0-setup")
    r = subprocess.run([s, "--dir", str(app / "inst"), "--silent"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (app / "inst/notes.txt").read_text() == "notes\n"
    assert subprocess.run([str(app / "inst/hello")], capture_output=True, text=True).stdout == "hello from a package\n"
    assert os.access(str(app / "inst/uninstall.sh"), os.X_OK)
    d = _bundle(app, "--format", "dmg", "--target", "x86_64-apple-darwin")
    sys.path.insert(0, ROOT)
    from apsi.isowriter import read_iso
    files = read_iso(d)
    assert "Hello.app/Contents/Info.plist" in files
    assert files["Hello.app/Contents/MacOS/hello"][:4] in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
