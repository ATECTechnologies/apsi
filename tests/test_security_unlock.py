"""apsi security: lifting restrictions one by one or all at once, for a while or until locked again."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apsi(tmp_path, *args, stdin=None):
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), APSI_HOME=str(tmp_path / ".apsi"),
               PYTHONPATH=ROOT,
               APSI_SCAN="off", NO_COLOR="1")
    return subprocess.run([sys.executable, "-m", "apsi", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, input=stdin, timeout=300)


@pytest.fixture
def secret(tmp_path):
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "id_test").write_text("KEY\n")
    prog = tmp_path / "read_key.apsi"
    prog.write_text(f'print(read_text("{(tmp_path / ".ssh" / "id_test").as_posix()}"))\n')   # (no \\ escapes)
    return prog


def test_status_list_and_unknown(tmp_path):
    r = apsi(tmp_path, "security")
    assert r.returncode == 0 and "every restriction is in place" in r.stdout
    r = apsi(tmp_path, "security", "list")
    for name in ("read", "write", "net", "secrets", "protected", "net-guard", "private-net", "overwrite-guard", "scan"):
        assert name in r.stdout
    assert "risk:" in r.stdout
    r = apsi(tmp_path, "security", "unlock", "nonsense", "--yes")
    assert r.returncode == 2 and "unknown restriction nonsense" in r.stderr
    r = apsi(tmp_path, "security", "unlock", "net")             # no terminal and no --yes: refuses
    assert r.returncode == 2 and "--yes" in r.stderr
    assert not (tmp_path / ".apsi" / "unlock.json").exists()


def test_unlock_lock_cycle(tmp_path, secret):
    denied = apsi(tmp_path, "run", "--allow-read", str(secret))
    assert denied.returncode != 0 and "apsi security unlock secrets --force" in denied.stderr
    r = apsi(tmp_path, "security", "unlock", "secrets", "--yes")      # a [--force] one: refused without it
    assert r.returncode == 2 and "--force" in r.stderr
    r = apsi(tmp_path, "security", "unlock", "secrets", "--yes", "--force")
    assert r.returncode == 0
    ok = apsi(tmp_path, "run", "--allow-read", str(secret))
    assert ok.returncode == 0 and "KEY" in ok.stdout and "restrictions lifted: secrets" in ok.stderr
    st = apsi(tmp_path, "security", "status")
    assert "secrets" in st.stdout and "until locked again" in st.stdout
    sandboxed = apsi(tmp_path, "run", "--sandbox", str(secret))     # a sandbox stays a sandbox
    assert sandboxed.returncode != 0
    r = apsi(tmp_path, "security", "lock", "all")
    assert r.returncode == 0
    again = apsi(tmp_path, "run", "--allow-read", str(secret))
    assert again.returncode != 0
    log = (tmp_path / ".apsi" / "security.log").read_text()
    assert "unlock secrets" in log and "lock read,write" in log
    shown = apsi(tmp_path, "security", "log")
    assert "unlock secrets" in shown.stdout and "run-with-lifted" in shown.stdout


def test_expiry_and_all(tmp_path):
    (tmp_path / ".apsi").mkdir()
    (tmp_path / ".apsi" / "unlock.json").write_text(json.dumps({"unlocked": {"net": 1.0, "env": None}}))
    st = apsi(tmp_path, "security", "status")
    assert "env" in st.stdout and " net " not in st.stdout        # expired ones are dropped
    r = apsi(tmp_path, "security", "unlock", "all", "--for", "1h", "--yes")
    assert r.returncode == 0
    st = apsi(tmp_path, "security", "status")
    assert st.stdout.count("lifted") >= 8 and "s more" in st.stdout
    assert " secrets " not in st.stdout and " protected " not in st.stdout     # [--force] ones stay in place
    r = apsi(tmp_path, "security", "unlock", "all", "--yes", "--force")
    st = apsi(tmp_path, "security", "status")
    assert " secrets " in st.stdout and " sandbox " in st.stdout


def test_settings_stay_closed(tmp_path):
    apsi(tmp_path, "security", "unlock", "all", "--yes")
    target = tmp_path / ".apsi" / "unlock.json"
    prog = tmp_path / "relock.apsi"
    prog.write_text(f'write_text("{target.as_posix()}", "{{}}")\n')
    r = apsi(tmp_path, "run", str(prog))
    assert r.returncode != 0 and "protected" in r.stderr
    assert "unlocked" in target.read_text()
