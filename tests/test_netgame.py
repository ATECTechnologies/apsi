"""use netgame: UDP game networking (apsi_netgame.c) in both engines: the handshake, reliable ordered messages of
any size under packet loss, unreliable messages, delta compression, keys, and the security policy."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "tests", "netgame")
WANT = ["server saw connect in order true big true", "players [0] client connected true", "stats true true",
        "delta bytes 13 back true"]


def run_py(prog, *flags, env=None):
    return subprocess.run([sys.executable, "-m", "apsi", "run", "--python", *flags, os.path.join(HERE, prog)],
                          cwd=ROOT, capture_output=True, text=True, timeout=600, env=env)


def test_chat_python_host():
    r = run_py("chat.apsi", "--allow-net")
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == WANT


@pytest.mark.parametrize("drop", ["0.3", "0.5"])
def test_reliable_messages_survive_packet_loss(drop):
    r = run_py("chat.apsi", "--allow-net", env=dict(os.environ, APSI_NETGAME_DROP=drop))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines()[0] == WANT[0]


def test_wrong_key_never_connects():
    r = run_py("wrongkey.apsi", "--allow-net")
    assert r.returncode == 0, r.stderr
    assert "connected false" in r.stdout and "server connect" not in r.stdout


def test_needs_net_permission():
    r = run_py("chat.apsi", "--sandbox")
    assert r.returncode != 0 and "needs permission 'net'" in r.stderr


def test_compiled_program_speaks_the_same(tmp_path):
    out = tmp_path / "out"
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", os.path.join(HERE, "chat.apsi"), "-o",
                        str(out)], cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert b.returncode == 0, b.stderr[-2000:]
    r = subprocess.run([str(out / "chat"), "--allow-net"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == WANT
