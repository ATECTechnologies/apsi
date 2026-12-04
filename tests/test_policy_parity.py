"""Apsi's own runtime enforces the policy `apsi run` enforces on the Python host: files are read from the program's
folder; read / write scopes (profiles, --allow-read / --allow-write); protected locations are never written and
credential folders are not read through a blanket grant; --allow-env names; --allow-net hosts and the addresses a
wildcard grant must not reach; Python modules (none for those that only compute, --allow-python=all for os, sys …);
the ransomware / wiper monitor. Each case runs on both engines; the output must match."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CASES = os.path.join(HERE, "policy_parity")

pytestmark = pytest.mark.skipif(not (shutil.which("clang") or shutil.which("gcc")), reason="no C compiler")

RUNS = [
    ("files_and_env.apsi", ["--allow-env=HOME"]),
    ("files_and_env.apsi", ["--allow-env"]),
    ("files_and_env.apsi", ["--profile", "strict", "--trust"]),
    ("strict_folders.apsi", ["--profile", "strict"]),
    ("strict_folders.apsi", []),
    ("net_rules.apsi", ["--allow-net"]),
    ("net_rules.apsi", ["--allow-net=example.com"]),
    ("net_rules.apsi", []),
    ("python_modules.apsi", []),
    ("python_modules.apsi", ["--allow-python"]),
    ("python_modules.apsi", ["--allow-python=all"]),
    ("python_import.apsi", []),
    ("python_import.apsi", ["--allow-python=all"]),
    ("python_pure.apsi", []),
]


def _run(mode, name, flags, cwd, tmp, extra=None):
    env = dict(os.environ, PYTHONPATH=ROOT, APSI_RUN=mode, APSI_CACHE=str(tmp / "cache"), NO_COLOR="1",
               **(extra or {}))
    p = subprocess.run([sys.executable, "-m", "apsi", "run", name, *flags], cwd=cwd, env=env, capture_output=True,
                       text=True, timeout=600)
    home = os.path.expanduser("~")
    return p.returncode, (p.stdout + "\n--\n" + p.stderr).replace(home, "~")


@pytest.mark.parametrize("name,flags", RUNS, ids=[f"{n}{' '.join(f)}" for n, f in RUNS])
def test_same_policy(name, flags, tmp_path):
    d = tmp_path / "prog"
    d.mkdir()
    shutil.copy(os.path.join(CASES, name), d / name)
    host = _run("python", name, flags, d, tmp_path)
    shutil.rmtree(d / "out", ignore_errors=True)
    own = _run("aot", name, flags, d, tmp_path)
    assert "needs the Python host" not in own[1], own[1]
    assert own == host, f"\n--- apsi run\n{host[1]}\n--- own runtime\n{own[1]}"


def test_guard_stops_a_wiper_on_both(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    (d / "w.apsi").write_text('for i in range(30):\n    write_text(f"f{i}.txt", "y")\n')
    out = {}
    for mode in ("python", "aot"):
        for i in range(30):
            (d / f"f{i}.txt").write_text("x")
        rc, text = _run(mode, "w.apsi", ["--trust"], d, tmp_path, {"APSI_GUARD_MAX_OVERWRITES": "10"})
        changed = sum((d / f"f{i}.txt").read_text() == "y" for i in range(30))
        out[mode] = (rc, text, changed)
    assert out["aot"] == out["python"]
    assert out["aot"][0] == 1 and "Apsi Guard stopped the program" in out["aot"][1] and out["aot"][2] == 10


def test_drop_permissions_on_both(tmp_path):
    d = tmp_path / "p"
    d.mkdir()
    shutil.copy(os.path.join(CASES, "drop_permissions.apsi"), d / "drop.apsi")
    host = _run("python", "drop.apsi", ["--allow-env", "--allow-net"], d, tmp_path)
    own = _run("aot", "drop.apsi", ["--allow-env", "--allow-net"], d, tmp_path)
    assert own == host and "W file access ('b.txt') needs write permission" in own[1], own[1]


def _policy_case(tmp_path):
    d = tmp_path / "p"
    (d / "keep").mkdir(parents=True)
    (d / "keep" / "k.txt").write_text("secret\n")
    (d / "data").mkdir()
    (d / "data" / "d.txt").write_text("d\n")
    pol = tmp_path / "policy.toml"
    keep = str(d / "keep").replace("\\", "/")
    pol.write_text(f'[grant]\nenv = ["HOME"]\n[protect]\nwrite = ["{keep}"]\nread = ["{keep}"]\n'
                   f'net = ["*.example.com"]\n[guard]\nmax_overwrites = 5\n')
    (d / "u.apsi").write_text(
        'use env\nuse net\nprint(env.get("HOME") is not none)\nfor p in ["keep/k.txt", "data/d.txt"]:\n'
        '    try:\n        print(read_text(p))\n    except PermissionError as e:\n        print("R", e)\n'
        'try:\n    write_text("keep/new.txt", "x")\nexcept PermissionError as e:\n    print("W", e)\n'
        'try:\n    print(net.http_get("http://api.example.com/x", timeout=2))\n'
        'except PermissionError as e:\n    print("N", e)\n')
    return d, pol


def test_your_policy_file_on_both(tmp_path):
    d, pol = _policy_case(tmp_path)
    extra = {"APSI_POLICY_FILE": str(pol)}
    host = _run("python", "u.apsi", ["--allow-net"], d, tmp_path, extra)
    own = _run("aot", "u.apsi", ["--allow-net"], d, tmp_path, extra)
    assert own == host, f"\n--- apsi run\n{host[1]}\n--- own runtime\n{own[1]}"
    for want in ("R file access: 'keep/k.txt' is closed to programs by your policy",
                 "W file access: 'keep/new.txt' is protected by your policy",
                 "N http_get(): 'api.example.com' is blocked by your policy", "true\n"):
        assert want in own[1], own[1]
    assert not (d / "keep" / "new.txt").exists()


def test_a_project_can_only_be_stricter(tmp_path):
    d = tmp_path / "p"
    (d / "data").mkdir(parents=True)
    (d / "w.apsi").write_text('write_text("data/z.txt", "1")\n')
    (d / "apsi.toml").write_text('[policy.protect]\nwrite = ["data"]\n')
    for mode in ("python", "aot"):
        rc, text = _run(mode, "w.apsi", [], d, tmp_path)
        assert rc == 1 and "is protected by your policy (apsi.toml)" in text, (mode, text)
    (d / "apsi.toml").write_text('[policy.grant]\nnet = ["*"]\n')
    for mode in ("python", "aot"):
        rc, text = _run(mode, "w.apsi", [], d, tmp_path)
        assert rc == 2 and "[policy.grant] is not allowed in a project" in text, (mode, text)
    from apsi.security import Policy, apply_policy_files
    (d / "apsi.toml").write_text('[policy.guard]\nmax_overwrites = 100000\nblock_private_net = false\n')
    pol = apply_policy_files(Policy.profile("strict", str(d)), str(d / "w.apsi"))
    assert pol.guard_limit <= 150 and pol.block_private is True
