"""apsi shader: each GPU function's static profile, its text for every platform, and validation with the Khronos
tools when they are installed."""
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FX = os.path.join(ROOT, "tests", "gfx", "effects.apsi")


def _shader(*a):
    return subprocess.run([sys.executable, "-m", "apsi", "shader", FX, *a], capture_output=True, text=True,
                          timeout=300, env=dict(os.environ, PYTHONPATH=ROOT))


def test_profile_and_check():
    r = _shader("--json", "--check")
    recs = json.loads(r.stdout)
    assert r.returncode == 0 and len(recs) >= 5
    by = {x["stage"]: x for x in recs}
    assert by["vs_full"]["kind"] == "vertex" and by["fs_fog"]["kind"] == "fragment"
    assert by["fs_fog"]["profile"]["transcendental"] > 0          # height fog: exp()
    assert by["fs_blur"]["profile"]["texture"] >= 1
    for x in recs:
        p = x["profile"]
        assert p["total"] == p["arithmetic"] + p["transcendental"] + p["texture"] + p["memory"] + p["branch"]
        if shutil.which("spirv-val"):
            assert x["spirv"] == "ok", x
        if shutil.which("glslangValidator"):
            assert x["glsl"] == "ok", x


def test_every_language():
    for lang, word in (("hlsl", "float4"), ("msl", "metal"), ("wgsl", "fn "), ("glsl", "#version")):
        r = _shader("--stage", "fs_blur", "--lang", lang)
        assert r.returncode == 0 and word in r.stdout, (lang, r.stdout[:300], r.stderr)
