"""FLAC: audio.load reads .flac files sample for sample as ffmpeg decodes them (the hashes below are of ffmpeg's
32-bit output), in apsi run and a native build; damaged files are refused, never played as noise."""
import hashlib
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "tests", "audio")
FILES = {   # name: (frames, channels, rate, bits, sha256 of ffmpeg -f s32le)
    "m3": (8820, 3, 22050, 16, "f7ad9b29b564ed0fec5e0644054e5f63b4ad56f5522a9f78a2e6f84ca53309a1"),
    "q": (4000, 2, 8000, 16, "ae98d75d5d001b9e059c472a85ea501f5ef041bc9b469cc9e462605046f6a50d"),
    "s24": (4000, 2, 8000, 24, "ae98d75d5d001b9e059c472a85ea501f5ef041bc9b469cc9e462605046f6a50d"),
}
PROG = """use audio
let s = audio.load(args()[0])
let i = audio.info(args()[0])
print(s.frames(), s.channels, s.rate, i["bits"], i["format"], s.tags.get("title", "-"), s.tags.get("artist", "-"))
write_bytes(args()[1], pcm_encode(s.data, 32))
"""


def _env():
    return dict(os.environ, PYTHONPATH=ROOT)


@pytest.fixture(scope="module")
def prog(tmp_path_factory):
    d = tmp_path_factory.mktemp("flac")
    p = d / "show.apsi"
    p.write_text(PROG)
    return p


@pytest.fixture(scope="module")
def native(prog, tmp_path_factory):
    out = tmp_path_factory.mktemp("flacbin")
    b = subprocess.run([sys.executable, "-m", "apsi", "build", "--native", "--allow-read", "--allow-write", str(prog),
                        "-o", str(out)], cwd=ROOT, capture_output=True, text=True, timeout=900, env=_env())
    assert b.returncode == 0, b.stderr[-2000:]
    return str(out / "show")


@pytest.mark.parametrize("engine", ["run", "native"])
@pytest.mark.parametrize("name", sorted(FILES))
def test_flac_samples_as_ffmpeg(name, engine, prog, native, tmp_path):
    frames, ch, rate, bits, digest = FILES[name]
    raw = tmp_path / "out.raw"
    src = os.path.join(DIR, name + ".flac")
    cmd = [native, src, str(raw)] if engine == "native" else \
        [sys.executable, "-m", "apsi", "run", "--python", "--allow-read", "--allow-write", str(prog), src, str(raw)]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600, env=_env())
    assert r.returncode == 0, r.stderr
    f = r.stdout.split()
    assert [int(x) for x in f[:4]] == [frames, ch, rate, bits] and f[4] == "flac", r.stdout
    if name == "q":
        assert f[5:] == ["Quiet", "Apsi"], r.stdout
    assert hashlib.sha256(raw.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("engine", ["run", "native"])
def test_damaged_flac_is_refused(engine, prog, native, tmp_path):
    b = bytearray(open(os.path.join(DIR, "q.flac"), "rb").read())
    b[len(b) - 500] ^= 0x10                                   # one bit inside the last frames
    bad = tmp_path / "bad.flac"
    bad.write_bytes(bytes(b))
    cut = tmp_path / "cut.flac"
    cut.write_bytes(open(os.path.join(DIR, "q.flac"), "rb").read()[:-3000])
    for f in (bad, cut):
        cmd = [native, str(f), str(tmp_path / "o")] if engine == "native" else \
            [sys.executable, "-m", "apsi", "run", "--python", "--allow-read", "--allow-write", str(prog), str(f),
             str(tmp_path / "o")]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300, env=_env())
        assert r.returncode != 0 and "flac_decode" in r.stderr, r.stdout + r.stderr


def test_corrupt_flac_never_crashes_the_native_decoder(native, tmp_path):
    """200 files with random bytes changed or cut: each is read or refused with a ValueError, never a crash"""
    import random
    rnd = random.Random(7)
    base = open(os.path.join(DIR, "m3.flac"), "rb").read()
    for k in range(200):
        b = bytearray(base)
        for _ in range(rnd.randint(1, 8)):
            b[rnd.randrange(4, len(b))] = rnd.randrange(256)
        if k % 5 == 0:
            b = b[:rnd.randrange(8, len(b))]
        f = tmp_path / "f.flac"
        f.write_bytes(bytes(b))
        r = subprocess.run([native, str(f), str(tmp_path / "o")], capture_output=True, text=True, timeout=60)
        assert r.returncode in (0, 1), (k, r.returncode, r.stderr[-500:])
        assert r.returncode == 0 or "flac_decode" in r.stderr or "Error" in r.stderr, (k, r.stderr[-500:])
