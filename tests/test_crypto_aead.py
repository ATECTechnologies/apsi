"""crypto.encrypt / decrypt (ChaCha20-Poly1305, RFC 8439) on both engines: the RFC's AEAD test vector, the pure
Python code against the `cryptography` package, and tokens made by one engine opened by the other."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from apsi import crypto as C  # noqa: E402

# RFC 8439, section 2.8.2 (the AEAD example)
RFC_KEY = bytes(range(0x80, 0xa0))
RFC_NONCE = bytes.fromhex("070000004041424344454647")
RFC_AAD = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
RFC_PT = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
          b"sunscreen would be it.")
RFC_TAG = bytes.fromhex("1ae10b594f09e26a7e902ecbd0600691")
RFC_CT_START = bytes.fromhex("d31a8d34648e60db7b86afbc53ef7ec2")


def test_rfc8439_vector_pure_python(monkeypatch):
    monkeypatch.setattr(C, "_fast_aead", lambda: None)
    sealed = C.aead_seal(RFC_KEY, RFC_NONCE, RFC_PT, RFC_AAD)
    assert sealed[:16] == RFC_CT_START
    assert sealed[-16:] == RFC_TAG
    assert C.aead_open(RFC_KEY, RFC_NONCE, sealed, RFC_AAD) == RFC_PT
    assert C.aead_open(RFC_KEY, RFC_NONCE, sealed, RFC_AAD + b"x") is None


def test_pure_python_matches_cryptography(monkeypatch):
    ref = pytest.importorskip("cryptography.hazmat.primitives.ciphers.aead").ChaCha20Poly1305
    monkeypatch.setattr(C, "_fast_aead", lambda: None)
    for n in (0, 1, 15, 16, 17, 63, 64, 65, 300):
        for an in (0, 5, 16, 40):
            k, no, pt, ad = os.urandom(32), os.urandom(12), os.urandom(n), os.urandom(an)
            assert C.aead_seal(k, no, pt, ad) == ref(k).encrypt(no, pt, ad)


def test_tokens_round_trip_and_refuse():
    k = C.new_key()
    assert len(k) == 43
    t = C.encrypt("text é", k, aad="u1")
    assert t.startswith("apsi1.")
    assert C.decrypt(t, k, aad="u1") == "text é"
    assert C.decrypt(C.encrypt(b"\x00\xff", k), k) == b"\x00\xff"
    for bad in (lambda: C.decrypt(t, k, aad="u2"), lambda: C.decrypt(t, C.new_key(), aad="u1"),
                lambda: C.decrypt(t[:-2] + ("A" if t[-2] != "A" else "B") + t[-1], k, aad="u1"),
                lambda: C.decrypt("nope", k), lambda: C.encrypt("x", "short")):
        with pytest.raises(Exception):
            bad()


def _cc():
    try:
        from apsi.aot.build import find_cc
        return find_cc()
    except Exception:                                                     # noqa: BLE001
        return shutil.which("clang") or shutil.which("gcc")


@pytest.mark.skipif(_cc() is None, reason="no C compiler")
def test_native_and_host_open_each_other(tmp_path):
    k = C.key_from_password("pw", "salt-1")
    host_token = C.encrypt("from the host", k, aad="a")
    src = tmp_path / "x.apsi"
    src.write_text(
        'use crypto\n'
        f'let k = crypto.key_from_password("pw", "salt-1")\n'
        f'print(k == "{k}")\n'
        f'print(crypto.decrypt("{host_token}", k, aad="a"))\n'
        'print(crypto.encrypt("from native", k, aad="b"))\n', encoding="utf-8")
    from apsi.aot.build import build
    exe = build(str(src), str(tmp_path / "x"))
    out = subprocess.run([exe], capture_output=True, text=True, timeout=120).stdout.splitlines()
    assert out[0] in ("true", "True")
    assert out[1] == "from the host"
    assert C.decrypt(out[2], k, aad="b") == "from native"
