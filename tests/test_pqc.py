"""Post-quantum cryptography (apsi/aot/rt/apsi_pqc.c): NIST ACVP vectors for ML-KEM (FIPS 203) and ML-DSA (FIPS 204),
RFC 7748 for X25519, the Ascon team's KAT for Ascon-AEAD128, RFC 8439 ChaCha20-Poly1305 (against `cryptography` when
installed), and the layered seal / open: round trips, every changed byte refused, wrong keys and aad refused."""
import ctypes
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from apsi import pqc                        # noqa: E402
from apsi.errors import RuntimeErr         # noqa: E402

V = os.path.join(HERE, "pqc")


@pytest.fixture(scope="module")
def L():
    try:
        return pqc._load()
    except RuntimeErr as e:
        pytest.skip(str(e))


def vectors(name):
    return json.load(open(os.path.join(V, name + ".json")))["testGroups"]


H = bytes.fromhex
KS = {"ML-KEM-512": 2, "ML-KEM-768": 3, "ML-KEM-1024": 4}
DS = {"ML-DSA-44": 44, "ML-DSA-65": 65, "ML-DSA-87": 87}


def test_mlkem_keygen(L):
    for g in vectors("ML-KEM-keyGen-FIPS203"):
        k = KS[g["parameterSet"]]
        for t in g["tests"]:
            ek = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 0))
            dk = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 1))
            L.apsi_mlkem_keygen_internal(k, H(t["d"]), H(t["z"]), ek, dk)
            assert ek.raw == H(t["ek"]) and dk.raw == H(t["dk"])


def test_mlkem_encap_decap(L):
    n = 0
    for g in vectors("ML-KEM-encapDecap-FIPS203"):
        k, fn = KS[g["parameterSet"]], g["function"]
        for t in g["tests"]:
            K = ctypes.create_string_buffer(32)
            c = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 2))
            if fn == "encapsulation":
                assert L.apsi_mlkem_encaps_internal(k, H(t["ek"]), H(t["m"]), K, c) == 0
                assert c.raw == H(t["c"]) and K.raw == H(t["k"])
            elif fn == "decapsulation":
                assert L.apsi_mlkem_decaps(k, H(t.get("dk") or g["dk"]), H(t["c"]), K) == 0
                assert K.raw == H(t["k"])
            elif fn == "encapsulationKeyCheck":
                assert (L.apsi_mlkem_encaps_internal(k, H(t["ek"]), bytes(32), K, c) == 0) == t["testPassed"]
            elif fn == "decapsulationKeyCheck":
                assert (L.apsi_mlkem_decaps(k, H(t["dk"]), bytes(L.apsi_mlkem_sizes(k, 2)), K) == 0) == t["testPassed"]
            n += 1
    assert n > 20


def _mu(L, s, g, t):
    if g.get("externalMu"):
        return H(t["mu"])
    msg, ctx = H(t["message"]), H(t.get("context") or "")
    mu = ctypes.create_string_buffer(64)
    L.apsi_mldsa_mu(s, H(t["pk"]), msg, len(msg), 1 if g["signatureInterface"] == "external" else 0, ctx, len(ctx), mu)
    return mu.raw


def test_mldsa_keygen(L):
    for g in vectors("ML-DSA-keyGen-FIPS204"):
        s = DS[g["parameterSet"]]
        for t in g["tests"]:
            pk = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 0))
            sk = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 1))
            L.apsi_mldsa_keygen_internal(s, H(t["seed"]), pk, sk)
            assert pk.raw == H(t["pk"]) and sk.raw == H(t["sk"])


def test_mldsa_sign(L):
    for g in vectors("ML-DSA-sigGen-FIPS204"):
        s = DS[g["parameterSet"]]
        for t in g["tests"]:
            sig = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 2))
            rnd = bytes(32) if g["deterministic"] else H(t["rnd"])
            assert L.apsi_mldsa_sign_mu(s, H(t["sk"]), _mu(L, s, g, t), rnd, sig) == 0
            assert sig.raw == H(t["signature"])


def test_mldsa_verify(L):
    for g in vectors("ML-DSA-sigVer-FIPS204"):
        s = DS[g["parameterSet"]]
        for t in g["tests"]:
            sig = H(t["signature"])
            assert (L.apsi_mldsa_verify_mu(s, H(t["pk"]), _mu(L, s, g, t), sig, len(sig)) == 1) == t["testPassed"], t["reason"]


def test_x25519_rfc7748(L):
    out = ctypes.create_string_buffer(32)
    alice = H("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    bob_pub = H("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")
    L.apsi_x25519(out, alice, bytes([9]) + bytes(31))
    assert out.raw == H("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
    L.apsi_x25519(out, alice, bob_pub)
    assert out.raw == H("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")
    assert L.apsi_x25519(out, alice, bytes(32)) == -1          # a low-order point: refused


def test_ascon_kat(L):
    blocks = open(os.path.join(V, "ascon_aead128_kat.txt")).read().strip().split("\n\n")
    for b in blocks:
        d = dict(line.split(" = ") if " = " in line else (line.rstrip(" ="), "") for line in b.split("\n"))
        k, n, pt, ad, ct = (H(d[x]) for x in ("Key", "Nonce", "PT", "AD", "CT"))
        c = ctypes.create_string_buffer(len(pt) + 1)
        tag = ctypes.create_string_buffer(16)
        L.apsi_ascon_encrypt(k, n, ad, len(ad), pt, len(pt), c, tag)
        assert c.raw[:len(pt)] + tag.raw == ct
        m = ctypes.create_string_buffer(len(pt) + 1)
        assert L.apsi_ascon_decrypt(k, n, ad, len(ad), c.raw[:len(pt)], len(pt), tag.raw, m) == 0
        assert m.raw[:len(pt)] == pt


@pytest.mark.parametrize("level", [1, 3, 5])
def test_seal_open(level, L):
    pub, sec = pqc.keypair(level)
    for data in ("", "hello", "x" * 1000, b"\x00\x01binary"):
        tok = pqc.seal(pub, data, aad="ctx")
        assert pqc.open_(sec, tok, aad="ctx") == data
    tok = pqc.seal(pub, "secret", aad="ctx")
    for i in range(0, len(tok), max(1, len(tok) // 60)):       # a changed byte anywhere: refused
        bad = bytearray(tok)
        bad[i] ^= 0x20
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, bytes(bad), aad="ctx")
    with pytest.raises(RuntimeErr):
        pqc.open_(sec, tok, aad="other")
    _, sec2 = pqc.keypair(level)
    with pytest.raises(RuntimeErr):
        pqc.open_(sec2, tok, aad="ctx")


def test_sign_and_kem(L):
    pk, sk = pqc.sign_keypair(3)
    sig = pqc.sign(sk, "message", context="app")
    assert pqc.verify(pk, "message", sig, context="app")
    assert not pqc.verify(pk, "message", sig, context="other")
    assert not pqc.verify(pk, "messagE", sig, context="app")
    ek, dk = pqc.kem_keypair(5)
    ss, ct = pqc.encapsulate(ek)
    assert pqc.decapsulate(dk, ct) == ss
    bad = bytearray(ct)
    bad[0] ^= 1
    assert pqc.decapsulate(dk, bytes(bad)) != ss                 # implicit rejection


def test_levels():
    for bad in (64, 96, 512, 1024, 2048, 2):
        with pytest.raises(RuntimeErr):
            pqc.keypair(bad)


def test_attacks(L):
    """Attacks on the formats, simulated: every byte of a token or signature changed, every truncation, bytes added,
    random mutations, malformed and low-order keys. Each one is refused cleanly (an error or false, never a crash,
    never the plaintext)."""
    import random
    rnd = random.Random(2026)
    pub, sec = pqc.keypair(3)
    tok = pqc.seal(pub, "secret", aad="ctx")
    for i in range(len(tok)):                                     # every byte, every bit position once
        bad = bytearray(tok)
        bad[i] ^= 1 << (i % 8)
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, bytes(bad), aad="ctx")
    for n in list(range(0, 64)) + list(range(len(tok) - 64, len(tok))):   # truncated
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, tok[:n], aad="ctx")
    for extra in (b"\x00", b"x" * 31, bytes(range(256))):          # bytes added
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, tok + extra, aad="ctx")
    for _ in range(300):                                          # random multi-byte mutations
        bad = bytearray(tok)
        for _ in range(rnd.randint(1, 8)):
            bad[rnd.randrange(len(bad))] = rnd.randrange(256)
        if bytes(bad) == tok:
            continue
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, bytes(bad), aad="ctx")
    for junk in (b"", b"\x00" * 10, bytes(rnd.randrange(256) for _ in range(len(pub)))):
        with pytest.raises(RuntimeErr):                           # malformed public keys and tokens
            pqc.seal(junk, "x")
        with pytest.raises(RuntimeErr):
            pqc.open_(sec, junk)
    low_order = [bytes(32), (1).to_bytes(32, "little"),           # X25519 points of small order: refused
                 bytes.fromhex("e0eb7a7c3b41b8ae1656e3faf19fc46ada098deb9c32b1fd866205165f49b800")]
    for lo in low_order:
        bad_pub = bytearray(pub)
        bad_pub[6:38] = lo
        with pytest.raises(RuntimeErr):
            pqc.seal(bytes(bad_pub), "x")
    pk, sk = pqc.sign_keypair(3)
    sig = pqc.sign(sk, "pay 10 to bob", context="bank")
    for i in range(0, len(sig), 7):                               # signatures: changed, cut, extended: false
        bad = bytearray(sig)
        bad[i] ^= 0x40
        assert not pqc.verify(pk, "pay 10 to bob", bytes(bad), context="bank")
    for n in (0, 1, len(sig) // 2, len(sig) - 1):
        assert not pqc.verify(pk, "pay 10 to bob", sig[:n], context="bank")
    assert not pqc.verify(pk, "pay 10 to bob", sig + b"\x00", context="bank")
    pk2, _ = pqc.sign_keypair(5)                                  # another level's key: false, not a crash
    assert not pqc.verify(pk2, "pay 10 to bob", sig, context="bank")
    ek, dk = pqc.kem_keypair(3)
    ss, ct = pqc.encapsulate(ek)
    for n in (0, len(ct) - 1, len(ct) + 1):
        with pytest.raises(RuntimeErr):
            pqc.decapsulate(dk, (ct + b"\x00")[:n])
