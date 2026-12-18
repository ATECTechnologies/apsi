"""use pqc: post-quantum cryptography (docs/SECURITY.md, section 0b).

- pqc.keypair(level) / pqc.seal(public, data) / pqc.open(secret, token): layered public-key encryption: X25519 and
  ML-KEM together (secret while either holds), then Ascon-AEAD128 inside ChaCha20-Poly1305 (both must fail).
- pqc.kem_keypair / encapsulate / decapsulate: ML-KEM (FIPS 203) alone.
- pqc.sign_keypair / sign / verify: ML-DSA (FIPS 204), hedged signatures, optional context.

level: 1, 3 or 5 (NIST categories: ML-KEM-512 / 768 / 1024, ML-DSA-44 / 65 / 87), or the bits of security 128, 192,
256. The C code (apsi/aot/rt/apsi_pqc.c) is the same in compiled programs and here; it is checked against NIST's
ACVP vectors (tests/test_pqc.py)."""
import ctypes
import hashlib
import os
import secrets
import shutil
import subprocess
import sys

from .errors import RuntimeErr

_SRC = os.path.join(os.path.dirname(__file__), "aot", "rt", "apsi_pqc.c")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    from .compile_cache import cache_dir
    import pkgutil
    src = pkgutil.get_data("apsi", "aot/rt/apsi_pqc.c")      # (also from inside a built app)
    tag = hashlib.sha256(src).hexdigest()[:16]
    d = os.path.join(cache_dir(), "pqc")
    os.makedirs(d, exist_ok=True)
    srcpath = os.path.join(d, f"apsi_pqc-{tag}.c")
    if not os.path.exists(srcpath):
        with open(srcpath + ".tmp", "wb") as fh:
            fh.write(src)
        os.replace(srcpath + ".tmp", srcpath)
    from .anxld.inproc import host_library
    L = host_library(srcpath, "pqc")       # (ANX: no C compiler)
    if L is not None:
        return _setup(L)
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = os.path.join(d, f"apsi_pqc-{tag}{ext}")
    if not os.path.exists(path):
        try:                                                  # the compiler apsi build uses (APSI_CC, Apsi's
            from .aot.toolchain import find                   # own toolchain, then the system's)
            cc = find()
        except Exception:                                     # noqa: BLE001 - none: the message below
            cc = None
        if cc is None:
            raise RuntimeErr("pqc: a C compiler is needed once to build the post-quantum code (or use a compiled "
                             "program: apsi build)")
        tmp = path + f".{os.getpid()}.tmp"
        r = subprocess.run([cc, "-O2", "-shared", "-fPIC", "-o", tmp, srcpath], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeErr("pqc: building the post-quantum code failed: " + r.stderr[-400:])
        os.replace(tmp, path)
    return _setup(ctypes.CDLL(path))


def _setup(L):
    global _lib
    sz = ctypes.c_size_t
    p = ctypes.c_char_p
    for name, args, res in (
            ("apsi_mlkem_sizes", [ctypes.c_int, ctypes.c_int], sz),
            ("apsi_mldsa_sizes", [ctypes.c_int, ctypes.c_int], sz),
            ("apsi_seal_sizes", [ctypes.c_int, ctypes.c_int], sz),
            ("apsi_mlkem_keygen_internal", [ctypes.c_int, p, p, p, p], ctypes.c_int),
            ("apsi_mlkem_encaps_internal", [ctypes.c_int, p, p, p, p], ctypes.c_int),
            ("apsi_mlkem_decaps", [ctypes.c_int, p, p, p], ctypes.c_int),
            ("apsi_mldsa_keygen_internal", [ctypes.c_int, p, p, p], ctypes.c_int),
            ("apsi_mldsa_mu", [ctypes.c_int, p, p, sz, ctypes.c_int, p, sz, p], ctypes.c_int),
            ("apsi_mldsa_mu_sk", [ctypes.c_int, p, p, sz, ctypes.c_int, p, sz, p], ctypes.c_int),
            ("apsi_mldsa_sign_mu", [ctypes.c_int, p, p, p, p], ctypes.c_int),
            ("apsi_mldsa_verify_mu", [ctypes.c_int, p, p, p, sz], ctypes.c_int),
            ("apsi_seal_keypair", [ctypes.c_int, p, p, p], ctypes.c_int),
            ("apsi_seal", [p, sz, p, p, sz, p, sz, p], ctypes.c_int),
            ("apsi_open", [p, sz, p, sz, p, sz, p], ctypes.c_int),
            ("apsi_x25519", [p, p, p], ctypes.c_int),
            ("apsi_ascon_encrypt", [p, p, p, sz, p, sz, p, p], None),
            ("apsi_ascon_decrypt", [p, p, p, sz, p, sz, p, p], ctypes.c_int)):
        f = getattr(L, name)
        f.argtypes, f.restype = args, res
    _lib = L
    return L


def _level(level, what):
    m = {1: 1, 3: 3, 5: 5, 128: 1, 192: 3, 256: 5, "1": 1, "3": 3, "5": 5}
    try:
        return m[level if not isinstance(level, str) else level.strip()]
    except (KeyError, TypeError):
        pass
    if isinstance(level, int) and level > 256:
        raise RuntimeErr(f"{what}: {level}-bit security does not exist for post-quantum keys: the highest NIST level is "
                         "256 bits (level 5: ML-KEM-1024, ML-DSA-87); seal adds a second, unrelated cipher on top")
    if isinstance(level, int) and level < 128:
        raise RuntimeErr(f"{what}: {level}-bit security is breakable; use level 1 (128-bit), 3 (192) or 5 (256)")
    raise RuntimeErr(f"{what}: level is 1, 3 or 5 (or 128, 192, 256 bits)")


def _b(x, what):
    if isinstance(x, (bytes, bytearray)):
        return bytes(x)
    if isinstance(x, str):
        return x.encode("utf-8")
    raise RuntimeErr(f"{what} takes bytes or Str")


_K = {1: 2, 3: 3, 5: 4}
_D = {1: 44, 3: 65, 5: 87}


# ---------------------------------------------------------------------------------------------- seal / open
def keypair(level=3):
    """(public, secret) bytes for seal / open"""
    lv = _level(level, "pqc.keypair")
    L = _load()
    pub = ctypes.create_string_buffer(L.apsi_seal_sizes(lv, 0))
    sec = ctypes.create_string_buffer(L.apsi_seal_sizes(lv, 1))
    if L.apsi_seal_keypair(lv, secrets.token_bytes(96), pub, sec):
        raise RuntimeErr("pqc.keypair failed")
    return pub.raw, sec.raw


def seal(public, data, aad=""):
    """data (Str or bytes) encrypted for the holder of the secret key: bytes"""
    L = _load()
    pub = _b(public, "pqc.seal")
    if isinstance(data, str):
        body = b"\0" + data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray)):
        body = b"\1" + bytes(data)
    else:
        raise RuntimeErr("pqc.seal takes Str or bytes")
    ad = _b(aad, "pqc.seal")
    if len(pub) < 6:
        raise RuntimeErr("pqc.seal: not a public key from pqc.keypair")
    out = ctypes.create_string_buffer(L.apsi_seal_sizes(pub[5], 2) + len(body))
    r = L.apsi_seal(pub, len(pub), secrets.token_bytes(64), ad, len(ad), body, len(body), out)
    if r == -1:
        raise RuntimeErr("pqc.seal: not a public key from pqc.keypair")
    if r:
        raise RuntimeErr("pqc.seal: the public key is invalid")
    return out.raw


def open_(secret, token, aad=""):
    """what seal was given; fails when the key is not the token's or the token or aad was changed"""
    L = _load()
    sec, tok, ad = _b(secret, "pqc.open"), _b(token, "pqc.open"), _b(aad, "pqc.open")
    if len(sec) < 6 or len(tok) < 5:
        raise RuntimeErr("pqc.open: not a secret key / token of pqc")
    n = len(tok) - L.apsi_seal_sizes(sec[5], 2)
    out = ctypes.create_string_buffer(max(n, 1))
    r = L.apsi_open(sec, len(sec), tok, len(tok), ad, len(ad), out) if n >= 1 else -1
    if r == -1:
        raise RuntimeErr("pqc.open: not a secret key and token of pqc (or of another level)")
    if r:
        raise RuntimeErr("pqc.open: the token does not open with this key (another key, or the token or the aad "
                         "was changed)")
    body = out.raw[:n]
    return body[1:].decode("utf-8") if body[:1] == b"\0" else body[1:]


# ---------------------------------------------------------------------------------------------- ML-KEM
def kem_keypair(level=3):
    """(encapsulation key, decapsulation key) of ML-KEM-512 / 768 / 1024"""
    k = _K[_level(level, "pqc.kem_keypair")]
    L = _load()
    ek = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 0))
    dk = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 1))
    L.apsi_mlkem_keygen_internal(k, secrets.token_bytes(32), secrets.token_bytes(32), ek, dk)
    return ek.raw, dk.raw


def _k_of(key, which, what):
    L = _load()
    for k in (2, 3, 4):
        if len(key) == L.apsi_mlkem_sizes(k, which):
            return k
    raise RuntimeErr(f"{what}: not an ML-KEM key")


def encapsulate(public):
    """(shared secret: 32 bytes, ciphertext) for the holder of the decapsulation key"""
    ek = _b(public, "pqc.encapsulate")
    k = _k_of(ek, 0, "pqc.encapsulate")
    L = _load()
    K = ctypes.create_string_buffer(32)
    c = ctypes.create_string_buffer(L.apsi_mlkem_sizes(k, 2))
    if L.apsi_mlkem_encaps_internal(k, ek, secrets.token_bytes(32), K, c):
        raise RuntimeErr("pqc.encapsulate: the key is invalid (FIPS 203 modulus check)")
    return K.raw, c.raw


def decapsulate(secret, ciphertext):
    """the shared secret (a changed ciphertext gives an unrelated secret, as FIPS 203 says)"""
    dk, c = _b(secret, "pqc.decapsulate"), _b(ciphertext, "pqc.decapsulate")
    k = _k_of(dk, 1, "pqc.decapsulate")
    L = _load()
    if len(c) != L.apsi_mlkem_sizes(k, 2):
        raise RuntimeErr("pqc.decapsulate: the ciphertext is not of this key's level")
    K = ctypes.create_string_buffer(32)
    if L.apsi_mlkem_decaps(k, dk, c, K):
        raise RuntimeErr("pqc.decapsulate: the key is invalid (FIPS 203 hash check)")
    return K.raw


# ---------------------------------------------------------------------------------------------- ML-DSA
def sign_keypair(level=3):
    """(public key, secret key) of ML-DSA-44 / 65 / 87"""
    s = _D[_level(level, "pqc.sign_keypair")]
    L = _load()
    pk = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 0))
    sk = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 1))
    L.apsi_mldsa_keygen_internal(s, secrets.token_bytes(32), pk, sk)
    return pk.raw, sk.raw


def _set_of(key, which, what):
    L = _load()
    for s in (44, 65, 87):
        if len(key) == L.apsi_mldsa_sizes(s, which):
            return s
    raise RuntimeErr(f"{what}: not an ML-DSA key")


def sign(secret, message, context=""):
    """an ML-DSA signature of message (hedged: fresh randomness each time); context: up to 255 bytes"""
    sk = _b(secret, "pqc.sign")
    m, ctx = _b(message, "pqc.sign"), _b(context, "pqc.sign")
    s = _set_of(sk, 1, "pqc.sign")
    if len(ctx) > 255:
        raise RuntimeErr("pqc.sign: the context is at most 255 bytes")
    L = _load()
    mu = ctypes.create_string_buffer(64)
    L.apsi_mldsa_mu_sk(s, sk, m, len(m), 1, ctx, len(ctx), mu)
    sig = ctypes.create_string_buffer(L.apsi_mldsa_sizes(s, 2))
    if L.apsi_mldsa_sign_mu(s, sk, mu.raw, secrets.token_bytes(32), sig):
        raise RuntimeErr("pqc.sign failed")
    return sig.raw


def verify(public, message, signature, context=""):
    """true when signature is public's signature of message (and context)"""
    pk = _b(public, "pqc.verify")
    m, sig, ctx = _b(message, "pqc.verify"), _b(signature, "pqc.verify"), _b(context, "pqc.verify")
    s = _set_of(pk, 0, "pqc.verify")
    if len(ctx) > 255:
        return False
    L = _load()
    mu = ctypes.create_string_buffer(64)
    L.apsi_mldsa_mu(s, pk, m, len(m), 1, ctx, len(ctx), mu)
    return L.apsi_mldsa_verify_mu(s, pk, mu.raw, sig, len(sig)) == 1


def module():
    return {"keypair": keypair, "seal": seal, "open": open_, "kem_keypair": kem_keypair, "encapsulate": encapsulate,
            "decapsulate": decapsulate, "sign_keypair": sign_keypair, "sign": sign, "verify": verify}
