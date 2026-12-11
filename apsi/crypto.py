"""`use crypto` — security primitives built on vetted implementations (hashlib/hmac/secrets).

Password hashes use scrypt where available and PBKDF2-HMAC-SHA256 otherwise (e.g. in
the WebAssembly playground); verification accepts both formats.

Apsi never rolls its own ciphers: everything here wraps audited standard algorithms.
"""
import base64
import hashlib
import hmac
import secrets

from .errors import RuntimeErr

_HASHES = {"sha256", "sha512", "sha3_256", "sha3_512", "blake2b", "blake2s", "md5", "sha1"}   # md5 / sha1: ids, not security


def _bytes(x):
    if isinstance(x, bytes):
        return x
    if isinstance(x, str):
        return x.encode("utf-8")
    raise RuntimeErr("crypto functions take Str values")


def hash(data, algo="sha256"):
    if algo not in _HASHES:
        raise RuntimeErr(f"unknown hash '{algo}'; use one of {', '.join(sorted(_HASHES))}")
    return hashlib.new(algo, _bytes(data)).hexdigest()


def crc32(data):
    """The CRC-32 of a text (as zlib computes it): a stable 32-bit number for bucketing, not security."""
    import zlib
    return zlib.crc32(_bytes(data)) & 0xFFFFFFFF


def hash_int(data, algo="sha256", mod=None):
    """The hash of a text as an integer (optionally % mod): stable ids / buckets for strings."""
    v = int(hash(data, algo), 16)
    return v % int(mod) if mod else v


def hmac_sign(key, message, algo="sha256"):
    return hmac.new(_bytes(key), _bytes(message), algo).hexdigest()


def hmac_verify(key, message, signature, algo="sha256"):
    return hmac.compare_digest(hmac_sign(key, message, algo), str(signature))


def secure_equal(a, b):
    """Constant-time comparison (prevents timing attacks)."""
    return hmac.compare_digest(_bytes(a), _bytes(b))


def random_token(nbytes=32):
    return secrets.token_urlsafe(int(nbytes))


def random_bytes_hex(nbytes=32):
    return secrets.token_hex(int(nbytes))


def secure_randint(lo, hi):
    """Uniform integer in [lo, hi) from the OS CSPRNG."""
    return int(lo) + secrets.randbelow(int(hi) - int(lo))


PBKDF2_ITERATIONS = 600_000      # OWASP 2023 recommendation for PBKDF2-HMAC-SHA256


def _pbkdf2_sha256(password, salt, iterations, dklen=32):
    """hashlib.pbkdf2_hmac when available; otherwise a pure-Python RFC 8018 implementation
    (used in WebAssembly builds without OpenSSL)."""
    if hasattr(hashlib, "pbkdf2_hmac"):
        return hashlib.pbkdf2_hmac("sha256", password, salt, iterations, dklen=dklen)
    inner = hmac.new(password, digestmod=hashlib.sha256)
    out = b""
    block = 1
    while len(out) < dklen:
        h = inner.copy()
        h.update(salt + block.to_bytes(4, "big"))
        u = h.digest()
        acc = int.from_bytes(u, "big")
        for _ in range(iterations - 1):
            h = inner.copy()
            h.update(u)
            u = h.digest()
            acc ^= int.from_bytes(u, "big")
        out += acc.to_bytes(32, "big")
        block += 1
    return out[:dklen]


def _b64(v):
    return base64.b64encode(v).decode()


def password_hash(password, n=2 ** 14, r=8, p=1):
    """Salted password hash to store in a database.

    scrypt (memory-hard) when the platform provides it, otherwise PBKDF2-HMAC-SHA256
    with 600k iterations. Format: 'scrypt$n$r$p$salt$hash' or 'pbkdf2_sha256$iter$salt$hash'.
    """
    salt = secrets.token_bytes(16)
    if hasattr(hashlib, "scrypt"):
        dk = hashlib.scrypt(_bytes(password), salt=salt, n=n, r=r, p=p, dklen=32)
        return f"scrypt${n}${r}${p}${_b64(salt)}${_b64(dk)}"
    iterations = PBKDF2_ITERATIONS if hasattr(hashlib, "pbkdf2_hmac") else 100_000
    dk = _pbkdf2_sha256(_bytes(password), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(dk)}"


def password_verify(password, stored):
    try:
        parts = str(stored).split("$")
        if parts[0] == "scrypt" and len(parts) == 6:
            _, n, r, p, salt, dk = parts
            salt, dk = base64.b64decode(salt), base64.b64decode(dk)
            got = hashlib.scrypt(_bytes(password), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(dk))
        elif parts[0] == "pbkdf2_sha256" and len(parts) == 4:
            _, it, salt, dk = parts
            salt, dk = base64.b64decode(salt), base64.b64decode(dk)
            got = _pbkdf2_sha256(_bytes(password), salt, int(it), len(dk))
        else:
            return False
        return hmac.compare_digest(got, dk)
    except (ValueError, TypeError, AttributeError):
        return False


def b64encode(text):
    return base64.b64encode(_bytes(text)).decode()


def b64decode(text):
    return base64.b64decode(_bytes(text)).decode("utf-8", "replace")


# ------------------------------------------------------------------------------ authenticated encryption
# ChaCha20-Poly1305 (RFC 8439), the AEAD of TLS 1.3 and WireGuard. The native runtime has the same code in C
# (apsi/aot/rt/apsi_crypto.c); both are checked against the RFC's test vectors and against each other.
# A token is "apsi1." + Base64url(nonce (12 random bytes) || ciphertext || tag (16 bytes)); the first byte of the
# plaintext says whether it was Str (0) or bytes (1), so decrypt gives back what was encrypted.
_M32 = 0xFFFFFFFF
TOKEN_PREFIX = "apsi1."


def _rotl(v, c):
    return ((v << c) & _M32) | (v >> (32 - c))


def _chacha_block(key, counter, nonce):
    import struct
    st = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574, *struct.unpack("<8I", key), counter & _M32,
          *struct.unpack("<3I", nonce)]
    x = list(st)

    def qr(a, b, c, d):
        x[a] = (x[a] + x[b]) & _M32; x[d] = _rotl(x[d] ^ x[a], 16)
        x[c] = (x[c] + x[d]) & _M32; x[b] = _rotl(x[b] ^ x[c], 12)
        x[a] = (x[a] + x[b]) & _M32; x[d] = _rotl(x[d] ^ x[a], 8)
        x[c] = (x[c] + x[d]) & _M32; x[b] = _rotl(x[b] ^ x[c], 7)
    for _ in range(10):
        qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)
        qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)
    return struct.pack("<16I", *[(a + b) & _M32 for a, b in zip(x, st)])


def _chacha_xor(key, counter, nonce, data):
    out = bytearray(len(data))
    for i in range(0, len(data), 64):
        ks = _chacha_block(key, counter + i // 64, nonce)
        chunk = data[i:i + 64]
        out[i:i + len(chunk)] = bytes(a ^ b for a, b in zip(chunk, ks))
    return bytes(out)


def _poly1305(key, msg):
    r = int.from_bytes(key[:16], "little") & 0x0ffffffc0ffffffc0ffffffc0fffffff
    s = int.from_bytes(key[16:32], "little")
    p = (1 << 130) - 5
    acc = 0
    for i in range(0, len(msg), 16):
        n = int.from_bytes(msg[i:i + 16] + b"\x01", "little")
        acc = (acc + n) * r % p
    return ((acc + s) & ((1 << 128) - 1)).to_bytes(16, "little")


def _pad16(n):
    return b"\0" * (-n % 16)


def _aead_mac(otk, aad, ct):
    import struct
    return _poly1305(otk, aad + _pad16(len(aad)) + ct + _pad16(len(ct)) + struct.pack("<QQ", len(aad), len(ct)))


def _fast_aead():
    try:
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        return ChaCha20Poly1305
    except Exception:                                          # noqa: BLE001 - not installed: the code above
        return None


def aead_seal(key, nonce, plaintext, aad=b""):
    """ChaCha20-Poly1305: ciphertext || tag"""
    f = _fast_aead()
    if f is not None:
        return f(key).encrypt(nonce, plaintext, aad)
    ct = _chacha_xor(key, 1, nonce, plaintext)
    return ct + _aead_mac(_chacha_block(key, 0, nonce)[:32], aad, ct)


def aead_open(key, nonce, sealed, aad=b""):
    """the plaintext, or None when the tag does not match (wrong key, changed data or aad)"""
    if len(sealed) < 16:
        return None
    f = _fast_aead()
    if f is not None:
        try:
            return f(key).decrypt(nonce, sealed, aad)
        except Exception:                                      # noqa: BLE001 - InvalidTag
            return None
    ct, tag = sealed[:-16], sealed[-16:]
    if not hmac.compare_digest(_aead_mac(_chacha_block(key, 0, nonce)[:32], aad, ct), tag):
        return None
    return _chacha_xor(key, 1, nonce, ct)


def _ub64(t):
    t = str(t)
    return base64.urlsafe_b64decode(t + "=" * (-len(t) % 4))


def _key(key, what):
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return bytes(key)
    try:
        k = _ub64(key) if isinstance(key, str) else None
    except (ValueError, TypeError):
        k = None
    if k is None or len(k) != 32:
        raise RuntimeErr(f"{what}: the key must be 32 bytes, or the text crypto.new_key() / "
                         "crypto.key_from_password() gives (43 characters of Base64url)")
    return k


def new_key():
    """A new random 256-bit key, as text (43 characters of Base64url): keep it secret, e.g. in an environment
    variable."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")


def key_from_password(password, salt, n=2 ** 15, r=8, p=1):
    """A 256-bit key from a password and a salt (scrypt, memory-hard): the same password and salt give the same key.
    Use a random salt per user or per file (crypto.random_token()) and keep it next to the data."""
    if not str(salt):
        raise RuntimeErr("key_from_password: give a salt (crypto.random_token() makes one); keep it with the data")
    dk = hashlib.scrypt(_bytes(password), salt=_bytes(salt), n=int(n), r=int(r), p=int(p), dklen=32,
                        maxmem=256 * 1024 * 1024)
    return base64.urlsafe_b64encode(dk).decode().rstrip("=")


def encrypt(data, key, aad=""):
    """Authenticated encryption (ChaCha20-Poly1305): a text token that only the same key opens. Anyone can see the
    token's length, but not its content; a changed token, or a changed aad, fails to decrypt. aad: text bound to the
    token without being encrypted (e.g. the user id the data belongs to), given again to decrypt."""
    k = _key(key, "encrypt")
    if isinstance(data, str):
        body = b"\0" + data.encode("utf-8")
    elif isinstance(data, (bytes, bytearray)):
        body = b"\1" + bytes(data)
    else:
        raise RuntimeErr("encrypt takes Str or bytes")
    nonce = secrets.token_bytes(12)
    sealed = aead_seal(k, nonce, body, _bytes(aad))
    return TOKEN_PREFIX + base64.urlsafe_b64encode(nonce + sealed).decode().rstrip("=")


def decrypt(token, key, aad=""):
    """What encrypt() was given (Str or bytes). Fails when the key is not the one that made the token, or the
    token or the aad was changed (they cannot be told apart, by design)."""
    k = _key(key, "decrypt")
    t = str(token)
    if not t.startswith(TOKEN_PREFIX):
        raise RuntimeErr("decrypt: not a token made by crypto.encrypt (it starts with 'apsi1.')")
    try:
        raw = _ub64(t[len(TOKEN_PREFIX):])
    except (ValueError, TypeError):
        raw = b""
    if len(raw) < 12 + 16 + 1:
        raise RuntimeErr("decrypt: the token is cut short or is not Base64url")
    body = aead_open(k, raw[:12], raw[12:], _bytes(aad))
    if body is None:
        raise RuntimeErr("decrypt: the token does not open with this key (a different key, or the token or the "
                         "aad was changed)")
    return body[1:].decode("utf-8") if body[:1] == b"\0" else body[1:]


def module():
    return {"encrypt": encrypt, "decrypt": decrypt, "new_key": new_key, "key_from_password": key_from_password,"hash": hash, "hmac_sign": hmac_sign, "hmac_verify": hmac_verify,
            "secure_equal": secure_equal, "random_token": random_token,
            "random_hex": random_bytes_hex, "secure_randint": secure_randint,
            "password_hash": password_hash, "password_verify": password_verify,
            "b64encode": b64encode, "b64decode": b64decode, "crc32": crc32, "hash_int": hash_int,
            "b64url_encode": lambda t: b64url_encode(t)}


def b64url_encode(text):
    return base64.urlsafe_b64encode(_bytes(text)).decode().rstrip("=")
