"""Ed25519 signatures (RFC 8032): the `cryptography` package when it is installed, else this module's own code.

    keypair()            -> (private 32 bytes, public 32 bytes)
    public_of(private)   -> public 32 bytes
    sign(private, msg)   -> 64-byte signature (deterministic: the same message gives the same signature)
    verify(public, msg, sig) -> True / False

The pure-Python path is constant in its results (it equals the C one bit for bit) but not in its timing: it is meant
for signing a package once and checking it when opened, not for a server signing secrets all day.
"""
import hashlib
import os

_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _P - 2, _P) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _crypto():
    try:
        from cryptography.hazmat.primitives.asymmetric import ed25519
        return ed25519
    except ImportError:
        return None


def _xrecover(y, sign):
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P:
        x = x * _I % _P
    if (x * x - xx) % _P:
        return None
    if x & 1 != sign:
        x = _P - x
    return x


_BY = 4 * pow(5, _P - 2, _P) % _P
_BX = _xrecover(_BY, 0)
_B = (_BX, _BY, 1, _BX * _BY % _P)


def _add(a, b):
    x1, y1, z1, t1 = a
    x2, y2, z2, t2 = b
    A = (y1 - x1) * (y2 - x2) % _P
    B = (y1 + x1) * (y2 + x2) % _P
    C = 2 * t1 * t2 * _D % _P
    D = 2 * z1 * z2 % _P
    E, F, G, H = B - A, D - C, D + C, B + A
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _mul(s, pt):
    q = (0, 1, 1, 0)
    while s:
        if s & 1:
            q = _add(q, pt)
        pt = _add(pt, pt)
        s >>= 1
    return q


def _encode(pt):
    x, y, z, _ = pt
    zi = pow(z, _P - 2, _P)
    x, y = x * zi % _P, y * zi % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode(b):
    if len(b) != 32:
        return None
    v = int.from_bytes(b, "little")
    y, sign = v & ((1 << 255) - 1), v >> 255
    if y >= _P:
        return None
    x = _xrecover(y, sign)
    if x is None or (x == 0 and sign):
        return None
    return (x, y, 1, x * y % _P)


def _secret(private):
    h = hashlib.sha512(private).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return a, h[32:]


def _hint(*parts):
    return int.from_bytes(hashlib.sha512(b"".join(parts)).digest(), "little")


def public_of(private):
    private = bytes(private)
    if len(private) != 32:
        raise ValueError("an Ed25519 private key is 32 bytes")
    c = _crypto()
    if c is not None:
        from cryptography.hazmat.primitives import serialization as S
        return c.Ed25519PrivateKey.from_private_bytes(private).public_key().public_bytes(S.Encoding.Raw,
                                                                                         S.PublicFormat.Raw)
    return _encode(_mul(_secret(private)[0], _B))


def keypair():
    private = os.urandom(32)
    return private, public_of(private)


def sign(private, msg):
    private, msg = bytes(private), bytes(msg)
    c = _crypto()
    if c is not None:
        return c.Ed25519PrivateKey.from_private_bytes(private).sign(msg)
    a, prefix = _secret(private)
    A = _encode(_mul(a, _B))
    r = _hint(prefix, msg) % _L
    R = _encode(_mul(r, _B))
    s = (r + _hint(R, A, msg) * a) % _L
    return R + s.to_bytes(32, "little")


def verify(public, msg, sig):
    public, msg, sig = bytes(public), bytes(msg), bytes(sig)
    if len(public) != 32 or len(sig) != 64:
        return False
    c = _crypto()
    if c is not None:
        from cryptography.exceptions import InvalidSignature
        try:
            c.Ed25519PublicKey.from_public_bytes(public).verify(sig, msg)
            return True
        except (InvalidSignature, ValueError):
            return False
    A, R = _decode(public), _decode(sig[:32])
    s = int.from_bytes(sig[32:], "little")
    if A is None or R is None or s >= _L:
        return False
    h = _hint(sig[:32], public, msg) % _L
    return _encode(_mul(s, _B)) == _encode(_add(R, _mul(h, A)))
