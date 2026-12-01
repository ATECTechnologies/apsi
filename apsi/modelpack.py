"""Trained models as sealed packages, and libraries that run them without the code that trained them.

  pack_model(path, model, params, password=None, key=None, metadata=None)
      one file (.apsipkg): the model's architecture (its layers and their settings) and its weights, encrypted with
      ChaCha20 (RFC 8439) under a 256-bit key and authenticated with HMAC-SHA256 (encrypt-then-MAC): without the key
      nothing in it can be read, and a changed byte is refused. The key comes from a password (scrypt, 2^15 x 8)
      or is given as 32 random bytes (new_key()).
  load_package(path, password=None, key=None) -> a Packaged model: .predict(x), .metadata, .model, .params
  package_info(path)       what can be read without the key (format, names in the metadata you chose to show, sizes,
                           the publisher's signature, checked)
  new_signing_key()        a publisher's Ed25519 key pair: pack_model(..., sign=private) signs the whole file, and
                           anyone can check who made it (package_info, load_package(..., signer=public)) without
                           the key that opens it; the key that opens a package cannot forge this signature
  watermark(params, key, mark) / watermark_check(params, key, marks)
                           a mark of your own spread over every weight matrix, too small to change what the model
                           does and different for every copy you hand out: weights taken from memory or fine-tuned
                           still carry it, and the check says which copy they came from
  build_library(package, out_dir, name)
      a Python library folder `name/` that holds the package and a three-function API (load, predict, info): it
      needs only the Apsi runtime, never the training program or its folder. Ship the folder (or zip it); the key
      stays with whoever may run the model (embed_key=True puts it inside the library: convenient, not secret).

The architecture is stored as data, not code: each layer's class (only classes of Apsi itself are accepted when
loading) and its settings, so opening a package never runs anything from the file.
"""
import base64
import hashlib
import hmac
import io
import json
import math
import os
import struct

import numpy as np

from .errors import RuntimeErr
from .values import Record

MAGIC = b"APSIPKG1"
SIG = 64                                              # an Ed25519 signature at the end of a signed package
FORMAT = "apsi-package"
SCRYPT = dict(n=2 ** 15, r=8, p=1)
_EXTRA = ("config",)                                  # attributes set on a layer after it was made, kept as well


class PackageError(RuntimeErr):
    pass


# ============================================================================= ChaCha20 (RFC 8439), vectorised
def _rotl(v, c):
    return ((v << np.uint32(c)) | (v >> np.uint32(32 - c))).astype(np.uint32)


def _chacha_blocks(key, nonce, counter, n_blocks):
    """n_blocks keystream blocks (64 bytes each) from block number `counter`: all blocks at once as uint32 columns."""
    const = np.array([0x61707865, 0x3320646E, 0x79622D32, 0x6B206574], np.uint32)
    k = np.frombuffer(key, "<u4")
    nn = np.frombuffer(nonce, "<u4")
    ctr = (np.arange(n_blocks, dtype=np.uint64) + np.uint64(counter)).astype(np.uint32)
    s = [np.full(n_blocks, c, np.uint32) for c in const] + [np.full(n_blocks, x, np.uint32) for x in k] + \
        [ctr] + [np.full(n_blocks, x, np.uint32) for x in nn]
    x = [v.copy() for v in s]

    def qr(a, b, c, d):
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], 16)                      # noqa: E702
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], 12)                      # noqa: E702
        x[a] += x[b]; x[d] = _rotl(x[d] ^ x[a], 8)                       # noqa: E702
        x[c] += x[d]; x[b] = _rotl(x[b] ^ x[c], 7)                       # noqa: E702
    with np.errstate(over="ignore"):
        for _ in range(10):
            qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)    # noqa: E702
            qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)    # noqa: E702
        out = np.stack([x[i] + s[i] for i in range(16)], axis=1)
    return out.astype("<u4").tobytes()


def chacha20(key, nonce, data, counter=1):
    """data XOR the ChaCha20 keystream (RFC 8439: 32-byte key, 12-byte nonce, block counter from `counter`)."""
    if len(key) != 32 or len(nonce) != 12:
        raise PackageError("chacha20: a 32-byte key and a 12-byte nonce")
    data = bytes(data)
    try:                                                                  # the same cipher, in C when installed
        from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
        enc = Cipher(algorithms.ChaCha20(key, struct.pack("<I", counter) + nonce), mode=None).encryptor()
        return enc.update(data) + enc.finalize()
    except ImportError:
        pass
    out = bytearray()
    step = 1 << 16                                                        # blocks per piece (4 MB)
    nb = (len(data) + 63) // 64
    for b0 in range(0, nb, step):
        nblk = min(step, nb - b0)
        ks = np.frombuffer(_chacha_blocks(key, nonce, counter + b0, nblk), np.uint8)
        piece = np.frombuffer(data, np.uint8, count=min(len(data) - 64 * b0, 64 * nblk), offset=64 * b0)
        out += (piece ^ ks[:len(piece)]).tobytes()
    return bytes(out)


def _keys(master, salt):
    """Encryption key and MAC key from the master key (HKDF-SHA256)."""
    prk = hmac.new(salt, master, hashlib.sha256).digest()
    t1 = hmac.new(prk, b"apsi-package enc\x01", hashlib.sha256).digest()
    t2 = hmac.new(prk, t1 + b"apsi-package mac\x02", hashlib.sha256).digest()
    return t1, t2


def new_key():
    """32 random bytes, as hex (keep it safe: it opens the package)."""
    return os.urandom(32).hex()


def _master(password, key, salt, kdf):
    if key is not None:
        k = bytes.fromhex(key) if isinstance(key, str) else bytes(key)
        if len(k) != 32:
            raise PackageError("the key is 32 bytes (64 hex digits): new_key() makes one")
        return k
    if password is None:
        raise PackageError("this package is encrypted: give password= or key=")
    return hashlib.scrypt(str(password).encode(), salt=salt, n=kdf["n"], r=kdf["r"], p=kdf["p"],
                          maxmem=256 * 1024 * 1024, dklen=32)


# ============================================================================= the architecture as data
def _spec(obj, arrays, depth=0):
    """Layers and their settings -> JSON-able data (arrays go to `arrays`, referenced by index)."""
    from .layers import Layer
    if depth > 200:
        raise PackageError("the model nests too deeply to package")
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        arrays.append(obj)
        return {"$a": len(arrays) - 1}
    if isinstance(obj, (list, tuple)):
        return {"$" + ("l" if isinstance(obj, list) else "t"): [_spec(v, arrays, depth + 1) for v in obj]}
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {"$d": {k: _spec(v, arrays, depth + 1) for k, v in obj.items()}}
        return {"$dk": [[_spec(k, arrays, depth + 1), _spec(v, arrays, depth + 1)] for k, v in obj.items()]}
    if isinstance(obj, (set, frozenset)):
        return {"$s": [_spec(v, arrays, depth + 1) for v in sorted(obj, key=repr)]}
    if isinstance(obj, Record):
        return {"$r": {k: _spec(v, arrays, depth + 1) for k, v in obj.fields.items()}}
    cls = type(obj)
    if isinstance(obj, Layer) or (cls.__module__.startswith("apsi.") and hasattr(obj, "__dict__")):
        if not cls.__module__.startswith("apsi."):
            raise PackageError(f"{cls.__name__} is a layer of your own program: a package holds Apsi's layers only "
                               "(write it with Apsi's layers, or ship your program with the weights instead)")
        made = vars(obj).get("_init_args")
        if made is not None and made[0] is cls:          # made again from the arguments it was made with
            return {"$o": f"{cls.__module__}:{cls.__qualname__}", "a": _spec(list(made[1]), arrays, depth + 1),
                    "k": _spec(dict(made[2]), arrays, depth + 1),
                    "x": {k: _spec(v, arrays, depth + 1) for k, v in vars(obj).items()
                          if k in _EXTRA and not callable(v)}}
        state = {k: _spec(v, arrays, depth + 1) for k, v in vars(obj).items() if not callable(v) or
                 isinstance(v, Layer)}
        return {"$o": f"{cls.__module__}:{cls.__qualname__}", "s": state}
    raise PackageError(f"cannot package a {cls.__name__} inside the model (functions and outside objects are not "
                       "stored: only layers, numbers, text, lists and arrays)")


def _unspec(v, arrays):
    if not isinstance(v, dict):
        return v
    if "$a" in v:
        return arrays[v["$a"]]
    if "$l" in v:
        return [_unspec(x, arrays) for x in v["$l"]]
    if "$t" in v:
        return tuple(_unspec(x, arrays) for x in v["$t"])
    if "$d" in v:
        return {k: _unspec(x, arrays) for k, x in v["$d"].items()}
    if "$dk" in v:
        return {_unspec(k, arrays): _unspec(x, arrays) for k, x in v["$dk"]}
    if "$s" in v:
        return set(_unspec(x, arrays) for x in v["$s"])
    if "$r" in v:
        return Record(**{k: _unspec(x, arrays) for k, x in v["$r"].items()})
    if "$o" in v:
        cls = _safe_class(v["$o"])
        if "a" in v:
            obj = cls(*_unspec(v["a"], arrays), **_unspec(v["k"], arrays))
            for k, x in v.get("x", {}).items():
                setattr(obj, k, _unspec(x, arrays))
            return obj
        obj = cls.__new__(cls)
        for k, x in v["s"].items():
            setattr(obj, k, _unspec(x, arrays))
        return obj
    raise PackageError("a damaged architecture in the package")


def _safe_class(name):
    """The class a package names, only when it is one of Apsi's own layers (or a part of one that Apsi marks as
    storable): a package opened from someone else never makes any other object (a process, a file, a socket)."""
    import importlib
    from .layers import Layer
    mod, _, qual = str(name).partition(":")
    if not (mod == "apsi" or mod.startswith("apsi.")) or not qual or any(p.startswith("_") and p != "__init__"
                                                                          for p in mod.split(".")[1:]):
        raise PackageError(f"refused: the package names a class outside Apsi's layers ({name})")
    try:
        obj = importlib.import_module(mod)
    except ImportError:
        raise PackageError(f"refused: no module {mod} in this Apsi") from None
    for part in qual.split("."):
        if not part.isidentifier() or part.startswith("__"):
            raise PackageError(f"refused: {name}")
        obj = getattr(obj, part, None)
        if not isinstance(obj, type):                     # only classes, never a module or a function on the way
            raise PackageError(f"refused: {name} is not one of Apsi's layers")
    if obj.__module__ != mod or obj.__qualname__ != qual:   # (a class imported into an Apsi module from elsewhere)
        raise PackageError(f"refused: {name} is not defined by Apsi")
    if not (issubclass(obj, Layer) or getattr(obj, "_packable", False)):
        raise PackageError(f"refused: {name} is not a layer (a package holds layers, numbers, text and arrays)")
    return obj


def _tree(params, arrays):
    if isinstance(params, Record):
        return {"$r": {k: _tree(v, arrays) for k, v in params.fields.items()}}
    if isinstance(params, (list, tuple)):
        return {"$l" if isinstance(params, list) else "$t": [_tree(v, arrays) for v in params]}
    if isinstance(params, dict):
        return {"$d": {str(k): _tree(v, arrays) for k, v in params.items()}}
    a = np.asarray(params.a if hasattr(params, "a") and not isinstance(params, np.ndarray) else params)
    arrays.append(np.ascontiguousarray(a))
    return {"$a": len(arrays) - 1}


def _npz(arrays):
    buf = io.BytesIO()
    np.savez(buf, **{f"a{i}": a for i, a in enumerate(arrays)})
    return buf.getvalue()


def _unnpz(raw):
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return [z[f"a{i}"] for i in range(len(z.files))]


# ============================================================================= the file
def new_signing_key():
    """A publisher's key pair: record(private=hex, public=hex). Keep the private one to yourself; give the public one
    to whoever should check that a package is yours."""
    from . import ed25519
    sk, pk = ed25519.keypair()
    return Record(private=sk.hex(), public=pk.hex())


def _key_bytes(k, what):
    b = bytes.fromhex(k) if isinstance(k, str) else bytes(k)
    if len(b) != 32:
        raise PackageError(f"{what} is 32 bytes (64 hex digits)")
    return b


def _until(expires):
    """An expiry as seconds since 1970 (UTC): a date "2027-01-31", a date and time, or a number."""
    import datetime
    if expires is None:
        return None
    if isinstance(expires, (int, float)):
        return float(expires)
    try:
        d = datetime.datetime.fromisoformat(str(expires))
    except ValueError:
        raise PackageError(f"expires={expires!r}: a date such as \"2027-01-31\"") from None
    if d.tzinfo is None:
        d = d.replace(tzinfo=datetime.timezone.utc)
    return d.timestamp()


def pack_model(path, model, params, password=None, key=None, metadata=None, public=None, sign=None, expires=None):
    """Write the model and its weights as one encrypted file. metadata: anything JSON-able, sealed with the rest;
    public: a few names / numbers anyone may read without the key (package_info); sign: the publisher's private
    signing key (new_signing_key()); expires: a date after which load_package refuses it. Returns the path."""
    if password is None and key is None:
        raise PackageError("pack_model needs password= or key= (new_key() makes a key)")
    arch, weights = [], []
    payload = json.dumps({"format": FORMAT, "model": _spec(model, arch), "params": _tree(params, weights),
                          "metadata": metadata if metadata is not None else {}, "expires": _until(expires)},
                         separators=(",", ":"), default=str).encode()
    body = struct.pack("<Q", len(payload)) + payload + _npz(arch + weights) + struct.pack("<Q", len(arch))
    salt, nonce = os.urandom(16), os.urandom(12)
    kdf = dict(SCRYPT) if key is None else None
    k_enc, k_mac = _keys(_master(password, key, salt, kdf or SCRYPT), salt)
    sealed = chacha20(k_enc, nonce, body)
    signer = None
    if sign is not None:
        from . import ed25519
        signer = ed25519.public_of(_key_bytes(sign, "the signing key")).hex()
    h = {"format": FORMAT, "version": 2 if signer else 1, "cipher": "chacha20+hmac-sha256", "salt": salt.hex(),
         "nonce": nonce.hex(), "kdf": ({"scrypt": kdf} if kdf else "key"), "public": public or {},
         "bytes": len(sealed)}
    if signer:
        h["signer"] = signer
    head = json.dumps(h, separators=(",", ":")).encode()
    mac = hmac.new(k_mac, MAGIC + struct.pack("<I", len(head)) + head + sealed, hashlib.sha256).digest()
    out = MAGIC + struct.pack("<I", len(head)) + head + sealed + mac
    if signer:
        from . import ed25519
        out += ed25519.sign(_key_bytes(sign, "the signing key"), out)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(out)
    os.replace(tmp, path)
    return str(path)


def _read(path):
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:8] != MAGIC or len(raw) < 12 + 32:
        raise PackageError(f"{path} is not an Apsi model package")
    hl = struct.unpack("<I", raw[8:12])[0]
    if 12 + hl + 32 > len(raw):
        raise PackageError(f"{path} is cut short or damaged")
    try:
        head = json.loads(raw[12:12 + hl])
    except ValueError:
        raise PackageError(f"{path}: a damaged header") from None
    if not isinstance(head, dict) or head.get("format") != FORMAT:
        raise PackageError(f"{path} is not an Apsi model package")
    return raw, head, hl


def _signature_ok(raw, head):
    """None for an unsigned package; True / False: the publisher's signature over everything before it."""
    signer = head.get("signer")
    if not signer:
        return None
    from . import ed25519
    try:
        return len(raw) > SIG and ed25519.verify(bytes.fromhex(signer), raw[:-SIG], raw[-SIG:])
    except ValueError:
        return False


def package_info(path):
    """What anyone can read without the key; signer / signed: the publisher's public key and whether the file is
    exactly as they signed it."""
    raw, head, _ = _read(path)
    return Record(format=head["format"], version=head["version"], cipher=head["cipher"],
                  password=isinstance(head["kdf"], dict), public=head.get("public", {}), bytes=len(raw),
                  signer=head.get("signer"), signed=_signature_ok(raw, head))


class Packaged:
    """A model opened from a package: predict(x) runs it (NumPy by default; backend="gpu" on a card)."""

    def __init__(self, model, params, metadata):
        self.model, self.params, self.metadata = model, params, metadata

    def predict(self, x, backend="numpy", **kw):
        from . import layers as L
        return L.predict(self.model, self.params, x, backend=backend, **kw)

    def __call__(self, x, **kw):
        return self.predict(x, **kw)

    def describe(self):
        return self.model.describe() if hasattr(self.model, "describe") else type(self.model).__name__


def load_package(path, password=None, key=None, signer=None):
    """Open a package (the same password or key it was packed with). A wrong key or a changed byte is refused
    before anything is decoded. signer: the publisher's public key: the package must be signed by it."""
    raw, head, hl = _read(path)
    ok = _signature_ok(raw, head)
    if ok is False:
        raise PackageError("the publisher's signature does not match: the package was changed")
    if signer is not None:
        want = _key_bytes(signer, "signer").hex()
        if ok is None:
            raise PackageError("the package is not signed (signer= asks for a signed one)")
        if head["signer"] != want:
            raise PackageError("the package is signed by someone else")
    if ok:
        raw = raw[:-SIG]
    salt, nonce = bytes.fromhex(head["salt"]), bytes.fromhex(head["nonce"])
    kdf = head["kdf"]["scrypt"] if isinstance(head["kdf"], dict) else SCRYPT
    if not isinstance(head["kdf"], dict) and key is None:
        raise PackageError("this package was sealed with a key: give key=")
    k_enc, k_mac = _keys(_master(password, key, salt, kdf), salt)
    sealed, mac = raw[12 + hl:-32], raw[-32:]
    want = hmac.new(k_mac, raw[:12 + hl] + sealed, hashlib.sha256).digest()
    if not hmac.compare_digest(want, mac):
        raise PackageError("wrong password / key, or the package was changed")
    body = chacha20(k_enc, nonce, sealed)
    n = struct.unpack("<Q", body[:8])[0]
    doc = json.loads(body[8:8 + n])
    if doc.get("expires") is not None:
        import time
        if time.time() > float(doc["expires"]):
            raise PackageError("this package has expired")
    narch = struct.unpack("<Q", body[-8:])[0]
    arrays = _unnpz(body[8 + n:-8])
    arch, weights = arrays[:narch], arrays[narch:]
    model = _unspec(doc["model"], arch)
    params = _unspec(doc["params"], weights)
    pk = Packaged(model, params, doc.get("metadata", {}))
    pk.signer = head.get("signer")
    return pk


# ============================================================================= watermarks in the weights
def _marked_leaves(params, min_size):
    """(index in tree order, array) of every weight matrix big enough to carry the mark."""
    from .values import tree_leaves
    out = []
    for i, a in enumerate(tree_leaves(params)):
        a_ = np.asarray(a.a if hasattr(a, "a") and not isinstance(a, np.ndarray) else a)
        if a_.dtype.kind == "f" and a_.ndim >= 2 and a_.size >= min_size:
            out.append((i, a_))
    return out


def _mark_key(key):
    if isinstance(key, (bytes, bytearray)) and len(key) == 32:
        return bytes(key)
    k = str(key)
    if len(k) == 64:
        try:
            return bytes.fromhex(k)
        except ValueError:
            pass
    if not k:
        raise PackageError("the watermark key is empty")
    return hashlib.sha256(k.encode()).digest()


def _pattern(key, mark, i, shape):
    """±1 for every weight of leaf i, from the owner's key and the mark (HMAC-SHA256 seeds the generator)."""
    k = _mark_key(key)
    seed = hmac.new(k, f"apsi-watermark|{mark}|{i}|{tuple(shape)}".encode(), hashlib.sha256).digest()
    rng = np.random.default_rng(int.from_bytes(seed[:16], "little"))
    return rng.integers(0, 2, size=shape, dtype=np.int8).astype(np.float32) * 2.0 - 1.0


def watermark(params, key, mark, strength=0.002, min_size=256):
    """The weights with `mark` (a text: a buyer, a download id) spread over every weight matrix: each weight moves by
    strength x its matrix's spread, in a direction only `key` (64 hex digits, or any text) can tell. Returns the
    new tree (the given one is not changed). The default moves weights by 0.2 % of their spread.

    Checking with the unmarked weights (watermark_check(..., reference=)) finds the mark in any model; without
    them the margin is about strength x sqrt(weights) standard deviations: enough from about 10 M weights at the
    default (a 1 B model: 60), or raise strength for a small model."""
    from .values import tree_leaves, tree_map
    strength = float(strength)
    chosen = dict(_marked_leaves(params, int(min_size)))
    if not chosen:
        raise PackageError(f"watermark: no weight matrix with {min_size} weights or more to carry the mark")
    it = iter(range(len(tree_leaves(params))))

    def mark_leaf(a):
        i = next(it)
        if i not in chosen:
            return a
        w = chosen[i].astype(np.float64)
        sd = float(w.std()) or 1.0
        return (w + strength * sd * _pattern(key, mark, i, w.shape)).astype(chosen[i].dtype)
    return tree_map(mark_leaf, params)


def watermark_check(params, key, marks, min_size=256, threshold=6.0, reference=None):
    """Which of `marks` these weights carry: record(found=the mark or none, scores={mark: z}, threshold, weights).
    z is how many standard deviations the weights lean toward that mark's pattern: about 0 (|z| < 4) for weights
    that never carried it, large for weights that did, also after fine-tuning or added noise. A found mark has z
    above threshold (6: one chance in a billion of a false match) and is the highest. reference: the weights before
    any mark (kept by the owner): the check then reads only what changed, and finds a mark in a model of any size."""
    leaves = _marked_leaves(params, int(min_size))
    if reference is not None:
        ref = dict(_marked_leaves(reference, int(min_size)))
        if set(ref) != {i for i, _ in leaves} or any(ref[i].shape != a.shape for i, a in leaves):
            raise PackageError("watermark_check: reference= is not the same model as the weights checked")
        leaves = [(i, a.astype(np.float64) - ref[i].astype(np.float64)) for i, a in leaves]
    marks = [marks] if isinstance(marks, (str, int)) else list(marks)
    total = sum(a.size for _, a in leaves)
    scores = {}
    for m in marks:
        num, den = 0.0, 0.0
        for i, a in leaves:
            x = a.astype(np.float64) - (0.0 if reference is not None else float(a.mean()))
            num += float((x * _pattern(key, m, i, a.shape)).sum())
            den += float((x * x).sum())
        scores[m] = num / math.sqrt(den) if den > 0 else 0.0
    best = max(scores, key=scores.get) if scores else None
    found = best if best is not None and scores[best] >= float(threshold) else None
    return Record(found=found, scores=scores, threshold=float(threshold), weights=total)


# ============================================================================= a library around a package
_LIB_INIT = '''"""{name}: a trained model (made with Apsi). load(...) opens it, predict(x) runs it."""
import os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_PKG = _os.path.join(_HERE, "model.apsipkg")
_KEY = {key!r}
_SIGNER = {signer!r}
_model = None


def load(password=None, key=None):
    """Open the model (once): the password or key it was sealed with{embedded}. A package that is not exactly as its
    publisher signed it is refused."""
    global _model
    from apsi.modelpack import load_package
    _model = load_package(_PKG, password=password, key=key if key is not None else _KEY, signer=_SIGNER)
    return _model


def predict(x, **kw):
    """The model's output for x (load() first, unless the key is inside the library)."""
    if _model is None:
        load()
    return _model.predict(x, **kw)


def info():
    from apsi.modelpack import package_info
    return package_info(_PKG)


def as_torch():
    """The model as a PyTorch module (inference): module(x) takes and gives torch tensors, on the device of x."""
    import numpy as np
    import torch

    class Model(torch.nn.Module):
        def forward(self, x):
            with torch.no_grad():
                y = predict(x.detach().cpu().numpy())
            return torch.from_numpy(np.ascontiguousarray(np.asarray(y, dtype=np.float32))).to(x.device)
    if _model is None:
        load()
    return Model()
'''


def build_library(package, out_dir, name, embed_key=None, signer=None):
    """A Python library folder out_dir/name holding the package and load / predict / info / as_torch (a PyTorch
    module). Only the Apsi runtime is needed to use it (pip install apsi): never the program that trained the model.
    embed_key: put this key in the library (anyone with the library can then run the model: use it for convenience,
    not for secrecy). signer: the publisher's public key, checked every time the library opens the package (by
    default the signer of a signed package)."""
    import re
    import shutil
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(name)):
        raise PackageError("the library's name: letters, digits and _ (a Python module name)")
    info = package_info(package)                                           # a package, or a clear error
    if info.signed is False:
        raise PackageError("the package's signature does not match: it was changed after it was signed")
    signer = _key_bytes(signer, "signer").hex() if signer is not None else info.signer
    d = os.path.join(str(out_dir), str(name))
    os.makedirs(d, exist_ok=True)
    shutil.copyfile(package, os.path.join(d, "model.apsipkg"))
    with open(os.path.join(d, "__init__.py"), "w", encoding="utf-8") as f:
        f.write(_LIB_INIT.format(name=name, key=embed_key, signer=signer,
                                 embedded=" (the key is inside this library)" if embed_key else ""))
    with open(os.path.join(str(out_dir), "pyproject.toml"), "w", encoding="utf-8") as f:
        f.write(f'[project]\nname = "{name}"\nversion = "1.0.0"\ndependencies = ["apsi"]\n\n'
                f'[tool.setuptools]\npackages = ["{name}"]\n\n[tool.setuptools.package-data]\n'
                f'{name} = ["model.apsipkg"]\n\n[build-system]\nrequires = ["setuptools>=61"]\n'
                f'build-backend = "setuptools.build_meta"\n')
    return d


def names():
    return dict(pack_model=pack_model, load_package=load_package, package_info=package_info,
                build_library=build_library, new_key=new_key, new_signing_key=new_signing_key, watermark=watermark,
                watermark_check=watermark_check)


def cmd_package(args):
    from .errors import ApsiError
    try:
        if args.action == "info":
            i = package_info(args.file)
            print(f"{args.file}: {i.format} v{i.version}, {i.cipher}, {'password' if i.password else 'key'}, "
                  f"{i.bytes:,} bytes")
            if i.signer:
                print(f"  signed by {i.signer}: " + ("the file is as signed" if i.signed else
                                                     "THE SIGNATURE DOES NOT MATCH (changed after signing)"))
            for k, v in (i.public or {}).items():
                print(f"  {k}: {v}")
        elif args.action == "lib":
            if not args.name:
                raise PackageError("lib needs a name: apsi package lib MODEL.apsipkg NAME [--out DIR]")
            d = build_library(args.file, args.out, args.name, embed_key=args.embed_key)
            print(f"wrote {d} (pip install {args.out} or put {args.name} next to your program; "
                  f"it needs only Apsi: pip install apsi)")
        elif args.action == "key":
            print(new_key())
    except (ApsiError, OSError) as e:
        print(f"error: {e}")
        return 1
    return 0


def add_parser(sub):
    p = sub.add_parser("package", help="sealed model packages: info, a library around one (lib), a new key")
    p.add_argument("action", choices=["info", "lib", "key"])
    p.add_argument("file", nargs="?")
    p.add_argument("name", nargs="?")
    p.add_argument("--out", default="dist", help="lib: the folder to write the library to (default dist)")
    p.add_argument("--embed-key", help="lib: put this key inside the library (convenient, not secret)")
    p.set_defaults(fn=cmd_package)
