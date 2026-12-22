"""use netgame: networking for real-time online games over UDP (docs/NETGAME.md).

    let server = netgame.host(7777, max_players=32, key=secret, game="my game")
    let client = netgame.connect("example.org", 7777, key=secret, game="my game")
    for ev in client.update():          # ("connect", peer) / ("disconnect", peer) / ("message", peer, data, reliable)
    client.send(0, data, reliable=true)
    server.broadcast(state, reliable=false)

The protocol is C (apsi_netgame.c, with apsi_pqc.c for the hybrid X25519 + ML-KEM key exchange and
ChaCha20-Poly1305), the same code compiled programs use."""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys

from .errors import RuntimeErr

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    import pkgutil
    from .compile_cache import cache_dir
    names = ("apsi_netgamelib.c", "apsi_pqc.c", "apsi_netgame.c")
    srcs = {n: pkgutil.get_data("apsi", "aot/rt/" + n) for n in names}
    h = hashlib.sha256()
    for n in names:
        h.update(srcs[n])
    tag = h.hexdigest()[:16]
    d = os.path.join(cache_dir(), "netgame")
    os.makedirs(d, exist_ok=True)
    sd = os.path.join(d, "src-" + tag)
    if not os.path.isdir(sd):
        os.makedirs(sd + ".tmp", exist_ok=True)
        for n in names:
            with open(os.path.join(sd + ".tmp", n), "wb") as fh:
                fh.write(srcs[n])
        try:
            os.replace(sd + ".tmp", sd)
        except OSError:
            pass
    from .anxld.inproc import host_library
    L = host_library(os.path.join(sd, "apsi_netgamelib.c"), "netgame")       # (ANX: no C compiler)
    if L is not None:
        return _setup(L)
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    path = os.path.join(d, f"apsi_netgame-{tag}{ext}")
    if not os.path.exists(path):
        try:                                                  # the compiler apsi build uses (APSI_CC, Apsi's
            from .aot.toolchain import find                   # own toolchain, then the system's)
            cc = find()
        except Exception:                                     # noqa: BLE001 - none: the message below
            cc = None
        if cc is None:
            raise RuntimeErr("netgame: a C compiler is needed once to build the network runtime")
        tmp = path + f".{os.getpid()}.tmp"
        cmd = [cc, "-O2", "-shared", "-fPIC", "-o", tmp, os.path.join(sd, "apsi_netgamelib.c")]
        if sys.platform == "win32":
            cmd += ["-lws2_32", "-lbcrypt"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeErr("netgame: building the network runtime failed: " + r.stderr[-400:])
        os.replace(tmp, path)
    return _setup(ctypes.CDLL(path))


def _setup(L):
    global _lib
    P, i32, sz = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t
    L.ng_open.argtypes = [i32, ctypes.c_char_p, i32, i32, ctypes.c_char_p, P]
    L.ng_open.restype = i32
    L.ng_update.argtypes = [i32]
    L.ng_send.argtypes = [i32, i32, i32, ctypes.c_char_p, sz]
    L.ng_next.argtypes = [i32, P, P, P, P, sz]
    L.ng_peek_len.argtypes = [i32]
    L.ng_stats.argtypes = [i32, i32, P, P, P, P]
    L.ng_connected.argtypes = [i32, i32]
    L.ng_kick.argtypes = [i32, i32]
    L.ng_close.argtypes = [i32]
    L.ng_port.argtypes = [i32]
    L.ng_error.restype = ctypes.c_char_p
    L.ng_delta_bound.argtypes = [sz]
    L.ng_delta_bound.restype = sz
    L.ng_delta.argtypes = [ctypes.c_char_p, sz, ctypes.c_char_p, sz, P, sz]
    L.ng_delta.restype = ctypes.c_long
    L.ng_undelta.argtypes = [ctypes.c_char_p, sz, ctypes.c_char_p, sz, P, sz]
    L.ng_undelta.restype = ctypes.c_long
    _lib = L
    return L


def _err():
    return (_lib.ng_error() or b"").decode(errors="replace")


def _bytes(x, what):
    if isinstance(x, (bytes, bytearray, memoryview)):
        return bytes(x)
    if isinstance(x, str):
        return x.encode("utf-8")
    raise RuntimeErr(f"netgame: {what} is Bytes or a Str, not {type(x).__name__}")


def _key(key):
    if key is None:
        return None
    k = _bytes(key, "key")
    # any length: the 32 bytes used are SHA3-256 of it (a passphrase or 32 random bytes)
    return (ctypes.c_uint8 * 32)(*hashlib.sha3_256(k).digest())


class Endpoint:
    def __init__(self, server, host, port, max_players, key, game, interp):
        if interp is not None:
            from .security import check_net, check_listen
            (check_listen if server else check_net)(interp, host or "0.0.0.0", port,
                                                    "netgame.host() (listening)" if server else "netgame.connect()")
        L = _load()
        self.server = server
        self.id = L.ng_open(1 if server else 0, (host or "").encode(), int(port), int(max_players),
                            str(game).encode(), _key(key))
        if self.id <= 0:
            raise RuntimeErr(f"netgame.{'host' if server else 'connect'}: {_err()}")
        self._buf = ctypes.create_string_buffer(1 << 16)

    def update(self):
        """receive and answer everything waiting, send what is due; the events since the last call:
        ("connect", peer), ("disconnect", peer), ("message", peer, data, reliable)"""
        L = _lib
        if self.id <= 0:
            return []
        L.ng_update(self.id)
        out = []
        k, p, r = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        while True:
            need = L.ng_peek_len(self.id)
            if need < 0:
                break
            if need > len(self._buf):
                self._buf = ctypes.create_string_buffer(need)
            n = L.ng_next(self.id, ctypes.byref(k), ctypes.byref(p), ctypes.byref(r), self._buf, len(self._buf))
            if k.value == 1:
                out.append(("connect", p.value))
            elif k.value == 2:
                out.append(("disconnect", p.value))
            else:
                out.append(("message", p.value, self._buf.raw[:n], bool(r.value)))
        return out

    def send(self, peer, data, reliable=True):
        """to one player (a client's peer is 0: the server); reliable: arrives, once, in order, any size"""
        b = _bytes(data, "data")
        if _lib.ng_send(self.id, int(peer), 1 if reliable else 0, b, len(b)) != 0:
            raise RuntimeErr(f"netgame.send: {_err()}")

    def broadcast(self, data, reliable=True, skip=None):
        b = _bytes(data, "data")
        for peer in self.players():
            if peer != skip and _lib.ng_send(self.id, peer, 1 if reliable else 0, b, len(b)) != 0:
                raise RuntimeErr(f"netgame.broadcast: {_err()}")

    def players(self):
        n = 256 if self.server else 1
        return [p for p in range(n) if _lib.ng_connected(self.id, p)]

    def connected(self, peer=0):
        return bool(_lib.ng_connected(self.id, int(peer)))

    def stats(self, peer=0):
        """{"rtt_ms", "loss", "sent", "received"} (bytes)"""
        a, b, c, d = (ctypes.c_double() for _ in range(4))
        _lib.ng_stats(self.id, int(peer), ctypes.byref(a), ctypes.byref(b), ctypes.byref(c), ctypes.byref(d))
        return {"rtt_ms": a.value, "loss": b.value, "sent": int(c.value), "received": int(d.value)}

    def kick(self, peer):
        _lib.ng_kick(self.id, int(peer))

    def port(self):
        return _lib.ng_port(self.id)

    def close(self):
        if self.id > 0 and _lib is not None:
            _lib.ng_close(self.id)
        self.id = 0

    def __del__(self):
        try:
            self.close()
        except Exception:                                   # noqa: BLE001
            pass


def delta(base, current):
    """current as its difference to base (a state the other side already has): small when little changed"""
    L = _load()
    b, c = _bytes(base, "base"), _bytes(current, "current")
    out = ctypes.create_string_buffer(L.ng_delta_bound(len(c)))
    n = L.ng_delta(b, len(b), c, len(c), out, len(out))
    if n < 0:
        raise RuntimeErr("netgame.delta: failed")
    return out.raw[:n]


def undelta(base, d):
    L = _load()
    b, dd = _bytes(base, "base"), _bytes(d, "delta")
    size = 1 << 20
    while True:
        out = ctypes.create_string_buffer(size)
        n = L.ng_undelta(b, len(b), dd, len(dd), out, len(out))
        if n >= 0:
            return out.raw[:n]
        if size >= 1 << 30:
            raise RuntimeErr("netgame.undelta: not a delta of this base")
        size *= 8


def module(interp=None):
    def host(port, max_players=32, key=None, game="apsi", address=""):
        return Endpoint(True, address, port, max_players, key, game, interp)

    def connect(host_, port, key=None, game="apsi"):
        return Endpoint(False, host_, port, 1, key, game, interp)

    return {"host": host, "connect": connect, "delta": delta, "undelta": undelta}
