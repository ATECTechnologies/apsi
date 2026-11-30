"""A tiny MySQL server speaking enough of the protocol to test clients: handshake (native / caching_sha2 full
authentication with RSA / an authentication switch), COM_QUERY echoing the SQL it received, a typed result set,
an OK with affected rows and insert id, an error, COM_PING and COM_QUIT."""
import hashlib, os, socket, struct, threading
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization

KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
PEM = KEY.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)

def lenenc(n):
    if n < 251: return bytes([n])
    if n < 65536: return b"\xfc" + struct.pack("<H", n)
    if n < 1 << 24: return b"\xfd" + struct.pack("<I", n)[:3]
    return b"\xfe" + struct.pack("<Q", n)
def lstr(b): return lenenc(len(b)) + b

class Conn:
    def __init__(self, s, mode, password):
        self.s, self.mode, self.pw, self.seq = s, mode, password, 0
    def recv(self, n):
        b = b""
        while len(b) < n:
            c = self.s.recv(n - len(b))
            if not c: raise EOFError
            b += c
        return b
    def read(self):
        h = self.recv(4); n = h[0] | h[1] << 8 | h[2] << 16; self.seq = (h[3] + 1) & 255
        return self.recv(n)
    def write(self, p):
        self.s.sendall(struct.pack("<I", len(p))[:3] + bytes([self.seq]) + p); self.seq = (self.seq + 1) & 255
    def ok(self, affected=0, insert_id=0): self.write(b"\x00" + lenenc(affected) + lenenc(insert_id) + struct.pack("<HH", 2, 0))
    def err(self, code, msg): self.write(b"\xff" + struct.pack("<H", code) + b"#42000" + msg.encode())
    def coldef(self, name, typ, charset=45):
        return b"".join(lstr(x) for x in [b"def", b"db", b"t", b"t", name.encode(), name.encode()]) + b"\x0c" + struct.pack("<HIBHB", charset, 255, typ, 0, 0) + b"\x00\x00"
    def result(self, cols, rows):
        self.write(lenenc(len(cols)))
        for name, typ, cs in cols: self.write(self.coldef(name, typ, cs))
        for r in rows: self.write(b"".join(b"\xfb" if v is None else lstr(v) for v in r))
        self.write(b"\xfe" + lenenc(0) + lenenc(0) + struct.pack("<HH", 2, 0))
    def run(self):
        nonce = os.urandom(20).replace(b"\0", b"\1")
        plugin = b"mysql_native_password" if self.mode == "native" else b"caching_sha2_password"
        caps = 0x200 | 0x8000 | 0x80000 | 0x200000 | 0x1000000 | 0x10000 | 0x20000 | 8 | 2 | 1 | 4 | 0x2000
        hs = (b"\x0a" + b"8.0.99-fake\0" + struct.pack("<I", 7) + nonce[:8] + b"\0" + struct.pack("<H", caps & 0xFFFF)
              + bytes([45]) + struct.pack("<H", 2) + struct.pack("<H", caps >> 16) + bytes([21]) + b"\0" * 10 + nonce[8:] + b"\0" + plugin + b"\0")
        self.write(hs)
        p = self.read()
        i = 32; user = p[i:p.index(b"\0", i)]; i = p.index(b"\0", i) + 1
        alen = p[i]; auth = p[i + 1:i + 1 + alen]
        if self.mode == "native":
            p1 = hashlib.sha1(self.pw.encode()).digest(); p3 = hashlib.sha1(nonce + hashlib.sha1(p1).digest()).digest()
            good = auth == bytes(a ^ b for a, b in zip(p1, p3))
        elif self.mode == "switch":
            n2 = os.urandom(20).replace(b"\0", b"\1")
            self.write(b"\xfe" + b"mysql_native_password\0" + n2 + b"\0")
            a2 = self.read()
            p1 = hashlib.sha1(self.pw.encode()).digest(); p3 = hashlib.sha1(n2 + hashlib.sha1(p1).digest()).digest()
            good = a2 == bytes(a ^ b for a, b in zip(p1, p3))
        else:
            self.write(b"\x01\x04")
            if self.read() != b"\x02": raise EOFError
            self.write(b"\x01" + PEM)
            enc = self.read()
            plain = KEY.decrypt(enc, padding.OAEP(mgf=padding.MGF1(hashes.SHA1()), algorithm=hashes.SHA1(), label=None))
            pw = bytes(b ^ nonce[k % len(nonce)] for k, b in enumerate(plain))
            good = pw == self.pw.encode() + b"\0"
        if not good:
            self.err(1045, "Access denied for user"); return
        self.ok()
        while True:
            self.seq = 0
            p = self.read()
            if p[0] == 0x01: return
            if p[0] == 0x0E: self.ok(); continue
            sql = p[1:].decode()
            if sql == "select types":
                self.result([("i", 3, 63), ("f", 5, 63), ("d", 246, 63), ("s", 253, 45), ("n", 3, 63), ("j", 245, 63), ("t", 12, 63), ("b", 252, 63)],
                            [[b"42", b"2.5", b"9.95", "héllo".encode(), None, b'{"a": [1, 2]}', b"2024-01-02 03:04:05", b"\x00\x01"]])
            elif sql.startswith("insert"):
                self.ok(2, 7)
            elif sql == "bad":
                self.err(1064, "You have an error in your SQL syntax")
            elif sql in ("start transaction", "commit", "rollback", "begin"):
                self.ok()
            else:
                self.result([("sql", 253, 45)], [[sql.encode()]])

def serve(port, mode, password):
    L = socket.socket(); L.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); L.bind(("127.0.0.1", port)); L.listen(8)
    def loop():
        while True:
            s, _ = L.accept()
            def one(s=s):
                try: Conn(s, mode, password).run()
                except Exception: pass
                finally: s.close()
            threading.Thread(target=one, daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()
    return L
