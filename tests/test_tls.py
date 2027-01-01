"""Apsi's own TLS 1.3 (apsi/aot/rt/apsi_tls.c), loaded with ANX in this process: known answers for the cryptography,
its client against OpenSSL's s_server and Python's ssl against its server, and the two against each other."""
import ctypes as C
import hashlib
import hmac
import os
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
P, S, I, V = C.c_char_p, C.c_size_t, C.c_int, C.c_void_p
_L = []


def lib():
    if not _L:
        from apsi.anxld import inproc
        _L.append(inproc.load_c(os.path.join(HERE, "tls", "tls_harness.c")))
    return _L[0]


def F(name, res, *args):
    return C.CFUNCTYPE(res, *args)(lib().address(name))


class Crypto(unittest.TestCase):
    def test_hashes_and_hmac(self):
        sha, hm = F("tt_sha", None, I, P, S, P), F("tt_hmac", None, I, P, S, P, S, P)
        for n in (0, 55, 56, 64, 111, 112, 128, 1000):
            m = os.urandom(n)
            for hid, name, ln in ((0, "sha256", 32), (1, "sha384", 48), (2, "sha512", 64)):
                o = C.create_string_buffer(64)
                sha(hid, m, n, o)
                self.assertEqual(o.raw[:ln], hashlib.new(name, m).digest())
                k = os.urandom(n % 150)
                hm(hid, k, len(k), m, n, o)
                self.assertEqual(o.raw[:ln], hmac.new(k, m, name).digest())

    def test_aead_and_x25519(self):
        gcm = F("tt_gcm", I, P, I, P, P, S, P, S, P, P, I)
        key, iv = bytes.fromhex("feffe9928665731c6d6a8f9467308308"), bytes.fromhex("cafebabefacedbaddecaf888")
        pt = bytes.fromhex("d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39")
        aad = bytes.fromhex("feedfacedeadbeeffeedfacedeadbeefabaddad2")
        out, tag = C.create_string_buffer(len(pt)), C.create_string_buffer(16)
        gcm(key, 128, iv, aad, len(aad), pt, len(pt), out, tag, 1)
        self.assertEqual(tag.raw.hex(), "5bc94fbc3221a5db94fae95ae7121a47")
        cha = F("tt_chacha", I, P, P, P, S, P, S, P, P, I)
        k, nonce = bytes(range(0x80, 0xa0)), bytes.fromhex("070000004041424344454647")
        aad = bytes.fromhex("50515253c0c1c2c3c4c5c6c7")
        pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
              b"sunscreen would be it.")
        out, tag = C.create_string_buffer(len(pt)), C.create_string_buffer(16)
        cha(k, nonce, aad, len(aad), pt, len(pt), out, tag, 1)
        self.assertEqual(tag.raw.hex(), "1ae10b594f09e26a7e902ecbd0600691")
        x = F("tt_x25519", None, P, P, P)
        o = C.create_string_buffer(32)
        x(o, bytes.fromhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
          bytes.fromhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c"))
        self.assertEqual(o.raw.hex(), "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552")


@unittest.skipUnless(shutil.which("openssl"), "openssl makes the test certificates and the peer")
class Handshakes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        keys = {"ec": ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-256"], "rsa": ["-newkey", "rsa:2048"],
                "ec384": ["-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:P-384"]}
        cas = []
        for kind, k in keys.items():
            j = lambda n: os.path.join(cls.d, n)  # noqa: E731
            run = lambda *a: subprocess.run(["openssl", *a], check=True, capture_output=True)  # noqa: E731
            run("req", "-x509", *k, "-nodes", "-keyout", j(f"ca_{kind}.key"), "-out", j(f"ca_{kind}.pem"), "-days", "3",
                "-subj", f"/CN=Test CA {kind}", "-addext", "basicConstraints=critical,CA:TRUE",
                "-addext", "keyUsage=critical,keyCertSign")
            run("req", *k, "-nodes", "-keyout", j(f"{kind}.key"), "-out", j(f"{kind}.csr"), "-subj", "/CN=localhost")
            with open(j("ext.cnf"), "w") as fh:
                fh.write("subjectAltName=DNS:localhost\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature\n")
            run("x509", "-req", "-in", j(f"{kind}.csr"), "-CA", j(f"ca_{kind}.pem"), "-CAkey", j(f"ca_{kind}.key"),
                "-CAcreateserial", "-out", j(f"{kind}.pem"), "-days", "2", "-extfile", j("ext.cnf"))
            cas.append(open(j(f"ca_{kind}.pem")).read())
        cls.cas = os.path.join(cls.d, "cas.pem")
        with open(cls.cas, "w") as fh:
            fh.write("".join(cas))
        os.environ["APSI_CA_FILE"] = cls.cas
        cls.cl = F("tt_client", V, P, I, P)
        cls.feed, cls.out = F("tt_feed", None, V, P, S), F("tt_out", S, V, P, S)
        cls.st, cls.err = F("tt_state", I, V), F("tt_err", P, V)
        cls.wr, cls.rd = F("tt_write", I, V, P, S), F("tt_read", S, V, P, S)
        cls.creds, cls.sv = F("tt_creds", P, P, P), F("tt_server", V)

    def client_over(self, port, host="localhost"):
        s = socket.create_connection(("127.0.0.1", port))
        s.settimeout(5)
        t = self.cl(host.encode(), 1, None)
        b = C.create_string_buffer(1 << 16)
        got, sent = b"", False
        try:
            while True:
                k = self.out(t, b, len(b))
                if k:
                    s.sendall(b.raw[:k])
                    continue
                if self.st(t) == 10:
                    return "ERR " + self.err(t).decode()
                if self.st(t) == 8 and not sent:
                    self.wr(t, b"GET / HTTP/1.0\r\n\r\n", 18)
                    sent = True
                    continue
                data = s.recv(65536)
                if not data:
                    break
                self.feed(t, data, len(data))
                k = self.rd(t, b, len(b))
                got += b.raw[:k]
        except socket.timeout:
            pass
        finally:
            s.close()
        return got

    def s_server(self, kind, *extra, version="-tls1_3"):
        with socket.socket() as s0:
            s0.bind(("127.0.0.1", 0))
            port = s0.getsockname()[1]
        p = subprocess.Popen(["openssl", "s_server", "-accept", str(port), "-cert", os.path.join(self.d, f"{kind}.pem"),
                              "-key", os.path.join(self.d, f"{kind}.key"), "-www", version, *extra],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        return p, port

    def test_client_against_openssl(self):
        for kind, extra in (("ec", ()), ("rsa", ()), ("ec384", ()), ("ec", ("-ciphersuites", "TLS_CHACHA20_POLY1305_SHA256")),
                            ("rsa", ("-ciphersuites", "TLS_AES_256_GCM_SHA384")), ("ec", ("-groups", "P-256"))):
            p, port = self.s_server(kind, *extra)
            try:
                got = self.client_over(port)
                self.assertTrue(isinstance(got, bytes) and got.startswith(b"HTTP/1.0 200 ok"), (kind, extra, got))
                bad = self.client_over(port, "127.0.0.2.example")      # (the certificate names localhost only)
                self.assertIn("does not name this host", bad)
            finally:
                p.terminate()
                p.wait()

    def test_client_against_openssl_tls12(self):
        for kind, extra in (("ec", ()), ("rsa", ()), ("ec384", ()),
                            ("ec", ("-cipher", "ECDHE-ECDSA-CHACHA20-POLY1305")), ("rsa", ("-cipher", "ECDHE-RSA-CHACHA20-POLY1305")),
                            ("rsa", ("-cipher", "ECDHE-RSA-AES256-GCM-SHA384")), ("ec", ("-cipher", "ECDHE-ECDSA-AES128-GCM-SHA256")),
                            ("ec", ("-groups", "P-256")), ("rsa", ("-groups", "P-384")),
                            ("rsa", ("-sigalgs", "RSA-PSS+SHA256"))):
            p, port = self.s_server(kind, *extra, version="-tls1_2")
            try:
                got = self.client_over(port)
                self.assertTrue(isinstance(got, bytes) and got.startswith(b"HTTP/1.0 200 ok"), (kind, extra, got))
                self.assertIn(b"TLSv1.2", got)
                bad = self.client_over(port, "127.0.0.2.example")
                self.assertIn("does not name this host", bad)
            finally:
                p.terminate()
                p.wait()

    def test_server_against_python(self):
        self.serve_python(ssl.TLSVersion.TLSv1_3)

    def test_server_against_python_tls12(self):
        self.serve_python(ssl.TLSVersion.TLSv1_2)
        for cipher in ("ECDHE-RSA-CHACHA20-POLY1305", "ECDHE-RSA-AES256-GCM-SHA384"):
            self.serve_python(ssl.TLSVersion.TLSv1_2, ("rsa",), cipher)

    def serve_python(self, version, kinds=("ec", "rsa", "ec384"), cipher=None):
        for kind in kinds:
            self.assertEqual(self.creds(os.path.join(self.d, f"{kind}.pem").encode(),
                                        os.path.join(self.d, f"{kind}.key").encode()), b"")
            ls = socket.socket()
            ls.bind(("127.0.0.1", 0))
            ls.listen(1)
            res = []

            def serve():
                c, _ = ls.accept()
                c.settimeout(5)
                t = self.sv()
                b = C.create_string_buffer(1 << 16)
                got = b""
                while b"\r\n\r\n" not in got:
                    data = c.recv(65536)
                    if not data:
                        break
                    self.feed(t, data, len(data))
                    k = self.rd(t, b, len(b))
                    got += b.raw[:k]
                    if b"\r\n\r\n" in got:
                        msg = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi"
                        self.wr(t, msg, len(msg))
                    while True:
                        k = self.out(t, b, len(b))
                        if not k:
                            break
                        c.sendall(b.raw[:k])
                res.append(self.st(t))
                c.close()
            th = threading.Thread(target=serve)
            th.start()
            ctx = ssl.create_default_context(cafile=self.cas)
            ctx.minimum_version = version
            ctx.maximum_version = version
            if cipher:
                ctx.set_ciphers(cipher)
            with socket.create_connection(ls.getsockname()) as s, ctx.wrap_socket(s, server_hostname="localhost") as ss:
                self.assertEqual(ss.version(), "TLSv1.3" if version == ssl.TLSVersion.TLSv1_3 else "TLSv1.2")
                ss.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
                data = b""
                while True:
                    d = ss.recv(4096)
                    if not d:
                        break
                    data += d
            th.join()
            ls.close()
            self.assertTrue(data.endswith(b"\r\n\r\nhi"), (kind, data))


if __name__ == "__main__":
    unittest.main()
