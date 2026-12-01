"""Sealed model packages and the libraries built around them."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from apsi import layers as L, modelpack as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Cipher(unittest.TestCase):
    def test_rfc8439_vector(self):
        """RFC 8439, 2.4.2: the sunscreen test vector, both the C path (when installed) and the NumPy path."""
        key, nonce = bytes(range(32)), bytes.fromhex("000000000000004a00000000")
        pt = (b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, "
              b"sunscreen would be it.")
        want = ("6e2e359a2568f98041ba0728dd0d6981e97e7aec1d4360c20a27afccfd9fae0bf91b65c5524733ab8f593dabcd62b3571639"
                "d624e65152ab8f530c359f0861d807ca0dbf500d6a6156a38e088a22b65e52bc514d16ccf806818ce91ab77937365af90bbf"
                "74a35be6b40b8eedf2785e42874d")
        self.assertEqual(P.chacha20(key, nonce, pt, 1).hex(), want)
        blocks = P._chacha_blocks(key, nonce, 1, 2)
        ks = np.frombuffer(blocks, np.uint8)[:len(pt)]
        self.assertEqual((np.frombuffer(pt, np.uint8) ^ ks).tobytes().hex(), want)


class Packages(unittest.TestCase):
    def models(self):
        rng = np.random.default_rng(0)
        mlp = L.Sequential([L.Linear(6, 16), L.Activation("gelu"), L.LayerNorm(16), L.Linear(16, 3)])
        lm = L.transformer_lm(50, d=32, heads=4, layers=2, context=16)
        return [(mlp, rng.normal(size=(5, 6))), (lm, rng.integers(0, 50, (2, 16)))]

    def test_round_trip_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            for i, (m, x) in enumerate(self.models()):
                p = m.init(seed=i)
                want = np.asarray(L.predict(m, p, x))
                path = os.path.join(d, f"m{i}.apsipkg")
                P.pack_model(path, m, p, password="correct horse", metadata={"task": "test"}, public={"name": "m"})
                info = P.package_info(path)
                self.assertTrue(info.password)
                self.assertEqual(info.public["name"], "m")
                got = P.load_package(path, password="correct horse")
                np.testing.assert_allclose(np.asarray(got.predict(x)), want, rtol=1e-6, atol=1e-7)
                self.assertEqual(got.metadata["task"], "test")
                with self.assertRaises(P.PackageError):
                    P.load_package(path, password="wrong")
                raw = bytearray(open(path, "rb").read())
                raw[len(raw) // 2] ^= 1
                bad = os.path.join(d, "bad.apsipkg")
                open(bad, "wb").write(bytes(raw))
                with self.assertRaises(P.PackageError):
                    P.load_package(bad, password="correct horse")
                with open(path, "rb") as f:
                    blob = f.read()
                self.assertNotIn(b"linear", blob.lower())               # the architecture is not readable
                self.assertNotIn(np.asarray(p.layers[0].W if hasattr(p, "layers") else 0.0).tobytes()[:16] or b"x",
                                 blob)

    def test_key_and_library(self):
        m, x = self.models()[0]
        p = m.init(seed=3)
        want = np.asarray(L.predict(m, p, x))
        key = P.new_key()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.apsipkg")
            P.pack_model(path, m, p, key=key)
            with self.assertRaises(P.PackageError):
                P.load_package(path)
            np.testing.assert_allclose(np.asarray(P.load_package(path, key=key).predict(x)), want, rtol=1e-6)
            out = os.path.join(d, "lib")
            P.build_library(path, out, "mymodel")
            np.save(os.path.join(d, "x.npy"), x)
            code = ("import numpy as np, mymodel; mymodel.load(key=%r); "
                    "print(np.asarray(mymodel.predict(np.load(%r))).tolist())" % (key, os.path.join(d, "x.npy")))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([out, ROOT]))
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            np.testing.assert_allclose(np.array(eval(r.stdout)), want, rtol=1e-6)
            # a signed package: the library checks the signature every time; as_torch() through a stand-in torch
            pub = P.new_signing_key()
            P.pack_model(path, m, p, key=key, sign=pub.private)
            out2 = os.path.join(d, "lib2")
            P.build_library(path, out2, "signed_model", embed_key=key)
            fake = os.path.join(d, "fake")
            os.makedirs(os.path.join(fake, "torch"))
            with open(os.path.join(fake, "torch", "__init__.py"), "w") as f:
                f.write("import contextlib, numpy as _np\n"
                        "class _T:\n    def __init__(s, a): s.a, s.device = _np.asarray(a), 'cpu'\n"
                        "    def detach(s): return s\n    def cpu(s): return s\n    def numpy(s): return s.a\n"
                        "    def to(s, d): return s\n"
                        "def tensor(a): return _T(a)\ndef from_numpy(a): return _T(a)\n"
                        "no_grad = contextlib.nullcontext\n"
                        "class _Module:\n    def __call__(s, *a): return s.forward(*a)\n"
                        "class nn:\n    Module = _Module\n")
            code = ("import numpy as np, torch, signed_model; mod = signed_model.as_torch(); "
                    "print(mod(torch.tensor(np.load(%r))).numpy().tolist())" % os.path.join(d, "x.npy"))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([out2, fake, ROOT]))
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=d)
            self.assertEqual(r.returncode, 0, r.stderr)
            np.testing.assert_allclose(np.array(eval(r.stdout)), want, rtol=1e-5)
            pkg = os.path.join(out2, "signed_model", "model.apsipkg")
            raw = bytearray(open(pkg, "rb").read())
            raw[-80] ^= 1                                   # changed inside the library: refused
            open(pkg, "wb").write(bytes(raw))
            r = subprocess.run([sys.executable, "-c", "import signed_model; signed_model.load()"],
                               capture_output=True, text=True, env=env, cwd=d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("signature", r.stderr)

    def test_own_classes_are_refused(self):
        class Mine(L.Linear):
            pass
        Mine.__module__ = "my_program"
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(P.PackageError):
                P.pack_model(os.path.join(d, "x.apsipkg"), Mine(2, 2), Mine(2, 2).init(), password="x")


    def test_a_package_never_makes_other_objects(self):
        """A package made by someone who holds the key but names a class outside Apsi's layers (a process, a module
        function, a class imported into an Apsi module) is refused before anything is made."""
        import hashlib
        import hmac
        import json
        import struct
        k = P.new_key()
        for name in ("apsi.fastc:subprocess.Popen", "apsi.modelpack:os.system", "builtins:eval",
                     "apsi.modelpack:PackageError", "apsi.layers:Layer.__subclasses__", "apsi._x:Y"):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "m.apsipkg")
                m = L.Linear(2, 2)
                P.pack_model(path, m, m.init(0), key=k)
                doc = {"format": P.FORMAT, "model": {"$o": name, "a": {"$l": [{"$l": ["echo", "x"]}]},
                                                     "k": {"$d": {}}, "x": {}}, "params": {"$l": []}, "metadata": {}}
                payload = json.dumps(doc).encode()
                body = struct.pack("<Q", len(payload)) + payload + P._npz([]) + struct.pack("<Q", 0)
                raw, head, hl = P._read(path)
                ke, km = P._keys(bytes.fromhex(k), bytes.fromhex(head["salt"]))
                sealed = P.chacha20(ke, bytes.fromhex(head["nonce"]), body)
                head["bytes"] = len(sealed)
                h = json.dumps(head, separators=(",", ":")).encode()
                pre = P.MAGIC + struct.pack("<I", len(h)) + h
                with open(path, "wb") as f:
                    f.write(pre + sealed + hmac.new(km, pre + sealed, hashlib.sha256).digest())
                with self.assertRaises(P.PackageError, msg=name):
                    P.load_package(path, key=k)

    def test_signed_packages_and_expiry(self):
        """The publisher's Ed25519 signature: checked without the key that opens the package; a changed byte, another
        publisher or an unsigned package is refused when signer= is given; an expired package is refused."""
        from apsi import ed25519
        from unittest import mock
        m, x = self.models()[0]
        p = m.init(seed=0)
        pub = P.new_signing_key()
        k = P.new_key()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.apsipkg")
            P.pack_model(path, m, p, key=k, sign=pub.private, expires="2999-01-01")
            info = P.package_info(path)
            self.assertEqual((info.signer, info.signed, info.version), (pub.public, True, 2))
            got = P.load_package(path, key=k, signer=pub.public)
            np.testing.assert_allclose(got.predict(x), L.predict(m, p, x))
            raw = bytearray(open(path, "rb").read())
            raw[-100] ^= 1
            bad = os.path.join(d, "bad.apsipkg")
            open(bad, "wb").write(bytes(raw))
            self.assertFalse(P.package_info(bad).signed)
            with self.assertRaises(P.PackageError):
                P.load_package(bad, key=k)
            with self.assertRaises(P.PackageError):
                P.load_package(path, key=k, signer=P.new_signing_key().public)
            plain = os.path.join(d, "plain.apsipkg")
            P.pack_model(plain, m, p, key=k)
            self.assertIsNone(P.package_info(plain).signed)
            with self.assertRaises(P.PackageError):
                P.load_package(plain, key=k, signer=pub.public)
            old = os.path.join(d, "old.apsipkg")
            P.pack_model(old, m, p, key=k, expires="2001-01-01")
            with self.assertRaises(P.PackageError):
                P.load_package(old, key=k)
        sk = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        sig = ("92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2e"
               "aeb4302aeeb00d291612bb0c00")
        for crypto in (True, False):                     # RFC 8032 test 2, with and without the C library
            with mock.patch.object(ed25519, "_crypto", ed25519._crypto if crypto else (lambda: None)):
                self.assertEqual(ed25519.public_of(sk).hex(),
                                 "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
                self.assertEqual(ed25519.sign(sk, b"\x72").hex(), sig)
                self.assertTrue(ed25519.verify(ed25519.public_of(sk), b"\x72", bytes.fromhex(sig)))
                self.assertFalse(ed25519.verify(ed25519.public_of(sk), b"\x73", bytes.fromhex(sig)))

    def test_watermarks(self):
        """A mark per copy: the model answers the same, the check names the copy (also after fine-tuning and added
        noise), never names a mark the weights do not carry, and finds nothing with another key."""
        from apsi.stdlib import Adam
        from apsi.values import tree_map
        m = L.transformer_lm(100, d=32, heads=4, layers=2, context=16)
        p = m.init(seed=0)
        marks = [f"copy-{i}" for i in range(30)]
        q = P.watermark(p, "owner key", "copy-7")
        x = np.random.default_rng(0).integers(0, 100, (2, 16))
        self.assertLess(float(np.abs(np.asarray(L.predict(m, p, x)) - np.asarray(L.predict(m, q, x))).max()), 0.2)
        r = P.watermark_check(q, "owner key", marks, reference=p)
        self.assertEqual(r.found, "copy-7")
        self.assertLess(max(v for k_, v in r.scores.items() if k_ != "copy-7"), 5.0)
        ids = np.random.default_rng(1).integers(0, 100, (8, 16))
        ft = L.fit(m, q, ids, ids, loss="cross_entropy", opt=Adam(1e-3), epochs=10, verbose=False).params
        noisy = tree_map(lambda a: a + np.random.default_rng(2).normal(size=np.shape(a)) * 0.02 * np.std(a), ft)
        self.assertEqual(P.watermark_check(noisy, "owner key", marks, reference=p).found, "copy-7")
        self.assertIsNone(P.watermark_check(p, "owner key", marks, reference=p).found)
        self.assertIsNone(P.watermark_check(q, "another key", marks, reference=p).found)
        big = L.Linear(3000, 1500).init(seed=0)            # blind: no reference, enough weights
        self.assertEqual(P.watermark_check(P.watermark(big, "owner key", "copy-3", strength=0.004), "owner key", marks).found,
                         "copy-3")
        self.assertIsNone(P.watermark_check(big, "owner key", marks).found)


if __name__ == "__main__":
    unittest.main()
