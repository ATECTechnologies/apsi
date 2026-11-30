"""A tiny MongoDB server speaking OP_MSG to test clients: hello, SCRAM-SHA-256 / SCRAM-SHA-1 logins, insert, find
(equality and $lt / $gt filters, sort, limit, batches with getMore), update ($set, upsert), delete, aggregate
($match + $count), distinct, ping and errors."""
import base64, hashlib, hmac, os, socket, struct, sys, threading
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from apsi.db_mongo import encode, decode

def _match(doc, flt):
    for k, want in flt.items():
        v = doc.get(k)
        if isinstance(want, dict) and any(x.startswith("$") for x in want):
            for op, x in want.items():
                if op == "$lt" and not (v is not None and v < x): return False
                if op == "$gt" and not (v is not None and v > x): return False
                if op == "$in" and v not in x: return False
        elif v != want:
            return False
    return True

class Server:
    def __init__(self, user, password, mech="SCRAM-SHA-256"):
        self.user, self.pw, self.mech = user, password, mech
        self.data = {}
        self.cursors = {}
        self.next_cursor = 100
    def scram_keys(self):
        h = hashlib.sha256 if self.mech == "SCRAM-SHA-256" else hashlib.sha1
        pw = self.pw if self.mech == "SCRAM-SHA-256" else hashlib.md5(f"{self.user}:mongo:{self.pw}".encode()).hexdigest()
        salt = b"saltsaltsalt1234"
        it = 4096
        salted = hashlib.pbkdf2_hmac(h().name, pw.encode(), salt, it)
        ck = hmac.new(salted, b"Client Key", h).digest()
        return h, salt, it, h(ck).digest(), hmac.new(salted, b"Server Key", h).digest()
    def handle(self, cmd, st):
        name = next(iter(cmd))
        coll = cmd.get(name)
        if name in ("hello", "isMaster"):
            return {"isWritablePrimary": True, "maxWireVersion": 17, "saslSupportedMechs": [self.mech], "ok": 1.0}
        if name == "saslStart":
            first = bytes(cmd["payload"]).decode()
            bare = first[3:]
            f = dict(p.split("=", 1) for p in bare.split(","))
            if cmd["mechanism"] != self.mech or f["n"] != self.user:
                return {"ok": 0.0, "errmsg": "Authentication failed.", "code": 18, "codeName": "AuthenticationFailed"}
            h, salt, it, stored, skey = self.scram_keys()
            nonce = f["r"] + base64.b64encode(os.urandom(18)).decode()
            sf = f"r={nonce},s={base64.b64encode(salt).decode()},i={it}"
            st.update(bare=bare, sf=sf, nonce=nonce)
            return {"conversationId": 1, "done": False, "payload": sf.encode(), "ok": 1.0}
        if name == "saslContinue":
            if "sf" not in st:
                return {"conversationId": 1, "done": True, "payload": b"", "ok": 1.0}
            final = bytes(cmd["payload"]).decode()
            f = dict(p.split("=", 1) for p in final.split(","))
            h, salt, it, stored, skey = self.scram_keys()
            wp = final[:final.index(",p=")]
            msg = f"{st['bare']},{st['sf']},{wp}".encode()
            sig = hmac.new(stored, msg, h).digest()
            ck = bytes(a ^ b for a, b in zip(base64.b64decode(f["p"]), sig))
            if h(ck).digest() != stored:
                return {"ok": 0.0, "errmsg": "Authentication failed.", "code": 18, "codeName": "AuthenticationFailed"}
            st.pop("sf")
            v = base64.b64encode(hmac.new(skey, msg, h).digest()).decode()
            return {"conversationId": 1, "done": False, "payload": f"v={v}".encode(), "ok": 1.0}
        if name == "ping":
            return {"ok": 1.0}
        docs = self.data.setdefault(coll, []) if isinstance(coll, str) else []
        if name == "insert":
            for d in cmd["documents"]:
                if any(x.get("_id") == d.get("_id") for x in docs):
                    return {"n": 0, "writeErrors": [{"index": 0, "code": 11000, "errmsg": "E11000 duplicate key error"}], "ok": 1.0}
                docs.append(d)
            return {"n": len(cmd["documents"]), "ok": 1.0}
        if name == "find":
            out = [d for d in docs if _match(d, cmd.get("filter", {}))]
            for k, dirn in reversed(list(cmd.get("sort", {}).items())):
                out.sort(key=lambda d: d.get(k), reverse=dirn < 0)
            if cmd.get("limit"): out = out[:cmd["limit"]]
            if cmd.get("projection"):
                keep = [k for k, v in cmd["projection"].items() if v]
                out = [{k: d[k] for k in ["_id"] + keep if k in d} for d in out]
            bs = cmd.get("batchSize", 2)
            cid = 0
            if len(out) > bs:
                cid = self.next_cursor; self.next_cursor += 1
                self.cursors[cid] = out[bs:]
            return {"cursor": {"firstBatch": out[:bs], "id": cid, "ns": f"shop.{coll}"}, "ok": 1.0}
        if name == "getMore":
            rest = self.cursors.pop(cmd["getMore"], [])
            batch, rest = rest[:2], rest[2:]
            cid = 0
            if rest:
                cid = self.next_cursor; self.next_cursor += 1
                self.cursors[cid] = rest
            return {"cursor": {"nextBatch": batch, "id": cid, "ns": f"shop.{cmd['collection']}"}, "ok": 1.0}
        if name == "update":
            n = m = 0; ups = []
            for u in cmd["updates"]:
                hits = [d for d in docs if _match(d, u["q"])]
                if not u.get("multi"): hits = hits[:1]
                for d in hits:
                    n += 1
                    if "$set" in u["u"]:
                        d.update(u["u"]["$set"]); m += 1
                if not hits and u.get("upsert"):
                    nd = dict(u["q"]); nd.update(u["u"].get("$set", {})); nd["_id"] = 99; docs.append(nd)
                    ups.append({"index": 0, "_id": 99}); n += 1
            r = {"n": n, "nModified": m, "ok": 1.0}
            if ups: r["upserted"] = ups
            return r
        if name == "delete":
            n = 0
            for dl in cmd["deletes"]:
                hits = [d for d in docs if _match(d, dl["q"])]
                if dl["limit"] == 1: hits = hits[:1]
                for d in hits: docs.remove(d); n += 1
            return {"n": n, "ok": 1.0}
        if name == "aggregate":
            out = docs
            for stage in cmd["pipeline"]:
                if "$match" in stage: out = [d for d in out if _match(d, stage["$match"])]
                if "$count" in stage: out = [{stage["$count"]: len(out)}] if out else []
            return {"cursor": {"firstBatch": out, "id": 0, "ns": f"shop.{coll}"}, "ok": 1.0}
        if name == "distinct":
            vals = []
            for d in docs:
                if _match(d, cmd.get("query", {})) and d.get(cmd["key"]) not in vals: vals.append(d.get(cmd["key"]))
            return {"values": vals, "ok": 1.0}
        return {"ok": 0.0, "errmsg": f"no such command: '{name}'", "code": 59, "codeName": "CommandNotFound"}

    def conn(self, s):
        st = {}
        def rx(n):
            b = b""
            while len(b) < n:
                c = s.recv(n - len(b))
                if not c: raise EOFError
                b += c
            return b
        while True:
            ln, rid, _, op = struct.unpack("<iiii", rx(16))
            data = rx(ln - 16)
            cmd = decode(data, 5)
            reply = self.handle(cmd, st)
            body = struct.pack("<I", 0) + b"\x00" + encode(reply)
            s.sendall(struct.pack("<iiii", 16 + len(body), 1, rid, 2013) + body)

def serve(port, user="app", password="pw", mech="SCRAM-SHA-256"):
    srv = Server(user, password, mech)
    L = socket.socket(); L.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); L.bind(("127.0.0.1", port)); L.listen(8)
    def loop():
        while True:
            c, _ = L.accept()
            def one(c=c):
                try: srv.conn(c)
                except Exception: pass
                finally: c.close()
            threading.Thread(target=one, daemon=True).start()
    threading.Thread(target=loop, daemon=True).start()
    return srv
