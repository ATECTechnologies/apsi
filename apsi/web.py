"""`use web` — a hardened, high-concurrency HTTP server framework for Apsi.

    use web
    let app = server()

    @app.get("/hello/{name}")
    fn hello(req) = {"message": "hi " + req.params["name"]}

    app.run(port=8080)

Architecture: an asyncio event loop accepts and parses connections (thousands of
concurrent keep-alive clients at low memory cost); handlers run on a worker thread
pool so numpy/AI work runs in parallel without blocking the loop. On Linux,
`processes=N` forks N copies that share the port (SO_REUSEPORT) to use every core.

Secure by default: request size limits, header/body timeouts (slowloris protection),
per-client rate limiting, connection caps, strict path matching, security headers,
no stack traces leaked to clients, optional TLS 1.2+, JWT (HS256) and API-key helpers,
path-traversal-safe static files, and graceful shutdown.
"""
import asyncio
import base64
import hashlib
import hmac
import collections
import itertools
import json
import mimetypes
import os
import re
import signal
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import unquote, parse_qs

from .errors import ApsiError
from .values import Record

for _ext, _type in ((".mjs", "text/javascript"), (".jsx", "text/javascript"), (".ts", "text/javascript"),
                    (".tsx", "text/javascript"), (".jsonl", "application/jsonl"), (".ndjson", "application/x-ndjson"),
                    (".wasm", "application/wasm"), (".webp", "image/webp"), (".avif", "image/avif"),
                    (".woff2", "font/woff2"), (".map", "application/json"), (".webmanifest", "application/manifest+json")):
    mimetypes.add_type(_type, _ext)

STATUS = {200: "OK", 201: "Created", 202: "Accepted", 204: "No Content", 301: "Moved Permanently",
          302: "Found", 304: "Not Modified", 307: "Temporary Redirect", 308: "Permanent Redirect", 421: "Misdirected Request", 400: "Bad Request", 401: "Unauthorized", 403: "Forbidden",
          404: "Not Found", 405: "Method Not Allowed", 408: "Request Timeout", 409: "Conflict",
          413: "Payload Too Large", 415: "Unsupported Media Type", 422: "Unprocessable Entity",
          429: "Too Many Requests", 431: "Request Header Fields Too Large", 500: "Internal Server Error",
          503: "Service Unavailable", 504: "Gateway Timeout"}

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


# =========================================================================== request / response
_ID_PREFIX = os.urandom(5).hex()
_ID_COUNT = itertools.count(1)


def _next_id():
    """A request id unique in this process (random per process, then a counter): no system call per request."""
    return f"{_ID_PREFIX}{next(_ID_COUNT):06x}"


CLOUDFLARE_RANGES = (                       # https://www.cloudflare.com/ips (2026-11)
    "173.245.48.0/20", "103.21.244.0/22", "103.22.200.0/22", "103.31.4.0/22", "141.101.64.0/18",
    "108.162.192.0/18", "190.93.240.0/20", "188.114.96.0/20", "197.234.240.0/22", "198.41.128.0/17",
    "162.158.0.0/15", "104.16.0.0/13", "104.24.0.0/14", "172.64.0.0/13", "131.0.72.0/22",
    "2400:cb00::/32", "2606:4700::/32", "2803:f800::/32", "2405:b500::/32", "2405:8100::/32", "2a06:98c0::/29",
    "2c0f:f248::/32")
LOCAL_RANGES = ("127.0.0.0/8", "::1/128")


class Request:
    __slots__ = ("method", "path", "query", "headers", "body", "params", "client", "id", "started", "user",
                 "peer", "scheme")

    def __init__(self, method, path, query, headers, body, client):
        self.method, self.path, self.query, self.headers = method, path, query, headers
        self.body, self.client = body, client
        self.peer = client               # the TCP peer; client is the real visitor once a trusted proxy says so
        self.scheme = "http"
        self.params = {}
        self.id = _next_id()
        self.started = time.perf_counter()
        self.user = None

    @property
    def host(self):
        """The Host header without the port, lower case."""
        h = self.headers.get("host", "")
        if h.startswith("["):
            return h[1:h.find("]")].lower() if "]" in h else h.lower()
        return h.rsplit(":", 1)[0].lower() if h.count(":") == 1 else h.lower()

    @property
    def url(self):
        q = "&".join(f"{k}={v}" for k, v in self.query.items()) if self.query else ""
        return f"{self.scheme}://{self.headers.get('host', '')}{self.path}{'?' + q if q else ''}"

    @property
    def text(self):
        return self.body.decode("utf-8", "replace")

    def json(self):
        from .interop import from_py
        if not self.body:
            return None
        try:
            return from_py(json.loads(self.body.decode("utf-8")))
        except (ValueError, UnicodeDecodeError):
            raise HTTPError(400, "request body is not valid JSON")

    def header(self, name, default=None):
        return self.headers.get(name.lower(), default)

    def __repr__(self):
        return f"<request {self.method} {self.path}>"


class Response:
    __slots__ = ("status", "headers", "body")

    def __init__(self, body=b"", status=200, headers=None, content_type=None):
        self.status = int(status)
        self.headers = dict(headers or {})
        if isinstance(body, str):
            body = body.encode("utf-8")
            self.headers.setdefault("Content-Type", content_type or "text/plain; charset=utf-8")
        elif content_type:
            self.headers.setdefault("Content-Type", content_type)
        self.body = body or b""


class HTTPError(BaseException):
    # BaseException so it travels through user code untouched in both engines
    def __init__(self, status, message, headers=None):
        super().__init__(message)
        self.status, self.message, self.headers = status, message, headers or {}


def response(body="", status=200, headers=None, type=None):
    """Build a response explicitly: response("created", status=201, headers={"X-A": "1"})."""
    if isinstance(body, (dict, list, Record)) or not isinstance(body, (str, bytes)):
        return _json_response(body, status, headers)
    return Response(body, status, headers, type)


def redirect(location, status=302):
    return Response(b"", status, {"Location": str(location)})


def abort(status, message="error"):
    """Abort the current request with an HTTP error: abort(404, "no such user")."""
    raise HTTPError(int(status), str(message))


def _clean(o):
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None                                   # JSON has no NaN/Infinity
    if isinstance(o, list):
        return [_clean(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    return o


def _json_default(o):
    from .interop import to_py
    v = to_py(o)
    if v is o:
        raise TypeError(f"{type(o).__name__} is not JSON serializable")
    return _clean(v)


_dumps = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=_json_default).encode


def _json_response(obj, status=200, headers=None):
    try:
        body = _dumps(obj).encode("utf-8")              # fast path: plain JSON values (and anything to_py knows)
    except ValueError:                                  # NaN / Infinity somewhere: JSON has no such numbers
        from .interop import to_py
        body = json.dumps(_clean(to_py(obj)), ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False).encode("utf-8")
    r = _new_response(Response)
    r.status, r.body = status, body
    r.headers = {"Content-Type": "application/json; charset=utf-8", **headers} if headers else \
        {"Content-Type": "application/json; charset=utf-8"}
    return r


_new_response = object.__new__


def _to_response(r):
    if isinstance(r, Response):
        return r
    if r is None:
        return Response(b"", 204)
    if isinstance(r, bytes):
        return Response(r, 200, content_type="application/octet-stream")
    if isinstance(r, str):
        return Response(r)
    return _json_response(r)


# =========================================================================== routing
_PARAM = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)(?::(int|float|str|path))?\}")
_CONVERT = {"int": (r"-?\d+", int), "float": (r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", float),
            "str": (r"[^/]+", str), "path": (r".+", str)}


class Route:
    def __init__(self, method, pattern, handler):
        self.method, self.pattern, self.handler = method, pattern, handler
        self.converters = {}
        regex, pos = "", 0
        for m in _PARAM.finditer(pattern):
            regex += re.escape(pattern[pos:m.start()])
            name, kind = m.group(1), m.group(2) or "str"
            rx, conv = _CONVERT[kind]
            regex += f"(?P<{name}>{rx})"
            self.converters[name] = conv
            pos = m.end()
        regex += re.escape(pattern[pos:])
        self.regex = re.compile("^" + regex + "$")

    def match(self, path):
        m = self.regex.match(path)
        if not m:
            return None
        try:
            return {k: self.converters[k](unquote(v)) for k, v in m.groupdict().items()}
        except ValueError:
            return None


class RateLimiter:
    """Token bucket per client: `rate` requests per `per` seconds, bursts up to `burst`."""

    def __init__(self, rate, per=1.0, burst=None):
        self.rate = float(rate) / float(per)
        self.burst = float(burst if burst is not None else rate)
        self.buckets = {}
        self.lock = threading.Lock()

    def allow(self, key):
        now = time.monotonic()
        with self.lock:
            tokens, last = self.buckets.get(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            if tokens < 1.0:
                self.buckets[key] = (tokens, now)
                return False, (1.0 - tokens) / self.rate
            self.buckets[key] = (tokens - 1.0, now)
            if len(self.buckets) > 100_000:            # bound memory under attack
                cutoff = now - 600
                self.buckets = {k: v for k, v in self.buckets.items() if v[1] > cutoff}
            return True, 0.0


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.errors = 0
        self.by_status = {}
        self.latencies = collections.deque(maxlen=10000)
        self.started = time.time()
        self.active = 0

    def record(self, status, seconds):
        with self.lock:
            self.requests += 1
            if status >= 500:
                self.errors += 1
            self.by_status[status] = self.by_status.get(status, 0) + 1
            self.latencies.append(seconds)

    def snapshot(self):
        with self.lock:
            lat = sorted(self.latencies)

            def pct(p):
                return round(lat[min(len(lat) - 1, int(p * len(lat)))] * 1000, 3) if lat else 0.0
            up = time.time() - self.started
            return {"requests": self.requests, "errors": self.errors,
                    "status": {str(k): v for k, v in sorted(self.by_status.items())},
                    "latency_ms": {"p50": pct(0.5), "p90": pct(0.9), "p99": pct(0.99)},
                    "active_connections": self.active, "uptime_s": round(up, 1),
                    "requests_per_s": round(self.requests / up, 1) if up > 0 else 0.0}


_COMPRESSIBLE = ("text/", "application/json", "application/javascript", "application/xml", "image/svg+xml",
                 "application/ld+json", "application/manifest+json")


def _maybe_gzip(req, resp, min_size, level):
    body = resp.body
    if len(body) < min_size or resp.status in (204, 206, 304) or req.method == "HEAD":
        return
    h = resp.headers
    if any(k.lower() == "content-encoding" for k in h):
        return
    ctype = next((str(v) for k, v in h.items() if k.lower() == "content-type"), "")
    if not ctype.lower().startswith(_COMPRESSIBLE):
        return
    accept = req.headers.get("accept-encoding", "").lower()
    if not any(p.split(";")[0].strip() == "gzip" and not p.replace(" ", "").endswith(";q=0")
               for p in accept.split(",")):
        return
    import gzip
    data = gzip.compress(body, compresslevel=level, mtime=0)
    if len(data) >= len(body):
        return
    resp.body = data
    h["Content-Encoding"] = "gzip"
    vary = next((k for k in h if k.lower() == "vary"), None)
    if vary is None:
        h["Vary"] = "Accept-Encoding"
    elif "accept-encoding" not in str(h[vary]).lower():
        h[vary] = f"{h[vary]}, Accept-Encoding"


class RouteGroup:
    """Routes that share a path prefix (app.group("/api/v1")); registration goes to the app itself."""

    def __init__(self, app, prefix):
        self.app = app
        self.prefix = "/" + str(prefix).strip("/") if str(prefix).strip("/") else ""

    def _path(self, path):
        rest = str(path).strip("/")
        return (self.prefix + "/" + rest) if rest else (self.prefix or "/")

    def route(self, method, path, handler=None):
        return self.app.route(method, self._path(path), handler)

    def get(self, path, handler=None):
        return self.route("GET", path, handler)

    def post(self, path, handler=None):
        return self.route("POST", path, handler)

    def put(self, path, handler=None):
        return self.route("PUT", path, handler)

    def patch(self, path, handler=None):
        return self.route("PATCH", path, handler)

    def delete(self, path, handler=None):
        return self.route("DELETE", path, handler)

    def websocket(self, path, handler=None, **kw):
        return self.app.websocket(self._path(path), handler, **kw)

    def group(self, prefix):
        return RouteGroup(self.app, self._path(prefix))

    def __repr__(self):
        return f"<route group {self.prefix or '/'}>"


# =========================================================================== application
class App:
    def __init__(self, name="apsi", max_body=1 << 20, max_header=16 << 10, header_timeout=10.0,
                 body_timeout=30.0, handler_timeout=60.0, keepalive_timeout=15.0, max_connections=10000,
                 workers=None, security_headers=True, log=True, interp=None):
        self.name = name
        self.routes = []
        self.before_hooks = []
        self.after_hooks = []
        self.static_dirs = []
        self.limiter = None
        self.cors_origins = None
        self.max_body = int(max_body)
        self.max_header = int(max_header)
        self.header_timeout = float(header_timeout)
        self.body_timeout = float(body_timeout)
        self.handler_timeout = float(handler_timeout)
        self.keepalive_timeout = float(keepalive_timeout)
        self.max_connections = int(max_connections)
        self.workers = int(workers) if workers else max(4, (os.cpu_count() or 1) * 4)
        self.security_headers = bool(security_headers)
        self.log = bool(log)
        self.metrics = Metrics()
        self.interp = interp
        self._executor = None
        self._server = None
        self._loop = None
        self._stopping = False
        self.tls = False
        self.ws_routes = []
        self._fast = {}                  # route index -> fast-run score (≥ _INLINE_AFTER: runs on the event loop)
        self._probe = {}                 # route index -> run the next request on the loop to measure it exactly
        self._strikes = {}               # route index -> slow runs on the loop in a row
        self._route_cache = {}
        self._sec_headers = None
        self._literal = None             # literal path -> routes without parameters (no regex needed)
        self.rooms = {}
        self._rooms_lock = threading.Lock()
        self._gzip = None                # (smallest body compressed, level) once compress() is called
        self._trusted = None             # trust_proxy(): networks whose forwarding headers are believed
        self._trust_cache = {}
        self._hosts = None               # allowed_hosts()
        self._force_https = False
        self._hsts = False

    # ------------------------------------------------------------- registration
    def route(self, method, path, handler=None):
        def add(h):
            self.routes.append(Route(method.upper(), str(path), h))
            return h
        return add(handler) if handler is not None else add

    def get(self, path, handler=None):
        return self.route("GET", path, handler)

    def post(self, path, handler=None):
        return self.route("POST", path, handler)

    def put(self, path, handler=None):
        return self.route("PUT", path, handler)

    def patch(self, path, handler=None):
        return self.route("PATCH", path, handler)

    def delete(self, path, handler=None):
        return self.route("DELETE", path, handler)

    def websocket(self, path, handler=None, origins=None, max_message=16 << 20, ping=20.0, on_open=None,
                  on_close=None, subprotocols=None):
        """A WebSocket route. handler(ws, msg) is called for every message (message mode, scales to many
        connections); handler(ws) runs the whole conversation in its own thread (session mode)."""
        def add(h):
            r = Route("WS", str(path), h)
            r.options = {"origins": list(origins) if origins else None, "max_message": int(max_message),
                         "ping": float(ping.v) if hasattr(ping, "v") else float(ping or 0), "on_open": on_open,
                         "on_close": on_close, "subprotocols": list(subprotocols or []),
                         "message_mode": _arity(h) >= 2}
            self.ws_routes.append(r)
            return h
        return add(handler) if handler is not None else add

    def room(self, name):
        """A named group of WebSocket connections: ws.join(name), app.room(name).send(msg)."""
        from .websocket import Room
        with self._rooms_lock:
            r = self.rooms.get(name)
            if r is None:
                r = self.rooms[name] = Room(name)
            return r

    def _log_ws_error(self, ws, err):
        if self.log:
            print(f"[{self.name}] websocket {ws.path} ({ws.id}) handler failed: {type(err).__name__}: {err}",
                  file=sys.stderr)

    def before(self, hook):
        """hook(req) runs before every handler; return a response to short-circuit (e.g. auth)."""
        self.before_hooks.append(hook)
        return hook

    def after(self, hook):
        """hook(req, resp) runs after every handler (logging, headers)."""
        self.after_hooks.append(hook)
        return hook

    def rate_limit(self, rate, per=1.0, burst=None):
        """Limit each client IP to `rate` requests per `per` seconds (429 + Retry-After otherwise)."""
        per = float(per.v) if hasattr(per, "v") else float(per)
        self.limiter = RateLimiter(rate, per, burst)
        return self

    def trust_proxy(self, *proxies):
        """Take the visitor's address and https from a proxy in front of this server: "cloudflare" (Cloudflare's
        published address ranges, CF-Connecting-IP), "local" (a proxy or tunnel on this machine: cloudflared,
        nginx, Caddy), or address ranges such as "10.0.0.0/8". Only a request whose TCP peer is in these ranges is
        believed; anyone else's X-Forwarded-For / CF-Connecting-IP headers are ignored. Rate limits and logs then
        use the real visitor (req.client), and req.scheme is "https" when the proxy says so."""
        import ipaddress
        nets = list(self._trusted or ())
        for p in proxies or ("local",):
            p = str(p).strip().lower()
            ranges = CLOUDFLARE_RANGES if p == "cloudflare" else LOCAL_RANGES if p in ("local", "loopback") else [p]
            for r in ranges:
                nets.append(ipaddress.ip_network(r, strict=False))
        self._trusted = tuple(nets)
        self._trust_cache = {}
        return self

    def allowed_hosts(self, *hosts):
        """Answer only requests for these host names (Host header): others get 421. "*.example.com" matches the
        subdomains. Stops host-header attacks and traffic for names that are not yours."""
        hs = []
        for h in hosts:
            hs.extend(h if isinstance(h, (list, tuple)) else [h])
        self._hosts = tuple(str(h).lower().strip() for h in hs)
        return self

    def force_https(self, hsts=True):
        """Redirect plain-http requests to https (308) and send Strict-Transport-Security on https answers. Behind a
        proxy (Cloudflare, a tunnel) call trust_proxy first so the server knows which requests came in over https."""
        self._force_https = True
        self._hsts = bool(hsts)
        self._sec_headers = None
        return self

    def production(self, domain=None, cloudflare=False, rate=None, per=1.0, compress=True):
        """One call for a public server: security headers, request/connection limits as configured, gzip, a rate
        limit per visitor (default 50 requests/s, bursts of 100), /health and /ready, and, with a domain, only
        that domain (and its www.) with https enforced. cloudflare=True trusts Cloudflare's ranges and a local
        tunnel (cloudflared) for the visitor's address and scheme."""
        self.security_headers = True
        if not domain:                               # the domain can also come from APSI_DOMAIN
            domain = os.environ.get("APSI_DOMAIN") or None
        if cloudflare:
            self.trust_proxy("cloudflare", "local")
        if domain:
            d = str(domain).lower().strip()
            self.allowed_hosts(d, "www." + d if not d.startswith("www.") else d[4:], "localhost", "127.0.0.1")
            self.force_https()
        if self.limiter is None:
            self.rate_limit(rate or 50, per, burst=(rate or 50) * 2)
        if compress and self._gzip is None:
            self.compress()
        names = {r.pattern for r in self.routes}
        if "/health" not in names:
            self.health()
        if "/ready" not in names:
            self.ready()
        return self

    def _from_proxy(self, req):
        """req.client / req.scheme from a trusted proxy's headers (see trust_proxy)."""
        peer = req.peer
        ok = self._trust_cache.get(peer)
        if ok is None:
            import ipaddress
            try:
                ip = ipaddress.ip_address(peer)
                ok = any(ip in n for n in self._trusted)
            except ValueError:
                ok = False
            if len(self._trust_cache) < 4096:
                self._trust_cache[peer] = ok
        if not ok:
            return
        h = req.headers
        real = h.get("cf-connecting-ip") or h.get("true-client-ip")
        if not real:
            fwd = h.get("x-forwarded-for")
            if fwd:                                     # the right-most address that is not a trusted proxy
                import ipaddress
                for part in reversed([x.strip() for x in fwd.split(",") if x.strip()]):
                    try:
                        ip = ipaddress.ip_address(part)
                    except ValueError:
                        break
                    real = part
                    if not any(ip in n for n in self._trusted):
                        break
        if real:
            try:
                import ipaddress
                req.client = str(ipaddress.ip_address(real.strip()))
            except ValueError:
                pass
        proto = h.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        if not proto and "cf-visitor" in h:
            proto = "https" if '"https"' in h["cf-visitor"] else "http"
        if proto in ("http", "https"):
            req.scheme = proto

    def cors(self, origins="*"):
        """Allow cross-origin browser calls from the given origins ("*" or a list)."""
        self.cors_origins = origins if origins == "*" else list(origins)
        return self

    def static(self, prefix, directory):
        """Serve files under `directory` at URL `prefix` (path traversal is impossible)."""
        if self.interp is not None:
            from .security import check_path
            directory = check_path(self.interp, directory, "read", "serving static files")
        self.static_dirs.append(("/" + str(prefix).strip("/"), os.path.realpath(directory), False))
        return self

    def spa(self, directory, prefix="/"):
        """A single-page app (a React / JSX / Vue / Svelte build: dist/, build/, out/): its files, and index.html
        for every other GET under prefix that is not a file and has no extension (the app's client-side routes)."""
        if self.interp is not None:
            from .security import check_path
            directory = check_path(self.interp, directory, "read", "serving static files")
        self.static_dirs.append(("/" + str(prefix).strip("/"), os.path.realpath(directory), True))
        return self

    def health(self, path="/health"):
        self.get(path, lambda req: {"status": "ok", "name": self.name,
                                    "uptime_s": round(time.time() - self.metrics.started, 1)})
        return self

    def ready(self, path="/ready"):
        """A readiness check for load balancers and orchestrators: 200 while serving, 503 once stop() was called
        (the server drains: requests in flight finish, new traffic goes to another instance)."""
        def check(req):
            if self._stopping:
                return Response(b'{"status":"stopping"}', 503, {"Content-Type": "application/json; charset=utf-8",
                                                                  "Retry-After": "1"})
            return {"status": "ready", "name": self.name}
        self.get(path, check)
        return self

    def compress(self, min_size=1024, level=5):
        """gzip the responses of clients that accept it: text, HTML, JSON, JavaScript, CSS, XML and SVG bodies of at
        least min_size bytes (smaller ones gain nothing). Responses that already set Content-Encoding are left as
        they are. level: 1 (fastest) to 9 (smallest)."""
        self._gzip = (max(0, int(min_size)), min(9, max(1, int(level))))
        return self

    def group(self, prefix):
        """Routes under one path prefix: api = app.group("/api/v1"); @api.get("/users") serves /api/v1/users.
        Groups nest: api.group("/admin")."""
        return RouteGroup(self, prefix)

    def expose_metrics(self, path="/metrics"):
        self.get(path, lambda req: self.metrics.snapshot())
        return self

    def stats(self):
        return self.metrics.snapshot()

    # ------------------------------------------------------------- dispatch (thread)
    def dispatch(self, req):
        """Route a parsed request to its handler; always returns a Response."""
        try:
            if self.tls:
                req.scheme = "https"
            if self._trusted is not None:
                self._from_proxy(req)
            if self._hosts is not None:
                host = req.host
                if not any(host == h or (h.startswith("*.") and host.endswith(h[1:])) for h in self._hosts):
                    raise HTTPError(421, "this server does not answer for that host name")
            if self._force_https and req.scheme != "https" and req.host not in ("localhost", "127.0.0.1", "::1"):
                q = "&".join(f"{k}={v}" for k, v in req.query.items()) if req.query else ""
                loc = f"https://{req.headers.get('host', '')}{req.path}{'?' + q if q else ''}"
                return self._finish(req, Response(b"", 308, {"Location": loc}))
            if self.limiter is not None:
                ok, wait = self.limiter.allow(req.client)
                if not ok:
                    raise HTTPError(429, "rate limit exceeded", {"Retry-After": str(max(1, int(wait + 0.999)))})
            if req.method == "OPTIONS" and self.cors_origins is not None:
                return self._finish(req, Response(b"", 204))
            for hook in self.before_hooks:
                r = hook(req)
                if r is not None:
                    return self._finish(req, _to_response(r))
            allowed = []
            lit = self._literal
            if lit is None or lit[0] != len(self.routes):
                table = {}
                for route in self.routes:
                    if not route.converters:
                        table.setdefault(route.pattern, []).append(route)
                lit = self._literal = (len(self.routes), table)
            for route in lit[1].get(req.path, ()):
                if route.method == req.method or (route.method == "GET" and req.method == "HEAD"):
                    req.params = {}
                    return self._finish(req, _to_response(route.handler(req)))
            for route in self.routes:
                params = route.match(req.path)
                if params is None:
                    continue
                if route.method != req.method and not (route.method == "GET" and req.method == "HEAD"):
                    allowed.append(route.method)
                    continue
                req.params = params
                resp = _to_response(route.handler(req))
                return self._finish(req, resp)
            static = self._static(req)
            if static is not None:
                return self._finish(req, static)
            if allowed:
                raise HTTPError(405, "method not allowed", {"Allow": ", ".join(sorted(set(allowed)))})
            raise HTTPError(404, "not found")
        except HTTPError as e:
            return self._finish(req, _json_response({"error": e.message, "status": e.status}, e.status, e.headers))
        except ApsiError as e:
            if e.kind in ("UnitError", "ShapeError", "TypeError"):      # bad input from the client
                return self._finish(req, _json_response({"error": e.msg, "kind": e.kind, "status": 400}, 400))
            self._log_internal(req, e)
            return self._finish(req, _json_response({"error": "internal server error", "id": req.id}, 500))
        except Exception as e:
            err = e
            comp = getattr(self.interp, "last_compiled", None) if self.interp is not None else None
            if comp is not None:
                try:
                    err = comp.translate(e, sys.exc_info()[2])
                    if err.filename is None:
                        err.filename = comp.filename
                except Exception:
                    err = e
            self._log_internal(req, err)
            return self._finish(req, _json_response({"error": "internal server error", "id": req.id}, 500))

    def _log_internal(self, req, err):
        msg = err.format() if isinstance(err, ApsiError) else "".join(
            traceback.format_exception(type(err), err, err.__traceback__))
        sys.stderr.write(f"[{self.name}] internal error in {req.method} {req.path} (request id {req.id}):\n"
                         f"  {msg}\n")

    def _static(self, req):
        if req.method not in ("GET", "HEAD"):
            return None
        for prefix, root, spa in self.static_dirs:
            if prefix == "/":
                prefix = ""
            if req.path == prefix or req.path.startswith(prefix + "/"):
                rel = req.path[len(prefix):].lstrip("/") or "index.html"
                full = os.path.realpath(os.path.join(root, unquote(rel)))
                if not (full == root or full.startswith(root + os.sep)):
                    raise HTTPError(403, "forbidden")
                if os.path.isdir(full):
                    full = os.path.join(full, "index.html")
                if not os.path.isfile(full):
                    index = os.path.join(root, "index.html")
                    if not spa or "." in rel.rsplit("/", 1)[-1] or not os.path.isfile(index):
                        return None
                    full = index                                # (a client-side route of the app)
                ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
                with open(full, "rb") as fh:
                    data = fh.read()
                etag = '"' + hashlib.sha256(data).hexdigest()[:16] + '"'
                if req.headers.get("if-none-match") == etag:
                    return Response(b"", 304, {"ETag": etag})
                h = {"Content-Type": ctype, "ETag": etag, "Cache-Control": "public, max-age=300",
                     "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'"}
                return Response(data, 200, h)
        return None

    def _finish(self, req, resp):
        if self.cors_origins is not None:
            origin = req.headers.get("origin")
            if self.cors_origins == "*":
                resp.headers.setdefault("Access-Control-Allow-Origin", "*")
            elif origin in self.cors_origins:
                resp.headers.setdefault("Access-Control-Allow-Origin", origin)
                resp.headers.setdefault("Vary", "Origin")
            resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization")
        if self.security_headers:
            sec = self._sec_headers
            if sec is None:
                sec = dict(SECURITY_HEADERS)
                if self.tls:
                    sec["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
                self._sec_headers = sec
            if self._hsts and req.scheme == "https" and "Strict-Transport-Security" not in sec:
                sec = dict(sec, **{"Strict-Transport-Security": "max-age=63072000; includeSubDomains"})
            h = resp.headers
            merged = sec.copy()                         # defaults first, the handler's own headers win
            if h:
                merged.update(h)
            resp.headers = merged
        if "X-Request-Id" not in resp.headers:
            resp.headers["X-Request-Id"] = req.id
        if self._gzip is not None:
            _maybe_gzip(req, resp, *self._gzip)
        for hook in self.after_hooks:
            try:
                hook(req, resp)
            except Exception:
                traceback.print_exc(file=sys.stderr)
        dt = time.perf_counter() - req.started
        self.metrics.record(resp.status, dt)
        if self.log:
            sys.stdout.write(f"{time.strftime('%H:%M:%S')} {req.client} {req.method} {req.path} "
                             f"{resp.status} {dt * 1000:.1f}ms\n")
        return resp

    # in-process testing (no network needed)
    def handle(self, method, path, body=None, headers=None, client="127.0.0.1"):
        """Call the app directly — handy for tests: app.handle("GET", "/hello/x")."""
        if body is not None and not isinstance(body, (bytes, str)):
            from .interop import to_py
            body = json.dumps(to_py(body))
        if isinstance(body, str):
            body = body.encode("utf-8")
        path, _, qs = str(path).partition("?")
        req = Request(method.upper(), path, _query(qs),
                      {k.lower(): str(v) for k, v in (headers or {}).items()}, body or b"", client)
        resp = self.dispatch(req)
        ctype = resp.headers.get("Content-Type", "")
        data = resp.body
        if resp.headers.get("Content-Encoding") == "gzip":   # what the client reads (the header still says gzip)
            import gzip
            data = gzip.decompress(data)
        if ctype.startswith("application/json") and data:
            from .interop import from_py
            data = from_py(json.loads(data.decode("utf-8")))
        elif ctype.startswith("text/"):
            data = data.decode("utf-8")
        return Record(status=resp.status, body=data, headers=dict(resp.headers))

    # ------------------------------------------------------------- network server
    def run(self, host="127.0.0.1", port=None, tls_cert=None, tls_key=None, processes=1, workers=None, shed_after=0.5,
            max_per_client=1000):   # shed_after, max_per_client: the native server (SERVER.md)
        """Start serving (blocks). processes > 1 forks workers sharing the port (Linux, macOS); processes="auto"
        uses one per CPU this process may run on. Each process has its own memory: share state through a
        database, memory.store() or rooms only within one process."""
        if port is None:                              # PORT (a platform's, a container's), else 8080
            port = int(os.environ.get("PORT") or 8080)
        if self.interp is not None:
            from .security import check_listen
            check_listen(self.interp, host, int(port), "app.run() (listening)")
        if workers:
            self.workers = int(workers)
        ssl_ctx = None
        if tls_cert:
            import ssl
            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_2
            ssl_ctx.load_cert_chain(tls_cert, tls_key)
            ssl_ctx.set_alpn_protocols(["h2", "http/1.1"] if _h2_available() else ["http/1.1"])
            self.tls = True
        if str(processes).lower() == "auto":
            try:
                processes = len(os.sched_getaffinity(0))
            except (AttributeError, OSError):
                processes = os.cpu_count() or 1
            if not hasattr(os, "fork"):
                processes = 1
        processes = int(processes or 1)
        sock = _bind(host, int(port), reuse_port=processes > 1)
        scheme = "https" if ssl_ctx else "http"
        print(f"{self.name} listening on {scheme}://{host}:{sock.getsockname()[1]}  "
              f"({processes} process{'es' if processes > 1 else ''} × {self.workers} worker threads, "
              f"{event_loop_name()} event loop)")
        if processes > 1 and hasattr(os, "fork"):
            children = []
            for _ in range(processes - 1):
                pid = os.fork()
                if pid == 0:
                    self._serve(sock, ssl_ctx)
                    os._exit(0)
                children.append(pid)
            try:
                self._serve(sock, ssl_ctx)
            finally:
                for pid in children:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
                for pid in children:
                    try:
                        os.waitpid(pid, 0)
                    except OSError:
                        pass
        else:
            self._serve(sock, ssl_ctx)
        return 0

    def run_background(self, host="127.0.0.1", port=0):
        """Start the server on a background thread; returns record(port, stop)."""
        sock = _bind(host, int(port))
        ready = threading.Event()

        def target():
            self._serve(sock, None, ready)
        t = threading.Thread(target=target, daemon=True)
        t.start()
        ready.wait(10)
        return Record(port=sock.getsockname()[1], stop=self.stop, url=f"http://{host}:{sock.getsockname()[1]}")

    def stop(self):
        self._stopping = True
        if self._loop is not None and self._server is not None:
            def close():
                self._server.close()
                task = getattr(self, "_main_task", None)
                if task is not None and not task.done():
                    task.cancel()                  # serve_forever ends (uvloop does not end it on close alone)
            try:
                self._loop.call_soon_threadsafe(close)
            except RuntimeError:                   # the loop has already finished
                pass

    def _serve(self, sock, ssl_ctx, ready=None):
        loop = _new_loop()
        self._loop = loop
        self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f"{self.name}-w")
        loop.set_default_executor(self._executor)

        async def main():
            app = self
            self._main_task = asyncio.current_task()
            self._server = await loop.create_server(lambda: _HTTPProtocol(app), sock=sock, ssl=ssl_ctx,
                                                    backlog=4096)
            if threading.current_thread().name == "apsi-program":
                # running under apsi.runner: Ctrl+C / SIGTERM arrive in the main thread and call stop()
                from . import runner
                runner.add_stop_hook(self.stop)
                hooked.append(True)
            elif threading.current_thread() is threading.main_thread():
                for sig in ("SIGINT", "SIGTERM"):
                    if hasattr(signal, sig):
                        try:
                            loop.add_signal_handler(getattr(signal, sig), self.stop)
                        except (NotImplementedError, RuntimeError):
                            pass
            if ready is not None:
                ready.set()
            async with self._server:
                try:
                    await self._server.serve_forever()
                except asyncio.CancelledError:
                    pass
        hooked = []
        try:
            loop.run_until_complete(main())
        except KeyboardInterrupt:
            pass
        finally:
            if hooked:
                from . import runner
                runner.remove_stop_hook(self.stop)
            # graceful: let in-flight handlers finish
            self._executor.shutdown(wait=True)
            loop.close()

    async def _client(self, reader, writer):
        peer = writer.get_extra_info("peername")
        client = peer[0] if isinstance(peer, tuple) else "unknown"
        if self.metrics.active >= self.max_connections:
            writer.close()
            return
        self.metrics.active += 1
        loop = asyncio.get_running_loop()
        try:
            first = True
            while not self._stopping:
                try:
                    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"),
                                                  self.header_timeout if first else self.keepalive_timeout)
                except asyncio.TimeoutError:
                    if first:
                        await self._send(writer, Response(b'{"error":"request timeout"}', 408,
                                                          {"Content-Type": "application/json"}), False)
                    break
                except asyncio.LimitOverrunError:
                    await self._send(writer, Response(b'{"error":"headers too large"}', 431,
                                                      {"Content-Type": "application/json"}), False)
                    break
                except (asyncio.IncompleteReadError, ConnectionError):
                    break
                first = False
                try:
                    method, target, version, headers = _parse_head(head, self.max_header)
                except HTTPError as e:
                    await self._send(writer, _json_response({"error": e.message}, e.status), False)
                    break
                if headers.get("upgrade", "").lower() == "websocket" and self.ws_routes:
                    path_only = target.partition("?")[0]
                    for wr in self.ws_routes:
                        params = wr.match(unquote(path_only))
                        if params is not None:
                            from . import websocket as _ws
                            req = Request(method, path_only, _query(target.partition("?")[2]), headers, b"", client)
                            req.params = params
                            await _ws.serve(self, wr, req, reader, writer, headers)
                            return
                keep = version == "HTTP/1.1" and headers.get("connection", "").lower() != "close"
                te = headers.get("transfer-encoding", "").lower()
                if te not in ("", "identity", "chunked"):
                    await self._send(writer, _json_response({"error": "only the chunked transfer coding is accepted"}, 501), False)
                    break
                if te == "chunked":                    # a chunked body (with Content-Length too: refused)
                    if "content-length" in headers:
                        await self._send(writer, _json_response({"error": "both Content-Length and Transfer-Encoding"}, 400), False)
                        break
                    got, body = bytearray(), None
                    try:
                        while body is None:
                            r = _dechunk(got, 0, self.max_body)
                            if r is not None:
                                body = r[0]
                                break
                            more = await asyncio.wait_for(reader.read(65536), self.body_timeout)
                            if not more:
                                raise asyncio.IncompleteReadError(bytes(got), None)
                            got += more
                    except HTTPError as e:
                        await self._send(writer, _json_response({"error": e.message}, e.status), False)
                        break
                    except (asyncio.TimeoutError, asyncio.IncompleteReadError):
                        await self._send(writer, _json_response({"error": "request timeout"}, 408), False)
                        break
                else:
                    try:
                        n = int(headers.get("content-length", "0") or 0)
                    except ValueError:
                        n = -1
                    if n < 0:
                        await self._send(writer, _json_response({"error": "bad Content-Length"}, 400), False)
                        break
                    if n > self.max_body:
                        await self._send(writer, _json_response({"error": "payload too large"}, 413), False)
                        break
                    try:
                        body = await asyncio.wait_for(reader.readexactly(n), self.body_timeout) if n else b""
                    except (asyncio.TimeoutError, asyncio.IncompleteReadError):
                        await self._send(writer, _json_response({"error": "request timeout"}, 408), False)
                        break
                path, _, qs = target.partition("?")
                if not path.startswith("/") or "\x00" in path:
                    await self._send(writer, _json_response({"error": "bad request target"}, 400), False)
                    break
                req = Request(method, unquote(path) if "%2f" not in path.lower() else path, _query(qs),
                              headers, body, client)
                try:
                    resp = await asyncio.wait_for(loop.run_in_executor(None, self.dispatch, req),
                                                  self.handler_timeout)
                except asyncio.TimeoutError:
                    resp = _json_response({"error": "handler timed out", "id": req.id}, 504)
                await self._send(writer, resp, keep, head_only=method == "HEAD")
                if not keep:
                    break
        finally:
            self.metrics.active -= 1
            try:
                writer.close()
            except Exception:
                pass

    async def _send(self, writer, resp, keep, head_only=False):
        status = resp.status
        lines = [f"HTTP/1.1 {status} {STATUS.get(status, 'Status')}"]
        h = resp.headers
        h["Content-Length"] = str(len(resp.body))
        h["Connection"] = "keep-alive" if keep else "close"
        h.setdefault("Server", "apsi")
        for k, v in h.items():
            if "\r" in str(v) or "\n" in str(v):        # header injection guard
                continue
            lines.append(f"{k}: {v}")
        data = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1", "replace")
        try:
            writer.write(data if head_only else data + resp.body)
            await writer.drain()
        except (ConnectionError, RuntimeError):
            pass


class _HTTPProtocol(asyncio.Protocol):
    """One HTTP/1.1 connection on the event loop (a protocol, not streams: no task or timer per request).

    Fast handlers run inline on the loop — no thread hop — and the app measures every route: a route whose calls
    take more than 2 ms (or that blocks once for longer than 20 ms) moves to the worker threads for good. Pipelined
    requests are answered in order; reading pauses while a request is being handled on a worker."""
    __slots__ = ("app", "t", "buf", "busy", "client", "timer", "closed", "first", "loop", "requests", "deadline",
                 "last_head", "last_parsed")

    def __init__(self, app):
        self.app = app
        self.buf = bytearray()
        self.busy = False
        self.closed = False
        self.first = True
        self.timer = None
        self.deadline = 0.0
        self.requests = 0
        self.last_head = None
        self.last_parsed = None

    def connection_made(self, transport):
        self.t = transport
        self.loop = asyncio.get_running_loop()
        peer = transport.get_extra_info("peername")
        self.client = peer[0] if isinstance(peer, tuple) else "unknown"
        app = self.app
        if app.metrics.active >= app.max_connections or app._stopping:
            transport.close()
            self.closed = True
            return
        app.metrics.active += 1
        sock = transport.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        self._arm(app.header_timeout)

    def _arm(self, seconds):
        """Move the connection's deadline. One timer per connection: it is re-armed only when it fires early,
        not on every request (scheduling and cancelling a timer per request costs more than the rest)."""
        self.deadline = self.loop.time() + seconds
        if self.timer is None:
            self.timer = self.loop.call_at(self.deadline, self._timeout)

    def _timeout(self):
        self.timer = None
        if self.closed:
            return
        if self.loop.time() < self.deadline - 0.001:
            self.timer = self.loop.call_at(self.deadline, self._timeout)
            return
        if not self.closed:
            if self.first or self.buf:
                self._write(_json_response({"error": "request timeout"}, 408), False)
            self._close()

    def connection_lost(self, exc):
        if not self.closed:
            self.closed = True
            self.app.metrics.active -= 1
        if self.timer is not None:
            self.timer.cancel()

    def _close(self):
        if not self.closed:
            self.closed = True
            self.app.metrics.active -= 1
            if self.timer is not None:
                self.timer.cancel()
            self.t.close()

    def data_received(self, data):
        self.buf += data
        if self.first and self.buf[:3] == b"PRI" and _h2_available():     # HTTP/2 with prior knowledge / ALPN h2
            if len(self.buf) < 24 and _H2_PREFACE.startswith(bytes(self.buf)):
                return
            if self.buf.startswith(_H2_PREFACE):
                _H2Conn.take_over(self)
                return
        if not self.busy:
            self._process()

    def _process(self):
        app = self.app
        while self.buf and not self.closed and not self.busy:
            end = self.buf.find(b"\r\n\r\n")
            if end < 0:
                if len(self.buf) > app.max_header:
                    self._write(_json_response({"error": "headers too large"}, 431), False)
                    self._close()
                return
            head = bytes(self.buf[:end + 4])
            if head == self.last_head:                         # keep-alive clients repeat the same header block
                method, target, version, headers = self.last_parsed
                headers = headers.copy()
            else:
                try:
                    parsed = _parse_head(head, app.max_header)
                except HTTPError as e:
                    self._write(_json_response({"error": e.message}, e.status), False)
                    self._close()
                    return
                method, target, version, headers = parsed
                self.last_head, self.last_parsed = head, (method, target, version, headers.copy())
            te = headers.get("transfer-encoding", "").lower()
            if te not in ("", "identity", "chunked"):
                self._write(_json_response({"error": "only the chunked transfer coding is accepted"}, 501), False)
                self._close()
                return
            if te == "chunked":                                # a chunked body (with Content-Length too: refused)
                if "content-length" in headers:
                    self._write(_json_response({"error": "both Content-Length and Transfer-Encoding"}, 400), False)
                    self._close()
                    return
                try:
                    r = _dechunk(self.buf, end + 4, app.max_body)
                except HTTPError as e:
                    self._write(_json_response({"error": e.message}, e.status), False)
                    self._close()
                    return
                if r is None:
                    self._arm(app.body_timeout)
                    return                                     # wait for the rest of the body
                body, used = r
                del self.buf[:end + 4 + used]
            else:
                try:
                    n = int(headers.get("content-length", "0") or 0)
                except ValueError:
                    n = -1
                if n < 0:
                    self._write(_json_response({"error": "bad Content-Length"}, 400), False)
                    self._close()
                    return
                if n > app.max_body:
                    self._write(_json_response({"error": "payload too large"}, 413), False)
                    self._close()
                    return
                if len(self.buf) < end + 4 + n:
                    self._arm(app.body_timeout)
                    return                                     # wait for the rest of the body
                body = bytes(self.buf[end + 4:end + 4 + n])
                del self.buf[:end + 4 + n]
            self.first = False
            path, _, qs = target.partition("?")
            if not path.startswith("/") or "\x00" in path:
                self._write(_json_response({"error": "bad request target"}, 400), False)
                self._close()
                return
            if headers.get("upgrade", "").lower() == "websocket" and app.ws_routes:
                self._upgrade(method, path, qs, headers)
                return
            keep = version == "HTTP/1.1" and headers.get("connection", "").lower() != "close"
            if "%" in path and "%2f" not in path.lower():
                path = unquote(path)
            req = Request(method, path, _query(qs), headers, body, self.client)
            route_key = _route_key(app, req)
            score = app._fast.get(route_key, 0) if route_key is not None else -1
            if score >= _INLINE_AFTER:                         # proven fast: run it here, watch the wall time only
                t0 = req.started
                resp = app.dispatch(req)
                dt = time.perf_counter() - t0
                if dt > 0.002:                                 # slow this time: three strikes and it moves
                    strikes = app._strikes.get(route_key, 0) + 1
                    app._strikes[route_key] = strikes
                    if strikes >= 3:
                        app._fast[route_key] = -1_000_000
                elif dt < 0.0005 and route_key in app._strikes:
                    app._strikes.pop(route_key, None)
                self._write(resp, keep, method == "HEAD")
                if not keep:
                    self._close()
                    return
                self._arm(app.keepalive_timeout)
                continue
            if score >= 0 and app._probe.pop(route_key, False):
                t0, c0 = time.perf_counter(), time.thread_time()
                resp = app.dispatch(req)
                dt, cpu = time.perf_counter() - t0, time.thread_time() - c0
                if cpu > 0.002:                                # too heavy for the loop: back to the workers for good
                    app._fast[route_key] = -1_000_000
                elif dt > 0.002:                               # blocked (I/O) or waited for the GIL: three strikes
                    strikes = app._strikes.get(route_key, 0) + 1
                    app._strikes[route_key] = strikes
                    if strikes >= 3:
                        app._fast[route_key] = -1_000_000
                elif dt < 0.0005:
                    app._strikes.pop(route_key, None)
                    if score < _INLINE_AFTER:                  # a probe that was fast: promote in a few steps
                        app._fast[route_key] = score + 4
                self._write(resp, keep, method == "HEAD")
                if not keep:
                    self._close()
                    return
                self._arm(app.keepalive_timeout)
                continue
            self.busy = True
            if self.timer is not None:                         # the handler timeout governs from here
                self.timer.cancel()
                self.timer = None
            self.t.pause_reading()
            fut = self.loop.run_in_executor(None, _timed, app.dispatch, req)
            timer = self.loop.call_later(app.handler_timeout, lambda f=fut: f.cancel())

            def done(f, keep=keep, head_only=method == "HEAD", req=req, timer=timer, rk=route_key):
                timer.cancel()
                if f.cancelled():
                    resp = _json_response({"error": "handler timed out", "id": req.id}, 504)
                    if rk is not None:
                        app._fast[rk] = -1_000_000
                else:
                    resp, dt, cpu = f.result()
                    if rk is not None:                         # fast and steady on the workers: run it inline
                        if dt < 0.0005:
                            app._fast[rk] = app._fast.get(rk, 0) + 1
                        elif cpu >= 0.002 or dt >= 1.0:        # heavy or blocking: stays on the workers
                            app._fast[rk] = -1_000_000
                        elif cpu < 0.0005 and app._fast.get(rk, 0) >= 0:
                            # little CPU but a long wall time: busy server or blocking I/O — measure it once on
                            # the loop itself (exact there) to tell which
                            app._probe[rk] = True
                self.busy = False
                if self.closed:
                    return
                self._write(resp, keep, head_only)
                if not keep:
                    self._close()
                    return
                self._arm(app.keepalive_timeout)
                try:
                    self.t.resume_reading()
                except Exception:                              # noqa: BLE001
                    pass
                if self.buf:
                    self._process()
            fut.add_done_callback(done)
            return

    def _write(self, resp, keep, head_only=False):
        h = resp.headers
        status = resp.status
        start = _STATUS_LINES.get((status, keep))
        if start is None:
            start = f"HTTP/1.1 {status} {STATUS.get(status, 'Status')}\r\n" \
                    f"{'Connection: keep-alive' if keep else 'Connection: close'}\r\n"
            if len(_STATUS_LINES) < 256:
                _STATUS_LINES[(status, keep)] = start
        lines = "".join([f"{k}: {v}\r\n" for k, v in h.items()])
        if lines.count("\n") != len(h) or lines.count("\r") != len(h):
            lines = "".join(f"{k}: {v}\r\n" for k, v in h.items()              # header injection guard
                            if "\r" not in f"{k}{v}" and "\n" not in f"{k}{v}")
        data = f"{start}Content-Length: {len(resp.body)}\r\n{'' if 'Server' in h else 'Server: apsi' + chr(13) + chr(10)}" \
               f"{lines}\r\n".encode("latin-1", "replace")
        self.t.write(data if head_only else data + resp.body)

    def _upgrade(self, method, path, qs, headers):
        """Hand the connection to the WebSocket code (stream based) without losing buffered bytes."""
        from . import websocket as _ws
        app = self.app
        for wr in app.ws_routes:
            params = wr.match(unquote(path))
            if params is None:
                continue
            reader = asyncio.StreamReader(limit=1 << 22)
            proto = asyncio.StreamReaderProtocol(reader)
            self.t.set_protocol(proto)
            proto.connection_made(self.t)
            if self.buf:
                reader.feed_data(bytes(self.buf))
                self.buf.clear()
            writer = asyncio.StreamWriter(self.t, proto, reader, self.loop)
            if self.timer is not None:
                self.timer.cancel()
            req = Request(method, path, _query(qs), headers, b"", self.client)
            req.params = params

            async def run():
                try:
                    await _ws.serve(app, wr, req, reader, writer, headers)
                finally:
                    if not self.closed:
                        self.closed = True
                        app.metrics.active -= 1
            self.loop.create_task(run())
            return
        self._write(_json_response({"error": "not found"}, 404), False)
        self._close()


def _new_loop():
    """uvloop (libuv; about twice the requests per second) when it is installed and APSI_UVLOOP is not 0,
    otherwise asyncio's own loop."""
    if os.environ.get("APSI_UVLOOP", "1") != "0" and sys.platform != "win32":
        try:
            import uvloop
            return uvloop.new_event_loop()
        except ImportError:
            pass
    return asyncio.new_event_loop()


def event_loop_name():
    loop = _new_loop()
    try:
        return type(loop).__module__.split(".")[0]
    finally:
        loop.close()


_STATUS_LINES = {}          # (status, keep-alive) -> the first two lines of the response head
_INLINE_AFTER = 32          # a route runs on the event loop after this many calls that each took < 0.5 ms


def _timed(f, req):
    """(response, wall seconds, CPU seconds of this thread). Under many connections the wall time includes
    waiting for the interpreter lock; the CPU time does not."""
    t0, c0 = time.perf_counter(), time.thread_time()
    r = f(req)
    return r, time.perf_counter() - t0, time.thread_time() - c0


def _route_key(app, req):
    """The handler a request will reach (for the inline/worker decision), or None for static files etc."""
    cache = app._route_cache
    k = (req.method, req.path)
    hit = cache.get(k)
    if hit is not None:
        return hit
    for i, route in enumerate(app.routes):
        if route.match(req.path) is not None:
            if len(cache) < 4096:
                cache[k] = i
            return i
    return None


def _arity(f):
    """How many positional parameters a handler takes (Apsi functions and Python callables)."""
    node = getattr(f, "_apsi_def", None)
    if node is not None and getattr(node, "params", None) is not None:
        return len([p for p in node.params if not p.star])
    import inspect
    try:
        return len([p for p in inspect.signature(f).parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty])
    except (TypeError, ValueError):
        return 1


def _bind(host, port, reuse_port=False):
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    s = socket.socket(fam, socket.SOCK_STREAM)
    if os.name != "nt":
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    else:
        s.setsockopt(socket.SOL_SOCKET, getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR), 1)
    if reuse_port and hasattr(socket, "SO_REUSEPORT"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    s.bind((host, port))
    s.listen(2048)
    s.setblocking(False)
    return s


_TOKEN = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


_HDR_BLOCK = re.compile(r"(?:[!#$%&'*+\-.^_`|~0-9A-Za-z]+:[^\r\n]*\r\n)*")
_HDR_LINE = re.compile(r"([!#$%&'*+\-.^_`|~0-9A-Za-z]+):[ \t]*([^\r\n]*?)[ \t]*\r\n")
_GUARDED = ("content-length", "host", "transfer-encoding")
_H2_PREFACE = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n"
_H2_OK = None


def _h2_available():
    """HTTP/2 under apsi run --python: with the h2 package (pip install h2); without it the server speaks HTTP/1.1.
    Programs built natively have their own HTTP/2."""
    global _H2_OK
    if _H2_OK is None:
        try:
            import h2.connection  # noqa: F401
            _H2_OK = os.environ.get("APSI_NO_HTTP2", "") in ("", "0")
        except ImportError:
            _H2_OK = False
    return _H2_OK


class _H2Conn(asyncio.Protocol):
    """One HTTP/2 connection (the h2 package's state machine): each stream's request goes through app.dispatch as
    an HTTP/1.1 request would (on the worker threads), its answer goes out as the window allows."""

    @classmethod
    def take_over(cls, old):
        new = cls(old.app, old.t, old.client)
        if old.timer is not None:
            old.timer.cancel()
            old.timer = None
        old.t.set_protocol(new)
        new.data_received(bytes(old.buf))
        old.buf.clear()
        old.closed = True                               # the connection is counted by the new protocol now
        return new

    def __init__(self, app, transport, client):
        import h2.config
        import h2.connection
        import h2.settings
        self.app, self.t, self.client = app, transport, client
        self.loop = asyncio.get_running_loop()
        self.c = h2.connection.H2Connection(h2.config.H2Configuration(client_side=False, header_encoding="utf-8"))
        self.c.local_settings = h2.settings.Settings(client=False, initial_values={
            h2.settings.SettingCodes.MAX_CONCURRENT_STREAMS: 100,
            h2.settings.SettingCodes.MAX_HEADER_LIST_SIZE: 65536})
        self.c.initiate_connection()
        self.reqs, self.out = {}, {}
        self.closed = False
        self._flush()

    def _flush(self):
        data = self.c.data_to_send()
        if data and not self.closed:
            self.t.write(data)

    def data_received(self, data):
        import h2.events
        import h2.exceptions
        try:
            events = self.c.receive_data(data)
        except h2.exceptions.ProtocolError:
            self._flush()
            self._close()
            return
        for ev in events:
            if isinstance(ev, h2.events.RequestReceived):
                self.reqs[ev.stream_id] = [dict(ev.headers), bytearray()]
            elif isinstance(ev, h2.events.DataReceived):
                r = self.reqs.get(ev.stream_id)
                self.c.acknowledge_received_data(ev.flow_controlled_length, ev.stream_id)
                if r is None:
                    continue
                r[1] += ev.data
                if len(r[1]) > self.app.max_body:
                    self.reqs.pop(ev.stream_id, None)
                    self.c.reset_stream(ev.stream_id, 11)
            elif isinstance(ev, h2.events.StreamEnded):
                r = self.reqs.pop(ev.stream_id, None)
                if r is not None:
                    self._request(ev.stream_id, r[0], bytes(r[1]))
            elif isinstance(ev, h2.events.WindowUpdated):
                self._pump()
            elif isinstance(ev, h2.events.StreamReset):
                self.reqs.pop(ev.stream_id, None)
                self.out.pop(ev.stream_id, None)
            elif isinstance(ev, h2.events.ConnectionTerminated):
                self._flush()
                self._close()
                return
        self._flush()

    def _request(self, sid, hd, body):
        app = self.app
        method, target = hd.get(":method", "GET"), hd.get(":path", "/")
        headers = {k: v for k, v in hd.items() if not k.startswith(":")}
        if ":authority" in hd:
            headers.setdefault("host", hd[":authority"])
        path, _, qs = target.partition("?")
        if not path.startswith("/") or "\x00" in path:
            self._answer(sid, _json_response({"error": "bad request target"}, 400), False)
            return
        if "%" in path and "%2f" not in path.lower():
            path = unquote(path)
        req = Request(method, path, _query(qs), headers, body, self.client)
        fut = self.loop.run_in_executor(None, _timed, app.dispatch, req)
        timer = self.loop.call_later(app.handler_timeout, lambda f=fut: f.cancel())

        def done(f):
            timer.cancel()
            resp = _json_response({"error": "handler timed out", "id": req.id}, 504) if f.cancelled() else f.result()[0]
            self._answer(sid, resp, method == "HEAD")
        fut.add_done_callback(done)

    def _answer(self, sid, resp, head_only):
        if self.closed:
            return
        hs = [(":status", str(resp.status))]
        for k, v in resp.headers.items():
            lk = str(k).lower()
            if lk in ("connection", "keep-alive", "transfer-encoding", "upgrade", "content-length") or \
                    "\r" in f"{k}{v}" or "\n" in f"{k}{v}":
                continue
            hs.append((lk, str(v)))
        if "Server" not in resp.headers:
            hs.append(("server", "apsi"))
        hs.append(("content-length", str(len(resp.body))))
        try:
            body = b"" if head_only else resp.body
            self.c.send_headers(sid, hs, end_stream=not body)
            if body:
                self.out[sid] = [memoryview(body), 0]
                self._pump()
        except Exception:                                 # noqa: BLE001 - the stream was reset meanwhile
            self.out.pop(sid, None)
        self._flush()

    def _pump(self):
        for sid in list(self.out):
            buf, at = self.out[sid]
            try:
                while at < len(buf):
                    room = min(self.c.local_flow_control_window(sid), self.c.max_outbound_frame_size)
                    if room <= 0:
                        break
                    chunk = buf[at:at + room]
                    at += len(chunk)
                    self.c.send_data(sid, bytes(chunk), end_stream=at >= len(buf))
            except Exception:                             # noqa: BLE001
                self.out.pop(sid, None)
                continue
            if at >= len(buf):
                self.out.pop(sid, None)
            else:
                self.out[sid][1] = at
        self._flush()

    def connection_lost(self, exc):
        if not self.closed:
            self.closed = True
            self.app.metrics.active -= 1

    def _close(self):
        if not self.closed:
            self.closed = True
            self.app.metrics.active -= 1
            self.t.close()


def _dechunk(buf, start, max_body):
    """A chunked request body in buf from start: (body, bytes used), or None when it is not all here yet.
    Raises HTTPError(400) for a malformed body and HTTPError(413) past max_body (the native server does the same)."""
    pos, out = start, []
    total = 0
    while True:
        e = buf.find(b"\r\n", pos)
        if e < 0:
            if len(buf) - pos > 64:
                raise HTTPError(400, "bad chunk size")
            return None
        line = bytes(buf[pos:e]).split(b";", 1)[0].strip()
        if len(line) > 16 or not line or any(ch not in b"0123456789abcdefABCDEF" for ch in line):
            raise HTTPError(400, "bad chunk size")
        size = int(line, 16)
        at = e + 2
        if size == 0:                                  # trailers (ignored) up to an empty line
            q = at
            while True:
                le = buf.find(b"\r\n", q)
                if le < 0:
                    return None
                if le == q:
                    return b"".join(out), le + 2 - start
                q = le + 2
        total += size
        if total > max_body:
            raise HTTPError(413, "payload too large")
        if len(buf) < at + size + 2:
            return None
        if buf[at + size:at + size + 2] != b"\r\n":
            raise HTTPError(400, "bad chunk")
        out.append(bytes(buf[at:at + size]))
        pos = at + size + 2


def _parse_head(head, limit):
    """Request line and headers. The whole header block is validated by one regular expression (token names,
    no folded or bare-CR lines) before it is split, which is both strict and fast."""
    if len(head) > limit:
        raise HTTPError(431, "headers too large")
    text = head.decode("latin-1")
    i = text.find("\r\n")
    parts = text[:i].split(" ")
    if len(parts) != 3 or not parts[2].startswith("HTTP/1.") or not _TOKEN.match(parts[0]):
        raise HTTPError(400, "bad request line")
    method, target, version = parts
    end = len(text) - 2                                  # the block ends with the empty line
    if not _HDR_BLOCK.fullmatch(text, i + 2, end):
        if any(line[:1] in (" ", "\t") for line in text[i + 2:end].split("\r\n")):
            raise HTTPError(400, "obsolete header folding is not allowed")
        raise HTTPError(400, "bad header")
    headers = {}
    n = 0
    for m in _HDR_LINE.finditer(text, i + 2, end):
        k = m.group(1).lower()
        if k in headers and k in _GUARDED:
            raise HTTPError(400, f"duplicate {k} header")     # request-smuggling guard
        headers[k] = m.group(2)
        n += 1
    if n > 100:
        raise HTTPError(431, "too many headers")
    return method.upper(), target, version, headers


def _query(qs):
    if not qs:
        return {}
    return {k: (v[0] if len(v) == 1 else v) for k, v in parse_qs(qs, keep_blank_values=True).items()}


# =========================================================================== auth helpers
def _b64u(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64u_dec(s):
    s = str(s)
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def jwt_sign(claims, secret, expires_in=3600):
    """Create an HS256 JSON Web Token. expires_in: seconds (number or Time quantity)."""
    from .interop import to_py
    exp = float(expires_in.v) if hasattr(expires_in, "v") else float(expires_in)
    payload = dict(to_py(claims))
    now = int(time.time())
    payload.setdefault("iat", now)
    if exp != 0:
        payload.setdefault("exp", now + int(exp))
    h = _b64u(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    p = _b64u(json.dumps(payload, separators=(",", ":")).encode())
    sig = hmac.new(str(secret).encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
    return f"{h}.{p}.{_b64u(sig)}"


def jwt_verify(token, secret, leeway=30):
    """Return the claims of a valid token, or none if the signature/expiry/algorithm is wrong."""
    from .interop import from_py
    try:
        h, p, s = str(token).split(".")
        header = json.loads(_b64u_dec(h))
        if header.get("alg") != "HS256":                 # blocks alg=none / key-confusion attacks
            return None
        expect = hmac.new(str(secret).encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expect, _b64u_dec(s)):
            return None
        claims = json.loads(_b64u_dec(p))
        now = time.time()
        if "exp" in claims and now > float(claims["exp"]) + float(leeway):
            return None
        if "nbf" in claims and now + float(leeway) < float(claims["nbf"]):
            return None
        return from_py(claims)
    except (ValueError, TypeError, KeyError):
        return None


def bearer_token(req):
    auth = req.headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return None


def require_jwt(secret, exempt=()):
    """A before-hook: rejects requests without a valid Bearer JWT; sets req.user to its claims."""
    exempt = tuple(exempt)

    def hook(req):
        if req.path in exempt or req.method == "OPTIONS":
            return None
        claims = jwt_verify(bearer_token(req) or "", secret)
        if claims is None:
            return Response(b'{"error":"unauthorized","status":401}', 401,
                            {"Content-Type": "application/json", "WWW-Authenticate": "Bearer"})
        req.user = claims
        return None
    return hook


def require_api_key(keys, header="x-api-key", exempt=()):
    """A before-hook accepting any of the given API keys (constant-time comparison)."""
    keys = [str(k).encode() for k in keys]
    exempt = tuple(exempt)

    def hook(req):
        if req.path in exempt or req.method == "OPTIONS":
            return None
        got = (req.headers.get(header.lower()) or "").encode()
        if not any(hmac.compare_digest(got, k) for k in keys):
            return Response(b'{"error":"unauthorized","status":401}', 401, {"Content-Type": "application/json"})
        return None
    return hook


def install(interp):
    def server(name="apsi", max_body=1 << 20, workers=None, max_connections=10000, log=True,
               handler_timeout=60.0, header_timeout=10.0, body_timeout=30.0, keepalive_timeout=15.0,
               security_headers=True):
        sec = lambda t: float(t.v) if hasattr(t, "v") else float(t)
        return App(name=name, max_body=max_body, workers=workers, max_connections=max_connections,
                   log=log, handler_timeout=sec(handler_timeout), header_timeout=sec(header_timeout),
                   body_timeout=sec(body_timeout), keepalive_timeout=sec(keepalive_timeout),
                   security_headers=security_headers, interp=interp)
    def websocket_connect(url, headers=None, timeout=10.0, subprotocols=None):
        from urllib.parse import urlparse
        from .security import check_net
        from .websocket import Client
        u = urlparse(str(url))
        check_net(interp, u.hostname, u.port or (443 if u.scheme == "wss" else 80), "websocket_connect()")
        return Client(str(url), headers, float(timeout.v) if hasattr(timeout, "v") else float(timeout), subprotocols)
    interp.modules["web"] = {
        "websocket_connect": websocket_connect,
        "server": server, "response": response, "redirect": redirect, "abort": abort,
        "jwt_sign": jwt_sign, "jwt_verify": jwt_verify, "bearer_token": bearer_token,
        "require_jwt": require_jwt, "require_api_key": require_api_key,
    }
