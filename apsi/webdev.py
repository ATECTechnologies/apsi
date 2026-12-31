"""`apsi web DIR`: serve any front-end (plain HTML, a React / JSX / Vue / Svelte build, a single-page app) with Apsi,
and an Apsi program's functions as its API on the same port, so the browser needs no CORS and no second server.

  apsi web site/                        # site/index.html at http://127.0.0.1:5173, every other path a file of site/
  apsi web dist/ --api app.apsi         # + app.apsi's functions: POST /api/<name> {"args": [...]}, GET /api
  apsi web site/ --reload               # the page reloads itself when a file of site/ (or the API program) changes
  apsi web dist/ --spa                  # client-side routes: an unknown path that is not a file gets index.html

What it does for each kind of front-end:
- a built app (Vite, Next export, CRA, Angular): point it at the build folder (dist/, out/, build/) with --spa;
- JSX without a build step: <script src="app.jsx"> (or type="text/babel" as for Babel standalone): Apsi turns
  the JSX into JavaScript as it serves it (apsi/jsx.py: no Babel, no CDN, works offline); inline text/babel
  scripts too; .mjs and .ts are served as JavaScript;
- a page that calls Apsi: fetch("/api/total", {method: "POST", body: JSON.stringify({args: [2, 3]})}).

The same safety as the rest of Apsi's server: no path leaves the folder, the API program runs under the permissions
given on the command line (--allow-*), request bodies are limited (1 MB)."""
import json
import mimetypes
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

for _ext, _type in ((".jsx", "text/javascript"), (".tsx", "text/javascript"), (".mjs", "text/javascript"),
                    (".ts", "text/javascript"), (".wasm", "application/wasm"), (".json", "application/json"),
                    (".svg", "image/svg+xml"), (".webmanifest", "application/manifest+json")):
    mimetypes.add_type(_type, _ext)

RELOAD_JS = b"""<script>(function(){var v=null;function p(){fetch('/__apsi/version').then(function(r){return r.text()})
.then(function(t){if(v!==null&&t!==v){location.reload()}v=t}).catch(function(){})}setInterval(p,700);p()})();</script>"""


def _tree_stamp(paths):
    """the newest modification time under the folders / files (what --reload watches)"""
    newest = 0.0
    for root in paths:
        if os.path.isfile(root):
            newest = max(newest, os.path.getmtime(root))
            continue
        for d, dirs, files in os.walk(root):
            dirs[:] = [x for x in dirs if x not in ("node_modules", ".git", "__pycache__")]
            for f in files:
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(d, f)))
                except OSError:
                    pass
    return newest


class Site:
    def __init__(self, root, spa=False, reload=False, api=None, api_file=None):
        self.root = os.path.realpath(root)
        self.spa = spa
        self.reload = reload
        self.api = api or {}                 # name -> callable(args, kwargs) -> JSON value
        self.api_file = api_file
        self.version = str(_tree_stamp([self.root] + ([api_file] if api_file else [])))
        if reload:
            threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        while True:
            time.sleep(0.5)
            self.version = str(_tree_stamp([self.root] + ([self.api_file] if self.api_file else [])))

    def file_for(self, path):
        """(full path, status) of the file a URL path names, or (None, 404); never outside the root"""
        rel = unquote(path).lstrip("/")
        full = os.path.realpath(os.path.join(self.root, rel))
        if not (full == self.root or full.startswith(self.root + os.sep)):
            return None, 403
        if os.path.isdir(full):
            full = os.path.join(full, "index.html")
        if os.path.isfile(full):
            return full, 200
        if self.spa and "." not in os.path.basename(rel):        # a client-side route (/users/7): the app's page
            idx = os.path.join(self.root, "index.html")
            if os.path.isfile(idx):
                return idx, 200
        return None, 404


_JSX = {}


def _jsx_cached(path, data):
    from .jsx import transform
    key = (path, os.path.getmtime(path), len(data))
    if key not in _JSX:
        _JSX[key] = transform(data.decode("utf-8")).encode("utf-8")
    return _JSX[key]


def _no_babel(html):
    """a page written for Babel standalone (type="text/babel") runs without it: the .jsx it loads comes turned
    into JavaScript, inline JSX is turned here, and the Babel script from a CDN is not needed"""
    import re
    if b"text/babel" not in html:
        return html
    from .jsx import transform
    text = html.decode("utf-8", "replace")
    text = re.sub(r'<script[^>]*src="[^"]*babel(?:\.min)?\.js"[^>]*>\s*</script>\s*', "", text, flags=re.I)

    def inline(m):
        attrs, body = m.group(1), m.group(2)
        kind = "module" if 'data-type="module"' in attrs else "text/javascript"
        attrs = re.sub(r'type="text/babel"', f'type="{kind}"', attrs)
        return f"<script{attrs}>{transform(body) if body.strip() else body}</script>"
    text = re.sub(r"<script([^>]*type=\"text/babel\"[^>]*)>(.*?)</script>", inline, text, flags=re.S | re.I)
    return text.encode("utf-8")


def make_handler(site):
    class Handler(BaseHTTPRequestHandler):
        server_version = "Apsi-web"

        def log_message(self, fmt, *args):                       # one short line per request
            print(f"  {self.command} {self.path} {args[1] if len(args) > 1 else ''}", flush=True)

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache" if site.reload else "public, max-age=60")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code, obj):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/__apsi/version":
                return self._send(200, site.version.encode(), "text/plain")
            if path in ("/api", "/api/"):
                return self._json(200, {"functions": sorted(site.api)})
            full, code = site.file_for(path)
            if full is None:
                return self._send(code, b"not found" if code == 404 else b"forbidden", "text/plain")
            with open(full, "rb") as fh:
                data = fh.read()
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            low = full.lower()
            if low.endswith((".jsx", ".tsx")):                  # JSX turned into JavaScript here (no Babel)
                try:
                    data = _jsx_cached(full, data)
                except Exception as e:                           # noqa: BLE001 - shown in the browser's console
                    msg = f"console.error({json.dumps(f'{os.path.basename(full)}: {e}')});"
                    return self._send(200, msg.encode(), "text/javascript; charset=utf-8")
            if ctype == "text/html":
                data = _no_babel(data)
            if site.reload and ctype == "text/html":            # the page reloads when a file changes
                i = data.lower().rfind(b"</body>")
                data = data[:i] + RELOAD_JS + data[i:] if i >= 0 else data + RELOAD_JS
            if ctype.startswith("text/") or ctype in ("application/json", "image/svg+xml"):
                ctype += "; charset=utf-8"
            self._send(200, data, ctype)

        def do_POST(self):
            path = urlparse(self.path).path
            if not path.startswith("/api/"):
                return self._json(404, {"error": "not found"})
            name = path[5:]
            fn = site.api.get(name)
            if fn is None:
                return self._json(404, {"error": f"no function {name!r}", "functions": sorted(site.api)})
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1 << 20:
                return self._json(413, {"error": "request body larger than 1 MB"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if isinstance(body, list):
                    body = {"args": body}
                result = fn(body.get("args", []), body.get("kwargs", {}))
                return self._json(200, {"result": result})
            except Exception as e:                               # noqa: BLE001 - reported to the page as JSON
                msg = getattr(e, "msg", None) or str(e)
                return self._json(400, {"error": msg, "kind": getattr(e, "kind", type(e).__name__)})
    return Handler


def api_from_program(args, path):
    """the top-level functions of an Apsi program, callable with JSON values (as apsi serve)"""
    from .cli import _read, _make_interp
    from .interop import to_py, from_py
    from .server import _is_apsi_fn
    src = _read(path)
    it = _make_interp(args, path)
    env = it.run(src, path)
    out = {}
    for k, v in env.vars.items():
        if _is_apsi_fn(v) and not k.startswith("_"):
            def call(a, kw, f=v):                             # (as apsi serve calls them)
                return to_py(f(*[from_py(x) for x in a], **{k2: from_py(x) for k2, x in kw.items()}))
            out[k] = call
    return out


def cmd_web(args):
    if not os.path.isdir(args.dir):
        print(f"apsi web: {args.dir} is not a folder (give the folder with index.html, or a build folder: dist/)")
        return 2
    api = api_from_program(args, args.api) if args.api else {}
    site = Site(args.dir, spa=args.spa, reload=args.reload, api=api, api_file=args.api)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(site))
    print(f"Apsi web: {os.path.abspath(args.dir)} at http://{args.host}:{args.port}/"
          + (f"  (API: {len(api)} function(s) at /api)" if api else "")
          + ("  (reload on change)" if args.reload else "") + ("  (single-page app)" if args.spa else ""), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def add_parser(sub, perm_flags):
    p = sub.add_parser("web", help="serve a front-end folder (HTML, JSX, a React/Vite build) and an Apsi API with it")
    p.add_argument("dir", help="the folder with index.html (or a build folder: dist/, out/, build/)")
    p.add_argument("--api", help="an Apsi program whose functions are served at /api/<name>")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5173)
    p.add_argument("--spa", action="store_true", help="unknown paths get index.html (client-side routes)")
    p.add_argument("--reload", action="store_true", help="the page reloads when a file changes")
    perm_flags(p)
    p.set_defaults(fn=cmd_web)
