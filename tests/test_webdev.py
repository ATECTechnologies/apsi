"""apsi web: a front-end folder served with an Apsi program's functions as its API (apsi/webdev.py)."""
import json
import os
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from apsi import webdev  # noqa: E402


def start(site):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), webdev.make_handler(site))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


def get(url, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def test_site_spa_reload_api(tmp_path):
    (tmp_path / "index.html").write_text("<html><body><div id=root></div></body></html>")
    (tmp_path / "app.jsx").write_text("export default () => <p>hi</p>")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "x.css").write_text("p{}")
    api = {"total": lambda a, kw: a[0] + a[1]}
    site = webdev.Site(str(tmp_path), spa=True, reload=True, api=api)
    httpd, base = start(site)
    try:
        code, ctype, body = get(base + "/")
        assert code == 200 and b"__apsi/version" in body                # reload script added to pages
        assert get(base + "/app.jsx")[1].startswith("text/javascript")
        assert get(base + "/assets/x.css")[1].startswith("text/css")
        assert get(base + "/users/7")[2].startswith(b"<html>")           # a client-side route: the app's page
        assert get(base + "/missing.png")[0] == 404                       # a missing file is not the page
        code, _, body = get(base + "/api/total", json.dumps({"args": [2, 3]}).encode())
        assert code == 200 and json.loads(body) == {"result": 5}
        assert get(base + "/api/nope", b"{}")[0] == 404
        assert json.loads(get(base + "/api")[2]) == {"functions": ["total"]}
        assert site.file_for("/../../etc/passwd")[1] == 403               # never outside the folder
    finally:
        httpd.shutdown()
