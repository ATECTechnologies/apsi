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


def test_jsx_is_served_as_javascript_without_babel(tmp_path):
    """JSX turned into React.createElement calls by Apsi itself; a page written for Babel standalone works
    offline: its CDN script is dropped and its text/babel scripts become JavaScript"""
    import shutil
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    shutil.copy(os.path.join(here, "jsx_sample.jsx"), tmp_path / "app.jsx")
    (tmp_path / "index.html").write_text(
        '<html><head><script src="https://unpkg.com/@babel/standalone/babel.min.js"></script></head><body>'
        '<script type="text/babel" src="app.jsx"></script>'
        '<script type="text/babel">const el = <h1 title="t">Hi</h1>;</script></body></html>')
    site = webdev.Site(str(tmp_path), spa=False, reload=False, api={})
    httpd, base = start(site)
    try:
        code, ctype, js = get(base + "/app.jsx")
        assert code == 200 and ctype.startswith("text/javascript")
        assert b"<div" not in js and b'React.createElement("div"' in js
        page = get(base + "/")[2].decode()
        assert "babel.min.js" not in page and "text/babel" not in page
        assert 'React.createElement("h1", {title: "t"}, "Hi")' in page
    finally:
        httpd.shutdown()
    (tmp_path / "app.js").write_bytes(js)
    if shutil.which("node"):                                  # the JavaScript it made runs and builds the tree
        r = subprocess.run(["node", os.path.join(here, "jsx_check.js"), str(tmp_path / "app.js")], capture_output=True,
                           text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        tree = json.loads(r.stdout)
        assert tree["t"] == "div" and tree["p"] == {"className": "box", "id": "x2", "extra": 5, "hidden": True}
        assert tree["k"][:3] == ["Hello ", "Ann", "!   & welcome"]
        assert tree["k"][3]["k"][0][1] == {"t": "li", "p": {"key": 2}, "k": [4]}
