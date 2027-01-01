"""use admin: a database admin page for a web app, the same on both engines: the token (header or login cookie),
local-only without one, names checked against the database (no SQL from a visitor), read_only."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WANT = """401
401 true
200 {"tables": ["users"], "read_only": false}
200 {"ok": true}
1 ["bob"]
[["ann", 32], ["cy", 40]]
400 {"error": "no column \\"name; drop table users\\" in users", "status": 400}
404
303 apsi_admin=s3cret; Path=/admin; HttpOnly; SameSite=Strict
200
200 true
200 401
403
"""


@pytest.mark.parametrize("engine", [["run"], ["run", "--python"]], ids=["own", "bytecode"])
def test_admin_page(engine):
    r = subprocess.run([sys.executable, "-m", "apsi", *engine, os.path.join(ROOT, "tests", "web_admin.apsi")],
                       capture_output=True, text=True, timeout=900, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.stdout == WANT, r.stdout + r.stderr
