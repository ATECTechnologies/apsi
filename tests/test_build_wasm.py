"""apsi build --wasm: an Apsi file's number functions as WebAssembly with an ES-module loader, run in Node.js."""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_build_lib import SRC  # noqa: E402

pytestmark = pytest.mark.skipif(not (shutil.which("wasm-ld") and shutil.which("node")), reason="wasm-ld and node")


def test_wasm_in_node(tmp_path):
    (tmp_path / "phys.apsi").write_text(SRC)
    r = subprocess.run([sys.executable, "-m", "apsi", "build", "--wasm", str(tmp_path / "phys.apsi")],
                       capture_output=True, text=True, timeout=600, env=dict(os.environ, PYTHONPATH=ROOT))
    assert r.returncode == 0, r.stdout + r.stderr
    d = tmp_path / "phys-wasm"
    assert (d / "phys.wasm").read_bytes()[:4] == b"\0asm"
    (d / "t.mjs").write_text("import { load } from './phys.js';\nconst m = await load();\n"
                             "console.log(m.hyp(3, 4), m.fib(50), m.fib(90), m.is_even(4));\n"
                             "try { m.fib(200) } catch (e) { console.log(e.message) }\n")
    out = subprocess.run(["node", str(d / "t.mjs")], capture_output=True, text=True, timeout=60)
    assert out.stdout == "5 12586269025 2880067194370816120n true\nfib(): an Int past 64 bits (code 2)\n", out.stderr
