"""`apsi guide` (the language in one text, for people and AI assistants) and `apsi doc` on modules written in Apsi;
class patterns on structs (`case Point(x, y):`)."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apsi(*args, inp=None):
    return subprocess.run([sys.executable, "-m", "apsi", *args], cwd=ROOT, capture_output=True, text=True,
                          input=inp, timeout=600)


def test_guide_text():
    r = apsi("guide")
    assert r.returncode == 0, r.stderr
    for part in ("## Syntax", "## Functions", "## Physical units", "## Errors", "## Commands"):
        assert part in r.stdout


@pytest.mark.parametrize("topic", ["syntax", "types", "functions", "structs", "units", "tensors", "errors",
                                   "modules", "commands"])
def test_guide_topic(topic):
    r = apsi("guide", "--topic", topic)
    assert r.returncode == 0 and r.stdout.startswith("## ")


def test_guide_bad_topic():
    r = apsi("guide", "--topic", "nope")
    assert r.returncode == 2 and "the topics:" in r.stderr


def test_guide_json():
    r = apsi("guide", "--json")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert {"keywords", "builtins", "modules", "commands", "error_kinds", "topics"} <= set(d)
    names = {b["name"] for b in d["builtins"]}
    assert {"print", "len", "sqrt", "tensor"} <= names
    mods = {m["module"] for m in d["modules"]}
    assert {"nn", "layers", "llm"} <= mods
    assert "guide" in {c["command"] for c in d["commands"]}
    assert "struct" in d["keywords"] and "match" in d["keywords"]


def test_guide_full_has_reference():
    r = apsi("guide", "--full")
    assert r.returncode == 0 and "## Every built-in" in r.stdout and "`llm` (written in Apsi)" in r.stdout


def test_doc_library_module():
    r = apsi("doc", "llm")
    assert r.returncode == 0 and "fn create(" in r.stdout
    r = apsi("doc", "llm.create")
    assert r.returncode == 0 and "fn create(" in r.stdout


SRC = '''struct Point:
    x: Float
    y: Float
struct Circle:
    r: Float
fn d(p):
    match p:
        case Point(x, y) if x > 5: return "far"
        case Point(x, y=yy): return x + yy
        case Circle(r) | Point(r, 0.0): return r
        case [Point(a, b), *rest]: return a * b + len(rest)
        case _: return -1
print(d(Point(1.0, 2.0)), d(Point(9.0, 1.0)), d(Circle(4.0)), d([Point(2.0, 3.0), 1, 2]), d(3))
'''


def test_struct_class_pattern(tmp_path):
    f = tmp_path / "m.apsi"
    f.write_text(SRC)
    r = apsi("run", str(f))
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["3.0", "far", "4.0", "8.0", "-1"]
