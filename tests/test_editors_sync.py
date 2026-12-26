"""Every editor integration knows the language as it is: the keywords of the lexer and the parser, the library
modules, and snippets that parse."""
import json
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from apsi.lexer import KEYWORDS  # noqa: E402
from apsi.lsp import SOFT_KEYWORDS, _shared_modules  # noqa: E402

ED = os.path.join(ROOT, "editors")
WORDS = sorted((KEYWORDS | {"try", "except", "finally", "raise", "class", "match", "with", "yield", "async",
                            "await", "parallel"}) - {"true", "false", "none"})


def _read(rel):
    with open(os.path.join(ED, rel), encoding="utf-8") as fh:
        return fh.read()


@pytest.mark.parametrize("word", WORDS)
@pytest.mark.parametrize("editor", ["vscode/syntaxes/apsi.tmLanguage.json", "sublime/Apsi/Apsi.tmLanguage",
                                    "textmate/Apsi.tmbundle/Syntaxes/Apsi.tmLanguage", "vim/syntax/apsi.vim",
                                    "emacs/apsi-mode.el", "notepad++/Apsi.xml"])
def test_keyword_is_highlighted(editor, word):
    assert re.search(r"(?<![\w-])" + word + r"(?![\w-])", _read(editor)), f"{editor} lacks {word}"


def test_generated_editors_are_up_to_date(tmp_path):
    """tools/build_editors.py was run after the VS Code grammar and snippets changed"""
    import subprocess
    before = {p: _read(p) for p in ("sublime/Apsi/Apsi.tmLanguage", "textmate/Apsi.tmbundle/Syntaxes/Apsi.tmLanguage")}
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_editors.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for p, v in before.items():
        assert _read(p) == v, f"{p} is out of date: run tools/build_editors.py"


SNIPPETS = json.loads(_read("vscode/snippets/apsi.json"))


def _expand(body):
    text = "\n".join(body).replace("\t", "    ")
    text = re.sub(r"\$\{\d+\|([^,|}]*)[^}]*\|\}", r"\1", text)            # choices: the first
    while re.search(r"\$\{\d+:([^{}]*)\}", text):
        text = re.sub(r"\$\{\d+:([^{}]*)\}", r"\1", text)
    text = re.sub(r"(?<=[\w)\]\"'])\$0", "", text)                 # the final cursor after code: nothing
    text = text.replace("$0", "0")                                    # in an empty place: a value
    text = re.sub(r"\$\d+", "x", text)
    if text.rstrip().splitlines()[-1].lstrip().startswith("@"):          # a decorator: on a function
        text = text.rstrip() + "\nfn f():\n    pass"
    return text


@pytest.mark.parametrize("name", sorted(SNIPPETS))
def test_snippet_parses(name):
    from apsi.parser import parse
    text = _expand(SNIPPETS[name]["body"])
    if name in ("Main guard",):
        pytest.skip("a fragment")
    try:
        parse(text + "\n")
    except Exception as e:                       # noqa: BLE001
        if "fragment" in SNIPPETS[name].get("description", "").lower():
            pytest.skip("a fragment")
        raise AssertionError(f"snippet {name!r} does not parse: {e}\n{text}")


def test_completion_knows_the_library_and_soft_keywords():
    assert {"collide", "audio", "geometry"} <= set(_shared_modules())
    assert {"try", "except", "class", "match", "with"} <= SOFT_KEYWORDS
