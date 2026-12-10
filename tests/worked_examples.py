"""The worked examples of the documentation (each "## Worked example" section of docs/*.md, and LANGUAGE chapter 29):
the first ```apsi block of the section, run as it is, must print the ```text block that follows it, on the Python
host and on Apsi's own runtime. Lines that time something are compared without their numbers (tests/example_parity).

    python tests/worked_examples.py             # all of them;  ... DATAFRAME LLM   only those pages
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DOCS = os.path.join(ROOT, "docs")
sys.path.insert(0, HERE)
from example_parity import same_line        # noqa: E402

BLOCK = re.compile(r"```(\w*)\n(.*?)\n```", re.S)


def examples():
    """(page, title, source, expected output, flags) for every worked example."""
    out = []
    for f in sorted(os.listdir(DOCS)):
        if not f.endswith(".md"):
            continue
        text = open(os.path.join(DOCS, f), encoding="utf-8").read()
        heads = [m for m in re.finditer(r"^## (Worked example: .*|29\. .*)$", text, re.M)]
        for h in heads:
            nxt = re.search(r"^## ", text[h.end():], re.M)
            sec = text[h.end(): h.end() + nxt.start()] if nxt else text[h.end():]
            blocks = list(BLOCK.finditer(sec))
            for i, b in enumerate(blocks):
                if b.group(1) == "apsi" and i + 1 < len(blocks) and blocks[i + 1].group(1) in ("text", ""):
                    if sec[b.end():blocks[i + 1].start()].strip():       # prose between: not its output
                        continue
                    src = b.group(2) + "\n"
                    m = re.search(r"#\s*run:\s*apsi run \S+((?:\s+--\S+)*)", src)
                    flags = m.group(1).split() if m else []
                    out.append((f, h.group(1), src, blocks[i + 1].group(2) + "\n", flags))
                    break
    return out


def run(src, flags, engine, d):
    p = os.path.join(d, "example.apsi")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(src)
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", APSI_RUN=engine, APSI_BUILD_WAIT="3600")
    r = subprocess.run([sys.executable, "-m", "apsi", "run", "example.apsi"] + flags, cwd=d, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", env=env, timeout=900)
    return r.returncode, r.stdout, ""


STAMP = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(\.\d+)?")


def _same(want, out):
    """The page's output and this run's: clock times masked; a training loss may differ by the order sums are taken
    in (a page shows one run), so numbers on a "loss" line are compared to within half."""
    a, b = STAMP.sub("<time>", want).splitlines(), STAMP.sub("<time>", out).splitlines()
    a = [x for x in a if x.strip()]
    b = [x for x in b if x.strip() and not x.startswith("apsi: note:")]
    if len(a) != len(b):
        return False, f"{len(b)} lines, the page shows {len(a)}"
    for i, (x, y) in enumerate(zip(a, b)):
        rel = 0.5 if "loss" in x else 1e-6
        if not same_line(x.rstrip(), y.rstrip(), rel):
            return False, f"line {i + 1}: page: {x!r}\n        run : {y!r}"
    return True, ""


def check(item):
    page, title, src, want, flags = item
    bad = []
    for engine in ("python", "aot"):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            rc, out, err = run(src, flags, engine, d)
        ok, why = _same(want, out)
        if not ok:
            bad.append(f"{engine}: {why}" + (f"\n        {out.strip()[-600:]}" if rc else ""))
    return bad


def main(argv):
    items = [x for x in examples() if not argv or any(x[0].startswith(a) for a in argv)]
    fails = 0
    for page, title, src, want, flags in items:
        bad = check((page, title, src, want, flags))
        fails += bool(bad)
        print(f"{'FAIL' if bad else 'PASS'}  {page}  {title}" + "".join("\n        " + b for b in bad), flush=True)
    print(f"worked examples: {len(items) - fails} passed, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
