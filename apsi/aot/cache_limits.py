"""The caches native builds keep, and their size limit.

Kept under ~/.apsi/cache (APSI_CACHE): rt/programs (linked programs), rt/units (compiled parts of large programs),
rt/<key> (the runtime's objects per compiler, flags and source) and compiled/aot (the programs `apsi run` built).
Together they stay under APSI_CACHE_MB megabytes (default 4096): after a build, at most every ten minutes, the
entries used least recently go first. `apsi cache info` shows the sizes; `apsi cache clear` empties them."""
import os
import re
import shutil
import time

_HEX = re.compile(r"^[0-9a-f]{24}$")


def base():
    return os.environ.get("APSI_CACHE") or os.path.join(os.path.expanduser("~"), ".apsi", "cache")


def _size(p):
    if os.path.isfile(p):
        try:
            return os.path.getsize(p)
        except OSError:
            return 0
    n = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n


def _used(p):
    """When an entry was last used: a file's time, or the newest file directly in a folder."""
    try:
        if os.path.isfile(p):
            return os.path.getmtime(p)
        t = os.path.getmtime(p)
        for f in os.listdir(p):
            try:
                t = max(t, os.path.getmtime(os.path.join(p, f)))
            except OSError:
                pass
        return t
    except OSError:
        return 0.0


def entries():
    """(last used, path, bytes, kind) for every entry of the build caches."""
    out = []
    rt = os.path.join(base(), "rt")
    for kind, folder, ok in (("programs", os.path.join(rt, "programs"), lambda n: True),
                             ("parts", os.path.join(rt, "units"), lambda n: n.endswith(".o")),
                             ("runtime", rt, lambda n: bool(_HEX.match(n))),
                             ("run", os.path.join(base(), "compiled", "aot"), lambda n: True)):
        try:
            names = os.listdir(folder)
        except OSError:
            continue
        for n in names:
            p = os.path.join(folder, n)
            if not ok(n) or n.startswith(".") or n.endswith(".tmp"):
                continue
            if kind == "run" and os.path.exists(os.path.join(p, "building")):
                continue                                         # being built right now
            out.append((_used(p), p, _size(p), kind))
    return out


def limit_bytes():
    try:
        return float(os.environ.get("APSI_CACHE_MB", "4096")) * 1048576
    except ValueError:
        return 4096 * 1048576.0


def over_limit(limit=None, keep=()):
    """[(path, bytes)] prune() would remove: the least recently used entries past the limit."""
    limit = limit_bytes() if limit is None else limit
    es = sorted(entries())
    total = sum(e[2] for e in es)
    out = []
    keep = {os.path.abspath(k) for k in keep}
    for used, p, size, _kind in es:
        if total <= limit:
            break
        if os.path.abspath(p) in keep or time.time() - used < 60:
            continue
        out.append((p, size))
        total -= size
    return out


def leftovers():
    """Half-built runtime folders (a build that was stopped) older than an hour."""
    rt = os.path.join(base(), "rt")
    out = []
    try:
        for n in os.listdir(rt):
            p = os.path.join(rt, n)
            if os.path.isdir(p) and "-" in n and _HEX.match(n.split("-")[0]) and time.time() - _used(p) > 3600:
                out.append(p)
    except OSError:
        pass
    return out


def prune(limit=None, keep=()):
    """Remove the least recently used entries until the caches fit in `limit` bytes; returns the bytes freed."""
    limit = limit_bytes() if limit is None else limit
    es = sorted(entries())
    total = sum(e[2] for e in es)
    freed = 0
    keep = {os.path.abspath(k) for k in keep}
    for used, p, size, _kind in es:
        if total <= limit:
            break
        if os.path.abspath(p) in keep or time.time() - used < 60:   # just made or used: another run may need it
            continue
        try:
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
        except OSError:
            continue
        total -= size
        freed += size
    return freed


def maybe_prune(keep=()):
    """prune(), at most every ten minutes (a stamp file says when it last ran); never fails a build."""
    try:
        stamp = os.path.join(base(), "rt", ".pruned")
        if os.path.exists(stamp) and time.time() - os.path.getmtime(stamp) < 600:
            return
        os.makedirs(os.path.dirname(stamp), exist_ok=True)
        with open(stamp, "w", encoding="utf-8") as fh:
            fh.write(str(time.time()))
        prune(keep=keep)
    except OSError:
        pass


def touch(p):
    """Mark an entry as used now (a cache hit), so it is kept longest."""
    try:
        os.utime(p, None)
    except OSError:
        pass


def info():
    """{kind: [entries, bytes]} for the build caches, plus the other caches under the same folder."""
    out = {}
    for _used_, _p, size, kind in entries():
        k = out.setdefault(kind, [0, 0])
        k[0] += 1
        k[1] += size
    for name, sub in (("checked programs", ("compiled",)), ("card kernels", ("gpu",)), ("@native", ("native",))):
        p = os.path.join(base(), *sub)
        if os.path.isdir(p):
            n = _size(p) - (out.get("run", [0, 0])[1] if name == "checked programs" else 0)
            out[name] = [None, n]
    return out


def clear(everything=False):
    """Empty the build caches (and with everything=True every cache under the folder); returns the bytes freed."""
    freed = 0
    for _used_, p, size, _kind in entries():
        try:
            shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
            freed += size
        except OSError:
            pass
    if everything:
        for sub in ("compiled", "gpu", "native", "c"):
            p = os.path.join(base(), sub)
            if os.path.isdir(p):
                freed += _size(p)
                shutil.rmtree(p, ignore_errors=True)
    return freed
