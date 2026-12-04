"""apsi gpu bench: complete 2-epoch trainings on a fixed synthetic English corpus (the speed measure of 3.07.2).

Every number is a whole training run trained to the end: tokens/s = all tokens of the 2 epochs / the wall time of the
whole training, and each epoch's own speed. The corpus is made here, by a few lines of code, from a fixed vocabulary
and a fixed seed: the same bytes on every run, every machine and every version, in well under a second.

This file imports only `apsi.layers`, `apsi.gpu_train` and `apsi.stdlib`, so it also measures an older Apsi the same
way:  set PYTHONPATH=<old source>  and run  python <this file> 127m  (the bench of BUILD_AND_BENCH_APSI_3.07.2.bat).
"""
import io
import json
import sys
import time

import numpy as np

WORDS = """the a an and or but if then when while because so very more most less some many few all every each
other new old good great small large long short high low early late young big little own same right left next last
first second third time year day week night morning world life hand part child eye woman man place work case point
government company number group problem fact water air fire earth light sound voice music word story book page letter
city town country house room door window table chair road river mountain tree flower garden field animal bird fish
horse dog cat food bread milk coffee tea friend family mother father brother sister teacher student doctor worker
make take give find tell ask seem feel try leave call keep let begin help show hear play run move live believe hold
bring write sit stand lose pay meet learn change lead understand watch follow stop create speak read spend grow open
walk win offer remember love consider appear buy wait serve send expect build stay fall cut reach kill remain
quickly slowly quietly together always never often sometimes today tomorrow yesterday here there""".split()

CONFIGS = {
    "127m": dict(vocab=256, d=1024, heads=16, layers=10, context=128, batch=32),
    "11m": dict(vocab=256, d=384, heads=6, layers=6, context=128, batch=32),
    "modern": dict(vocab=256, d=1024, heads=16, layers=10, context=128, batch=32, kv_heads=4, rope=True,
                   qk_norm=True, norm="rms", ffn="swiglu"),
}
WINDOWS = 4480          # training windows of 128 tokens in each epoch (2.6.0 measured 4,441); a multiple of 32


def corpus(n_bytes, seed=20261202):
    """Synthetic English text: sentences of 5 to 14 words from WORDS, drawn with a 64-bit xorshift generator (its
    own code, so the bytes never depend on a library version)."""
    s = seed & 0xFFFFFFFFFFFFFFFF or 1
    out, size = [], 0

    def nxt():
        nonlocal s
        s ^= (s << 13) & 0xFFFFFFFFFFFFFFFF
        s ^= s >> 7
        s ^= (s << 17) & 0xFFFFFFFFFFFFFFFF
        return s

    while size < n_bytes:
        k = 5 + nxt() % 10
        ws = [WORDS[nxt() % len(WORDS)] for _ in range(k)]
        sent = " ".join(ws).capitalize() + (". " if nxt() % 5 else "? ")
        out.append(sent)
        size += len(sent)
    return "".join(out).encode("ascii")[:n_bytes]


def windows(context=128, n=WINDOWS):
    """n non-overlapping windows of context+1 byte tokens: inputs and next-token targets."""
    ids = np.frombuffer(corpus(n * (context + 1)), dtype=np.uint8).astype(np.int64).reshape(n, context + 1)
    return ids[:, :-1], ids[:, 1:]


class _Stamps(io.TextIOBase):
    """Passes the output through and notes when each "epoch" line of fit's log arrives (the end of that epoch)."""

    def __init__(self, inner):
        self.inner, self.marks = inner, []

    def write(self, s):
        if s.lstrip().startswith("epoch"):
            self.marks.append(time.perf_counter())
        return self.inner.write(s)

    def flush(self):
        self.inner.flush()


def run(which="127m", epochs=2, repeats=3, precision="auto", out=None):
    from apsi import layers as L, gpu_train as GT
    from apsi.stdlib import adamw
    out = out or sys.stdout
    cfg = dict(CONFIGS[which])
    ops, why = GT.device("cuda")
    if ops is None:
        print(f"no GPU: {why}", file=out)
        return 1, None
    block = {k: cfg.pop(k) for k in ("kv_heads", "rope", "qk_norm", "norm", "ffn") if k in cfg}
    batch = cfg.pop("batch")
    t = time.perf_counter()
    X, Y = windows(cfg["context"])
    made = time.perf_counter() - t
    model = L.transformer_lm(cfg["vocab"], d=cfg["d"], heads=cfg["heads"], layers=cfg["layers"],
                             context=cfg["context"], **block)
    count = None
    try:
        from apsi.values import tree_leaves
        count = sum(int(np.asarray(a).size) for a in tree_leaves(model.init(seed=0)) if isinstance(a, np.ndarray))
    except Exception:                                         # noqa: BLE001 - an older Apsi without tree_leaves
        pass
    tokens = X.size * epochs
    print(f"{which}: {count / 1e6:.1f} M parameters, " if count else f"{which}: ", end="", file=out)
    print(f"{len(X)} windows of {cfg['context']} tokens an epoch (synthetic English corpus, {X.size + len(X):,} bytes "
          f"made in {made:.2f} s), batch {batch}, {epochs} epochs x {repeats} runs, precision {precision}", file=out)
    runs = []
    for i in range(max(1, int(repeats))):
        params = model.init(seed=0)
        stamps = _Stamps(out)
        old, sys.stdout = sys.stdout, stamps
        try:
            ops.sync()
            t0 = time.perf_counter()
            res = GT.fit(model, params, X, Y, loss="cross_entropy", opt=adamw(lr=1e-3), epochs=epochs,
                         batch_size=batch, verbose=True, precision=precision, ops=ops)
            ops.sync()
            wall = time.perf_counter() - t0
        finally:
            sys.stdout = old
        ends = stamps.marks[-epochs:] if len(stamps.marks) >= epochs else []
        per = []
        if ends:
            prev = t0
            for e in ends:
                per.append(X.size / max(e - prev, 1e-9))
                prev = e
        tps = tokens / wall
        runs.append(tps)
        ep_txt = ", ".join(f"epoch {k + 1} {v:,.0f}" for k, v in enumerate(per))
        print(f"run {i + 1}: {tps:,.0f} tokens/s over {wall:.1f} s for {epochs} whole epochs"
              + (f" ({ep_txt} tokens/s)" if ep_txt else "")
              + f", loss {res.history[0]:.3f} -> {res.history[-1]:.3f}"
              + (f", {GT.LAST_REPLAY['replayed']} of {GT.LAST_REPLAY['steps']} steps replayed"
                 if getattr(GT, "LAST_REPLAY", None) else ""), file=out, flush=True)
    _profile(GT, model, X, Y, batch, cfg["context"], precision, ops, adamw, out)
    med = sorted(runs)[len(runs) // 2]
    print(f"\n{which}: {med:,.0f} tokens/s, median of {len(runs)} whole {epochs}-epoch trainings "
          f"(runs {min(runs):,.0f} to {max(runs):,.0f})", file=out)
    print(json.dumps({"bench": "epochs", "model": which, "epochs": epochs, "windows": len(X),
                      "tokens_per_s_median": round(med), "runs": [round(r) for r in runs],
                      "card": getattr(ops, "name", None)}), file=out)
    return 0, med


def _profile(GT, model, X, Y, batch, context, precision, ops, adamw, out):
    """Where the card's time goes: 8 steps with every kernel timed on the card's own clock (what to fuse or tune
    next), and the speed the kernels alone would allow."""
    if not hasattr(ops, "start_profile"):
        return
    steps = 8
    try:
        ops.start_profile()
        GT.fit(model, model.init(seed=0), X[:steps * batch], Y[:steps * batch], loss="cross_entropy",
               opt=adamw(lr=1e-3), epochs=1, batch_size=batch, verbose=False, precision=precision, ops=ops)
        prof = ops.stop_profile()
    except Exception as e:                                    # noqa: BLE001
        print(f"(no kernel profile: {type(e).__name__}: {e})", file=out)
        return
    total = sum(t for t, _ in prof.values())
    if not total:
        return
    groups = {}
    for name, (t, c) in prof.items():
        g = name.split(" ")[0]
        gt, gc = groups.get(g, (0.0, 0))
        groups[g] = (gt + t, gc + c)
    launches = sum(c for _, c in prof.values()) / steps
    print(f"\nkernels alone: {steps * batch * context / total:,.0f} tokens/s ({1000 * total / steps:.2f} ms of card time "
          f"a step, {launches:.0f} launches a step)", file=out)
    print("kernel                       share    ms/step  launches/step", file=out)
    for g, (t, c) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:20]:
        print(f"{g:<28} {100 * t / total:5.1f} %  {1000 * t / steps:8.3f}  {c / steps:6.1f}", file=out)


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    which = a[0] if a else "127m"
    if which not in CONFIGS:
        print(f"models: {', '.join(CONFIGS)}")
        return 2
    return run(which)[0]


if __name__ == "__main__":
    sys.exit(main())
