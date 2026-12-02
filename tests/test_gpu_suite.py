"""`apsi gpu test` and `apsi gpu bench max` on the Emulator (the real card runs the same code)."""
import io
import os
import shutil
import tempfile
import unittest

from apsi import gpu_bench, gpu_suite, gpu_train as GT


class GpuSuite(unittest.TestCase):
    def setUp(self):
        self._device = GT.device
        GT.device = lambda name="cuda": (GT.Emulator(), "")

    def tearDown(self):
        GT.device = self._device

    def test_the_apsi_program_part(self):
        out = io.StringIO()
        self.assertEqual(gpu_suite._program(out), 0, out.getvalue())
        text = out.getvalue()
        self.assertIn("ALL OK", text)
        self.assertIn("stopped and resumed", text)

    def test_largest_model_ladder(self):
        ladder = list(gpu_bench.MAX_LADDER)
        try:
            gpu_bench.MAX_LADDER[:] = [("tiny", dict(d=32, heads=2, layers=1)), ("small", dict(d=64, heads=4, layers=2))]
            out = io.StringIO()
            rc, best = gpu_bench.largest(out=out, context=16, batch=2, vocab=50)
        finally:
            gpu_bench.MAX_LADDER[:] = ladder
        self.assertEqual(rc, 0, out.getvalue())
        self.assertEqual(best["size"], "small")

    def test_report_without_a_card(self):
        GT.device = lambda name="cuda": (None, "no NVIDIA driver")
        d = tempfile.mkdtemp()
        try:
            import contextlib
            with contextlib.redirect_stdout(io.StringIO()):
                rc = gpu_suite.run(os.path.join(d, "r"), quick=True)
            self.assertEqual(rc, 1)
            with open(os.path.join(d, "r", "report.txt"), encoding="utf-8") as fh:
                self.assertIn("RESULT: 0 of 1 parts passed", fh.read())
        finally:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()


def test_bench_times_repeated_runs_and_reports_the_median(monkeypatch):
    """apsi gpu bench: whole runs repeated, the median kept, steady from the median runs (no card needed: fit is
    replaced by one that takes a fixed time a step, with one slow run that must not move the result)."""
    import io, json, time as _t
    from apsi import gpu_bench

    class Ops:
        name = "fake card"
        launches = 0

        def sync(self):
            pass

        def start_profile(self):
            raise RuntimeError("no profile here")

    calls = {"n": 0}

    class R:
        history = [5.0]
        gpu_temperature = None
        params = None

    def fit(model, params, X, Y, batch_size=32, **kw):
        calls["n"] += 1
        steps = len(X) // batch_size
        slow = 0.05 if calls["n"] == 3 else 0.0          # one slow run (the first long run)
        _t.sleep(0.01 + steps * 0.001 + slow)
        return R()

    monkeypatch.setattr(GT, "device", lambda name="cuda": (Ops(), ""))
    monkeypatch.setattr(GT, "fit", fit)
    monkeypatch.setitem(gpu_bench.CONFIGS, "tiny", dict(vocab=50, d=16, heads=2, layers=1, context=8, batch=4))
    out = io.StringIO()
    assert gpu_bench.bench("tiny", 40, "auto", out=out) == 0
    text = out.getvalue()
    rec = json.loads(text.split("send this line back for tuning:\n")[1].strip())
    assert rec["runs"] == 3 and len(rec["tokens_per_s_runs"]) == 3
    assert "median run" in text and "ms a step" in text
    ideal = 40 * 4 * 8 / (0.01 + 40 * 0.001)                   # tokens / the time of an ordinary run
    assert 0.7 * ideal < rec["tokens_per_s"] < 1.05 * ideal, rec   # the slow run did not set the result
