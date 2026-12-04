"""`use rt` — real-time loops at 1000–2000 Hz and video pipelines from 640×480 to 3840×2160.

One scheduler instead of a flood of commands: you describe *what* runs and *how often*, and one precise loop
calls it on time. Waiting is a coarse sleep followed by a short spin on the high-resolution clock, so ticks land
within microseconds of their deadline while the CPU stays mostly idle.

    use rt
    fn control(tick, t):                       # called 1000 times per second
        ...
    let stats = rt.loop(1000, control, seconds=5)
    print(stats.hz, stats.jitter_p99_us, stats.missed)

    for tick in rt.ticks(2000, seconds=1):     # the same timing as a for loop (2 kHz)
        ...

    let s = rt.scheduler()                     # many tasks, one loop, each at its own rate
    s.every(1ms, read_sensor)
    s.every(10ms, update_model)
    s.every(100ms, draw)
    let report = s.run(seconds=10)

Video (one command runs the whole pipeline — capture thread, newest-frame-only hand-off, your function,
timing, adaptive resolution under load, error isolation):

    let cam = rt.camera(0, width=1920, height=1080, fps=60)     # or rt.synthetic(1920, 1080, fps=240)
    fn process(frame, info):
        let m = rt.motion(info.prev_gray, rt.gray(frame))
        ...
    let report = rt.video(cam, process, fps=120, seconds=10)
    print(report)

Frame helpers (OpenCV when installed — SIMD and multithreaded — otherwise NumPy; `rt.backend("gpu")` moves the
frame helpers to CUDA through PyTorch or CuPy when present):
    rt.gray  rt.resize  rt.downsample  rt.diff  rt.motion  rt.ema  rt.box_blur  rt.edges  rt.threshold
    rt.fps_meter
Detection: rt.background() (.update(frame) -> moving, mask, objects, light), rt.blobs(mask), rt.tracker()
(.update(objects) -> id, cx, cy, vx, vy, box). 3-D: rt.intrinsics, rt.rotation, rt.transform, rt.project,
rt.locate, rt.backproject, rt.stereo_depth.
"""
import gc
import os
import sys
import threading
import time

import math
import numpy as np

from .units import Quantity

# the last part of each wait busy-waits on the clock for microsecond accuracy; the rest sleeps. Linux sleeps wake
# within ~60 µs once the timer slack is 1 ns (set while a loop runs); Windows' high-resolution timer (Python 3.11+)
# within ~0.5 ms; elsewhere keep a wider margin. A shorter spin is less CPU for the same accuracy.
_SPIN_NS = 200_000 if sys.platform.startswith("linux") else (
    600_000 if sys.platform.startswith("win") and sys.version_info >= (3, 11) else 1_500_000)
_THREADS = max(1, min(8, (os.cpu_count() or 1) - 1))     # frame helpers split large frames over these
_POOL = None
_MEMO = [None, None]           # rt.video: the frame being processed and its gray image (rt.gray(frame) reuses it)


def _par_rows(h, fn, min_rows=64):
    """fn(r0, r1) over horizontal bands of a frame, on worker threads (NumPy releases the GIL in its loops)."""
    global _POOL
    n = min(_THREADS, max(1, h // min_rows))
    if n <= 1:
        fn(0, h)
        return
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=_THREADS, thread_name_prefix="apsi-rt")
    step = (h + n - 1) // n
    futs = [_POOL.submit(fn, r, min(h, r + step)) for r in range(step, h, step)]
    fn(0, min(h, step))
    for f in futs:
        f.result()

class _LazyCV:
    """OpenCV, imported on first use (it takes ~20 ms to load); falsy when it is not installed."""
    _mod = None
    _tried = False

    def _load(self):
        if not _LazyCV._tried:
            _LazyCV._tried = True
            try:
                import cv2
                cv2.setUseOptimized(True)
                _LazyCV._mod = cv2
            except Exception:                              # noqa: BLE001
                _LazyCV._mod = None
        return _LazyCV._mod

    def __bool__(self):
        return self._load() is not None

    def __repr__(self):
        return "true" if self else "false"

    def __getattr__(self, k):
        m = self._load()
        if m is None:
            raise AttributeError(k)
        return getattr(m, k)


_cv = _LazyCV()                    # OpenCV is optional; everything works without it


def _seconds(v):
    """A period from a time quantity (1ms), a number of seconds, or none."""
    if v is None:
        return None
    if isinstance(v, Quantity):
        return float(v.v)
    return float(v)


def _record(**kw):
    from .values import Record
    return Record(**kw)


# ------------------------------------------------------------------------------------------- timing
class _Realtime:
    """Everything that makes a loop steadier while it runs, undone afterwards:
    1 ms timer resolution on Windows, the garbage collector paused (no surprise pauses mid-frame), and a higher
    thread priority where the OS allows it without admin rights."""

    def __enter__(self):
        self.undo = []
        if sys.platform.startswith("win"):
            try:
                import ctypes
                ctypes.windll.winmm.timeBeginPeriod(1)
                self.undo.append(lambda: ctypes.windll.winmm.timeEndPeriod(1))
                k = ctypes.windll.kernel32
                th = k.GetCurrentThread()
                old = k.GetThreadPriority(th)
                if k.SetThreadPriority(th, 2):              # THREAD_PRIORITY_HIGHEST
                    self.undo.append(lambda: k.SetThreadPriority(th, old))
            except Exception:                               # noqa: BLE001
                pass
        elif sys.platform.startswith("linux"):
            try:                                            # timers wake on time, not up to 50 µs late
                import ctypes
                libc = ctypes.CDLL(None, use_errno=True)
                libc.prctl(29, 1, 0, 0, 0)                  # PR_SET_TIMERSLACK = 1 ns
                self.undo.append(lambda: libc.prctl(29, 0, 0, 0, 0))
            except Exception:                               # noqa: BLE001
                pass
            # (SCHED_FIFO is not used: a spinning real-time thread is throttled by the kernel and stalls for ~50 ms)
        self.gc_was = gc.isenabled()
        if self.gc_was:
            gc.collect(0)
            gc.disable()
            self.undo.append(gc.enable)
        return self

    def __exit__(self, *exc):
        for f in reversed(self.undo):
            try:
                f()
            except Exception:                               # noqa: BLE001
                pass
        return False


_LATE = [_SPIN_NS / 2]          # how late a sleep wakes on this machine (a slowly decaying maximum)


def _wait_until(deadline_ns, spin_ns=None):
    """Sleep most of the way, then spin to the deadline. The spin margin adapts to how late sleeps actually wake
    here (twice the worst recent overshoot, 0.1–3 ms): tight on a quiet machine (less CPU), wider under load or in a
    VM (no missed deadlines)."""
    now = time.perf_counter_ns()
    remaining = deadline_ns - now
    spin = spin_ns if spin_ns is not None else min(3_000_000, max(100_000, int(2 * _LATE[0]) + 50_000))
    if remaining > spin:
        want = deadline_ns - spin
        time.sleep((want - now) / 1e9)
        over = time.perf_counter_ns() - want
        _LATE[0] = max(float(over), _LATE[0] * 0.995)
    while time.perf_counter_ns() < deadline_ns:
        pass


class Stats:
    """What a real-time run achieved."""

    def __init__(self, hz_target, lateness_ns, missed, busy_ns, total_ns, errors=0):
        lat = np.asarray(lateness_ns, dtype=np.float64) / 1000.0
        self.target_hz = hz_target
        self.ticks = int(lat.size)
        self.hz = self.ticks / (total_ns / 1e9) if total_ns else 0.0
        self.missed = int(missed)
        self.errors = int(errors)
        self.jitter_p50_us = float(np.percentile(lat, 50)) if lat.size else 0.0
        self.jitter_p99_us = float(np.percentile(lat, 99)) if lat.size else 0.0
        self.max_late_us = float(lat.max()) if lat.size else 0.0
        self.busy = busy_ns / total_ns if total_ns else 0.0

    def __str__(self):
        s = (f"{self.ticks} ticks at {self.hz:.1f} Hz (target {self.target_hz:g} Hz), lateness p50 "
             f"{self.jitter_p50_us:.1f} µs / p99 {self.jitter_p99_us:.1f} µs / max {self.max_late_us:.1f} µs, "
             f"missed {self.missed}, work {self.busy * 100:.1f} % of the time")
        return s + (f", {self.errors} errors" if self.errors else "")

    __repr__ = __str__


def loop(hz, step, seconds=None, steps=None, catch_up=False, on_error="raise"):
    """Call step(tick, t) `hz` times per second for `seconds` (or `steps` ticks). A tick that cannot start on time
    is counted as missed and skipped (catch_up=true runs it late instead), so the rhythm never drifts.
    on_error="skip" keeps the loop alive when one tick raises (the error is counted and the first one printed)."""
    hz = float(hz)
    if hz <= 0 or hz > 100_000:
        raise ValueError("rt.loop: hz must be between 0 and 100000")
    period = int(round(1e9 / hz))
    n = int(steps) if steps is not None else int(round(_seconds(seconds) * hz)) if seconds is not None else None
    if n is None:
        raise ValueError("rt.loop needs seconds= or steps=")
    lateness = np.zeros(n, dtype=np.int64)               # preallocated: no list growth inside the loop
    li = missed = busy = errors = 0
    skip = on_error == "skip"
    with _Realtime():
        t0 = time.perf_counter_ns() + period
        k = 0
        while k < n:
            deadline = t0 + k * period
            _wait_until(deadline)
            start = time.perf_counter_ns()
            lateness[li] = start - deadline
            li += 1
            try:
                step(k, (start - t0) / 1e9)
            except Exception as e:                         # noqa: BLE001
                if not skip:
                    raise
                errors += 1
                if errors == 1:
                    print(f"apsi: rt.loop tick {k} failed ({type(e).__name__}: {e}); continuing", file=sys.stderr)
            end = time.perf_counter_ns()
            busy += end - start
            k += 1
            if not catch_up:
                behind = (end - t0) // period - k + 1
                if behind > 0:                           # the work took longer than a period: skip, keep rhythm
                    missed += int(behind)
                    k += int(behind)
        total = time.perf_counter_ns() - t0 + period
    return Stats(hz, lateness[:li], missed, busy, total, errors)


def ticks(hz, seconds=None, steps=None):
    """A for-loop that runs at `hz`: `for tick in rt.ticks(1000, seconds=2):`. Yields the tick number."""
    hz = float(hz)
    period = int(round(1e9 / hz))
    n = int(steps) if steps is not None else int(round(_seconds(seconds) * hz))
    with _Realtime():
        t0 = time.perf_counter_ns() + period
        for k in range(n):
            _wait_until(t0 + k * period)
            yield k


class Scheduler:
    """Many periodic tasks, one precise loop. Each task: every(period, fn) — fn(t) with t in seconds."""

    def __init__(self):
        self.tasks = []                   # [period_ns, next_ns, fn, name, runs, late_ns_max, errors]

    def every(self, period, fn, name=None):
        p = _seconds(period)
        if not p or p <= 0:
            raise ValueError("every(): the period must be positive (e.g. 1ms)")
        self.tasks.append([int(p * 1e9), 0, fn, name or getattr(fn, "name", None) or getattr(fn, "__name__", "task"),
                           0, 0, 0])
        return self

    def hz(self, rate, fn, name=None):
        return self.every(1.0 / float(rate), fn, name)

    def run(self, seconds=None, on_error="raise"):
        end = time.perf_counter_ns() + int(_seconds(seconds) * 1e9) if seconds is not None else None
        start = time.perf_counter_ns()
        for t in self.tasks:
            t[1] = start + t[0]
        with _Realtime():
            while self.tasks:
                nxt = min(t[1] for t in self.tasks)
                if end is not None and nxt > end:
                    break
                _wait_until(nxt)
                now = time.perf_counter_ns()
                for t in self.tasks:
                    if t[1] <= now:
                        t[5] = max(t[5], now - t[1])
                        try:
                            t[2]((now - start) / 1e9)
                        except Exception as e:             # noqa: BLE001
                            if on_error != "skip":
                                raise
                            t[6] += 1
                            if t[6] == 1:
                                print(f"apsi: task {t[3]} failed ({type(e).__name__}: {e}); continuing",
                                      file=sys.stderr)
                        t[4] += 1
                        t[1] += t[0]
                        while t[1] <= now:                  # fell behind: skip, keep the rhythm
                            t[1] += t[0]
        total = (time.perf_counter_ns() - start) / 1e9
        return [_record(name=t[3], runs=t[4], rate_hz=t[4] / total if total else 0.0, max_late_us=t[5] / 1000,
                        errors=t[6]) for t in self.tasks]


def scheduler():
    return Scheduler()


# ------------------------------------------------------------------------------------------- backends
_BACKEND = {"name": "cpu"}


def _gpu_lib():
    try:
        import torch
        if torch.cuda.is_available():
            return "torch", torch
    except Exception:                                      # noqa: BLE001
        pass
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() > 0:
            return "cupy", cupy
    except Exception:                                      # noqa: BLE001
        pass
    return None, None


def backend(name=None):
    """rt.backend() → the current frame backend; rt.backend("cpu" | "gpu" | "auto").
    "auto" picks the GPU only for frames large enough to beat the copy to the card (≥ 1600×900); "gpu" without a
    usable card stays on the CPU and says so once."""
    if name is None:
        return _BACKEND["name"]
    name = str(name).lower()
    if name not in ("cpu", "gpu", "auto"):
        raise ValueError('rt.backend: use "cpu", "gpu" or "auto"')
    if name in ("gpu", "auto"):
        kind, lib = _gpu_lib()
        if kind is None:
            if name == "gpu":
                print("apsi: note: no CUDA device (PyTorch or CuPy) found; rt stays on the CPU", file=sys.stderr)
            _BACKEND.update(name="cpu", kind=None, lib=None)
            return "cpu"
        _BACKEND.update(name=name, kind=kind, lib=lib)
        return name
    _BACKEND.update(name="cpu", kind=None, lib=None)
    return "cpu"


def _use_gpu(a):
    n = _BACKEND["name"]
    return n == "gpu" or (n == "auto" and a.shape[0] * a.shape[1] >= 1600 * 900)


def _to_gpu(a):
    kind, lib = _BACKEND["kind"], _BACKEND["lib"]
    if kind == "torch":
        return lib.from_numpy(np.ascontiguousarray(a)).cuda(non_blocking=True)
    return lib.asarray(a)


def _to_cpu(x):
    kind = _BACKEND.get("kind")
    if kind == "torch":
        return x.cpu().numpy()
    if kind == "cupy":
        return x.get()
    return x


def _a(x):
    if isinstance(x, Quantity):
        x = x.v
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def _u8(a):
    return a.dtype == np.uint8


# ------------------------------------------------------------------------------------------- frames
def gray(rgb):
    """Luminance of an RGB(A) image (BT.601). uint8 in → uint8 out (fast path); other types → float32."""
    a = _a(rgb)
    if a is _MEMO[0] and _MEMO[1] is not None:        # inside rt.video: the pipeline already made it
        return _MEMO[1]
    if a.ndim == 2:
        return a if _u8(a) else a.astype(np.float32)
    if _u8(a):
        if _cv:
            return _cv.cvtColor(a, _cv.COLOR_RGBA2GRAY if a.shape[2] == 4 else _cv.COLOR_RGB2GRAY)
        # integer weights 77/150/29 (= .299/.587/.114 × 256) in uint16: exact to ±1 and 5× faster than floats;
        # bands of rows stay in the cache and run on several cores
        h, w = a.shape[:2]
        out = np.empty((h, w), np.uint8)

        def band(r0, r1):
            x = a[r0:r1]
            r = np.multiply(x[..., 0], 77, dtype=np.uint16)
            t = np.multiply(x[..., 1], 150, dtype=np.uint16)
            r += t
            np.multiply(x[..., 2], 29, out=t, dtype=np.uint16)
            r += t
            r += 128
            r >>= 8
            np.copyto(out[r0:r1], r, casting="unsafe")
        _par_rows(h, band, min_rows=max(16, 65536 // max(1, w)))
        return out
    if _BACKEND["name"] != "cpu" and _use_gpu(a):
        x = _to_gpu(a.astype(np.float32))
        return _to_cpu(x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114)
    a = a.astype(np.float32, copy=False)
    return a[..., 0] * np.float32(0.299) + a[..., 1] * np.float32(0.587) + a[..., 2] * np.float32(0.114)


def resize(img, width, height=None):
    """Resize to width×height (area averaging when shrinking — no aliasing; smooth when enlarging).
    resize(img, 0.5) scales by a factor."""
    a = _a(img)
    if height is None:
        f = float(width)
        width, height = max(1, int(round(a.shape[1] * f))), max(1, int(round(a.shape[0] * f)))
    width, height = int(width), int(height)
    if (a.shape[1], a.shape[0]) == (width, height):
        return a
    if _cv and a.dtype in (np.uint8, np.float32, np.uint16, np.float64):
        shrink = width < a.shape[1]
        return _cv.resize(a, (width, height), interpolation=_cv.INTER_AREA if shrink else _cv.INTER_LINEAR)
    ys = (np.arange(height) * (a.shape[0] / height)).astype(np.intp)
    xs = (np.arange(width) * (a.shape[1] / width)).astype(np.intp)
    return a[ys][:, xs]


def downsample(img, k=2):
    """Average k×k blocks (fast, no aliasing from skipping pixels)."""
    a = _a(img)
    k = int(k)
    if k <= 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    if _cv and a.dtype in (np.uint8, np.float32, np.uint16, np.float64):
        return _cv.resize(a[:h, :w], (w // k, h // k), interpolation=_cv.INTER_AREA)
    a = a[:h, :w].astype(np.float32)
    return a.reshape(h // k, k, w // k, k, *a.shape[2:]).mean(axis=(1, 3))


def _absdiff(a, b):
    if a.shape != b.shape:
        raise ValueError(f"rt.diff: frame sizes differ ({a.shape} vs {b.shape})")
    if _u8(a) and _u8(b):
        if _cv:
            return _cv.absdiff(a, b)
        return np.maximum(a, b) - np.minimum(a, b)             # stays uint8: no overflow, no float temporaries
    return np.abs(a.astype(np.float32) - b.astype(np.float32))


def diff(a, b, threshold=0.0):
    """|a - b| per pixel (largest channel for colour); with a threshold, a boolean mask of pixels that changed
    more than it."""
    d = _absdiff(_a(a), _a(b))
    if d.ndim == 3:
        d = d.max(axis=2)
    return d > float(threshold) if threshold else d


def motion(prev, cur, threshold=25.0, step=None):
    """Did something move? record(moved, fraction, cx, cy, box): changed share of pixels, the centre of the change
    and its bounding box [x0, y0, x1, y1] in full-frame pixels. Works on gray or colour frames of any size; above
    640×480 it measures on a 2×-subsampled grid (step=1 forces full resolution) — same answer, 4× less work."""
    p, c = _a(prev), _a(cur)
    if p.ndim == 3:
        p, c = gray(p), gray(c)
    if step is None:
        step = 2 if p.shape[0] * p.shape[1] > 640 * 480 else 1
    step = max(1, int(step))
    if step > 1:
        p, c = p[::step, ::step], c[::step, ::step]
    if p.shape != c.shape:
        raise ValueError(f"rt.diff: frame sizes differ ({p.shape} vs {c.shape})")
    m = np.empty(p.shape, bool)
    thr = float(threshold)

    def band(r0, r1):
        np.greater(_absdiff(p[r0:r1], c[r0:r1]), thr, out=m[r0:r1])
    _par_rows(p.shape[0], band, min_rows=max(16, 65536 // max(1, p.shape[1])))
    n = int(np.count_nonzero(m))
    if n == 0:
        return _record(moved=False, fraction=0.0, cx=-1.0, cy=-1.0, box=[-1, -1, -1, -1])
    cols = np.count_nonzero(m, axis=0)
    rows = np.count_nonzero(m, axis=1)
    xs = np.flatnonzero(cols)
    ys = np.flatnonzero(rows)
    cx = float(cols @ np.arange(cols.size)) / n
    cy = float(rows @ np.arange(rows.size)) / n
    frac = n / m.size
    return _record(moved=frac > 0.001, fraction=frac, cx=cx * step, cy=cy * step,
                   box=[int(xs[0] * step), int(ys[0] * step), int(xs[-1] * step + step - 1),
                        int(ys[-1] * step + step - 1)])


def ema(prev, new, alpha=0.2):
    """Exponential moving average (smooths noise while staying responsive)."""
    a = float(alpha)
    p, n = _a(prev), _a(new)
    if _cv and p.shape == n.shape and p.dtype == n.dtype and p.dtype in (np.uint8, np.float32):
        return _cv.addWeighted(p, 1.0 - a, n, a, 0.0)
    return p * (1.0 - a) + n * a


def box_blur(img, r=1):
    """Mean filter of radius r (cost independent of r)."""
    a = _a(img)
    r = int(r)
    if r <= 0:
        return a
    k = 2 * r + 1
    if _cv and a.dtype in (np.uint8, np.float32, np.uint16):
        return _cv.blur(a, (k, k), borderType=_cv.BORDER_REPLICATE)
    a = a.astype(np.float64)
    p = np.pad(a, [(r + 1, r)] + [(r + 1, r)] + [(0, 0)] * (a.ndim - 2), mode="edge")
    s = p.cumsum(0).cumsum(1)
    out = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]
    return (out / (k * k)).astype(np.float32)


def threshold(img, t, high=255):
    """Pixels above t become `high`, the rest 0 (uint8)."""
    a = _a(img)
    if a.ndim == 3:
        a = gray(a)
    if _cv and a.dtype in (np.uint8, np.float32):
        return _cv.threshold(a, float(t), float(high), _cv.THRESH_BINARY)[1].astype(np.uint8, copy=False)
    return np.where(a > t, np.uint8(high), np.uint8(0))


def edges(img, low=50, high=150):
    """Edge map (Canny with OpenCV; gradient magnitude above `high` otherwise), uint8 0/255."""
    a = _a(img)
    if a.ndim == 3:
        a = gray(a)
    if _cv:
        return _cv.Canny(a.astype(np.uint8, copy=False), float(low), float(high))
    f = a.astype(np.float32)
    gx = np.zeros_like(f)
    gy = np.zeros_like(f)
    gx[:, 1:-1] = f[:, 2:] - f[:, :-2]
    gy[1:-1] = f[2:] - f[:-2]
    return np.where(np.hypot(gx, gy) > high, np.uint8(255), np.uint8(0))


class FpsMeter:
    def __init__(self):
        self.t = []

    def tick(self):
        self.t.append(time.perf_counter())
        if len(self.t) > 240:
            del self.t[:120]
        return self.fps()

    def fps(self):
        if len(self.t) < 2:
            return 0.0
        return (len(self.t) - 1) / (self.t[-1] - self.t[0])


def fps_meter():
    return FpsMeter()


# ------------------------------------------------------------------------------------------- sources
class _Latest:
    """Single-slot hand-off between a capture thread and the processing loop: the producer always overwrites, the
    consumer always gets the newest frame. Old frames are dropped (counted), never queued — queues are what make
    video lag grow over time."""

    def __init__(self):
        self.cv = threading.Condition()
        self.frame = None
        self.t = 0
        self.seq = 0
        self.taken = 0
        self.dropped = 0
        self.closed = False
        self.error = None

    def put(self, frame, t_ns):
        with self.cv:
            if self.frame is not None and self.seq != self.taken:
                self.dropped += 1
            self.frame, self.t = frame, t_ns
            self.seq += 1
            self.cv.notify_all()

    def wait_room(self, ahead, stop):
        """Producer side: wait until fewer than `ahead` frames are waiting beyond the one the consumer holds. With
        ahead=1 nothing is made that nobody takes (no wasted work); ahead=2 keeps real-time dropping while never
        touching the buffer the consumer is working on."""
        with self.cv:
            while self.seq - self.taken >= ahead and not self.closed and not stop.is_set():
                self.cv.wait(0.05)

    def get(self, timeout):
        with self.cv:
            if self.seq == self.taken and not self.closed:
                self.cv.wait(timeout)
            if self.error is not None:
                raise self.error
            if self.seq == self.taken:
                return None, 0, self.seq
            self.taken = self.seq
            self.cv.notify_all()                            # room for the producer
            return self.frame, self.t, self.seq

    def close(self, error=None):
        with self.cv:
            self.closed = True
            self.error = error
            self.cv.notify_all()


class Source:
    """Base for frame sources. A source runs its own capture thread once started."""

    reuses_buffers = False         # true when a later frame may be painted into an earlier frame's buffer

    width = height = 0
    fps = 0.0
    name = "source"

    def start(self):
        self.slot = _Latest()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name=f"apsi-rt-{self.name}", daemon=True)
        self.thread.start()
        return self

    def stop(self):
        if getattr(self, "_stop", None) is not None:
            self._stop.set()
            self.thread.join(2.0)
        self.close()

    def close(self):
        pass

    def _run(self):
        try:
            self._produce()
            self.slot.close()
        except Exception as e:                              # noqa: BLE001
            self.slot.close(RuntimeError(f"{self.name}: {type(e).__name__}: {e}"))

    def read(self):
        """One frame without the pipeline (blocking)."""
        raise NotImplementedError

    def __str__(self):
        return f"<{self.name} {self.width}x{self.height} @ {self.fps:g} fps>"

    __repr__ = __str__


class Synthetic(Source):
    """A test source: a textured background with a moving square, at an exact frame rate (or as fast as possible
    with fps=0). Use it to measure a pipeline without a camera."""

    reuses_buffers = True

    def __init__(self, width=640, height=480, fps=120.0, channels=3, noise=False):
        self.width, self.height, self.fps = int(width), int(height), float(fps)
        self.name = "synthetic"
        rng = np.random.default_rng(1)
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        base = ((xx * 255 // max(1, self.width - 1)) ^ (yy * 255 // max(1, self.height - 1))).astype(np.uint8)
        self.bg = np.repeat(base[..., None], channels, axis=2) if channels > 1 else base
        if noise:
            self.bg = (self.bg.astype(np.int16) + rng.integers(-6, 7, self.bg.shape)).clip(0, 255).astype(np.uint8)
        self.side = max(8, self.height // 6)
        self.bufs = [self.bg.copy() for _ in range(3)]       # a small ring: no allocation per frame
        self.drawn = [None] * 3                              # where each buffer has its square
        self.k = 0

    def _frame(self, k):
        i = k % 3
        buf = self.bufs[i]
        if self.drawn[i] is not None:                        # repaint only what changed, not the whole frame
            y0, x0 = self.drawn[i]
            buf[y0:y0 + self.side, x0:x0 + self.side] = self.bg[y0:y0 + self.side, x0:x0 + self.side]
        span = max(1, self.width - self.side)
        x = (k * 7) % (2 * span)
        x = x if x < span else 2 * span - x
        y = (self.height - self.side) // 2
        buf[y:y + self.side, x:x + self.side] = 255
        self.drawn[i] = (y, x)
        return buf

    def read(self):
        f = self._frame(self.k).copy()                     # yours to keep: the ring is reused
        self.k += 1
        return f

    def _produce(self):
        period = int(1e9 / self.fps) if self.fps > 0 else 0
        t0 = time.perf_counter_ns()
        k = 0
        while not self._stop.is_set():
            # the ring has 3 buffers: never more than 2 frames ahead of the consumer, so the frame being processed is
            # never repainted; uncapped (fps=0) a frame is made only when the previous one was taken
            self.slot.wait_room(2 if period else 1, self._stop)
            if self._stop.is_set():
                break
            if period:                                  # plain sleep: a spinning producer would steal the GIL
                d = t0 + k * period - time.perf_counter_ns()
                if d > 0:
                    time.sleep(d / 1e9)
            self.slot.put(self._frame(k), time.perf_counter_ns())
            k += 1


SIZES = {                                  # named frame sizes (any width x height works too)
    "qvga": (320, 240), "vga": (640, 480), "svga": (800, 600), "wvga": (854, 480), "xga": (1024, 768),
    "hd": (1280, 720), "720p": (1280, 720), "wxga": (1366, 768), "hd+": (1600, 900), "900p": (1600, 900),
    "fhd": (1920, 1080), "1080p": (1920, 1080), "qhd": (2560, 1440), "1440p": (2560, 1440),
    "4k": (3840, 2160), "uhd": (3840, 2160), "2160p": (3840, 2160),
}


def size(width, height=None):
    """(width, height) from 1600, 900 / "1600x900" / "fhd" / "1080p" / (w, h)."""
    if isinstance(width, (tuple, list)):
        width, height = width
    if isinstance(width, str):
        key = width.strip().lower()
        if key in SIZES:
            return SIZES[key]
        w, sep, h = key.replace("*", "x").partition("x")
        if not sep:
            raise ValueError(f"unknown frame size '{width}': use WIDTHxHEIGHT or one of {', '.join(SIZES)}")
        return int(w), int(h)
    if height is None:
        raise ValueError("give both width and height, or a size such as \"1600x900\" or \"fhd\"")
    w, h = int(width), int(height)
    if w < 16 or h < 16 or w > 16384 or h > 16384:
        raise ValueError(f"frame size {w}x{h} is outside 16..16384")
    return w, h


def synthetic(width=640, height=None, fps=120.0, noise=False):
    if height is None and not isinstance(width, (str, tuple, list)):
        height = 480 if int(width) == 640 else int(width) * 9 // 16
    w, h = size(width, height)
    return Synthetic(w, h, fps, noise=bool(noise))


class Camera(Source):
    """A camera through OpenCV with the settings that matter for latency: a one-frame driver buffer, MJPG at high
    resolutions (USB cameras only reach 60–120 fps at 720p/1080p in MJPG), frames read into reused buffers."""

    def __init__(self, index=0, width=None, height=None, fps=None, fourcc=None):
        if not _cv:
            raise RuntimeError("rt.camera needs OpenCV: apsi pkg install opencv-python")
        self.name = f"camera {index}"
        api = _cv.CAP_DSHOW if sys.platform.startswith("win") else (_cv.CAP_V4L2 if sys.platform.startswith("linux")
                                                                    else _cv.CAP_ANY)
        self.cap = _cv.VideoCapture(index, api) if isinstance(index, int) else _cv.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap = _cv.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        want_mjpg = fourcc or ("MJPG" if (width or 0) >= 1280 or (fps or 0) > 60 else None)
        if want_mjpg:
            self.cap.set(_cv.CAP_PROP_FOURCC, _cv.VideoWriter_fourcc(*str(want_mjpg)[:4]))
        for prop, v in ((_cv.CAP_PROP_FRAME_WIDTH, width), (_cv.CAP_PROP_FRAME_HEIGHT, height),
                        (_cv.CAP_PROP_FPS, fps)):
            if v:
                self.cap.set(prop, float(v))
        self.cap.set(_cv.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(_cv.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(_cv.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(self.cap.get(_cv.CAP_PROP_FPS) or 0.0)
        if width and height and (self.width, self.height) != (int(width), int(height)):
            print(f"apsi: note: the camera gave {self.width}x{self.height} instead of {width}x{height}",
                  file=sys.stderr)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("the camera returned no frame")
        return _cv.cvtColor(frame, _cv.COLOR_BGR2RGB)

    def _produce(self):
        bufs = [None, None, None]
        k = 0
        fails = 0
        while not self._stop.is_set():
            ok, bufs[k % 3] = self.cap.read(bufs[k % 3])
            t = time.perf_counter_ns()
            if not ok:
                fails += 1
                if fails > 50:
                    raise RuntimeError("the camera stopped sending frames")
                time.sleep(0.002)
                continue
            fails = 0
            rgb = _cv.cvtColor(bufs[k % 3], _cv.COLOR_BGR2RGB)
            self.slot.put(rgb, t)
            k += 1

    def close(self):
        self.cap.release()



# ------------------------------------------------------------------------------------------- ffmpeg sources
def _ffmpeg():
    return os.environ.get("APSI_FFMPEG") or "ffmpeg"


def _ffprobe():
    return os.environ.get("APSI_FFPROBE") or "ffprobe"


def _run(args, timeout=30):
    import subprocess
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                           timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.SubprocessError):
        return -1, ""


def _probe(inp):
    code, out = _run([_ffprobe(), "-v", "error"] + inp + ["-select_streams", "v:0", "-show_entries",
                                                          "stream=width,height,r_frame_rate", "-of", "csv=p=0"])
    if code != 0:
        return None
    for line in out.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            f = 0.0
            if len(parts) >= 3 and "/" in parts[2]:
                a, b = parts[2].split("/")[:2]
                f = float(a) / float(b) if float(b) > 0 else 0.0
            return int(parts[0]), int(parts[1]), f
    return None


def _dshow_name(index):
    _code, out = _run([_ffmpeg(), "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
    names = [ln[ln.index('"') + 1:ln.index('"', ln.index('"') + 1)] for ln in out.splitlines()
             if "(video)" in ln and '"' in ln]
    if int(index) >= len(names):
        raise RuntimeError(f"rt.camera: camera {index} not found ({len(names)} cameras)")
    return names[int(index)]


class FfmpegSource(Source):
    """Frames from an ffmpeg process (a camera, a file, an RTSP/HTTP stream) as raw RGB on a pipe. Live sources keep
    only the newest frame; a file read with realtime=false gives every frame."""

    def __init__(self, name, inp, width=None, height=None, fps=None, scale=False, realtime=False, loop=False,
                 live=True):
        if width is None or height is None:
            p = _probe(inp)
            if p is None:
                raise RuntimeError(f"{name}: cannot open {' '.join(inp)} (is ffmpeg installed and the source "
                                   "reachable? Windows: winget install ffmpeg, Linux: apt install ffmpeg)")
            width, height = p[0], p[1]
            if fps is None and p[2] > 0:
                fps = p[2]
        self.name, self.width, self.height = name, int(width), int(height)
        self.fps = float(fps) if fps else 0.0
        args = [_ffmpeg(), "-hide_banner", "-loglevel", "fatal", "-nostdin"]
        if realtime:
            args.append("-re")
        if loop:
            args += ["-stream_loop", "-1"]
        args += list(inp) + ["-an", "-sn"]
        if scale:
            args += ["-vf", f"scale={self.width}:{self.height}"]
        self.args = args + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        self.every = not realtime and not live
        self.proc = None

    def _open(self):
        import subprocess
        if self.proc is None:
            try:
                self.proc = subprocess.Popen(self.args, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL,
                                             bufsize=0, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except OSError as e:
                raise RuntimeError(f"{self.name}: could not start ffmpeg ({e}); install it (Windows: winget install "
                                   "ffmpeg, Linux: apt install ffmpeg, macOS: brew install ffmpeg)") from None

    def _one(self, buf):
        view = memoryview(buf).cast("B")
        got, n = 0, len(view)
        while got < n:
            k = self.proc.stdout.readinto(view[got:])
            if not k:
                return False
            got += k
        return True

    def read(self):
        self._open()
        buf = np.empty((self.height, self.width, 3), np.uint8)
        if not self._one(buf):
            raise RuntimeError(f"{self.name}: no frame")
        return buf

    def _produce(self):
        self._open()
        bufs = [np.empty((self.height, self.width, 3), np.uint8) for _ in range(4)]
        k = 0
        while not self._stop.is_set():
            # 4 buffers, never more than 2 frames ahead: the frame being processed is never overwritten
            self.slot.wait_room(1 if self.every else 2, self._stop)
            if self._stop.is_set():
                break
            b = bufs[k % 4]
            if not self._one(b):
                break
            self.slot.put(b, time.perf_counter_ns())
            k += 1

    def close(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(5)
            except Exception:                               # noqa: BLE001
                pass
            self.proc = None


def _camera_ffmpeg(index=0, width=None, height=None, fps=None, fourcc=None):
    if isinstance(index, str) and index.startswith("lavfi:"):
        inp = ["-f", "lavfi", "-i", index[6:] + ",realtime"]
    elif sys.platform.startswith("win"):
        inp = ["-f", "dshow", "-rtbufsize", "16M"]
        if fps:
            inp += ["-framerate", str(fps)]
        if width:
            inp += ["-video_size", f"{width}x{height}"]
        if fourcc and str(fourcc).upper() == "MJPG":
            inp += ["-vcodec", "mjpeg"]
        inp += ["-i", "video=" + (index if isinstance(index, str) else _dshow_name(index))]
    elif sys.platform == "darwin":
        inp = ["-f", "avfoundation"] + (["-framerate", str(fps)] if fps else []) + \
              (["-video_size", f"{width}x{height}"] if width else []) + ["-i", str(index)]
    else:
        inp = ["-fflags", "nobuffer", "-flags", "low_delay", "-f", "v4l2"]
        if fps:
            inp += ["-framerate", str(fps)]
        if width:
            inp += ["-video_size", f"{width}x{height}"]
        if fourcc:
            inp += ["-input_format", "mjpeg" if str(fourcc).upper() == "MJPG" else str(fourcc).lower()]
        inp += ["-i", index if isinstance(index, str) else f"/dev/video{int(index)}"]
    return FfmpegSource("camera", inp, width, height, fps)


def stream(source, width=None, height=None, fps=None, realtime=None, loop=False):
    """A video file or a network stream (rtsp://, rtmp://, http(s)://, udp://, srt://, or "lavfi:testsrc=…")
    through ffmpeg. width/height scale the frames. Files play at their own speed (realtime=true, the default) or
    give every frame as fast as they decode (realtime=false); loop=true repeats a file."""
    if isinstance(width, (str, tuple, list)):
        width, height = size(width, height)
    src = str(source)
    net = "://" in src
    if src.startswith("lavfi:"):
        inp = ["-f", "lavfi", "-i", src[6:] + ("" if realtime is False else ",realtime")]
    elif src.startswith(("rtsp://", "rtsps://")):
        inp = ["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay", "-i", src]
    elif net:
        inp = ["-fflags", "nobuffer", "-flags", "low_delay", "-i", src]
    else:
        inp = ["-i", src]
    file = not net and not src.startswith("lavfi:")
    rt_ = realtime if realtime is not None else not net
    return FfmpegSource("stream", inp, width, height, fps, scale=width is not None and height is not None,
                        realtime=bool(rt_ and file), loop=loop, live=not file)


class _ArraySource(Source):
    """Frames from a list/tensor of images (or a generator) — replays them at `fps`."""

    def __init__(self, frames, fps=0.0):
        self.frames = frames
        self.fps = float(fps)
        self.name = "frames"
        first = frames[0] if hasattr(frames, "__getitem__") else None
        if first is not None:
            self.height, self.width = _a(first).shape[:2]

    def read(self):
        return _a(self.frames[0])

    def _produce(self):
        period = int(1e9 / self.fps) if self.fps > 0 else 0
        t0 = time.perf_counter_ns()
        for k, f in enumerate(self.frames):
            if self._stop.is_set():
                break
            if period:
                d = t0 + k * period - time.perf_counter_ns()
                if d > 0:
                    time.sleep(d / 1e9)
            else:                                       # uncapped replay: every frame is processed, none dropped
                self.slot.wait_room(1, self._stop)
                if self._stop.is_set():
                    break
            self.slot.put(_a(f), time.perf_counter_ns())


# ------------------------------------------------------------------------------------------- video pipeline
_SCALES = (1.0, 0.75, 0.5, 0.375, 0.25)


class VideoReport:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __str__(self):
        s = (f"{self.frames} frames in {self.seconds:.2f} s = {self.fps:.1f} fps "
             f"(source {self.source}, target {self.target_fps:g} fps)\n"
             f"  work per frame   p50 {self.work_p50_ms:.2f} ms  p99 {self.work_p99_ms:.2f} ms  max {self.work_max_ms:.2f} ms"
             f"  (budget {self.budget_ms:.2f} ms, headroom {self.headroom * 100:.0f} %)\n"
             f"  latency          p50 {self.latency_p50_ms:.2f} ms  p99 {self.latency_p99_ms:.2f} ms"
             f"  (camera timestamp → your function finished)\n"
             f"  frame interval   p50 {self.interval_p50_ms:.2f} ms  p99 {self.interval_p99_ms:.2f} ms"
             f"  jitter (p99 - p50) {self.jitter_ms:.2f} ms\n"
             f"  dropped stale {self.dropped}, late {self.late}, errors {self.errors}, "
             f"scale {self.scale_min:g}–{self.scale_max:g} ({self.scale_changes} changes)")
        return s

    __repr__ = __str__


def _pct(a, q):
    return float(np.percentile(a, q)) if len(a) else 0.0


def video(source, process, fps=None, seconds=None, frames=None, adapt=False, min_scale=0.25, on_error="skip",
          gray_prev=True, warmup=5):
    """Run `process(frame, info)` on the newest frame from `source` until `seconds` or `frames` is reached.

    - The source captures on its own thread; the pipeline always takes the newest frame, so latency never builds up
      (frames that arrive while you work are dropped and counted, not queued).
    - fps= caps the processing rate (None = as fast as frames arrive).
    - adapt=true: when the work no longer fits the frame budget it lowers the working resolution in steps
      (1, 0.75, 0.5 …, never below min_scale) and raises it again when there is room — one slow frame never
      triggers it, a sustained overload does (p95 of the last 30 frames).
    - on_error="skip": an exception in your function is counted and the pipeline keeps going (first one printed);
      "raise" stops it.
    - info: record(index, t, latency_ms, scale, prev, prev_gray, fps) — prev/prev_gray are the previous frame and
      its gray image, ready for rt.motion.
    Returns a report with fps, work time, latency, jitter, dropped frames, errors and the scales used."""
    if isinstance(source, (list, tuple)) or (isinstance(source, np.ndarray) and source.ndim >= 3):
        source = _ArraySource(source)
    if not isinstance(source, Source):
        raise TypeError("rt.video: the source must be rt.camera(...), rt.synthetic(...) or a list of frames")
    cap_fps = float(fps) if fps else 0.0
    budget = 1.0 / cap_fps if cap_fps else (1.0 / source.fps if source.fps else 1 / 60)
    min_period = int(1e9 / cap_fps) if cap_fps else 0
    max_frames = int(frames) if frames is not None else None
    src_period = 1.0 / source.fps if source.fps else 0.0
    fresh = bool(cap_fps and source.fps and source.fps >= 1.5 * cap_fps)
    end_ns = None
    work, lat, inter = [], [], []
    errors = late = changes = 0
    scale_i = 0
    smin = smax = 1.0
    prev = prev_g = None
    from .values import Record
    source.start()
    try:
        with _Realtime():
            t_start = time.perf_counter_ns()
            if seconds is not None:
                end_ns = t_start + int(_seconds(seconds) * 1e9)
            last_done = None
            k = 0
            next_ok = t_start
            idle_collect = 0
            while True:
                if max_frames is not None and k >= max_frames + warmup:
                    break
                now = time.perf_counter_ns()
                if end_ns is not None and now >= end_ns:
                    break
                waited_from = now
                if min_period and now < next_ok:
                    _wait_until(next_ok, 300_000)
                    waited_from = next_ok - (src_period * 1e9 * 0.25 if fresh else 0)
                frame, t_cap, _seq = source.slot.get(0.25)
                if fresh and frame is not None and t_cap < waited_from:
                    # the source is much faster than the cap: skip the frame that waited in the slot and take the
                    # next one, so what you process is at most a fraction of a source period old
                    f2, t2, _s2 = source.slot.get(src_period * 1.5)
                    if f2 is not None:
                        frame, t_cap = f2, t2
                if frame is None:
                    if source.slot.closed:
                        break
                    continue
                t0 = time.perf_counter_ns()
                scale = _SCALES[scale_i]
                f = frame if scale == 1.0 else resize(frame, scale)
                g = gray(f) if gray_prev else None
                if prev is not None and prev.shape != f.shape:    # the working scale changed: start a new pair
                    prev = prev_g = None
                info = Record(index=k, t=(t0 - t_start) / 1e9, latency_ms=(t0 - t_cap) / 1e6, scale=scale,
                              prev=prev, prev_gray=prev_g if prev_g is not None else g, gray=g,
                              fps=(1e9 / inter[-1]) if inter else 0.0)
                _MEMO[0], _MEMO[1] = (f, g) if g is not None else (None, None)
                try:
                    process(f, info)
                except Exception as e:                      # noqa: BLE001
                    if on_error == "raise":
                        raise
                    errors += 1
                    if errors == 1:
                        print(f"apsi: rt.video frame {k} failed ({type(e).__name__}: {e}); continuing",
                              file=sys.stderr)
                _MEMO[0] = _MEMO[1] = None
                t1 = time.perf_counter_ns()
                # keep the previous frame; copy it only when the source may paint over its buffer (a paced synthetic
                # source can run 2 frames ahead; uncapped it never overwrites the previous frame)
                keep = f is frame and source.reuses_buffers and source.fps > 0
                prev, prev_g = (f.copy() if keep else f), (g.copy() if g is not None and g is f and keep else g)
                if k >= warmup:
                    work.append(t1 - t0)
                    lat.append(t1 - t_cap)
                    if last_done is not None:
                        inter.append(t1 - last_done)
                        if (t1 - last_done) > 1.5e9 * budget:
                            late += 1
                last_done = t1
                if min_period:
                    next_ok = max(next_ok + min_period, t1 - min_period // 4)
                k += 1
                if adapt and len(work) >= 30 and k % 10 == 0:
                    recent = np.asarray(work[-30:]) / 1e9
                    p95 = float(np.percentile(recent, 95))
                    if p95 > 0.85 * budget and _SCALES[min(scale_i + 1, len(_SCALES) - 1)] >= min_scale \
                            and scale_i < len(_SCALES) - 1:
                        scale_i += 1
                        changes += 1
                    elif scale_i > 0 and len(work) >= 120 and \
                            float(np.percentile(np.asarray(work[-120:]) / 1e9, 95)) < 0.45 * budget:
                        scale_i -= 1
                        changes += 1
                    smin, smax = min(smin, _SCALES[scale_i]), max(smax, _SCALES[scale_i])
                # spare time this frame: a cheap young-generation collection keeps memory flat without pauses
                idle_collect += 1
                if idle_collect >= 120 and (time.perf_counter_ns() - t1) < budget * 2e8:
                    gc.collect(0)
                    idle_collect = 0
            t_end = time.perf_counter_ns()
    finally:
        source.stop()
    n = len(work)
    w = np.asarray(work, dtype=np.float64) / 1e6
    lt = np.asarray(lat, dtype=np.float64) / 1e6
    it = np.asarray(inter, dtype=np.float64) / 1e6
    secs = (t_end - t_start) / 1e9
    measured = (it.sum() / 1e3) if it.size else secs
    return VideoReport(
        frames=n, seconds=secs, fps=(len(it) / measured) if it.size and measured else 0.0, target_fps=cap_fps,
        source=f"{source.width}x{source.height}" + (f" @ {source.fps:g} fps" if source.fps else ""),
        budget_ms=budget * 1e3, work_p50_ms=_pct(w, 50), work_p99_ms=_pct(w, 99),
        work_max_ms=float(w.max()) if n else 0.0, headroom=max(0.0, 1 - _pct(w, 50) / (budget * 1e3)),
        latency_p50_ms=_pct(lt, 50), latency_p99_ms=_pct(lt, 99), interval_p50_ms=_pct(it, 50),
        interval_p99_ms=_pct(it, 99), jitter_ms=_pct(it, 99) - _pct(it, 50), dropped=source.slot.dropped,
        late=late, errors=errors, scale_min=smin, scale_max=smax, scale_changes=changes)



# ------------------------------------------------------------------------------------------- detection
def _label_cells(active, reach_y=1):
    """Connected groups of True cells in a small 2-D grid (8 neighbours; cells up to `reach_y` rows apart also
    join): a list of index arrays, in the order the native runtime finds them."""
    h, w = active.shape
    flat = active.ravel()
    seen = np.zeros(flat.size, bool)
    groups = []
    for start in np.flatnonzero(flat):
        if seen[start]:
            continue
        seen[start] = True
        stack, members = [int(start)], []
        while stack:
            i = stack.pop()
            members.append(i)
            y, x = divmod(i, w)
            for dy in range(-reach_y, reach_y + 1):
                yy = y + dy
                if yy < 0 or yy >= h:
                    continue
                for dx in (-1, 0, 1):
                    xx = x + dx
                    if 0 <= xx < w:
                        j = yy * w + xx
                        if flat[j] and not seen[j]:
                            seen[j] = True
                            stack.append(j)
        groups.append(np.asarray(members, np.intp))
    return groups


def _valley(p, x0, x1):
    """The column where two side-by-side things touch, or -1 (as the native runtime): two humps of at least half
    the highest column and between them a valley at most half the lower hump."""
    if x1 - x0 + 1 < 5:
        return -1
    M = max(p[x0:x1 + 1])
    best, bs = -1, 0.0
    for v in range(x0 + 2, x1 - 1):
        L = max(p[x0:v])
        R = max(p[v + 1:x1 + 1])
        lo = min(L, R)
        if L < 0.5 * M or R < 0.5 * M or lo <= 0 or p[v] > 0.5 * lo:
            continue
        sc = p[v] / lo
        if best < 0 or sc < bs:
            best, bs = v, sc
    return best


def _split(cnt, w, idx, depth=0, aspect=0.0):
    """Split sorted cell indices at valleys (or, with an aspect, where a group is k things wide), depth first: a
    list of index lists, as the native runtime."""
    xs = [i % w for i in idx]
    ys = [i // w for i in idx]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    v = -1
    left_valley = False
    prof = [0.0] * w
    if depth < 6 and len(idx) >= 5:
        for i in idx:
            prof[i % w] += cnt[i]
        v = _valley(prof, x0, x1)
        if v >= 0:
            left_valley = prof[v - 1] >= prof[v + 1]
        elif aspect > 0:
            wc, one = float(x1 - x0 + 1), aspect * float(y1 - y0 + 1)
            if wc > 1.6 * one:
                k = min(8, max(2, int(math.floor(wc / one + 0.5))))
                t, r = x0 + wc / k, 0.25 * wc / k
                lo, hi = max(x0 + 1, int(math.ceil(t - r))), min(x1, int(math.floor(t + r)))
                for x in range(lo, hi + 1):
                    if v < 0 or prof[x] < prof[v]:
                        v = x
    if v < 0:
        return [idx]
    left = [i for i in idx if i % w < v or (i % w == v and left_valley)]
    right = [i for i in idx if not (i % w < v or (i % w == v and left_valley))]
    return _split(cnt, w, left, depth + 1, aspect) + _split(cnt, w, right, depth + 1, aspect)


def blobs(mask, min_area=0.0005, cell=None, max_blobs=32, scale=1, split=True, join=1, aspect=None):
    """The separate moving things in a mask: a list of record(box, cx, cy, area, fraction), largest first.
    box = [x0, y0, x1, y1] in pixels; min_area is a share of the frame (0.0005 = 0.05 %) or a pixel count (≥ 1).
    Pixels are grouped in cells of `cell` pixels (auto: 4 up to 640×480, 8 up to 1920×1080, 16 above), so the cost
    stays a few milliseconds even at 4K. Parts of one body up to `join` cells apart one above the other (a head and
    a torso the mask lost the neck of) stay one thing; things side by side that touch (two people walking together)
    are split at the narrow place between them (split=False keeps them whole). aspect = the width / height of one
    thing (about 0.4 for people standing): a group much wider than that is cut into as many things as fit, even
    when no narrow place shows (people walking shoulder to shoulder)."""
    m = _a(mask)
    if m.ndim == 3:
        m = m.max(axis=2)
    if m.dtype != bool:
        m = m != 0
    H, W = m.shape
    c = int(cell) if cell else (4 if H * W <= 320 * 240 else (8 if H * W <= 1280 * 1024 else 16))
    mv = m.view(np.uint8)
    while True:
        h, w = H // c, W // c
        if h == 0 or w == 0:
            return []
        # two short sums (along rows of a cell, then down the cell) instead of one 4-D reduction: ~5× faster
        rows = mv[:h * c, :w * c].reshape(h * c, w, c).sum(axis=2, dtype=np.uint16)
        counts = rows.reshape(h, c, w).sum(axis=1, dtype=np.int32)
        active = counts >= max(1, (c * c) // 8)
        if np.count_nonzero(active) <= 6000 or c >= 64:   # a frame that changed everywhere: coarser cells
            break
        c *= 2
    total = float(H * W)
    need = float(min_area) if float(min_area) >= 1 else float(min_area) * total
    out = []
    ww = counts.shape[1]
    cnt = counts.ravel().astype(np.float64)
    s = float(scale)
    for g in _label_cells(active, 1 + max(0, int(join))):
        idx = sorted(int(i) for i in g)
        for part in (_split(cnt, ww, idx, 0, float(aspect) if aspect else 0.0) if split else [idx]):
            pa = np.asarray(part, np.intp)
            area = float(cnt[pa].sum())
            ys, xs = np.divmod(pa, ww)
            cy0, cy1, cx0, cx1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            grid = np.zeros((cy1 - cy0 + 1, cx1 - cx0 + 1), bool)
            grid[ys - cy0, xs - cx0] = True
            pm = np.repeat(np.repeat(grid, c, axis=0), c, axis=1) & m[cy0 * c:(cy1 + 1) * c, cx0 * c:(cx1 + 1) * c]
            py, px = np.nonzero(pm)
            if py.size == 0 or area < need:
                continue
            py = py + cy0 * c
            px = px + cx0 * c
            n = float(py.size)
            out.append(_record(box=[int(int(px.min()) * s), int(int(py.min()) * s), int((int(px.max()) + 1) * s) - 1,
                                    int((int(py.max()) + 1) * s) - 1],
                               cx=float(px.sum()) / n * s, cy=float(py.sum()) / n * s, area=area * s * s,
                               fraction=area / total))
    out.sort(key=lambda b: -b.fields["area"])
    return out[:int(max_blobs)]


def _median_at(v):
    """The element a full sort puts at len // 2 (the native runtime's median)."""
    return float(np.partition(v, v.size // 2)[v.size // 2])


class Background:
    """A per-pixel model of the empty scene that learns as it watches: mean and spread of every pixel, so a pixel
    counts as foreground only when it differs by more than `k` × its own usual noise (and at least `min_diff`).
    A change of lighting is taken out tile by tile (`tile` pixels; the median change of the tile's pixels that were
    background in the last frame), so a lamp on one side, a cloud over half the scene or a camera's auto-exposure
    does not light up the mask. shadows: a pixel darker by a steady factor whose texture is unchanged is a shadow,
    not an object. ghost: what the scene had in it while learning (a person standing there) goes after this many
    frames of standing still. aspect: see rt.blobs (0.4 for people). clean: a 3×3 majority vote takes out single noisy pixels and closes pinholes. relearn: when more
    than this share of the frame changes at once (the lights went off, the camera moved) the scene is learned again
    instead of reporting one giant object. Things that stop moving fade into the background after about `absorb`
    frames of standing still (none = never); this also clears "ghosts", the places an object stood while the model
    was learning. Moving things are never learned into the scene."""

    def __init__(self, alpha=0.03, k=3.0, min_diff=12.0, warmup=10, absorb=60, step=None, tile=32, shadows=True,
                 clean=True, relearn=0.6, ghost=8, aspect=None, device="auto"):
        self.alpha, self.k, self.min_diff = float(alpha), float(k), float(min_diff)
        self.warmup, self.absorb, self.step = int(warmup), absorb, step
        self.tile, self.shadows, self.clean, self.relearn = tile, shadows, clean, relearn
        self.ghost, self.aspect, self.device = ghost, aspect, device   # device: the native runtime's card (here numpy)
        self.mean = self.var = self.prev = self.still = self.fgprev = None
        self.n = 0
        self.light = 0.0
        self.relearns = 0

    def reset(self):
        self.mean = self.var = self.prev = self.still = self.fgprev = None
        self.n = 0

    def update(self, frame, min_area=0.0005):
        """Learn from one frame; returns record(moving, fraction, mask, objects, light, relearned). objects =
        rt.blobs of the mask in full-frame pixels; light = the brightness change of the whole frame."""
        g = gray(frame)
        H, W = g.shape[:2]
        st = self.step if self.step is not None else (2 if H * W > 640 * 480 else 1)
        st = max(1, int(st))
        x = np.ascontiguousarray((g[::st, ::st] if st > 1 else g), dtype=np.float32)
        if self.mean is None or self.mean.shape != x.shape:
            self.mean, self.var = x.copy(), np.full(x.shape, 25.0, np.float32)
            self.prev, self.still = x.copy(), np.zeros(x.shape, np.float32)
            self.fgprev = None
            self.n = 1
            return _record(moving=False, fraction=0.0, mask=np.zeros(x.shape, bool), objects=[], light=0.0,
                           relearned=False)
        mean, var, prev, still = self.mean, self.var, self.prev, self.still
        Hh, Ww = x.shape
        d0 = x - mean
        smp = d0[::4, ::4].ravel()                          # the whole frame's change: the median of every 4th pixel
        shift = _median_at(smp) if smp.size else 0.0
        self.light = shift
        T = int(self.tile) if self.tile else 0
        if T <= 0 or T % 4:
            T = 0
        s = np.float32(shift)
        if T:                                               # each tile's own change, from pixels that were scene
            fp = self.fgprev
            ts = np.empty(((Hh + T - 1) // T, (Ww + T - 1) // T), np.float32)
            for ty in range(0, Hh, T):
                for tx in range(0, Ww, T):
                    v = d0[ty:ty + T:4, tx:tx + T:4]
                    if fp is not None:
                        v = v[~fp[ty:ty + T:4, tx:tx + T:4]]
                    v = np.ascontiguousarray(v).ravel()
                    ts[ty // T, tx // T] = np.float32(_median_at(v)) if v.size >= 8 else np.float32(shift)
            gh, gw = ts.shape
            if gh * gw > 1:                                 # light changes over areas, an object is local:
                t2 = np.empty_like(ts)                      # the median of each tile and its neighbours
                for ty in range(gh):
                    for tx in range(gw):
                        t2[ty, tx] = _median_at(np.ascontiguousarray(ts[max(0, ty - 1):ty + 2, max(0, tx - 1):tx + 2]).ravel())
                ts = t2
                # a tile follows its own light only when it differs from the whole frame by min_diff or more
                md = np.sqrt(np.float32(self.min_diff * self.min_diff))
                ts = np.where(np.abs(ts - np.float32(shift)) < md, np.float32(shift), ts).astype(np.float32)
            def up(t):
                return np.repeat(np.repeat(t, T, axis=0), T, axis=1)[:Hh, :Ww]
            # the light level that explains each pixel best: its tile's or a neighbouring tile's (a light edge
            # inside a tile), tried in the native runtime's order
            s = up(ts)
            e = np.abs(d0 - s)
            for c in (np.concatenate([ts[:, :1], ts[:, :-1]], axis=1), np.concatenate([ts[:, 1:], ts[:, -1:]], axis=1),
                      np.concatenate([ts[:1], ts[:-1]], axis=0), np.concatenate([ts[1:], ts[-1:]], axis=0)):
                cu = up(c)
                ec = np.abs(d0 - cu)
                better = ec < e
                s = np.where(better, cu, s)
                e = np.where(better, ec, e)
            gain = _median_at(np.ascontiguousarray((x[::4, ::4] + np.float32(1)) / (mean[::4, ::4] + np.float32(1))).ravel())
            if abs(np.float32(gain) - np.float32(1)) >= np.float32(0.03):     # light that scales every pixel
                cg = (np.float32(gain) - np.float32(1)) * mean
                s = np.where(np.abs(d0 - cg) < e, cg, s)
        learning = self.n < self.warmup
        a = np.float32(1.0 / (self.n + 1) if learning else self.alpha)
        hold = int(self.absorb) if self.absorb else 0
        k2, md2 = np.float32(self.k * self.k), np.float32(self.min_diff * self.min_diff)
        d = d0 - s
        sq = d * d
        lim = np.maximum(var * k2, md2)
        fg = np.zeros(x.shape, bool) if learning else sq > lim
        shadow = np.zeros(x.shape, bool)
        if self.shadows and fg.any():
            xs = x - s
            r = (xs + np.float32(1)) / (mean + np.float32(1))
            xr = np.concatenate([x[:, 1:], x[:, -1:]], axis=1)
            mr = np.concatenate([mean[:, 1:], mean[:, -1:]], axis=1)
            xd = np.concatenate([x[1:], x[-1:]], axis=0)
            md = np.concatenate([mean[1:], mean[-1:]], axis=0)
            gx = (xr - x) - r * (mr - mean)
            gy = (xd - x) - r * (md - mean)
            shadow = fg & (r >= np.float32(0.45)) & (r <= np.float32(0.95)) & ((np.abs(gx) + np.abs(gy)) < np.float32(10))
            fg = fg & ~shadow
        moved = x - prev - s
        slim = np.maximum(var * (k2 / np.float32(4)), md2 / np.float32(4))
        fs = fg & (moved * moved <= slim)
        still[...] = np.where(fs, still + np.float32(1), np.float32(0))
        if hold and self.ghost and self.n == self.warmup:   # what learning left behind (ghosts) goes after `ghost` frames
            g0 = np.float32(hold - int(self.ghost))
            if g0 > 0:
                still[...] = np.where(fg & (still < g0), g0, still)
        rr = np.where(fg | shadow, np.float32(0), a)
        mean[...] = mean + (rr * d + s)
        nv = var + rr * (sq - var)
        var[...] = np.maximum(nv, np.float32(4))
        if hold:
            snap = still >= hold
            if snap.any():
                mean[snap] = x[snap]
                still[snap] = 0
                fg = fg & ~snap
        prev[...] = x
        raw_share = float(np.count_nonzero(fg)) / fg.size
        if self.clean:                                      # a 3×3 majority vote
            p = np.pad(fg.view(np.uint8), 1)
            n9 = sum(p[1 + dy:1 + dy + Hh, 1 + dx:1 + dx + Ww].astype(np.uint8) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
            fg = n9 >= 5
        if self.relearn is not None and not learning and raw_share > float(self.relearn):
            self.mean, self.var = x.copy(), np.full(x.shape, 25.0, np.float32)
            self.still = np.zeros(x.shape, np.float32)
            self.fgprev = None
            self.n = 1
            self.relearns += 1
            return _record(moving=False, fraction=0.0, mask=np.zeros(x.shape, bool), objects=[], light=shift,
                           relearned=True)
        self.fgprev = fg
        self.n += 1
        objs = blobs(fg, min_area=min_area, scale=st, aspect=self.aspect)
        frac = float(np.count_nonzero(fg)) / fg.size
        return _record(moving=bool(objs), fraction=frac, mask=fg, objects=objs, light=shift, relearned=False)


def background(alpha=0.03, k=3.0, min_diff=12.0, warmup=10, absorb=60, step=None, tile=32, shadows=True, clean=True,
               relearn=0.6, ghost=8, aspect=None, device="auto"):
    return Background(alpha, k, min_diff, warmup, absorb, step, tile, shadows, clean, relearn, ghost, aspect, device)


class Tracker:
    """Keeps an identity on each moving thing from frame to frame: the same id while it moves, its velocity in
    pixels per frame, and a predicted position while it is hidden. Each track is a constant-velocity Kalman filter
    per axis (position and velocity with their uncertainty), so noisy detections give a smooth, unbiased position
    and an accurate velocity; matching is by distance to each track's prediction (closest pairs first).
    A track that disappears inside another thing's box (one person walking behind another) is occluded, not gone:
    it keeps its prediction three times longer and comes back with its own id. A detection far outside a track's
    expected spread (a sudden turn or a burst of speed) makes that track more agile for a few frames, so fast
    things are not lost. update(objects, dt=...) takes the time since the last frame in frames, for dropped frames.
    noise = how far a detection may be off (pixels, standard deviation); agility = how quickly things can change
    speed (pixels per frame², standard deviation)."""

    def __init__(self, max_distance=None, max_missed=10, min_hits=2, noise=1.5, agility=0.3):
        self.max_distance = max_distance
        self.max_missed, self.min_hits = int(max_missed), int(min_hits)
        self.R = float(noise) ** 2
        self.q = float(agility) ** 2
        self.tracks = []
        self.next_id = 1

    def _predict(self, t, dt):
        q = self.q
        if t["boost"] > 0:
            q = q * 4.0
            t["boost"] -= 1
        for ax in ("x", "y"):
            P = t["P" + ax]
            t["p" + ax] = t[ax] + t["v" + ax] * dt
            t["Q" + ax] = [P[0] + 2 * dt * P[1] + dt * dt * P[2] + q * dt ** 4 / 4, P[1] + dt * P[2] + q * dt ** 3 / 2,
                           P[2] + q * dt * dt]

    def _correct(self, t, ax, z):
        a, b, d = t["Q" + ax]
        S = a + self.R
        k0, k1 = a / S, b / S
        y = z - t["p" + ax]
        if y * y > 9.0 * S:
            t["boost"] = 3
        t[ax] = t["p" + ax] + k0 * y
        t["v" + ax] = t["v" + ax] + k1 * y
        t["P" + ax] = [(1 - k0) * a, (1 - k0) * b, d - k1 * b]

    def update(self, objects, dt=1.0):
        """objects: rt.blobs / background.update(...).objects (records with cx, cy, box), or [x, y] points.
        Returns the confirmed tracks: record(id, cx, cy, vx, vy, box, age, missed, speed, error, occluded) — error is
        the standard deviation of the position estimate in pixels."""
        dt = float(dt)
        pts = []
        for o in objects or []:
            if isinstance(o, (list, tuple)):
                pts.append((float(o[0]), float(o[1]), None))
            else:
                f = o.fields if hasattr(o, "fields") else o
                if "box" in f and f["box"] is not None:          # the box centre: steadier than the pixel centroid
                    b = list(f["box"])                           # when the object has holes in its mask
                    pts.append(((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0, b))
                else:
                    pts.append((float(f["cx"]), float(f["cy"]), None))
        for t in self.tracks:
            self._predict(t, dt)
        gate0 = self.max_distance
        if gate0 is None:
            spans = [max(b[2] - b[0], b[3] - b[1]) for _, _, b in pts if b]
            gate0 = max(40.0, 2.0 * (float(sorted(spans)[len(spans) // 2]) if spans else 40.0))
        pairs = []
        for i, t in enumerate(self.tracks):
            gate = max(gate0, 4.0 * (t["Qx"][0] + t["Qy"][0] + 2 * self.R) ** 0.5) if self.max_distance is None \
                else gate0
            for j, (x, y, _b) in enumerate(pts):
                dd = ((t["px"] - x) ** 2 + (t["py"] - y) ** 2) ** 0.5
                if dd <= gate:
                    pairs.append((dd, i, j))
        pairs.sort(key=lambda q: q[0])
        ti, pj = set(), set()
        for dd, i, j in pairs:
            if i in ti or j in pj:
                continue
            ti.add(i)
            pj.add(j)
            t = self.tracks[i]
            x, y, b = pts[j]
            self._correct(t, "x", x)
            self._correct(t, "y", y)
            t["box"], t["hits"], t["missed"] = b, t["hits"] + 1, 0
            t["age"] += 1
            t["occluded"] = False
        for i, t in enumerate(self.tracks):
            if i not in ti:                                  # hidden: keep the prediction and its growing doubt
                t["x"], t["y"], t["Px"], t["Py"] = t["px"], t["py"], t["Qx"], t["Qy"]
                t["missed"] += 1
                t["age"] += 1
                hid = False
                if t["hits"] >= self.min_hits:               # behind something that was seen: inside its box (+10 %)
                    for j in pj:
                        b = pts[j][2]
                        if b is not None:
                            mx, my = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
                            if b[0] - mx <= t["px"] <= b[2] + mx and b[1] - my <= t["py"] <= b[3] + my:
                                hid = True
                t["occluded"] = hid
        self.tracks = [t for t in self.tracks
                       if t["missed"] <= (self.max_missed * 3 if t["occluded"] else self.max_missed)]
        for j, (x, y, b) in enumerate(pts):
            if j not in pj:
                P0 = [self.R, 0.0, 100.0]
                self.tracks.append({"id": self.next_id, "x": x, "y": y, "vx": 0.0, "vy": 0.0, "px": x, "py": y,
                                    "Px": list(P0), "Py": list(P0), "Qx": list(P0), "Qy": list(P0), "box": b,
                                    "hits": 1, "missed": 0, "age": 1, "boost": 0, "occluded": False})
                self.next_id += 1
        out = []
        for t in self.tracks:
            if t["hits"] >= self.min_hits:
                out.append(_record(id=t["id"], cx=t["x"], cy=t["y"], vx=t["vx"], vy=t["vy"], box=t["box"],
                                   age=t["age"], missed=t["missed"], speed=(t["vx"] ** 2 + t["vy"] ** 2) ** 0.5,
                                   error=((t["Px"][0] + t["Py"][0]) / 2) ** 0.5, occluded=t["occluded"]))
        return out


def tracker(max_distance=None, max_missed=10, min_hits=2, noise=1.5, agility=0.3):
    return Tracker(max_distance, max_missed, min_hits, noise, agility)


# ------------------------------------------------------------------------------------------- 3-D
def intrinsics(width=640, height=None, fov=60.0, fx=None, fy=None, cx=None, cy=None):
    """The 3×3 camera matrix K. From a horizontal field of view in degrees (fov=) or from calibrated fx, fy, cx,
    cy in pixels. width may be a size name ("fhd")."""
    w, h = size(width, height) if (height is None or isinstance(width, str)) else (int(width), int(height))
    if fx is None:
        fx = (w / 2.0) / np.tan(np.radians(float(fov)) / 2.0)
    fy = fx if fy is None else fy
    cx = (w - 1) / 2.0 if cx is None else cx
    cy = (h - 1) / 2.0 if cy is None else cy
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def rotation(yaw=0.0, pitch=0.0, roll=0.0):
    """A 3×3 rotation from angles in degrees: yaw about the vertical axis, pitch about the sideways axis, roll
    about the viewing axis (camera axes: x right, y down, z forward); applied roll, then pitch, then yaw."""
    y, p, r = (np.radians(float(v)) for v in (yaw, pitch, roll))
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def transform(points, R=None, t=None):
    """R · p + t for every point (N×3)."""
    p = np.asarray(_a(points), np.float64).reshape(-1, 3)
    if R is not None:
        p = p @ np.asarray(_a(R), np.float64).T
    if t is not None:
        p = p + np.asarray(_a(t), np.float64).reshape(1, 3)
    return p


def project(points, K, R=None, t=None):
    """3-D points (N×3, camera axes after R, t) → N×2 pixel coordinates; points behind the camera give NaN."""
    p = transform(points, R, t)
    K = np.asarray(_a(K), np.float64)
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * p[:, 0] / z + K[0, 2]
        v = K[1, 1] * p[:, 1] / z + K[1, 2]
    bad = ~(z > 1e-9)
    u[bad] = np.nan
    v[bad] = np.nan
    return np.stack([u, v], axis=1)


def locate(x, y, depth, K):
    """The 3-D point [X, Y, Z] seen at pixel (x, y) at distance `depth` along the optical axis (Z), in the unit of
    depth. Use it with a tracked object's cx, cy and a depth camera or a known distance."""
    K = np.asarray(_a(K), np.float64)
    z = float(depth.v if isinstance(depth, Quantity) else depth)
    return [(float(x) - K[0, 2]) * z / K[0, 0], (float(y) - K[1, 2]) * z / K[1, 1], z]


def backproject(depth, K, step=1, max_depth=None):
    """A depth image (H×W, distance along Z per pixel; 0 or NaN = no reading) → the N×3 point cloud in camera axes.
    step=2 takes every second pixel (4× fewer points)."""
    d = np.asarray(_a(depth), np.float32)
    st = max(1, int(step))
    if st > 1:
        d = d[::st, ::st]
    K = np.asarray(_a(K), np.float64)
    h, w = d.shape
    ys, xs = np.mgrid[0:h, 0:w]
    ok = np.isfinite(d) & (d > 0)
    if max_depth is not None:
        ok &= d <= float(max_depth)
    z = d[ok].astype(np.float64)
    X = (xs[ok] * st - K[0, 2]) * z / K[0, 0]
    Y = (ys[ok] * st - K[1, 2]) * z / K[1, 1]
    return np.stack([X, Y, z], axis=1).astype(np.float32)


def stereo_depth(disparity, focal_px, baseline):
    """Depth from a stereo pair's disparity (pixels): Z = f · B / d; 0 where the disparity is not positive."""
    d = np.asarray(_a(disparity), np.float64)
    with np.errstate(divide="ignore"):
        z = np.where(d > 0, float(focal_px) * float(baseline.v if isinstance(baseline, Quantity) else baseline) / d, 0.0)
    return z.astype(np.float32)


def module(interp=None):
    m = {"loop": loop, "ticks": ticks, "scheduler": scheduler, "gray": gray, "resize": resize,
         "downsample": downsample, "diff": diff, "motion": motion, "ema": ema, "box_blur": box_blur,
         "threshold": threshold, "edges": edges, "fps_meter": fps_meter, "synthetic": synthetic, "video": video,
         "backend": backend, "has_opencv": _cv, "size": size, "sizes": dict(SIZES),
         "blobs": blobs, "background": background, "tracker": tracker, "intrinsics": intrinsics,
         "rotation": rotation, "transform": transform, "project": project, "locate": locate,
         "backproject": backproject, "stereo_depth": stereo_depth}
    if interp is not None:
        def camera(index=0, width=None, height=None, fps=None, fourcc=None):
            """A camera: through OpenCV when it is installed (needs --allow-python), otherwise through ffmpeg as in
            native programs (needs --allow-ffi). `width` may be a size name or "WxH" ("fhd", "1600x900")."""
            from .security import need
            if isinstance(width, (str, tuple, list)):
                width, height = size(width, height)
            if _cv and not (isinstance(index, str) and index.startswith("lavfi:")):
                need(interp, "python", "rt.camera()")
                return Camera(index, width, height, fps, fourcc)
            need(interp, "ffi", "rt.camera / rt.stream (runs ffmpeg)")
            return _camera_ffmpeg(index, width, height, fps, fourcc)

        def stream_(source, width=None, height=None, fps=None, realtime=None, loop=False):
            """A video file or network stream (RTSP, HTTP, ...) through ffmpeg; needs --allow-ffi."""
            from .security import need
            need(interp, "ffi", "rt.camera / rt.stream (runs ffmpeg)")
            return stream(source, width, height, fps, realtime, loop)
        m["camera"] = camera
        m["stream"] = stream_
    return m


_ = os
