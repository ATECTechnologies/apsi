"""Machine-code engine for Apsi native functions.

ANX x64 (Apsi's own back end) turns the IR produced by `apsi.native.compiler` into machine code for the processor
it runs on (AVX2 / FMA when it has them); ANX's loader places it in this process. No LLVM.

* **Machine-code cache** - every compiled module is stored in ``~/.apsi/cache/native-anx`` as an object file
  signed with HMAC-SHA256 (the same per-user key as the compile cache). A signature that does not verify is never
  loaded. The key covers the IR, the processor's features and ANX's own version, so a cached object is only
  reused where it is valid. ``APSI_NO_CACHE=1`` turns it off.
* **Parallel runtime** - ``apsi_parallel`` splits an iteration range into a fixed number of chunks and runs them on
  a pool of OS threads. Each thread calls a small native runner once and claims chunks with an atomic counter, so a
  parallel region costs one thread wake-up per core, not one Python call per chunk. Chunk boundaries do not depend
  on the number of threads, so parallel reductions give bit-identical results on every machine.
* **Errors** - native code never raises. It records an error code, the source line/column and two operands in
  ``apsi_err`` and returns; the Python side turns that into the usual Apsi error.
"""
import ctypes
import ctypes.util
import hashlib
import hmac
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

NCHUNKS = 256                     # chunks per parallel region (fixed -> reproducible reductions)
# parallel runtime state: one 64-byte cache line per field (no false sharing between threads)
P_GEN, P_INF, P_SPIN, P_BUSY, P_NTH, P_CNT = 0, 8, 16, 24, 32, 40
P_FN, P_CTX, P_LO, P_HI, P_N = 48, 49, 50, 51, 52
P_STOP = 56
P_SLOTS = {"P_STOP": P_STOP, "P_GEN": P_GEN, "P_INF": P_INF, "P_SPIN": P_SPIN, "P_BUSY": P_BUSY, "P_NTH": P_NTH, "P_CNT": P_CNT,
           "P_FN": P_FN, "P_CTX": P_CTX, "P_LO": P_LO, "P_HI": P_HI, "P_N": P_N}
SPIN_LIMIT = int(os.environ.get("APSI_SPIN", "200000"))   # idle spins (~2-10 ms) before a worker sleeps
_PSTATE = None
OPT_VERSION = "apsi-native-4"     # bump when the optimisation pipeline changes

_lock = threading.RLock()
_engine = None
_error = None


class NativeUnavailable(Exception):
    pass


# ----------------------------------------------------------------------------- threads
def default_threads():
    env = os.environ.get("APSI_THREADS", "").strip()
    if env.isdigit() and int(env) > 0:
        return int(env)
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


class _Pool:
    """Worker threads for parallel regions. Each runs the native worker loop with the GIL released; when that loop
    has been idle for a while it returns and the thread sleeps on a semaphore until the dispatcher wakes it."""

    def __init__(self):
        self.threads = default_threads()
        self.pool = None
        self.local = threading.local()
        self.sem = threading.Semaphore(0)
        self.workers = []
        self.pending = 0

    def wake(self, k):
        with _lock:
            want = max(0, self.threads - 1)
            while len(self.workers) < want:                       # start workers on first use
                t = threading.Thread(target=self._run, name=f"apsi-native-{len(self.workers)}", daemon=True)
                self.workers.append(t)
                t.start()
            k = min(int(k), want) - self.pending
            for _ in range(max(0, k)):
                self.pending += 1
                self.sem.release()

    def _run(self):
        while True:
            self.sem.acquire()
            with _lock:
                self.pending -= 1
            eng = _engine
            if eng is not None and not _STOPPING:
                eng.worker(SPIN_LIMIT)

    @staticmethod
    def shutdown():
        """At exit: make spinning workers leave machine code before the interpreter (and the JIT) goes away."""
        global _STOPPING
        _STOPPING = True
        if _PSTATE is None:
            return
        import time
        _PSTATE[P_STOP] = 1
        deadline = time.monotonic() + 2.0
        while _PSTATE[P_SPIN] > 0 and time.monotonic() < deadline:
            time.sleep(0.0005)

    def set_threads(self, n):
        n = max(1, int(n))
        with _lock:
            self.threads = n
            if _PSTATE is not None:
                _PSTATE[P_NTH] = n

    def executor(self):
        if self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=max(1, self.threads - 1),
                                           thread_name_prefix="apsi-native")
        return self.pool


_STOPPING = False
POOL = _Pool()
import atexit                                                   # noqa: E402
atexit.register(_Pool.shutdown)


# ----------------------------------------------------------------------------- engine
_MATH = ["sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "exp", "expm1",
         "log", "log10", "log2", "log1p", "pow", "fmod", "cbrt", "hypot", "erf", "erfc",
         "sinf", "cosf", "tanf", "asinf", "acosf", "atanf", "atan2f", "sinhf", "coshf", "tanhf", "expf",
         "logf", "log10f", "log2f", "powf", "fmodf", "exp2", "floor", "ceil", "trunc",
         "round", "nearbyint", "rint", "fmin", "fmax", "floorf", "ceilf", "truncf", "roundf", "fminimum", "fmaximum",
         "fminimumf", "fmaximumf"]


class Engine:
    """Apsi's own machine code for @native functions in this process: the IR module through ANX x64, the object
    placed in memory by ANX's loader (apsi/anxld/inproc.py). The parallel runtime (jit_rt.c) and the mathematics
    (Apsi's C library, libc/math.c: the same digits as a built program) are ANX-compiled C loaded beside."""

    def __init__(self):
        from ..anxld import inproc
        if not inproc.usable():
            raise NativeUnavailable("@native functions run as machine code on x86-64 here (ANX x64); this "
                                    "processor is not supported by apsi run yet - apsi build makes the program")
        from . import x64
        from ..aot import anx_build
        self._inproc, self._x64, self._ab = inproc, x64, anx_build
        self.avx = anx_build._avx()
        self.fma = x64.has_fma()
        self.fmt = "coff" if os.name == "nt" else "elf"
        self.triple = f"x86_64-{self.fmt}"
        self.cpu = "anx-x64" + ("-avx" if self.avx else "") + ("-fma" if self.fma else "")
        self.features = ""
        self.llvm_version = "none"
        self._cache_dir = None
        self.cache_hits = 0
        self.cache_misses = 0
        self.compile_seconds = 0.0
        self._callbacks = []
        here = os.path.dirname(os.path.abspath(__file__))
        libc_math = os.path.join(os.path.dirname(here), "aot", "rt", "libc", "math.c")
        self.rt = inproc.load_c_many([os.path.join(here, "jit_rt.c"), libc_math])
        self._register_symbols()

    # ---------------------------------------------------------------- symbols
    def _register_symbols(self):
        global _error, _PSTATE, _floor
        rt = self.rt
        _error = (ctypes.c_int64 * 8).from_address(rt.address("apsi_err"))
        _floor = ctypes.c_uint64.from_address(rt.address("apsi_native_stack_floor"))
        _PSTATE = (ctypes.c_int64 * 64).from_address(rt.address("apsi_pstate"))
        _PSTATE[P_NTH * 1] = POOL.threads
        syms = {n: rt.address(n) for n in ("apsi_err", "apsi_pstate", "apsi_native_stack_floor", "apsi_parallel",
                                          "apsi_wake", "apsi_matmul", "apsi_gemm", "apsi_print", "apsi_round_digits",
                                          "apsi_runner", "apsi_worker")}
        for n in _MATH:
            try:
                syms[n] = rt.address(n)
            except AttributeError:
                pass
        self.symbols = syms

        def setcb(name, proto, fn):
            cb = proto(fn)
            self._callbacks.append(cb)
            ctypes.c_void_p.from_address(rt.address(name)).value = ctypes.cast(cb, ctypes.c_void_p).value
        setcb("apsi_wake_cb", ctypes.CFUNCTYPE(None, ctypes.c_int64), _wake)
        setcb("apsi_matmul_cb", ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                                                 ctypes.c_void_p), _matmul_cb)
        setcb("apsi_gemm_cb", ctypes.CFUNCTYPE(ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                                               ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64), _gemm_cb)
        setcb("apsi_print_cb", ctypes.CFUNCTYPE(None, ctypes.c_int64, ctypes.c_void_p), _print_cb)
        setcb("apsi_round_digits_cb", ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double, ctypes.c_int64), _round_digits_cb)
        self.runner = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                                       ctypes.c_int64, ctypes.c_void_p)(syms["apsi_runner"])
        self.worker = ctypes.CFUNCTYPE(None, ctypes.c_int64)(syms["apsi_worker"])

    # ---------------------------------------------------------------- cache
    def cache_dir(self):
        if self._cache_dir is None:
            from ..security import config_dir
            self._cache_dir = os.path.join(config_dir(), "cache", "native-anx")
        return self._cache_dir

    @staticmethod
    def _cache_on():
        return os.environ.get("APSI_NO_CACHE", "") not in ("1", "true", "yes")

    @staticmethod
    def _secret():
        from ..data import _cache_key
        return _cache_key()

    def key(self, text):
        h = hashlib.sha256()
        for part in (text, self.cpu, self.fmt, OPT_VERSION, self._x64_version()):
            h.update(part.encode())
            h.update(b"\0")
        return h.hexdigest()[:32]

    def _x64_version(self):
        from ..aot.llvm_native import _x64_version
        return _x64_version()

    def _object(self, module, exported, text):
        """the module's object bytes: from the signed cache, or compiled now"""
        key = self.key(text)
        path = os.path.join(self.cache_dir(), key[:2], key + ".o")
        if self._cache_on() and os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    blob = fh.read()
                sig, data = blob[:32], blob[32:]
                if hmac.compare_digest(sig, hmac.new(self._secret(), data, hashlib.sha256).digest()):
                    self.cache_hits += 1
                    return data
            except OSError:
                pass
        self.cache_misses += 1
        data = self._x64.compile_module(module, exported, self.fmt, avx=self.avx, fma=self.fma)
        if self._cache_on():
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                tmp = f"{path}.{os.getpid()}.tmp"
                with open(tmp, "wb") as fh:
                    fh.write(hmac.new(self._secret(), data, hashlib.sha256).digest() + data)
                os.replace(tmp, path)
            except OSError:
                pass
        return data

    def load_module(self, module, text, functions, data=()):
        """compile an IR module (apsi.native.compiler's) and load it; {name: address} of the functions and data"""
        import time
        t0 = time.perf_counter()
        exported = {n: n for n in functions}
        with _lock:
            obj = self._object(module, exported, text)
            lib = self._inproc.load_objects([("native.o", obj)], self.symbols)
            if getattr(lib, "missing", None):
                raise NativeUnavailable("native: not found for the machine code: " + ", ".join(lib.missing))
            self._keep = getattr(self, "_keep", []) + [lib]
            out = {}
            for n in list(functions) + list(data):
                try:
                    out[n] = lib.address(n)
                except AttributeError:
                    raise RuntimeError(f"native: {n} was not produced") from None
        self.compile_seconds += time.perf_counter() - t0
        return out

    def assembly(self, text):
        return text, "(machine code by ANX x64: no assembly listing; `apsi build --native --emit-c` shows the C)"


def engine():
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                _engine = Engine()
    return _engine


def available():
    try:
        engine()
        return True
    except NativeUnavailable:
        return False


def error_slots():
    engine()
    return _error


# ----------------------------------------------------------------------------- callbacks from native code
def _wake(k):
    try:
        POOL.wake(k)
    except BaseException as e:                                   # never let an exception cross into native code
        sys.stderr.write(f"apsi native: could not start worker threads: {e}\n")


def _dispatch(chunk, ctx, lo, hi, n):
    """apsi_parallel(chunk, ctx, lo, hi, nchunks): run chunks [0, n) of [lo, hi) on all cores."""
    try:
        eng = _engine
        counter = ctypes.c_int64(0)
        cptr = ctypes.addressof(counter)
        threads = POOL.threads
        if threads <= 1 or n <= 1 or getattr(POOL.local, "busy", False):
            eng.runner(chunk, ctx, lo, hi, n, cptr)          # nested region or one core: run here
            return

        def work():
            POOL.local.busy = True
            try:
                eng.runner(chunk, ctx, lo, hi, n, cptr)
            finally:
                POOL.local.busy = False
        ex = POOL.executor()
        futs = [ex.submit(work) for _ in range(min(threads - 1, n - 1))]
        work()
        for f in futs:
            if not f.cancel():                               # not started yet -> nothing left for it to do
                f.result()
    except BaseException as e:                               # never let an exception cross into native code
        if _error is not None and _error[0] == 0:
            _error[0] = 99
        sys.stderr.write(f"apsi native: parallel runtime error: {e}\n")


PRINT_SITES = []


def _as_numpy(desc, nd, dtype):
    """A NumPy view of a native tensor descriptor {data*, base*, shape[nd], strides[nd]} (strides in elements)."""
    import numpy as np
    w = ctypes.cast(desc, ctypes.POINTER(ctypes.c_int64))
    data = w[0]
    shape = tuple(int(w[2 + k]) for k in range(nd))
    strides = tuple(int(w[2 + nd + k]) for k in range(nd))
    span = 1 + sum((n - 1) * st for n, st in zip(shape, strides) if n)
    buf = (ctypes.c_char * max(1, span * dtype.itemsize)).from_address(data) if data else bytearray(dtype.itemsize)
    return np.ndarray(shape, dtype=dtype, buffer=buf, strides=tuple(st * dtype.itemsize for st in strides))


def _round_digits_cb(x, nd):
    """round(x, nd) for machine code on the Python host: Python's own (the C runtime's apsi_round_digits agrees)"""
    try:
        return float(round(x, nd))
    except (OverflowError, ValueError):
        return x


def _matmul_cb(code, da, db, dout):
    """apsi_matmul(code, a, b, out): out[...] = a @ b with NumPy's BLAS (multi-threaded, releases the GIL)."""
    try:
        import numpy as np
        dtype = np.dtype(np.float64 if code // 100 == 8 else np.float32)
        na, nb = code // 10 % 10, code % 10
        a = _as_numpy(da, na, dtype)
        b = _as_numpy(db, nb, dtype)
        out = _as_numpy(dout, 2 if na == 2 and nb == 2 else 1, dtype)
        np.matmul(a, b, out=out)
    except BaseException as e:
        if _error is not None and _error[0] == 0:
            _error[0] = 99
        sys.stderr.write(f"apsi native: matmul failed: {e}\n")


def _gemm_cb(code, da, db, dc, M, N, K):
    """apsi_gemm: a loop nest recognised as a matrix product (see apsi/idioms.py). 0 = done with BLAS, 1 = the
    compiled loops must run (nothing was written)."""
    try:
        import numpy as np
        from ..idioms import gemm
        dtype = np.dtype(np.float64 if code // 100 == 8 else np.float32)
        a, b, c = (_as_numpy(d, 2, dtype) for d in (da, db, dc))
        return 0 if gemm(code % 100, a, b, c, M, N, K) else 1
    except BaseException:                                     # noqa: BLE001
        return 1


def _print_cb(site, slots):
    try:
        PRINT_SITES[site](slots)
    except BaseException as e:
        sys.stderr.write(f"apsi native: print failed: {e}\n")
