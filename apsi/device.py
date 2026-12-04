"""One setting for where work runs and in what number format, the same in every module.

    device="gpu" | "cpu" | "auto"      (also "cuda", "cuda:N")      precision="auto" | "fp64" | "fp32" | "bf16" |
                                                                    "fp16" | "fp8" | "fp6" | "fp4" | "int8" | "int4"

The value given to a function wins; otherwise the environment variable APSI_DEVICE / APSI_PRECISION, then the
project's apsi.toml ([run] device = "…", precision = "…"), then "auto": the GPU when there is a card, else the
processor; precision "auto" is bf16 on a GPU and fp32 on the processor.
"""
import os
import re

from .errors import RuntimeErr

DEVICES = ("auto", "gpu", "cpu")
PRECISIONS = ("auto", "fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "fp6", "fp4", "int8", "int4")
TRAINABLE = ("fp64", "fp32", "tf32", "bf16", "fp16", "fp8")       # formats a model can be trained in
_PROJECT = []


def _project(key):
    if not _PROJECT:
        try:
            from .project import load_project
            _root, cfg = load_project()
            _PROJECT.append((cfg or {}).get("run", {}) if isinstance(cfg, dict) else {})
        except BaseException:                                # noqa: BLE001 - no project: nothing set
            _PROJECT.append({})
    v = _PROJECT[0].get(key)
    return str(v) if v is not None else None


def gpu_present():
    try:
        from . import gpu_train as GT
        ops, _why = GT.device("cuda")
        return ops is not None
    except Exception:                                         # noqa: BLE001 - no driver: no card
        return False


def resolve(want=None):
    """"gpu" or "cpu" for a device= value (None: the program's setting)."""
    w = str(want or os.environ.get("APSI_DEVICE") or _project("device") or "auto").strip().lower()
    if w == "cuda" or w.startswith("cuda:") or w == "gpu":
        if not gpu_present():
            raise RuntimeErr(f'device="{w}": no GPU was found (an NVIDIA card with its driver); use device="cpu" '
                             f'or device="auto"')
        return "gpu"
    if w in ("cpu", "processor"):
        return "cpu"
    if w == "auto":
        return "gpu" if gpu_present() else "cpu"
    raise RuntimeErr(f'device must be "gpu", "cpu" or "auto" (got "{want}")')


def resolve_precision(want=None, device="cpu", training=False):
    """The number format for precision= (None: the program's setting); for training only the formats a model can
    learn in are accepted, and the error names them."""
    w = str(want or os.environ.get("APSI_PRECISION") or _project("precision") or "auto").strip().lower()
    if w not in PRECISIONS:
        raise RuntimeErr(f'precision must be one of {", ".join(PRECISIONS)} (got "{want}")')
    if w == "auto":
        w = "bf16" if device == "gpu" else "fp32"
    if training and w not in TRAINABLE:
        raise RuntimeErr(f'precision="{w}" stores finished weights (inference); training needs one of '
                         f'{", ".join(TRAINABLE)}')
    if w == "tf32" and device != "gpu":
        w = "fp32"                                            # tf32 is a GPU tensor-core mode; fp32 on the CPU
    return w


def _windows_cpu():
    """Windows has no /proc: the vector unit from IsProcessorFeaturePresent, the rated clock from the registry and
    the physical cores from GetLogicalProcessorInformation. Returns (flags, GHz or None, cores or None)."""
    import ctypes
    flags, ghz, cores = "", None, None
    try:
        k32 = ctypes.windll.kernel32
        if k32.IsProcessorFeaturePresent(40):                # PF_AVX2_INSTRUCTIONS_AVAILABLE
            flags += " avx2"
        if k32.IsProcessorFeaturePresent(41):                # PF_AVX512F_INSTRUCTIONS_AVAILABLE
            flags += " avx512f"
        n = ctypes.c_ulong(0)
        k32.GetLogicalProcessorInformation(None, ctypes.byref(n))
        size = 32 if ctypes.sizeof(ctypes.c_void_p) == 8 else 24
        if n.value:
            buf = ctypes.create_string_buffer(n.value)
            if k32.GetLogicalProcessorInformation(buf, ctypes.byref(n)):
                off = ctypes.sizeof(ctypes.c_void_p)     # Relationship follows the ULONG_PTR processor mask
                c = sum(1 for i in range(n.value // size)
                        if int.from_bytes(buf.raw[i * size + off:i * size + off + 4], "little") == 0)
                cores = c or None
    except (AttributeError, OSError):
        pass
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            mhz = winreg.QueryValueEx(key, "~MHz")[0]
            ghz = mhz / 1000 if mhz else None
    except OSError:
        pass
    return flags, ghz, cores


def cpu_report():
    """A short description of the processor work runs on, and its theoretical fp32 peak in GFLOP/s (None when
    the clock speed cannot be read): threads x vector lanes x 2 (FMA) x 2 (FMA units) x GHz."""
    threads = os.cpu_count() or 1
    flags, ghz = "", None
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="ignore") as f:
            info = f.read()
        m = re.search(r"^flags\s*:(.*)$", info, re.M)
        flags = m.group(1) if m else ""
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") as f:
                ghz = int(f.read()) / 1e6
        except OSError:
            mh = re.findall(r"^cpu MHz\s*:\s*([\d.]+)", info, re.M)
            ghz = max(float(x) for x in mh) / 1000 if mh else None
    except OSError:
        pass
    cores = None
    if os.name == "nt":
        flags, ghz, cores = _windows_cpu()
    lanes, simd = (16, "AVX-512") if " avx512f" in flags else ((8, "AVX2/FMA") if " avx2" in flags else (4, "SSE/NEON"))
    if cores is None:
        cores = max(1, threads // 2) if " ht" in flags else threads
    peak = cores * lanes * 2 * 2 * ghz if ghz else None
    return {"threads": threads, "cores": cores, "simd": simd, "ghz": ghz, "peak_gflops": peak}


def device_builtin(want=None):
    """device(want=none) -> "gpu" | "cpu"
    Where work runs for this program: want (or APSI_DEVICE, or apsi.toml [run] device) resolved; "auto" is the
    GPU when there is one. Every training function takes the same device= values ("gpu", "cpu", "auto").

    Example
      print(device("cpu"))                     # cpu

    Module: built-in
    See also: precision_of"""
    return resolve(want)


def precision_builtin(want=None, on=None, training=False):
    """precision_of(want=none, on=none, training=false) -> Str
    The number format work runs in: want (or APSI_PRECISION, or apsi.toml [run] precision) resolved; "auto" is
    bf16 on a GPU and fp32 on the processor. Every training function takes the same precision= values.

    Example
      print(precision_of("auto", "cpu"))       # fp32

    Module: built-in
    See also: device"""
    return resolve_precision(want, on or resolve(None), training)


def cpu_peak_builtin():
    """cpu_peak() -> Record
    The processor: threads, cores, vector unit, clock (GHz) and its theoretical fp32 peak in GFLOP/s (none when
    the clock cannot be read).

    Module: built-in"""
    from .values import Record
    return Record(**cpu_report())
