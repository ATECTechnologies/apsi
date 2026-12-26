"""Hardware detection and the machines Apsi supports (`apsi doctor`, the installer, `use sys`).

Supported (64-bit only; anything older is refused by the installer and by `apsi`):
  CPU  Intel: Core i3 12th gen or newer, i5-9400 or newer, i7-8700 or newer, i9-10900 or newer, Core Ultra.
       AMD: Zen 3 or newer (Ryzen 3 5300G, Ryzen 5 5500, Ryzen 7 5700, Ryzen 9 5900X, ..., Ryzen 7000/8000/9000,
       Ryzen AI). Servers and cloud machines (Xeon, EPYC, unknown names): x86-64-v3 (AVX2 + FMA). Apple Silicon.
  GPU  NVIDIA: GTX 1660 or newer (compute capability 7.5+: RTX 20 to RTX 50, data-center cards to B300 and later).
       AMD: RDNA 2 RX 6000 (not RX 6500 XT / RX 6400), RDNA 3 RX 7600 or newer, RDNA 4 RX 9060 / 9070, Instinct
       MI100 or newer. RDNA 1 (RX 5000) and older are not supported.
  A machine with no supported GPU is supported: it runs on the CPU (an older GPU is not used).
"""
import re
import os
import platform
import shutil
import subprocess


CPU_REQUIRED = ("AVX2", "FMA3")
GPU_MIN_CC = 7.5


def cpu_supported(name, arch="x86_64", features=()):
    """(supported, why) for a CPU by its name and architecture (and SIMD features, for names not known)"""
    arch = (arch or "").lower()
    n = " ".join((name or "").replace("(R)", " ").replace("(TM)", " ").replace("®", " ").replace("™", " ").split())
    low = n.lower()
    if arch in ("arm64", "aarch64"):
        return True, "ARM 64-bit (Apple Silicon, ARMv8)"
    if arch not in ("x86_64", "amd64", "x64"):
        return False, f"a {arch or 'unknown'} processor: Apsi needs a 64-bit x86-64 or ARM64 processor"
    feats = {f.upper() for f in features}
    m = re.search(r"core\s*ultra", low)
    if m:
        return True, "Intel Core Ultra"
    m = re.search(r"\bi([3579])[- ](\d{4,5})([a-z]*)", low)
    if m:
        tier, num = int(m.group(1)), m.group(2)
        if len(num) == 5:                                  # i5-12400, i9-10900K
            gen, model = int(num[:2]), int(num[2:])
        elif num[0] == "1" and num[1] in "01234":          # laptops: i3-1215U, i7-1165G7 (10th to 14th gen)
            gen, model = int(num[:2]), 999
        else:                                              # i5-9400, i7-8700
            gen, model = int(num[0]), int(num[1:])
        need = {3: (12, 0), 5: (9, 400), 7: (8, 700), 9: (10, 900)}[tier]
        ok = (gen, model) >= need if gen == need[0] else gen > need[0]
        lowest = {3: "i3 12th gen", 5: "i5-9400", 7: "i7-8700", 9: "i9-10900"}[tier]
        return (True, f"Intel Core i{tier}") if ok else (False, f"Intel Core i{tier}-{num}: Apsi needs {lowest} or newer")
    if re.search(r"\b(pentium|celeron|atom|core 2|core\(tm\)2|athlon|phenom|fx-\d|a\d+-\d{4})", low):
        return False, f"{n}: Apsi needs an Intel Core i3 12th gen / i5-9400 / i7-8700 / i9-10900 or AMD Zen 3 or newer"
    if "ryzen" in low:
        if re.search(r"ryzen\s+ai", low):
            return True, "AMD Ryzen AI (Zen 5)"
        m = re.search(r"ryzen\s+(?:threadripper\s+)?(?:pro\s+)?(?:\d\s+)?(?:pro\s+)?(\d{4})([a-z0-9]*)", low)
        if not m:
            return (True, "AMD Ryzen") if {"AVX2", "FMA3"} <= feats or {"AVX2", "FMA"} <= feats \
                else (False, f"{n}: not known to be Zen 3 or newer")
        num, suf = int(m.group(1)), m.group(2)
        series, mid = num // 1000, num % 100
        thr = "threadripper" in low
        if thr:
            ok = series >= 5                               # 3000 / 2000 / 1000: Zen 2 and older
        elif series >= 8:
            ok = True
        elif series == 7:
            ok = mid != 20                                 # 7020 laptops (7320U, 7520U): Zen 2
        elif series == 6:
            ok = True                                      # Zen 3+
        elif series == 5:
            ok = not (suf.startswith("u") and num in (5300, 5500, 5700))    # Lucienne: Zen 2
        else:
            ok = False                                     # 4000 and older: Zen 2 and older
        return (True, "AMD Zen 3 or newer") if ok else (False, f"AMD Ryzen {num}{suf.upper()}: Apsi needs Zen 3 or newer")
    if "epyc" in low:
        m = re.search(r"epyc\s+(\d{4})", low)
        if m:
            num = m.group(1)
            ok = num[0] in "489" or (num[0] == "7" and num[3] >= "3")
            return (True, "AMD EPYC (Zen 3 or newer)") if ok else (False, f"AMD EPYC {num}: Apsi needs Zen 3 or newer")
    # servers, cloud machines and names not known: by the instructions the processor has
    if {"AVX2"} <= feats and ({"FMA3"} <= feats or {"FMA"} <= feats):
        return True, "x86-64-v3 (AVX2 + FMA)"
    return False, f"{n or 'this processor'}: Apsi needs AVX2 and FMA (x86-64-v3) at least"


_NV_OLD = re.compile(r"\b(gtx\s*(9\d\d|10\d\d|16[0-5]\d)|gt\s*\d+|mx\s*\d+|quadro\s+[kpm]\d|tesla\s+[kpm]\d|titan\s+(x|xp|v)\b|"
                     r"[pv]100\b|p40\b|p4\b)")


def gpu_supported(name, vendor=None, compute_capability=None):
    """(supported, why) for a graphics card by its name (and NVIDIA compute capability when known)"""
    low = " ".join((name or "").lower().split())
    v = (vendor or "").lower()
    if "nvidia" in low or v == "nvidia" or re.search(r"\b(gtx|rtx|quadro|tesla)\b", low) or re.search(r"\b[abhl]\d{2,3}\b|\bb[23]00\b|\bgb[23]00\b", low):
        if _NV_OLD.search(low):
            return False, f"{name}: Apsi needs a GTX 1660 / RTX 2060 or newer"
        if compute_capability is not None and float(compute_capability or 0) < GPU_MIN_CC:
            return False, f"{name} (compute capability {compute_capability}): Apsi needs 7.5 or newer (GTX 1660 / RTX 20)"
        return True, "NVIDIA, compute capability 7.5 or newer"
    if "amd" in low or "radeon" in low or "instinct" in low or v in ("amd", "ati"):
        m = re.search(r"\bmi\s*(\d{2,3})", low)
        if m:
            return (True, "AMD Instinct") if int(m.group(1)) >= 100 else (False, f"{name}: Apsi needs Instinct MI100 or newer")
        m = re.search(r"\brx\s*(\d{4})\s*(xtx|xt|gre)?", low)
        if m:
            num = int(m.group(1))
            if num in (6400, 6500) or (num == 6500 and m.group(2) == "xt"):
                return False, f"{name}: the RX 6500 XT and RX 6400 are not supported"
            if 6000 <= num < 7000:
                return True, "AMD RDNA 2"
            if 7000 <= num < 8000:
                return (True, "AMD RDNA 3") if num >= 7600 else (False, f"{name}: Apsi needs an RX 7600 or newer")
            if 9000 <= num < 10000:
                return True, "AMD RDNA 4"
            return False, f"{name}: RDNA 1 (RX 5000) and older are not supported"
        return False, f"{name}: Apsi supports AMD RDNA 2 (RX 6000), RDNA 3 (RX 7600+), RDNA 4 and Instinct MI100+"
    return False, f"{name or 'this graphics card'}: not a supported GPU (NVIDIA GTX 1660+ or AMD RDNA 2+)"


def _flags_fast():
    """the processor's AVX2 / FMA without numpy (apsi's start-up)"""
    out = set()
    try:
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        f = set(line.split(":", 1)[1].split())
                        out |= {"AVX2"} if "avx2" in f else set()
                        out |= {"FMA3"} if "fma" in f else set()
                        break
        elif platform.system() == "Windows":
            import ctypes
            k = ctypes.windll.kernel32
            if k.IsProcessorFeaturePresent(40):            # PF_AVX2_INSTRUCTIONS_AVAILABLE
                out |= {"AVX2", "FMA3"}                    # (every AVX2 processor Apsi knows has FMA)
    except Exception:                                  # noqa: BLE001
        pass
    return out


def require_supported():
    """None on a supported machine, else the reason (apsi refuses to run there; APSI_ALLOW_UNSUPPORTED=1 lets it)"""
    if os.environ.get("APSI_ALLOW_UNSUPPORTED") == "1":
        return None
    arch = platform.machine().lower()
    if __import__("sys").maxsize <= 2 ** 32 or arch in ("i386", "i686", "x86", "armv7l", "arm"):
        return "Apsi needs a 64-bit processor and a 64-bit system"
    ok, why = cpu_supported(_cpu_name(), arch, _flags_fast())
    return None if ok else why


def _cpu_features():
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as f
    except ImportError:
        try:
            from numpy.core._multiarray_umath import __cpu_features__ as f
        except ImportError:
            f = {}
    return {k for k, v in f.items() if v}


def _cpu_name():
    name = platform.processor() or ""
    if platform.system() == "Windows":
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            return name
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=5).stdout.strip() or name
        except Exception:
            pass
    return name or platform.machine()


def _ram_gb():
    if platform.system() == "Windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return st.ullTotalPhys / 1e9
        except Exception:
            return None
    try:
        if hasattr(os, "sysconf"):
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError):
        pass
    return None


def _find_smi():
    smi = shutil.which("nvidia-smi")
    if smi:
        return smi
    if platform.system() == "Windows":
        for p in (r"C:\Windows\System32\nvidia-smi.exe",
                  r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"):
            if os.path.exists(p):
                return p
    return None


def os_info():
    """(description, meets_target) — Windows 11 (build 22000+); Linux: Ubuntu 26.04 / Debian 13 class (kernel 6.1+,
    glibc 2.41+); macOS 13+"""
    system = platform.system()
    if system == "Windows":
        try:
            build = __import__("sys").getwindowsversion().build
        except Exception:
            build = 0
        name = "Windows 11" if build >= 22000 else ("Windows 10" if build >= 10240 else f"Windows ({platform.release()})")
        return f"{name} (build {build})", build >= 22000
    if system == "Linux":
        rel = platform.release()
        try:
            major, minor = (int(x) for x in rel.split(".")[:2])
        except ValueError:
            major, minor = 0, 0
        distro = ""
        try:
            with open("/etc/os-release", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("PRETTY_NAME="):
                        distro = line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        libc = " ".join(platform.libc_ver())
        desc = f"{distro or 'Linux'} (kernel {rel}{', ' + libc if libc.strip() else ''})"
        try:
            gl = tuple(int(x) for x in platform.libc_ver()[1].split(".")[:2])
        except ValueError:
            gl = (0, 0)
        return desc, (major, minor) >= (6, 1) and (gl == (0, 0) or gl >= (2, 41))
    if system == "Darwin":
        v = platform.mac_ver()[0]
        try:
            ok = int(v.split(".")[0]) >= 13
        except ValueError:
            ok = True
        return f"macOS {v}", ok
    return f"{system} {platform.release()}", False


def _gpus():
    out = []
    smi = _find_smi()
    if not smi:
        return out
    try:
        r = subprocess.run([smi, "--query-gpu=name,compute_cap,driver_version,memory.total",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        for line in r.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                try:
                    cc = float(parts[1])
                except ValueError:
                    cc = 0.0
                out.append({"name": parts[0], "compute_capability": cc, "driver": parts[2],
                            "memory": parts[3], "meets_target": cc >= GPU_MIN_CC})
    except Exception:
        pass
    return out


def _other_gpus():
    """graphics cards other than NVIDIA's (AMD, Intel) by name: the system's list of display adapters"""
    names = []
    try:
        if platform.system() == "Windows":
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True,
                               timeout=8)
            names = [x.strip() for x in r.stdout.splitlines() if x.strip()]
        elif shutil.which("lspci"):
            r = subprocess.run(["lspci", "-mm"], capture_output=True, text=True, timeout=5)
            for line in r.stdout.splitlines():
                parts = re.findall(r'"([^"]*)"', line)
                if len(parts) >= 3 and re.search(r"vga|3d|display", parts[0], re.I):
                    names.append(f"{parts[1]} {parts[2]}")
    except Exception:                                  # noqa: BLE001 - no list: no other cards
        pass
    return [n for n in names if "nvidia" not in n.lower()]


def _cupy_ok():
    try:
        import cupy  # noqa: F401
        return True
    except Exception:
        return False


def info():
    feats = _cpu_features()
    arch = platform.machine().lower()
    is_arm = arch in ("arm64", "aarch64")
    name = _cpu_name()
    cpu_ok, cpu_why = cpu_supported(name, arch, feats)
    gpus = _gpus()
    for g in gpus:
        g["meets_target"], g["why"] = gpu_supported(g["name"], "nvidia", g["compute_capability"])
    for n in _other_gpus():
        ok, why = gpu_supported(n)
        gpus.append({"name": n, "compute_capability": None, "driver": "", "memory": "", "meets_target": ok,
                     "why": why})
    os_desc, os_ok = os_info()
    return {
        "os": os_desc, "os_meets_target": os_ok,
        "python": platform.python_version(),
        "cpu": name, "arch": arch, "threads": os.cpu_count(), "cpu_why": cpu_why,
        "bits": 64 if platform.architecture()[0] == "64bit" and arch in ("x86_64", "amd64", "arm64", "aarch64") else 32,
        "ram_gb": _ram_gb(),
        "simd": sorted(f for f in feats if f.startswith(("AVX", "FMA", "SSE4", "ASIMD", "NEON"))),
        "cpu_meets_target": bool(cpu_ok) and arch in ("x86_64", "amd64", "arm64", "aarch64"),
        "gpus": gpus, "gpu_meets_target": any(g["meets_target"] for g in gpus),
        "cupy": _cupy_ok(),
        "numpy": __import__("numpy").__version__,
    }


def doctor(verbose=True):
    i = info()
    ok = lambda b: "✓" if b else "✗"
    print("Apsi doctor — hardware check")
    print(f"  OS       : {i['os']}")
    print(f"  Python   : {i['python']}   numpy {i['numpy']}")
    print(f"  {ok(i['os_meets_target'])} OS          : Windows 11, or Linux with kernel 6.1+ (Ubuntu 26.04, Debian 13), or macOS 13+")
    print(f"  CPU      : {i['cpu']}  ({i['arch']}, {i['threads']} threads)")
    if i["ram_gb"]:
        print(f"  RAM      : {i['ram_gb']:.1f} GB")
    print(f"  SIMD     : {', '.join(i['simd']) or 'unknown'}")
    print(f"  {ok(i['cpu_meets_target'])} CPU         : {i['cpu_why']}")
    if i["gpus"]:
        for g in i["gpus"]:
            extra = f"  cc {g['compute_capability']}  driver {g['driver']}  {g['memory']}" if g.get("driver") else ""
            print(f"  {ok(g['meets_target'])} GPU         : {g['name']}{extra}  ({g['why']})")
        print(f"  {'✓' if i['cupy'] else '-'} CuPy        : {'found' if i['cupy'] else 'not installed; optional, only for use gpu tensors (apsi pkg install gpu)'}")
    else:
        print("  - GPU         : none found (programs run on the CPU)")
    ready = i["cpu_meets_target"] and i["os_meets_target"]
    try:                                              # the native tier (machine code) and @gpu kernels
        from . import native as _nat
        from .native.gpu import info as _ginfo
        n = _nat.info()
        if n["available"]:
            print(f"  {ok(True)} Native      : LLVM {n['llvm']} for {n['cpu']} ({', '.join(n['simd'][-4:]) or 'scalar'}),"
                  f" {n['threads']} threads for parallel for")
        else:
            print(f"  {ok(False)} Native      : {n.get('reason')} (functions run on the bytecode engine)")
        g = _ginfo()
        if g["available"]:
            for d in g["devices"]:
                print(f"  {ok(True)} @gpu        : GPU {d['index']} {d['name']} (sm {d['compute_capability']}, "
                      f"{d['memory_gb']} GB) - driver PTX JIT, no toolkit needed")
            print(f"  {ok(True)} use hub     : language models run on GPU {g['devices'][0]['index']} by themselves"
                  " (nothing to install)")
        else:
            print(f"  - @gpu        : {g['reason']}; @gpu functions use all CPU cores")
    except Exception as e:                            # never let diagnostics fail
        print(f"  - Native      : could not be checked ({e})")
    print(f"\n  Status: {'ready' if ready else 'below target tier'}")
    return 0 if ready else 1


# ------------------------------------------------------------------ GPU tensors
def gpu_available():
    i = info()
    return i["gpu_meets_target"] and i["cupy"]


def to_gpu(x):
    import cupy
    from . import ops
    from .units import Quantity
    if isinstance(x, Quantity):
        return Quantity(cupy.asarray(ops.raw(x)), x.dim, x.disp)
    return cupy.asarray(ops.raw(x))


def to_cpu(x):
    from .units import Quantity
    v = x.v if isinstance(x, Quantity) else x
    if hasattr(v, "get"):
        v = v.get()
    return Quantity(v, x.dim, x.disp) if isinstance(x, Quantity) else v


def device():
    """"cuda:0" when a GPU meeting Apsi's target tier is usable through CuPy, otherwise "cpu"."""
    return "cuda:0" if gpu_available() else "cpu"


def to_device(x, dev=None):
    dev = dev or device()
    return to_gpu(x) if str(dev).startswith("cuda") else to_cpu(x)


def gpu_info():
    """GPU 0: name, compute capability, memory. Works with CuPy, or with just the NVIDIA driver."""
    from .values import Record
    try:
        import cupy
    except ImportError:
        cupy = None
    if cupy is None:
        from .native import cuda
        devs = cuda.devices()
        if not devs:
            from .errors import RuntimeErr
            raise RuntimeErr(f"no NVIDIA GPU is available ({cuda.unavailable_reason()})")
        d = devs[0]
        return Record(name=d["name"], compute_capability=d["compute_capability"], memory_gb=d["memory_gb"],
                      free_gb=None, multiprocessors=d["multiprocessors"])
    p = cupy.cuda.runtime.getDeviceProperties(0)
    free, total = cupy.cuda.runtime.memGetInfo()
    return Record(name=p["name"].decode() if isinstance(p["name"], bytes) else p["name"],
                  compute_capability=f"{p['major']}.{p['minor']}", memory_gb=total / 1e9,
                  free_gb=free / 1e9, multiprocessors=p["multiProcessorCount"])


def module():
    from .values import Record

    def hardware():
        i = info()
        i = dict(i)
        i["gpus"] = [Record(**g) for g in i["gpus"]]
        return Record(**i)
    return {"hardware": hardware, "gpu_available": gpu_available, "to_gpu": to_gpu,
            "to_cpu": to_cpu, "cpu_threads": lambda: os.cpu_count(), "device": device,
            "to_device": to_device, "gpu_info": gpu_info}
