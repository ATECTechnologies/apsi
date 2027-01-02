"""Hardware detection and the machines Apsi supports (`apsi doctor`, the installer, `use sys`).

Supported (64-bit only; anything older is refused by the installer and by `apsi`):
  CPU  Intel: Core i5-8400 / i5-8500 / i7-8700 or newer (8th gen on), i3 and i9 from the 12th gen, laptop chips of
       the same generations, Core Ultra. AMD: Zen 3 or newer (Ryzen 3 5300G, Ryzen 5 5500, ...) and the Ryzen 5
       3600. Servers: EPYC Rome (7002) or newer, Xeon Scalable 2nd gen (Cascade Lake) or newer, Xeon 6, AWS
       Graviton5; other server and cloud chips: x86-64-v3 (AVX2 + FMA). Apple Silicon. Google TPU / AWS Trainium
       as accelerators.
  GPU  NVIDIA: GTX 1660 or newer (compute capability 7.5+: RTX 20 to RTX 50, data-center cards to B300 and later).
       AMD: RDNA 2 RX 6000 (not RX 6500 XT / RX 6400), RDNA 3 RX 7600 or newer, RDNA 4 RX 9060 / 9070, Instinct
       MI100 or newer. RDNA 1 (RX 5000) and older are not supported.
  A machine with no GPU installs and runs (on the CPU); GPU features need a card of this list.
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
        m = re.search(r"graviton\s*(\d+)", low)
        if m and int(m.group(1)) < 5:
            return False, f"AWS Graviton{m.group(1)}: Apsi needs Graviton5 or newer"
        return True, "ARM 64-bit (Apple Silicon, Graviton5, ARMv8.2+)"
    if arch not in ("x86_64", "amd64", "x64"):
        return False, f"a {arch or 'unknown'} processor: Apsi needs a 64-bit x86-64 or ARM64 processor"
    feats = {f.upper() for f in features}
    if re.search(r"core\s*ultra", low):
        return True, "Intel Core Ultra"
    m = re.search(r"\bi([3579])[- ](\d{4,5})([a-z]*\d*)", low)
    if m:
        tier, num, suf = int(m.group(1)), m.group(2), m.group(3)
        laptop = bool(re.match(r"(u|h|hq|hk|hs|hx|g\d|y|p)", suf))
        if len(num) == 5:                                  # i5-12400, i9-10900K
            gen, model = int(num[:2]), int(num[2:])
        elif num[0] == "1" and num[1] in "01234":          # laptops: i3-1215U, i7-1165G7 (10th to 14th gen)
            gen, model, laptop = int(num[:2]), 999, True
        else:                                              # i5-8400, i7-8700, i5-8250U
            gen, model = int(num[0]), int(num[1:])
        # desktop: i5-8400 and i7-8700 or newer, i3 and i9 from the 12th gen; laptops: the same generations
        need = {3: (12, 0), 5: (8, 400), 7: (8, 700), 9: (12, 0)}[tier]
        if laptop and tier in (5, 7):
            need = (8, 0)                                  # i5-8250U, i7-8550U: four cores, as the desktop parts
        ok = (gen, model) >= need if gen == need[0] else gen > need[0]
        lowest = {3: "i3 12th gen", 5: "i5-8400", 7: "i7-8700", 9: "i9 12th gen"}[tier]
        return (True, f"Intel Core i{tier}") if ok else (False, f"Intel Core i{tier}-{num}{suf.upper()}: Apsi needs {lowest} or newer")
    if "xeon" in low:
        m = re.search(r"xeon\s+(?:platinum|gold|silver|bronze)\s+(\d)(\d)(\d\d)", low)
        if m:                                              # Scalable: the second digit is the generation
            g = int(m.group(2))
            return (True, f"Intel Xeon Scalable gen {g}") if g >= 2 else \
                (False, f"{n}: Apsi needs Xeon Scalable 2nd gen (Cascade Lake) or newer")
        if re.search(r"xeon\s*6\b|xeon\s+6\d{3}[a-z]", low):
            return True, "Intel Xeon 6"
        if re.search(r"xeon\s+(e3|e5|e7|x\d{4}|l\d{4}|w\d{4}|e\d{4})|xeon\s+(phi|d-1)", low) or re.search(r"\bv[1-4]\b", low):
            return False, f"{n}: Apsi needs Xeon Scalable 2nd gen (Cascade Lake), Xeon W-2200 / W-3200 or newer"
        m = re.search(r"xeon\s+w\d?-(\d)(\d)", low)
        if m:
            return (True, "Intel Xeon W") if int(m.group(2)) >= 2 or int(m.group(1)) >= 3 else (False, f"{n}: Apsi needs Xeon W-2200 or newer")
    if re.search(r"\b(pentium|celeron|atom|core 2|core\(tm\)2|athlon|phenom|fx-\d|a\d+-\d{4})", low):
        return False, f"{n}: Apsi needs an Intel Core i5-8400 / i7-8700 (i3 and i9: 12th gen) or AMD Zen 3 / Ryzen 5 3600 or newer"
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
        elif num == 3600:
            ok = suf in ("", "x", "xt")                    # the Ryzen 5 3600 (X, XT): the one Zen 2 part taken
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
        return (True, "AMD Zen 3 or newer" if num != 3600 else "AMD Ryzen 5 3600") if ok else \
            (False, f"AMD Ryzen {num}{suf.upper()}: Apsi needs Zen 3 or newer (or the Ryzen 5 3600)")
    if "epyc" in low:
        m = re.search(r"epyc\s+(\d{4})", low)
        if m:
            num = m.group(1)
            ok = num[0] in "489" or (num[0] == "7" and num[3] >= "2")          # 7xx2 Rome (Zen 2) and newer
            return (True, "AMD EPYC (Rome or newer)") if ok else (False, f"AMD EPYC {num}: Apsi needs EPYC Rome (7002) or newer")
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
    if re.search(r"\btpu\b|trainium|inferentia", low):
        return True, "an accelerator (Google TPU / AWS Trainium)"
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


# The newest release of each system at this Apsi's release, and how far back Apsi goes: Windows 11 and later;
# a Linux distribution's newest release and the two before it; macOS's newest and the one before it.
# (Bring these up to date for each Apsi release.)
LINUX_NEWEST = {"ubuntu": ("26.10", ["26.10", "26.04", "25.10"]),   # (newest, the releases supported)
                "debian": ("13", ["13", "12", "11"]),
                "fedora": ("45", ["45", "44", "43"]),
                "linuxmint": ("23", ["23", "22.3", "22.2"]),
                "pop": ("26.04", ["26.04", "24.04"]),
                "rhel": ("10", ["10", "9"]), "rocky": ("10", ["10", "9"]), "almalinux": ("10", ["10", "9"]),
                "opensuse-leap": ("16.0", ["16.0", "15.6"])}
ROLLING = ("arch", "manjaro", "endeavouros", "opensuse-tumbleweed", "gentoo", "void", "nixos")
MACOS_SUPPORTED = (26, 27)                 # macOS 27 (newest) and macOS 26


def _ver(v):
    try:
        return tuple(int(x) for x in str(v).split("."))
    except ValueError:
        return ()


def linux_supported(distro_id, version_id, kernel=(0, 0), glibc=(0, 0)):
    """(supported, why) for a Linux system by its /etc/os-release ID and VERSION_ID"""
    d = (distro_id or "").lower()
    if d in ROLLING:
        return (True, f"{d} (rolling)") if kernel >= (6, 1) else (False, f"{d} with kernel {kernel}: kernel 6.1+")
    if d in LINUX_NEWEST:
        newest, ok_list = LINUX_NEWEST[d]
        oldest = min(ok_list, key=_ver)
        if _ver(version_id) >= _ver(oldest):
            return True, f"{d} {version_id}"
        return False, f"{d} {version_id}: Apsi supports {d} {oldest} or newer (the newest, {newest}, and the two before it)"
    # other distributions: as new as those (kernel 6.1+ and glibc 2.41+)
    if kernel >= (6, 1) and (glibc == (0, 0) or glibc >= (2, 41)):
        return True, "kernel 6.1+ and glibc 2.41+"
    return False, f"{d or 'this Linux'}: Apsi needs a current release (kernel 6.1+, glibc 2.41+)"


def macos_supported(version):
    v = _ver(version)
    if not v:
        return True, "macOS"
    return (True, f"macOS {v[0]}") if v[0] >= min(MACOS_SUPPORTED) else \
        (False, f"macOS {version}: Apsi supports macOS {MACOS_SUPPORTED[-1]} and {MACOS_SUPPORTED[0]}")


def windows_supported(build):
    return (True, "Windows 11") if build >= 22000 else (False, f"Windows build {build}: Apsi needs Windows 11 or newer")


def os_info():
    """(description, meets_target): Windows 11 and newer; a Linux distribution's newest release and the two before
    it; macOS's newest and the one before it"""
    system = platform.system()
    if system == "Windows":
        try:
            build = __import__("sys").getwindowsversion().build
        except Exception:
            build = 0
        name = "Windows 11" if build >= 22000 else ("Windows 10" if build >= 10240 else f"Windows ({platform.release()})")
        return f"{name} (build {build})", windows_supported(build)[0]
    if system == "Linux":
        rel = platform.release()
        kernel = (_ver(rel.split("-")[0]) + (0, 0))[:2]
        fields = {}
        try:
            with open("/etc/os-release", encoding="utf-8") as fh:
                for line in fh:
                    if "=" in line:
                        k, v = line.rstrip("\n").split("=", 1)
                        fields[k] = v.strip().strip('"')
        except OSError:
            pass
        libc = " ".join(platform.libc_ver())
        glibc = (_ver(platform.libc_ver()[1]) + (0, 0))[:2]
        desc = f"{fields.get('PRETTY_NAME', 'Linux')} (kernel {rel}{', ' + libc if libc.strip() else ''})"
        return desc, linux_supported(fields.get("ID", ""), fields.get("VERSION_ID", ""), kernel, glibc)[0]
    if system == "Darwin":
        v = platform.mac_ver()[0]
        return f"macOS {v}", macos_supported(v)[0]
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
    print(f"  {ok(i['os_meets_target'])} OS          : Windows 11+; Linux: the newest release and the two before it"
          f" (Ubuntu 25.10+, Debian 11+, Fedora 43+, ...); macOS {MACOS_SUPPORTED[-1]} and {MACOS_SUPPORTED[0]}")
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
                      f"{d['memory_gb']} GB) - driver NPTX JIT, no toolkit needed")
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
            "to_device": to_device, "gpu_info": gpu_info, "sleep": _sleep}


def _sleep(seconds):
    import time
    s = float(seconds)
    if s > 0:
        time.sleep(s)

