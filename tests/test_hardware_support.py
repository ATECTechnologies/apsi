"""The machines Apsi supports (apsi/hardware.py): processors and graphics cards by name, 64-bit only, and apsi
refusing to run elsewhere."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from apsi.hardware import cpu_supported, gpu_supported  # noqa: E402

CPUS = [
    ("12th Gen Intel(R) Core(TM) i3-12100F", True), ("12th Gen Intel(R) Core(TM) i3-1215U", True),
    ("13th Gen Intel(R) Core(TM) i3-1315U", True), ("Intel(R) Core(TM) i3-10100 CPU @ 3.60GHz", False),
    ("Intel(R) Core(TM) i3-1115G4", False), ("Intel(R) Core(TM) i5-9400F CPU @ 2.90GHz", True),
    ("Intel(R) Core(TM) i5-9600K", True), ("Intel(R) Core(TM) i5-9300H", True), ("Intel(R) Core(TM) i5-8400", True),
    ("Intel(R) Core(TM) i5-1035G1", True), ("Intel(R) Core(TM) i5-12400F", True), ("Intel(R) Core(TM) i5-7500", False),
    ("Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz", True), ("Intel(R) Core(TM) i7-8700", True),
    ("Intel(R) Core(TM) i7-8650U", True), ("Intel(R) Core(TM) i7-7700HQ", False), ("Intel(R) Core(TM) i7-1165G7", True),
    ("Intel(R) Core(TM) i7-14700K", True), ("Intel(R) Core(TM) i9-9900K", False), ("Intel(R) Core(TM) i9-10900K", False),
    ("Intel(R) Core(TM) i9-10850K", False), ("Intel(R) Core(TM) i9-10980HK", False), ("Intel(R) Core(TM) i9-14900K", True),
    ("Intel(R) Core(TM) Ultra 7 155H", True), ("Intel(R) Core(TM) Ultra 9 285K", True),
    ("Intel(R) Pentium(R) Gold G6400", False), ("Intel(R) Celeron(R) N4020", False), ("Intel(R) Atom(TM) x5-Z8350", False),
    ("AMD Ryzen 3 5300G with Radeon Graphics", True), ("AMD Ryzen 5 5500", True), ("AMD Ryzen 5 5600X", True),
    ("AMD Ryzen 5 5500U with Radeon Graphics", False), ("AMD Ryzen 7 5700U", False), ("AMD Ryzen 3 5300U", False),
    ("AMD Ryzen 7 5800U", True), ("AMD Ryzen 5 5625U", True), ("AMD Ryzen 7 5700", True),
    ("AMD Ryzen 9 5900X 12-Core Processor", True), ("AMD Ryzen 9 5950X", True), ("AMD Ryzen 7 6800H", True),
    ("AMD Ryzen 5 3600 6-Core Processor", True), ("AMD Ryzen 7 2700X", False), ("AMD Ryzen 7 4800H", False),
    ("AMD Ryzen 5 7520U", False), ("AMD Ryzen 3 7320U", False), ("AMD Ryzen 5 7530U", True), ("AMD Ryzen 7 7840HS", True),
    ("AMD Ryzen 5 7600X", True), ("AMD Ryzen 7 8700G", True), ("AMD Ryzen 9 9950X", True),
    ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", True), ("AMD Ryzen Threadripper 3990X", False),
    ("AMD Ryzen Threadripper PRO 5995WX", True), ("AMD Ryzen Threadripper 7980X", True),
    ("AMD EPYC 7763 64-Core Processor", True), ("AMD EPYC 7742 64-Core Processor", True),
    ("AMD EPYC 7601 32-Core Processor", False), ("AMD EPYC 9654 96-Core Processor", True),
    ("AMD Athlon Silver 3050U", False), ("AMD FX-8350", False), ("AMD A10-7850K", False),
    # the 2027 rules: Intel 8th gen i5 / i7, i3 and i9 from the 12th gen, laptops alike, the Ryzen 5 3600, servers
    ("Intel(R) Core(TM) i5-8500", True), ("Intel(R) Core(TM) i5-8600K", True), ("Intel(R) Core(TM) i5-8250U", True),
    ("Intel(R) Core(TM) i5-8350U CPU @ 1.70GHz", True), ("Intel(R) Core(TM) i7-8550U", True),
    ("Intel(R) Core(TM) i7-8750H", True), ("Intel(R) Core(TM) i5-8300H", True), ("Intel(R) Core(TM) i5-7300HQ", False),
    ("Intel(R) Core(TM) i5-8100", False), ("Intel(R) Core(TM) i7-8086K", False), ("Intel(R) Core(TM) i3-8100", False),
    ("Intel(R) Core(TM) i3-9100F", False), ("Intel(R) Core(TM) i3-1005G1", False), ("Intel(R) Core(TM) i3-12100", True),
    ("Intel(R) Core(TM) i3-N305", False), ("Intel(R) Core(TM) i9-11900K", False), ("Intel(R) Core(TM) i9-12900K", True),
    ("12th Gen Intel(R) Core(TM) i9-12900H", True), ("Intel(R) Core(TM) i9-13980HX", True),
    ("Intel(R) Core(TM) i5-10400F", True), ("Intel(R) Core(TM) i7-9750H", True), ("Intel(R) Core(TM) i7-10700K", True),
    ("AMD Ryzen 5 3600X 6-Core Processor", True), ("AMD Ryzen 5 3600XT", True), ("AMD Ryzen 5 3500X", False),
    ("AMD Ryzen 7 3700X 8-Core Processor", False), ("AMD Ryzen 5 3600U", False),
    ("AMD EPYC 7702P 64-Core Processor", True), ("AMD EPYC 7543 32-Core Processor", True),
    ("AMD EPYC 9754 128-Core Processor", True), ("AMD EPYC 9965 192-Core Processor", True),
    ("AMD EPYC 4564P 16-Core Processor", True), ("AMD EPYC 8534P 64-Core Processor", True),
    ("AMD EPYC 7551 32-Core Processor", False),
    ("Intel(R) Xeon(R) Gold 6248R CPU @ 3.00GHz", True), ("Intel(R) Xeon(R) Platinum 8280", True),
    ("Intel(R) Xeon(R) Silver 4210R", True), ("Intel(R) Xeon(R) Platinum 8380 CPU @ 2.30GHz", True),
    ("Intel(R) Xeon(R) Gold 6338", True), ("Intel(R) Xeon(R) Platinum 8480+", True),
    ("Intel(R) Xeon(R) Platinum 8592+", True), ("Intel(R) Xeon(R) 6980P", True), ("Intel(R) Xeon(R) 6780E", True),
    ("Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz", False), ("Intel(R) Xeon(R) Platinum 8180", False),
    ("Intel(R) Xeon(R) Silver 4114", False), ("Intel(R) Xeon(R) CPU E5-2690 v4 @ 2.60GHz", False),
    ("Intel(R) Xeon(R) CPU E3-1230 v6", False), ("Intel(R) Xeon(R) W-2295", True), ("Intel(R) Xeon(R) w9-3495X", True),
    ("Intel(R) Xeon(R) W-2145", False),
]


@pytest.mark.parametrize("name,ok", CPUS)
def test_processor(name, ok):
    got, why = cpu_supported(name, "x86_64", [])
    assert got is ok, why
    assert why


@pytest.mark.parametrize("feats,ok", [(["AVX2", "FMA3"], True), (["AVX2"], False), ([], False), (["AVX", "SSE42"], False)])
def test_servers_by_their_instructions(feats, ok):
    assert cpu_supported("Intel(R) Xeon(R) Processor @ 2.10GHz", "x86_64", feats)[0] is ok
    assert cpu_supported("QEMU Virtual CPU version 2.5+", "x86_64", feats)[0] is ok


@pytest.mark.parametrize("arch", ["i686", "i386", "x86", "armv7l", "riscv64", ""])
def test_32_bit_and_other_processors_are_refused(arch):
    assert cpu_supported("Intel(R) Core(TM) i7-8700K", arch, ["AVX2", "FMA3"])[0] is False


@pytest.mark.parametrize("name,ok", [("AWS Graviton5", True), ("Graviton5 X9gdz", True), ("AWS Graviton4", False),
                                     ("AWS Graviton3", False), ("Graviton2", False)])
def test_graviton(name, ok):
    assert cpu_supported(name, "aarch64")[0] is ok


@pytest.mark.parametrize("name", ["Google TPU v5p", "Google Cloud TPU v6e", "AWS Trainium2", "AWS Inferentia2"])
def test_accelerators(name):
    assert gpu_supported(name)[0]


def test_unsupported_gpu_is_not_used_but_the_machine_is(monkeypatch):
    """no GPU or an old one: apsi installs and runs on the processor; GPU features refuse that card and say why"""
    import apsi.gpu_train as GT
    from apsi.native import cuda

    class D:
        index, name, cc = 0, "NVIDIA GeForce GTX 1060 6GB", (6, 1)

    class Drv:
        devices = [D()]
    monkeypatch.setattr(cuda, "driver", lambda: Drv())
    monkeypatch.delenv("APSI_ALLOW_UNSUPPORTED", raising=False)
    ops, why = GT.device("cuda")
    assert ops is None and "GTX 1660" in why and 'device="cpu"' in why


@pytest.mark.parametrize("name", ["Apple M1", "Apple M4 Max", "Neoverse-V2", ""])
def test_arm64(name):
    assert cpu_supported(name, "arm64")[0] and cpu_supported(name, "aarch64")[0]


GPUS = [
    ("NVIDIA GeForce GTX 1660", True), ("NVIDIA GeForce GTX 1660 SUPER", True), ("NVIDIA GeForce GTX 1660 Ti", True),
    ("NVIDIA GeForce GTX 1650", False), ("NVIDIA GeForce GTX 1650 SUPER", False), ("NVIDIA GeForce GTX 1080 Ti", False),
    ("NVIDIA GeForce GTX 1050", False), ("NVIDIA GeForce GTX 970", False), ("NVIDIA GeForce MX450", False),
    ("NVIDIA GeForce RTX 2060", True), ("NVIDIA GeForce RTX 3060", True), ("NVIDIA GeForce RTX 3060 Laptop GPU", True),
    ("NVIDIA GeForce RTX 4090", True), ("NVIDIA GeForce RTX 5090", True), ("NVIDIA RTX A6000", True),
    ("NVIDIA H100 80GB HBM3", True), ("NVIDIA A100-SXM4-80GB", True), ("NVIDIA B200", True), ("NVIDIA B300", True),
    ("NVIDIA L4", True), ("Tesla T4", True), ("Tesla V100-SXM2-16GB", False), ("Tesla P100-PCIE-16GB", False),
    ("Tesla K80", False), ("Quadro P4000", False), ("NVIDIA TITAN V", False),
    ("AMD Radeon RX 6600", True), ("AMD Radeon RX 6600 XT", True), ("AMD Radeon RX 6700 XT", True),
    ("AMD Radeon RX 6800 XT", True), ("AMD Radeon RX 6950 XT", True), ("AMD Radeon RX 6500 XT", False),
    ("AMD Radeon RX 6400", False), ("AMD Radeon RX 5700 XT", False), ("AMD Radeon RX 5500 XT", False),
    ("AMD Radeon RX 580 2048SP", False), ("AMD Radeon RX Vega 64", False), ("AMD Radeon RX 7600", True),
    ("AMD Radeon RX 7700 XT", True), ("AMD Radeon RX 7900 XTX", True), ("AMD Radeon RX 7900 GRE", True),
    ("AMD Radeon RX 9060 XT", True), ("AMD Radeon RX 9070 XT", True), ("AMD Instinct MI100", True),
    ("AMD Instinct MI210", True), ("AMD Instinct MI300X", True), ("AMD Instinct MI350X", True),
    ("AMD Instinct MI50", False), ("Intel(R) UHD Graphics 770", False), ("Microsoft Basic Display Adapter", False),
]


@pytest.mark.parametrize("name,ok", GPUS)
def test_graphics_card(name, ok):
    got, why = gpu_supported(name)
    assert got is ok, why


@pytest.mark.parametrize("cc,ok", [(7.0, False), (6.1, False), (7.5, True), (8.6, True), (9.0, True), (10.0, True), (12.0, True)])
def test_nvidia_by_compute_capability(cc, ok):
    assert gpu_supported("NVIDIA Future GPU", "nvidia", cc)[0] is ok


def _apsi(*args, **env):
    e = dict(os.environ, PYTHONPATH=ROOT, **env)
    return subprocess.run([sys.executable, "-m", "apsi", *args], capture_output=True, text=True, timeout=120, env=e)


def test_apsi_refuses_an_unsupported_machine(monkeypatch):
    import apsi.hardware as H
    monkeypatch.setattr(H, "_cpu_name", lambda: "Intel(R) Core(TM) i5-7500")
    monkeypatch.setattr(H, "_flags_fast", lambda: {"AVX2", "FMA3"})
    monkeypatch.delenv("APSI_ALLOW_UNSUPPORTED", raising=False)
    assert "i5-8400" in H.require_supported()
    monkeypatch.setenv("APSI_ALLOW_UNSUPPORTED", "1")
    assert H.require_supported() is None


def test_this_machine_runs_and_doctor_reports():
    r = _apsi("doctor", "--json")
    assert r.returncode == 0
    import json
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert {"cpu", "cpu_why", "cpu_meets_target", "bits", "gpus", "os_meets_target"} <= set(d)
    assert d["bits"] == 64


@pytest.mark.parametrize("d,v,ok", [("ubuntu", "26.10", True), ("ubuntu", "26.04", True), ("ubuntu", "25.10", True),
                                    ("ubuntu", "25.04", False), ("ubuntu", "24.04", False), ("debian", "13", True),
                                    ("debian", "12", True), ("debian", "11", True), ("debian", "10", False),
                                    ("fedora", "45", True), ("fedora", "43", True), ("fedora", "42", False),
                                    ("rhel", "9.4", True), ("rhel", "8.10", False), ("arch", "", True)])
def test_linux_releases(d, v, ok):
    from apsi.hardware import linux_supported
    assert linux_supported(d, v, (6, 12), (2, 41))[0] is ok


@pytest.mark.parametrize("v,ok", [("27.2", True), ("26.7", True), ("15.6", False), ("14.0", False), ("28.0", True)])
def test_macos_releases(v, ok):
    from apsi.hardware import macos_supported
    assert macos_supported(v)[0] is ok


@pytest.mark.parametrize("build,ok", [(26100, True), (22000, True), (22631, True), (19045, False), (10240, False)])
def test_windows_releases(build, ok):
    from apsi.hardware import windows_supported
    assert windows_supported(build)[0] is ok
