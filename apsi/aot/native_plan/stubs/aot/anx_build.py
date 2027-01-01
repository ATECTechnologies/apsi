"""apsi_plan: anx_build._avx (AVX for this machine's processor, as the C compiler's -march=native)"""
import os


def _avx():
    if os.environ.get("APSI_PORTABLE") or os.environ.get("APSI_X64_AVX") == "0":
        return False
    t = os.environ.get("APSI_ANX_TARGET") or os.environ.get("APSI_TARGET", "")
    if t and not t.startswith("linux"):
        return os.environ.get("APSI_X64_AVX") == "1"
    from ..native import x64
    return x64.has_avx()
