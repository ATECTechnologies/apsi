"""apsi_plan: no @gpu kernels yet (their PTX comes from apsi/native/gpu.py and ptx.py, not in apsi_plan): a @gpu
function is ordinary compiled code in apsi_native's builds"""


def gpu_options(fd):
    return None


def build_parts(fd, table):
    return []
