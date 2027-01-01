"""apsi_plan: the NumPy types the native compiler tests values against (no value is ever one of them here)"""


class generic:
    pass


class integer(generic):
    pass


class floating(generic):
    pass


class bool_(generic):
    pass


class float32(floating):
    pass


class float64(floating):
    pass


class int64(integer):
    pass


class ndarray:
    pass


def dtype(x):
    raise RuntimeError("NumPy dtypes are not used by a build")
