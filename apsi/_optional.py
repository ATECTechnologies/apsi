"""NumPy is optional: Apsi's own tool chain (apsi run, apsi build --native: ANX) does not use it.

The Python host (apsi run --python, the REPL, `import apsi` from Python) computes with NumPy. Without NumPy installed,
a stand-in module takes its name so that Apsi's modules load; the first real use of NumPy says what to install. The
stand-in is put in place only when `import numpy` fails, and only for this process."""
import sys
import types

NEEDS = ("this part of Apsi runs on the Python host, which needs NumPy: pip install numpy "
         "(apsi run and apsi build --native do not: they use ANX, Apsi's own compiler)")


class NumpyMissing(ImportError):
    pass


class _Missing:
    """numpy.<name>: loads, can be stored and passed around; calling it or reading into it says NumPy is missing"""
    __slots__ = ("_n",)

    def __init__(self, n):
        self._n = n

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        return _Missing(f"{self._n}.{k}")

    def __call__(self, *a, **k):                      # (deferred: a module that keeps np.f(...) still loads)
        return _Missing(f"{self._n}()")

    def _no(self, *a, **k):
        raise NumpyMissing(f"numpy.{self._n.split('(')[0]}: {NEEDS}")

    def _later(self, *a, **k):                        # (arithmetic when a module loads: deferred as well)
        return _Missing(self._n)

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = _later
    __floordiv__ = __mod__ = __pow__ = __rpow__ = __neg__ = __abs__ = __matmul__ = __rmatmul__ = _later
    __and__ = __or__ = __xor__ = __invert__ = __getitem__ = _later
    __lt__ = __le__ = __gt__ = __ge__ = _no            # a value read out of it: NumPy is needed now
    __iter__ = __len__ = __setitem__ = __contains__ = __float__ = __int__ = __index__ = __array__ = _no
    __complex__ = _no

    def __repr__(self):
        return f"<numpy.{self._n}: NumPy is not installed>"

    def __bool__(self):
        return False

    def __mro_entries__(self, bases):                 # (class X(np.something): a plain base)
        return (object,)


# names used as types (isinstance checks, annotations): classes nothing is an instance of
_TYPES = ("ndarray", "generic", "number", "integer", "signedinteger", "unsignedinteger", "floating", "inexact",
          "complexfloating", "bool_", "float64", "float32", "float16", "int64", "int32", "int16", "int8", "uint8",
          "uint16", "uint32", "uint64", "complex64", "complex128", "dtype", "ufunc", "str_", "bytes_", "object_",
          "datetime64", "timedelta64", "void", "flexible", "character", "longdouble", "intc", "uintc", "intp",
          "uintp", "half", "single", "double", "csingle", "cdouble", "matrix", "memmap", "recarray")


def _module(name):
    m = types.ModuleType(name)
    m.__apsi_stand_in__ = True
    m.__version__ = "0"
    base = name.split(".", 1)[1] if "." in name else ""

    def __getattr__(k):
        if k.startswith("__"):
            raise AttributeError(k)
        if k in _TYPES:
            t = type(k, (), {"__init__": lambda self, *a, **kw: None})
            setattr(m, k, t)
            return t
        return _Missing(f"{base + '.' if base else ''}{k}")
    m.__getattr__ = __getattr__
    m.pi, m.e, m.inf, m.nan, m.newaxis = 3.141592653589793, 2.718281828459045, float("inf"), float("nan"), None
    if not base:                                      # settings made when a module loads: nothing to set
        import contextlib
        m.seterr = lambda *a, **k: {}
        m.set_printoptions = lambda *a, **k: None
        m.errstate = lambda *a, **k: contextlib.nullcontext()
    return m


def install():
    """the stand-in, when NumPy is not installed (returns True then)"""
    if "numpy" in sys.modules:
        return getattr(sys.modules["numpy"], "__apsi_stand_in__", False)
    try:                                              # (found, not imported: apsi build / run start faster)
        import importlib.util
        if importlib.util.find_spec("numpy") is not None:
            return False
    except (ImportError, ValueError):
        pass
    root = _module("numpy")
    root.__path__ = []
    sys.modules["numpy"] = root
    for sub in ("random", "linalg", "fft", "lib", "lib.stride_tricks", "ma", "polynomial", "testing", "typing"):
        m = _module("numpy." + sub)
        m.__path__ = []
        sys.modules["numpy." + sub] = m
        parent, _, leaf = ("numpy." + sub).rpartition(".")
        setattr(sys.modules[parent], leaf, m)
    return True


def has_numpy():
    return not getattr(sys.modules.get("numpy"), "__apsi_stand_in__", False)
