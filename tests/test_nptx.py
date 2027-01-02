"""ANX NPTX (apsi/native/nptx.py), Apsi's own back end for NVIDIA cards, checked without a card: the kernels run in
the NPTX interpreter (apsi/native/nptxsim.py) and their results are compared with NumPy and Python's math."""
import math
import os
import random
import struct
import unittest

import numpy as np

from apsi import Interpreter, ir
from apsi.native import gpu as G, nptx as P
from apsi.native.nptxsim import Sim, GLOBAL_BASE  # noqa: F401

GPU_SRC = """
@gpu
fn saxpy(a: Float, x, y):
    parallel for i in 0..len(x):
        y[i] = a * x[i] + y[i]

@gpu
fn sumsq(x) -> Float:
    var s = 0.0
    parallel for i in 0..len(x):
        s += x[i] * x[i]
    return s

@gpu
fn rows(m, out):
    parallel for i in 0..m.shape[0]:
        var acc = 0.0
        for j in 0..m.shape[1]:
            acc += m[i, j]
        out[i] = acc

@gpu
fn uses_exp(x):
    parallel for i in 0..len(x):
        x[i] = exp(x[i]) + sin(x[i])
"""


def run_gpu(fn, args):
    """the @gpu function's kernel in the interpreter, launched as gpu.py launches it; (arrays after, reduction)"""
    nptx = fn.nptx(*args)
    sim = Sim(nptx)
    slots, arrays = [], []
    n = None
    for a in args:
        if isinstance(a, np.ndarray):
            d = np.ascontiguousarray(a, dtype=np.float64)
            p = sim.alloc(d.nbytes)
            sim.write(p, d.tobytes())
            arrays.append((p, d))
            slots += [p, 0] + list(d.shape) + [s // 8 for s in d.strides]
            n = d.shape[0] if n is None else n
        else:
            slots.append(struct.unpack("<q", struct.pack("<d", float(a)))[0])
    arg = sim.alloc(8 * len(slots))
    sim.write(arg, struct.pack(f"<{len(slots)}q", *slots))
    sim.write(sim.sym["apsi_krange"], struct.pack("<2q", 0, n))
    block = G.BLOCK
    sim.launch("apsi_kernel", ((n + block - 1) // block,), (block,), [arg])
    out = [np.frombuffer(sim.read(p, d.nbytes), dtype=np.float64).reshape(d.shape) for p, d in arrays]
    red = struct.unpack("<d", sim.read(sim.sym["apsi_red"], 8))[0] if "apsi_red" in sim.sym else None
    return out, red


class GpuFunctions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ["APSI_NATIVE_QUIET"] = "1"
        cls.env = Interpreter().run(GPU_SRC, "<nptx-test>")

    def test_saxpy(self):
        x, y = np.linspace(0, 1, 300), np.ones(300)
        (xo, yo), _ = run_gpu(self.env.lookup("saxpy"), (2.5, x, y))
        np.testing.assert_array_equal(yo, 2.5 * x + 1.0)

    def test_reduction(self):
        x = np.linspace(-1, 1, 257)
        _, red = run_gpu(self.env.lookup("sumsq"), (x,))
        self.assertAlmostEqual(red, float(np.sum(x * x)), places=10)

    def test_rows(self):
        m = np.arange(60.0).reshape(12, 5)
        (_, out), _ = run_gpu(self.env.lookup("rows"), (m, np.zeros(12)))
        np.testing.assert_array_equal(out, m.sum(axis=1))

    def test_math_inside(self):
        x = np.linspace(-3, 3, 40)
        (xo,), _ = run_gpu(self.env.lookup("uses_exp"), (x.copy(),))
        np.testing.assert_allclose(xo, np.exp(x) + np.sin(x), rtol=1e-15, atol=1e-15)


class GpuMath(unittest.TestCase):
    def test_within_two_ulp(self):
        """gpu_math.c through ANX C and ANX NPTX: every function within 2 ulp of Python's math"""
        m = ir.Module(name="mt")
        d, i32 = ir.DoubleType(), ir.IntType(32)
        tid = ir.Function(m, ir.FunctionType(i32, []), name="llvm.nvvm.read.ptx.sreg.tid.x")
        names = ["exp", "log", "sin", "cos", "tan", "atan", "asin", "acos", "sinh", "cosh", "tanh", "expm1", "log1p",
                 "log2", "log10", "exp2", "cbrt", "pow"]
        for n in names:
            fn = ir.Function(m, ir.FunctionType(ir.VoidType(), [d.as_pointer(1), d.as_pointer(1)]), name="k_" + n)
            fn.calling_convention = "nptx_kernel"
            b = ir.IRBuilder(fn.append_basic_block("e"))
            i = b.zext(b.call(tid, []), ir.IntType(64))
            x = b.load(b.gep(fn.args[1], [i]))
            nm = f"llvm.{n}.f64"
            two = n == "pow"
            cf = ir.Function(m, ir.FunctionType(d, [d, d] if two else [d]), name=nm)
            r = b.call(cf, [x, b.fmul(x, ir.Constant(d, 0.75))] if two else [x])
            b.store(r, b.gep(fn.args[0], [i]))
            b.ret_void()
        sim = Sim(P.compile_modules([m, G._gpu_math_module()], "sm_75", calls=G._gpu_math_map()))
        rnd = random.Random(1)
        N = 64
        ranges = {"asin": (-1, 1), "acos": (-1, 1), "log": (1e-3, 100), "log1p": (-0.9, 50), "log2": (1e-3, 1e3),
                  "log10": (1e-3, 1e3), "sinh": (-20, 20), "cosh": (-20, 20), "exp": (-50, 50), "expm1": (-5, 5),
                  "exp2": (-50, 50), "pow": (0.01, 5)}
        for n in names:
            xs = [rnd.uniform(*ranges.get(n, (-10, 10))) for _ in range(N)]
            a, o = sim.alloc(8 * N), sim.alloc(8 * N)
            sim.write(a, struct.pack(f"<{N}d", *xs))
            sim.launch("k_" + n, (1,), (N,), [o, a])
            ys = struct.unpack(f"<{N}d", sim.read(o, 8 * N))
            ref = {"exp2": lambda x: 2.0 ** x, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
                   "pow": lambda x: x ** (0.75 * x)}.get(n) or getattr(math, n)
            for x, y in zip(xs, ys):
                r = ref(x)
                self.assertLessEqual(abs(y - r) / math.ulp(r), 2.0, f"{n}({x!r}) = {y!r}, not {r!r}")


class TensorKernels(unittest.TestCase):
    """kernels.c (the tensor kernels of built programs) through ANX C and ANX NPTX"""

    @classmethod
    def setUpClass(cls):
        from apsi.aot import gen_kernels
        cls.sim_text = gen_kernels.nptx_text()

    def kargs(self, n, op, bufs, s=0.0, nd=1):
        b = struct.pack("<6q", n, n, 1, 0, 0, 0) + struct.pack("<4i", op, nd, 0, 0)
        b += struct.pack("<8f", s, 0, 0, 0, 0, 0, 0, 0)
        b += struct.pack("<8q", n, 0, 0, 0, 0, 0, 0, 0) + struct.pack("<8q", 1, 0, 0, 0, 0, 0, 0, 0) * 3
        return b + struct.pack("<4Q", *(bufs + [0] * (4 - len(bufs))))

    def test_fill_and_binary(self):
        sim = Sim(self.sim_text)
        n = 300
        x = np.linspace(-2, 2, n).astype(np.float32)
        y = np.linspace(1, 3, n).astype(np.float32)
        a, b, c = sim.alloc(4 * n), sim.alloc(4 * n), sim.alloc(4 * n)
        sim.write(a, x.tobytes())
        sim.write(b, y.tobytes())
        sim.launch("k_fill", (2,), (256,), [self.kargs(n, 0, [0, 0, c], s=1.5)])
        np.testing.assert_array_equal(np.frombuffer(sim.read(c, 4 * n), np.float32), np.full(n, 1.5, np.float32))
        for op, f in ((0, np.add), (2, np.multiply), (3, np.divide), (7, np.maximum)):
            sim.launch("k_binary", (2,), (256,), [self.kargs(n, op, [a, b, c])])
            got = np.frombuffer(sim.read(c, 4 * n), np.float32)
            np.testing.assert_array_equal(got, f(x, y).astype(np.float32), f"op {op}")


class TrainModules(unittest.TestCase):
    def test_every_module_builds_without_llvm(self):
        from apsi import gpu_train_kernels as KS
        text = KS._main_module()
        self.assertIn("Generated by ANX NPTX", text)
        self.assertIn(".entry softmax_f", text)


if __name__ == "__main__":
    unittest.main()
