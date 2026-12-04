"""StepReplay (apsi/gpu_train.py): a recorded training step replays with the step's own numbers, and anything it
cannot explain turns replay off. Checked on a stand-in card that only notes the launches."""
import ctypes
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from apsi import gpu_train as GT  # noqa: E402


class _Drv:
    def check(self, r, what):
        assert r == 0, what


class _Dev:
    drv = _Drv()

    def ensure(self):
        pass


def _card():
    ops = GT.Gpu.__new__(GT.Gpu)
    ops.launched = []

    def launch(fn, gx, gy, gz, block, a, b, dyn, stream, arr, extra):
        vals = []
        for i in range(len(launch.objs_of[id(arr)])):
            vals.append(launch.objs_of[id(arr)][i].value)
        ops.launched.append((fn, gx, vals))
        return 0
    launch.objs_of = {}
    ops._launch = launch
    ops.fn = {"adam": "ADAM", "gemm": "GEMM"}
    ops._dyn, ops.side, ops.cur, ops.dev = {}, None, None, _Dev()
    ops._flush_every, ops._calls, ops.profile, ops.launches = 0, {}, None, 0
    ops._wgen, ops._w16_gen, ops._rec, ops._lib = 0, -1, None, None
    real_go = GT.Gpu._go

    def go(name, grid, block, *args):              # record as the card does, launch on the stand-in
        if ops._rec is not None:
            ops._rec.append(("k", name, grid, 1, 1, block, args, False))
        ops.launched.append((ops.fn[name], grid, [v for _, v in args]))
    ops._go = go
    del real_go
    return ops, launch


def _step(ops, lr, c1, ptr=1000):
    ops._go("gemm", 4, 256, ("p", ptr), ("u", 64))
    ops._go("adam", 2, 256, ("p", 2000), ("f", lr), ("f", c1), ("u", 7))


def test_replay_puts_in_the_steps_own_numbers():
    ops, launch = _card()
    rp = GT.StepReplay(ops)
    for t, lr in ((1, 0.1), (2, 0.2)):
        rp.start()
        _step(ops, lr, 1 - 0.9 ** t)
        rp.stop({"lr": lr, "c1": 1 - 0.9 ** t})
    assert rp.plan is not None and rp.due()
    for _, ca, _ in rp.plan:                       # the stand-in reads the ctypes values back
        if ca is not None:
            launch.objs_of[id(ca[1])] = ca[0]
    ops.launched.clear()
    rp.run({"lr": 0.3, "c1": 1 - 0.9 ** 3})
    assert ops.launched[0] == ("GEMM", 4, [1000, 64])
    fn, grid, vals = ops.launched[1]
    assert fn == "ADAM" and abs(vals[1] - 0.3) < 1e-7 and abs(vals[2] - (1 - 0.9 ** 3)) < 1e-7 and vals[3] == 7


def test_an_unexplained_difference_turns_replay_off():
    ops, _ = _card()
    rp = GT.StepReplay(ops)
    for t, ptr in ((1, 1000), (2, 3000)):          # another buffer in the second step
        rp.start()
        _step(ops, 0.1, 0.5, ptr)
        rp.stop({"lr": 0.1, "c1": 0.5})
    assert rp.plan is None and not rp.due()
    rp2 = GT.StepReplay(ops)
    for lr in (0.1, 0.2):                          # a number that changes but is not a known one
        rp2.start()
        _step(ops, lr, 0.5)
        rp2.stop({"c1": 0.5})
    assert rp2.plan is None


def test_a_copy_to_the_processor_inside_a_step_means_no_replay():
    ops, _ = _card()
    rp = GT.StepReplay(ops)
    rp.start()
    _step(ops, 0.1, 0.5)
    ops._rec.append(("bad", "get"))
    rp.stop({"lr": 0.1, "c1": 0.5})
    assert rp.off
