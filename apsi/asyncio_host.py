"""Apsi's own `asyncio` under apsi run (the same names as apsi/aot/lib/asyncio.apsi in native programs).

`import asyncio` and pyimport("asyncio") give this module, not Python's: it has the event loop and the parts that
programs use (run, sleep, gather, create_task, ensure_future, wait_for, current_task, Event, Lock, Queue and the
errors), and nothing that reaches the rest of the computer (no subprocesses, sockets, files or threads), so it
needs no --allow-python. It runs on Python's event loop underneath, so async functions compiled by apsi run, the
interpreter's async functions and the web server's handlers all work with it.
"""
import asyncio as _aio

from .values import Namespace

_NO_LOOP = "no running event loop: start one with asyncio.run(main())"


def _loop_or_error():
    try:
        return _aio.get_running_loop()
    except RuntimeError:
        raise RuntimeError(_NO_LOOP) from None


async def _await(aw):
    return await aw


def _coro(aw):
    """A Python coroutine for any awaitable (the interpreter's async functions give awaitables)."""
    import inspect
    return aw if inspect.iscoroutine(aw) else _await(aw)


def run(main, debug=False):
    """Run the coroutine main() to the end on a new event loop and return its result."""
    try:
        _aio.get_running_loop()
    except RuntimeError:
        return _aio.run(_coro(main), debug=bool(debug))
    raise RuntimeError("asyncio.run() cannot be called from a running event loop")


def sleep(delay, result=None):
    """Wait `delay` seconds (a number, or a time with a unit) without blocking the other tasks."""
    d = getattr(delay, "v", delay)
    return _aio.sleep(max(0.0, float(d)), result)


def create_task(coro, name=None):
    """Start a coroutine as a task on the running loop; await the task for its result."""
    _loop_or_error()
    return _aio.get_running_loop().create_task(_coro(coro), name=None if name is None else str(name))


def ensure_future(aw):
    """A task for a coroutine (a task is returned as it is)."""
    _loop_or_error()
    return _aio.ensure_future(aw)


def gather(*aws, return_exceptions=False):
    """Run the awaitables at the same time; their results in the order given."""
    _loop_or_error()
    return _aio.gather(*aws, return_exceptions=bool(return_exceptions))


async def _wait_for(aw, timeout):
    try:
        return await _aio.wait_for(aw, None if timeout is None else float(getattr(timeout, "v", timeout)))
    except _aio.TimeoutError:
        raise TimeoutError(f"timed out after {timeout} s") from None


def wait_for(aw, timeout):
    """The result of aw, or TimeoutError when it takes longer than `timeout` seconds (aw is cancelled)."""
    return _wait_for(aw, timeout)


def current_task():
    """The task running now (none outside a task)."""
    try:
        return _aio.current_task()
    except RuntimeError:
        return None


class QueueEmpty(Exception):
    pass


class Queue(_aio.Queue):
    """A first-in first-out queue between tasks (maxsize=0: no limit)."""

    def get_nowait(self):
        try:
            return super().get_nowait()
        except _aio.QueueEmpty:
            raise QueueEmpty("the queue is empty") from None


MEMBERS = {
    "run": run, "sleep": sleep, "create_task": create_task, "ensure_future": ensure_future, "gather": gather,
    "wait_for": wait_for, "current_task": current_task, "Event": _aio.Event, "Lock": _aio.Lock, "Queue": Queue,
    "CancelledError": _aio.CancelledError, "TimeoutError": TimeoutError, "QueueEmpty": QueueEmpty,
    "InvalidStateError": _aio.InvalidStateError,
}

_MODULE = []


def module():
    if not _MODULE:
        _MODULE.append(Namespace("asyncio", dict(MEMBERS)))
    return _MODULE[0]
