"""Letting go of background threads.

Qt aborts the whole program when a ``QThread`` is destroyed while it runs, and a calculation (text
recognition, a model, a deconvolution) cannot be stopped from outside. So a thread nobody waits
for any longer - its window was closed, another image was opened - is kept here until it ends, with
its job's signals blocked: its result is not wanted.

At exit the threads still running get ``EXIT_WAIT_MS``; after that the process ends without the
clean-up that would abort it.
"""

from __future__ import annotations

import atexit
import os
import sys
from typing import Any

from qtpy.QtCore import QElapsedTimer, QObject, QThread

EXIT_WAIT_MS = 30_000
_kept: list[tuple[QThread, tuple[Any, ...]]] = []  # still running, and the jobs on them


def retire(thread: QThread | None, *jobs: Any, wait_ms: int = 0) -> bool:
    """Ask ``thread`` to end, wait at most ``wait_ms``, and keep it alive if it still runs.
    Returns whether it has ended. Call it from the thread that made it (the window's)."""
    _kept[:] = [(t, j) for t, j in _kept if not t.isFinished()]
    if thread is None:
        return True
    thread.quit()
    if not thread.isRunning() or thread.wait(wait_ms):
        return True
    for job in jobs:
        if isinstance(job, QObject):
            job.blockSignals(True)
    thread.setParent(None)  # a parent would destroy it with the window
    _kept.append((thread, jobs))
    return False


def _held(value: Any, depth: int = 2) -> list[QObject]:
    """The Qt objects in an attribute: itself, or inside lists, tuples and dicts."""
    if isinstance(value, QObject):
        return [value]
    if depth and isinstance(value, (list, tuple, dict)):
        return [o for v in (value.values() if isinstance(value, dict) else value) for o in _held(v, depth - 1)]
    return []


def retire_all(window: Any, wait_ms: int = 5000) -> bool:
    """``retire`` for every thread a closing window holds in its attributes, with the jobs that live
    on them; ``wait_ms`` for all of them together. A thread or job kept running is taken out of the
    window's attributes. Returns whether all have ended."""
    import shiboken6

    held = {k: [o for o in _held(v) if shiboken6.isValid(o)] for k, v in vars(window).items()}
    threads = list({id(o): o for objs in held.values() for o in objs if isinstance(o, QThread)}.values())
    clock = QElapsedTimer()
    clock.start()
    for t in threads:
        t.quit()
    gone: set[int] = set()
    for t in threads:
        jobs = [o for objs in held.values() for o in objs if o is not t and o.thread() is t]
        if not retire(t, *jobs, wait_ms=max(0, wait_ms - clock.elapsed())):
            gone |= {id(t), *map(id, jobs)}
    for k, objs in held.items():
        if not any(id(o) in gone for o in objs):
            continue
        v = getattr(window, k)
        if isinstance(v, list):
            setattr(window, k, [x for x in v if not any(id(o) in gone for o in _held(x))])
        elif isinstance(v, dict):
            v.update({n: None for n, x in v.items() if any(id(o) in gone for o in _held(x))})
        else:
            setattr(window, k, None)
    return not gone


@atexit.register
def _finish() -> None:
    """Before Qt's own clean-up at exit, which destroys what is left (registered after it, so run
    before it)."""
    clock = QElapsedTimer()
    clock.start()
    for t, _jobs in _kept:
        if not t.wait(max(0, EXIT_WAIT_MS - clock.elapsed())):
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)  # still calculating: end here rather than abort with a crash report


__all__ = ["EXIT_WAIT_MS", "retire", "retire_all"]
