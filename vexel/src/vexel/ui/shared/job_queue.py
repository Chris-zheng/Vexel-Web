"""Non-blocking background job queue with cooperative cancellation and progress reporting.

Used to run multi-image SEM / Fluorescence batch pipelines off the Qt main thread so the UI
remains responsive (< 100 ms event loop latency) and users can cancel safely between items.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from qtpy.QtCore import QObject, Qt, QThread, Signal
from vexel.ui.shared import threads


class CancellationToken:
    """Thread-safe cooperative cancellation flag."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass
class BatchJobResult:
    results: list[Any] = field(default_factory=list)
    errors: list[tuple[int, str, str]] = field(default_factory=list)  # (index, label, error_msg)
    completed: int = 0
    total: int = 0
    cancelled: bool = False


class _BatchWorker(QObject):
    progress = Signal(int, int, str)  # done, total, current_label
    item_done = Signal(int, object)
    finished = Signal(object)  # BatchJobResult

    def __init__(
        self,
        items: Sequence[Any],
        fn: Callable[[Any, CancellationToken], Any],
        label_fn: Callable[[Any], str],
        token: CancellationToken,
    ) -> None:
        super().__init__()
        self._home = QThread.currentThread()  # the thread it goes back to when done (the GUI thread)
        self._items = list(items)
        self._fn = fn
        self._label_fn = label_fn
        self._token = token

    def run(self) -> None:
        total = len(self._items)
        res = BatchJobResult(total=total)
        for idx, item in enumerate(self._items):
            if self._token.cancelled:
                res.cancelled = True
                break
            label = self._label_fn(item)
            self.progress.emit(idx, total, label)
            try:
                out = self._fn(item, self._token)
                if self._token.cancelled:
                    res.cancelled = True
                    break
                res.results.append(out)
                res.completed += 1
                self.item_done.emit(idx, out)
            except Exception as e:  # noqa: BLE001
                res.errors.append((idx, label, f"{type(e).__name__}: {e}"))
        self.progress.emit(res.completed, total, "")
        self.moveToThread(self._home)  # so the GUI thread can delete it once the thread has ended
        self.finished.emit(res)


class AsyncJobQueue(QObject):
    """Single-flight cancellable Qt background batch runner."""

    started = Signal(int)  # total items
    progress = Signal(int, int, str)  # done, total, label
    item_done = Signal(int, object)
    finished = Signal(object)  # BatchJobResult

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: _BatchWorker | None = None
        self._token: CancellationToken | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def submit_batch(
        self,
        items: Sequence[Any],
        fn: Callable[[Any, CancellationToken], Any],
        *,
        label_fn: Callable[[Any], str] = str,
    ) -> CancellationToken:
        """Start running ``fn(item, token)`` over ``items`` on a dedicated QThread."""
        if self.running:
            raise RuntimeError("A batch job is already running; cancel or wait for it first.")
        token = CancellationToken()
        self._token = token
        thread = QThread()
        worker = _BatchWorker(items, fn, label_fn, token)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.progress.connect(self.progress)
        worker.item_done.connect(self.item_done)
        worker.finished.connect(self._on_finished)
        # direct: quit() is thread-safe, and wait() must not depend on the GUI event loop running
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._release)
        self._thread = thread
        self._worker = worker
        self.started.emit(len(items))
        threads.start(thread, worker)
        return token

    def cancel(self) -> None:
        if self._token is not None:
            self._token.cancel()

    def wait(self, timeout_ms: int = 10_000) -> bool:
        if self._thread is not None and self._thread.isRunning():
            return bool(self._thread.wait(timeout_ms))
        return True

    def stop(self, wait_ms: int = 2000) -> None:
        """Cancel, and let go of the thread if the item it is on takes longer than ``wait_ms``."""
        from vexel.ui.shared.threads import retire

        self.cancel()
        if not retire(self._thread, self._worker, wait_ms=wait_ms):
            self._thread = self._worker = None

    def _on_finished(self, result: BatchJobResult) -> None:
        self.finished.emit(result)

    def _release(self) -> None:
        """After the thread ended: wait until it has really stopped (``finished`` comes while it
        is still winding down, and deleting a running QThread aborts the process), then hand the
        thread and the worker to Qt, which ends Python's ownership, and let the event loop
        delete them. They were deleted straight from ``finished`` before, which crashed the tests
        at random on Linux (abort) and Windows (access violation)."""
        thread, worker = self._thread, self._worker
        self._thread = None
        self._worker = None
        if thread is not None:
            thread.wait()
        for obj in (worker, thread):
            if obj is not None and obj.thread() is self.thread():
                obj.setParent(self)
                obj.deleteLater()
