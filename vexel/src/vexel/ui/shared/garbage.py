"""Python's garbage collector on the interface thread only.

Python runs its cycle collector on whichever thread happens to allocate, and a closed window
leaves cycles that hold Qt objects (buttons, pictures, timers). Collected on the thread of a
background calculation they are destroyed there, which Qt does not allow: the program crashes at
random (seen on Linux CI: a segmentation fault while collecting inside a SEM measurement).

``collect_on_this_thread()`` turns automatic collection off and lets a timer of the calling
(interface) thread do it, by the same thresholds. Objects outside cycles are freed at once as
before.
"""

from __future__ import annotations

import gc

from qtpy.QtCore import QCoreApplication, QObject, QTimer

from vexel.ui.shared import threads

INTERVAL_MS = 1000


class _Collector(QObject):
    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self.timer = QTimer(self)
        self.timer.setInterval(INTERVAL_MS)
        self.timer.timeout.connect(self.check)
        self.timer.start()

    def check(self) -> int:
        """Collect the oldest generation that is due (as the automatic collector would); returns
        its number, -1 when none is."""
        threads.prune()
        due = [n > limit > 0 for n, limit in zip(gc.get_count(), gc.get_threshold())]
        if not due[0]:
            return -1
        generation = 2 if due[1] and due[2] else 1 if due[1] else 0
        gc.collect(generation)
        return generation


def collect_on_this_thread() -> None:
    """Call once on the interface thread, after the application object was made."""
    app = QCoreApplication.instance()
    if app is None or app.findChild(_Collector) is not None:
        return
    gc.disable()
    _Collector(app)


__all__ = ["collect_on_this_thread"]
