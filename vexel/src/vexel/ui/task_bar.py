"""The strip under the main image: what is being computed right now and how far it is.

Several things can run at once (image processing, a segmentation preview, measurements of a
large image, training); each is a task with a key. The strip shows the newest running task -
its text, a progress bar (a count when the task knows how many parts it has, otherwise moving)
and the seconds since it started - and "+N" for the others. It hides when nothing runs.

Work done on the window's own thread blocks painting; ``begin`` repaints the strip at once so the
text is visible while it runs.
"""

from __future__ import annotations

import time
from typing import Any

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QFrame, QHBoxLayout, QLabel, QProgressBar

from vexel.i18n import tr


class TaskBar(QFrame):
    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setObjectName("taskBar")
        self.setStyleSheet("#taskBar { border-top: 1px solid rgba(100,116,139,0.35); }")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(8)
        self.text = QLabel("")
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(220)
        self.bar.setTextVisible(True)
        self.bar.setMaximumHeight(14)
        self.time = QLabel("")
        self.more = QLabel("")
        lay.addWidget(self.text, 1)
        lay.addWidget(self.more)
        lay.addWidget(self.bar)
        lay.addWidget(self.time)
        self.tasks: dict[str, dict[str, Any]] = {}
        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._show)
        self.hide()

    # -- tasks ---------------------------------------------------------------------------------------

    def begin(self, key: str, text: str, total: int = 0, *, repaint: bool = False) -> None:
        """A task starts (or its text changes): ``total`` parts, 0 when unknown."""
        t = self.tasks.get(key)
        if t is None:
            self.tasks[key] = {"text": text, "done": 0, "total": int(total), "t0": time.monotonic()}
        else:
            self.tasks[key].update(text=text, total=int(total) or t["total"])
        self._show()
        if repaint:  # work on the window's thread: show the text before it blocks
            self.repaint()
            QApplication.processEvents()

    def progress(self, key: str, done: int, total: int | None = None, text: str | None = None) -> None:
        t = self.tasks.get(key)
        if t is None:
            return
        t["done"] = int(done)
        if total is not None:
            t["total"] = int(total)
        if text:
            t["text"] = text
        self._show()

    def end(self, key: str) -> None:
        self.tasks.pop(key, None)
        self._show()

    def running(self) -> list[str]:
        return list(self.tasks)

    def current_text(self) -> str:
        return self.text.text() if self.isVisibleTo(self.parentWidget()) or self.tasks else ""

    def _show(self) -> None:
        if not self.tasks:
            self._tick.stop()
            self.hide()
            return
        key = next(reversed(self.tasks))
        t = self.tasks[key]
        self.text.setText(t["text"])
        if t["total"] > 0:
            self.bar.setRange(0, t["total"])
            self.bar.setValue(min(t["done"], t["total"]))
            self.bar.setFormat(f"{min(t['done'], t['total'])}/{t['total']}")
        else:
            self.bar.setRange(0, 0)  # moving: the task does not know how far it is
        self.time.setText(tr(f"{time.monotonic() - t['t0']:.0f} 秒"))
        n = len(self.tasks) - 1
        self.more.setText(tr(f"另有 {n} 项") if n else "")
        if not self._tick.isActive():
            self._tick.start()
        self.show()


__all__ = ["TaskBar"]
