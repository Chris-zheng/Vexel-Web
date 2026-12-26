"""Closing a window, or opening another image, while background work is still running must not
end the program: Qt aborts the process when a running QThread is destroyed. Each case runs in its
own process, since the failure is a crash."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

START = """
import gc, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from qtpy.QtWidgets import QApplication
app = QApplication.instance() or QApplication([])
"""

OPEN_ANOTHER = """
import vexel.packs.sem.calibrate as C
from vexel.ui.sem_window import SemWindow
C.for_file = lambda path, **k: time.sleep(7) or (_ for _ in ()).throw(RuntimeError("late"))
from PIL import Image
out = Path(sys.argv[1])
for n in "ab":
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (120, 160), np.uint8)).save(out / f"{n}.png")
w = SemWindow(); w.show()
w.open_path(out / "a.png"); app.processEvents()
t0 = time.monotonic()
w.open_path(out / "b.png")
assert time.monotonic() - t0 < 4, "opening another image waits for the first one's text recognition"
gc.collect(); app.processEvents()
w.close(); del w; gc.collect(); app.processEvents()
print("alive")
"""

CLOSE_WINDOW = """
from qtpy.QtCore import QCoreApplication, QEvent, QObject, QThread, Signal
from {module} import {cls} as W
class Job(QObject):
    done = Signal(object)
    def run(self):
        time.sleep(11)
        self.done.emit(1)
w = W(); w.show(); app.processEvents()
got = []
def busy():
    t, j = QThread({parent}), Job()
    j.moveToThread(t); t.started.connect(j.run); j.done.connect(got.append); t.start()
    return t, j
{hold}
time.sleep(0.2)
w.close(); w.deleteLater(); QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
del w; gc.collect(); app.processEvents()
print("alive")
"""

LATE_PREVIEW = """
from qtpy.QtCore import QCoreApplication, QEvent
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo.io import from_array
from vexel.synthetic.fluo import NAMES, cells_image
from vexel.ui.fluo_window import FluoWindow
gc.disable()
real = an.make_prep
an.make_prep = lambda *a, **k: time.sleep(3) or real(*a, **k)
w = FluoWindow(); w.show()
w.set_image(from_array(cells_image(256, 14, seed=2)[0], list(NAMES), pixel_size=0.325))
w.open_step("prep"); w.prep_strip.buttons["fluo_background"].click()
assert w._preview_timer.isActive() and w._preview["thread"] is None
w.close()
assert not w._preview_timer.isActive()  # nothing starts after the window closed
w._start_preview()  # and if something does, its thread outlives the window
assert w._preview["thread"].isRunning()
w.deleteLater(); QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
del w; gc.collect(); time.sleep(5); app.processEvents()
print("alive")
"""

CASES = {
    "fluo: preview after closing": LATE_PREVIEW,
    "sem: open another image": OPEN_ANOTHER,
    "sem: preview": ("vexel.ui.sem_window", "SemWindow", "", "w._preview_thread, w._preview_job = busy()"),
    "sem: candidates": ("vexel.ui.sem_window", "SemWindow", "", "w._cons_jobs = [busy()]"),
    "sem: batch": ("vexel.ui.sem_window", "SemWindow", "",
                   "from vexel.ui.shared.job_queue import AsyncJobQueue as Q; w._batch_queue = Q(); w._batch_queue.submit_batch([1], lambda i, t: time.sleep(11))"),
    "sem: training": ("vexel.ui.sem_window", "SemWindow", "", "w._train_thread, w._train_job = busy()"),
    "fluo: analysis": ("vexel.ui.fluo_window", "FluoWindow", "w", "w._thread, w._job = busy()"),
    "fluo: comparison": ("vexel.ui.fluo_window", "FluoWindow", "", "w._cmp_jobs = [busy()]"),
    "droplet: recognition": ("vexel.ui.droplet.window", "DropletWindow", "", "w._probe_thread, w._probe_worker = busy()"),
}  # fmt: skip


@pytest.mark.parametrize("case", list(CASES))
def test_background_work_outlives_the_window(case, tmp_path):
    c = CASES[case]
    code = START + (c if isinstance(c, str) else CLOSE_WINDOW.format(module=c[0], cls=c[1], parent=c[2], hold=c[3]))
    env = os.environ | {"QT_QPA_PLATFORM": "offscreen", "VEXEL_HOME": str(tmp_path / "home")}
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(tmp_path)], capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0 and "alive" in r.stdout, (r.returncode, r.stdout[-300:], r.stderr[-1500:])


def test_retired_threads_are_kept_silent_and_let_go():
    import time

    from qtpy.QtCore import QObject, QThread, Signal
    from qtpy.QtWidgets import QApplication

    from vexel.ui.shared import threads as T

    app = QApplication.instance() or QApplication([])

    class Job(QObject):
        done = Signal(int)

        def run(self) -> None:
            time.sleep(0.5)
            self.done.emit(1)

    class Window:
        pass

    got: list[int] = []
    w, t, j = Window(), QThread(), Job()
    j.moveToThread(t)
    t.started.connect(j.run)
    j.done.connect(got.append)
    w.thread, w.job, w.pairs, w.other = t, j, [(t, j), "kept"], 5
    t.start()
    assert T.retire_all(w, 0) is False
    assert w.thread is None and w.job is None and w.pairs == ["kept"] and w.other == 5
    assert any(k is t for k, _ in T._kept)
    assert t.wait(5000)
    app.processEvents()
    assert got == []  # nobody wants the result any more
    assert T.retire(None) and not any(k is t for k, _ in T._kept)  # let go once it has ended


def test_every_background_thread_is_started_through_the_keeper():
    """``threads.start`` keeps a thread until it has ended; ``thread.start()`` does not."""
    import re
    from pathlib import Path

    import vexel.ui

    bad = []
    for f in Path(vexel.ui.__file__).parent.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        if f.name == "threads.py" or "QThread" not in text:
            continue
        names = set(re.findall(r"([\w.]+)\s*=\s*(?:QThread|_Preview)\(", text))
        bad += [f"{f.name}: {n}.start()" for n in names if re.search(rf"^\s*{re.escape(n)}\.start\(\)", text, re.M)]
        bad += [f"{f.name}: a QThread with a parent" for _ in re.findall(r"= QThread\([^)]", text)]
    assert bad == []
