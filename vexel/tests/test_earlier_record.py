"""Opening an image processed before asks whether to load its earlier results (12-21), and the
histogram's Min/Max boxes show their whole value in the narrow layer panel."""

from __future__ import annotations

import time

import numpy as np
import pytest

from vexel.packs.sem import measure_io
from vexel.synthetic.sem import write_sem


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    from vexel.ui.theme import apply

    QCoreApplication.setOrganizationName("VexelTests")  # keep test settings apart from the user's
    application = QApplication.instance() or QApplication([])
    apply(application, dark=False)  # the real theme: its spin-box padding is what hid the numbers
    return application


def _processed(tmp_path):
    """An image with a record holding one manual measurement."""
    from vexel.packs.sem.calibrate import calibrate

    path = tmp_path / "t.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    cal = calibrate(path, use_ocr=False)
    ms = measure_io.new_set(path, cal)
    ms.add("line", [(100, 100), (300, 180)], name="gate")
    measure_io.autosave(ms)
    return path, cal, ms


def test_set_aside_keeps_the_earlier_record(tmp_path):
    _, cal, ms = _processed(tmp_path)
    assert measure_io.has_work(ms) and not measure_io.has_work(None)
    moved = measure_io.set_aside_record(cal.sha256)
    assert moved is not None and moved.parent.name == "earlier" and moved.is_file()
    assert measure_io.load_record(cal.sha256) is None  # the image's next autosave cannot overwrite it
    assert measure_io.set_aside_record(cal.sha256) is None


def _open_and_wait(app, w, path):
    w.open_path(path)  # on a worker thread, as in the window
    end = time.monotonic() + 30
    while (w.cal is None or w.ms is None) and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    assert w.ms is not None
    app.processEvents()  # the 推荐 recognition starts after the first paint; let it finish before closing
    while any(t.isRunning() for t, _job in w._rec_jobs) and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


@pytest.mark.parametrize("load", [True, False])
def test_opening_a_processed_image_asks_to_load_or_start_from_scratch(app, tmp_path, monkeypatch, load):
    from vexel.ui.sem_window import SemWindow

    path, cal, ms = _processed(tmp_path)
    w = SemWindow()
    asked = []
    monkeypatch.setattr(w, "_ask_load_earlier", lambda text: asked.append(text) or load)
    _open_and_wait(app, w, path)
    assert len(asked) == 1 and "1 个手动测量" in asked[0]
    if load:
        assert w.ms.digest() == ms.digest()
        assert measure_io.load_record(cal.sha256) is not None
    else:
        assert not w.ms.items and not w.ms.analyses  # from scratch
        assert measure_io.load_record(cal.sha256) is None
        assert list((measure_io.records_dir() / "earlier").glob(f"{cal.sha256}-*.json"))
    w.close()


def test_an_image_without_earlier_work_is_not_asked_about(app, tmp_path, monkeypatch):
    from vexel.ui.sem_window import SemWindow

    path = tmp_path / "new.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    w = SemWindow()
    monkeypatch.setattr(w, "_ask_load_earlier", lambda text: pytest.fail("asked about an image never processed"))
    _open_and_wait(app, w, path)
    w.close()


@pytest.mark.parametrize("load", [True, False])
def test_fluo_offers_an_exported_result_of_the_same_image(app, tmp_path, monkeypatch, load):
    """荧光细胞 (UI2): an exported result beside the image (x.cells.summary.json, same file
    contents) is offered when the image is opened again; 加载上次结果 runs its record again."""
    import tifffile

    from vexel.synthetic.fluo import cells_image
    from vexel.ui.fluo_window import FluoWindow

    img, _ = cells_image(128, 6, seed=2)
    path = tmp_path / "c.tif"
    tifffile.imwrite(path, img, imagej=True, metadata={"axes": "CYX"})
    w = FluoWindow()
    monkeypatch.setattr(w, "_ask_load_earlier", lambda text: pytest.fail("nothing exported yet"))
    assert w.open_path(path) and w.choose_workflow("cells") and w.run(wait=True)
    n = w.result.summary["cells"]
    w.export_csv(path.with_suffix(".cells.csv"))
    w.close()
    w2 = FluoWindow()
    asked: list[str] = []
    monkeypatch.setattr(w2, "_ask_load_earlier", lambda text: asked.append(text) or load)
    assert w2.open_path(path)
    assert asked and f"{n} 个细胞" in asked[0]
    if load:
        assert w2.result is not None and w2.result.summary["cells"] == n and w2.workflow == "cells" and w2.steps.current() == "results"
    else:
        assert w2.result is None
    assert path.with_suffix(".cells.summary.json").exists()  # the export stays where it is
    w2.close()
    other = tmp_path / "d.tif"  # different contents under the record's name: not offered
    tifffile.imwrite(other, img[:, ::-1].copy(), imagej=True, metadata={"axes": "CYX"})
    path.with_suffix(".cells.summary.json").rename(other.with_suffix(".cells.summary.json"))
    w3 = FluoWindow()
    monkeypatch.setattr(w3, "_ask_load_earlier", lambda text: pytest.fail("another image's record"))
    assert w3.open_path(other)
    w3.close()


def test_histogram_values_fit_the_layer_panel(app):
    from qtpy.QtWidgets import QVBoxLayout, QWidget

    from vexel.ui.shared.histogram_lut import HistogramLutWidget, display_decimals

    assert [display_decimals(s) for s in (1000, 1, 0.01)] == [0, 3, 5] and display_decimals(0.5, integer=True) == 0
    box = QWidget()
    box.setFixedWidth(214)  # the 图层 dock is 230 px with 8 px margins
    QVBoxLayout(box).addWidget(h := HistogramLutWidget(box))
    rng = np.random.default_rng(0)
    h.set_image(rng.integers(0, 65536, (64, 64)).astype(np.uint16))
    box.show()
    app.processEvents()
    assert h.min_spin.decimals() == 0 and "." not in h.max_spin.text()
    for sp in (h.min_spin, h.max_spin):  # the whole number is in view, not behind −/+ buttons
        assert sp.lineEdit().width() >= sp.fontMetrics().horizontalAdvance("65535")
    h.set_window(0, 70000, 1.0, emit=False)  # a window past the data (the camera's full range) is kept
    assert h.max_spin.value() == 70000
    h.set_image((rng.random((64, 64)) * 0.01).astype(np.float32))
    assert h.max_spin.decimals() == 5 and float(h.max_spin.text()) > 0.005
    box.close()
