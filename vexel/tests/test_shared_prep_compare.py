"""SEM and fluorescence share their preprocessing buttons, the short settings form under them and
the 卷帘 (before / after curtain): one implementation in ``vexel.ui.shared`` (2026-12-25)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("qtpy")

import tifffile  # noqa: E402
from qtpy.QtCore import QPointF, Qt  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def sem(app, tmp_path, monkeypatch):
    from test_phase3_ui import _dispose, _open_sample

    w = _open_sample(tmp_path, monkeypatch, app)
    yield w
    _dispose(w)


@pytest.fixture
def fluo(app, tmp_path, monkeypatch):
    from vexel.synthetic.fluo import NAMES, cells_image
    from vexel.ui.fluo_window import FluoWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    img, _ = cells_image(160, 8, seed=2)
    path = tmp_path / "cells.ome.tif"
    tifffile.imwrite(path, img, ome=True, metadata={"axes": "CYX", "Channel": {"Name": NAMES}, "PhysicalSizeX": 0.325, "PhysicalSizeXUnit": "µm"})
    w = FluoWindow()
    w.show()
    assert w.open_path(path, offer=False)
    yield w
    w.close()


def test_both_windows_use_the_same_widgets(sem, fluo):
    from vexel.ui.shared.compare import CompareCurtain
    from vexel.ui.shared.prep_panel import PrepPanel

    for w in (sem, fluo):
        assert isinstance(w.view.curtain, CompareCurtain)
        assert w.split_act.iconText() == "卷帘" and w.split_act.isCheckable()
        assert w.split_act.toolTip() == sem.split_act.toolTip()
    assert isinstance(sem.quick_prep, PrepPanel) and isinstance(fluo.prep_strip, PrepPanel)
    assert {"background", "denoise", "deconvolve"} <= set(sem.quick_prep.buttons)
    assert set(fluo.prep_strip.buttons) == {"fluo_flat", "fluo_background", "fluo_denoise", "fluo_deconvolve", "fluo_register"}
    labels = {b.text() for b in sem.quick_prep.buttons.values()} & {b.text() for b in fluo.prep_strip.buttons.values()}
    assert {"均一化/去背景", "反卷积"} <= labels  # the same names for the same steps


def test_sem_button_shows_the_short_form_and_edits_the_step(sem, app):
    """SEM: a click on 反卷积 adds the step and shows its few settings (method, σ, iterations; the
    rest in 专家模式); an edit there changes the step in the chain."""
    from vexel.ui.workflow import TAB_PROCESSING

    w = sem
    w.advanced_act.setChecked(False)
    w._open_prep_subtab(TAB_PROCESSING)
    strip = w.quick_prep
    strip.buttons["deconvolve"].click()
    w.wait_processing()
    assert "deconvolve" in [s.op for s in w.ms.processing.active()]
    assert strip.is_shown("deconvolve") and list(strip.form.widgets) == ["method", "sigma", "iterations"]
    before = strip.form.widgets["iterations"][1].value()  # fitted to the image when the step was added
    strip.form.widgets["iterations"][1].setValue(before + 3)
    w._quick_timer.timeout.emit()  # the pause after an edit
    w.wait_processing()
    st = next(s for s in w.ms.processing.steps if s.op == "deconvolve")
    assert st.params["iterations"] == before + 3
    w.undo()
    w.wait_processing()
    app.processEvents()
    assert strip.form.widgets["iterations"][1].value() == before  # the form follows the chain
    w.advanced_act.setChecked(True)  # 专家模式: the full list and form instead of the short one
    assert not strip.detail.isVisible()
    w.advanced_act.setChecked(False)
    assert strip.detail.isVisible()
    strip.buttons["deconvolve"].click()  # the one shown: off
    assert "deconvolve" not in [s.op for s in w.ms.processing.active()] and strip.current is None


def test_curtain_drag_is_the_same_in_both_views(sem, fluo, app):
    """The yellow line is dragged on either view and reports where it is."""
    from qtpy.QtCore import QEvent
    from qtpy.QtGui import QMouseEvent

    w = fluo
    w.open_step("prep")
    w.prep_strip.buttons["fluo_denoise"].click()
    assert w.wait_prep_preview()
    sem.toggle_compare_split(True)
    w.toggle_compare_split(True)
    for view in (sem.view, w.view):
        assert view.curtain.active() and view.split == 0.5
        moved: list[float] = []
        view.split_moved.connect(moved.append)
        width = view.curtain.before.width()

        def at(x: float) -> QPointF:
            return QPointF(view.mapFromScene(QPointF(x, 10)))

        def send(kind: QEvent.Type, x: float, buttons: Qt.MouseButton) -> None:
            p = at(x)
            ev = QMouseEvent(kind, p, view.viewport().mapToGlobal(p), Qt.MouseButton.LeftButton, buttons, Qt.KeyboardModifier.NoModifier)
            {QEvent.Type.MouseButtonPress: view.mousePressEvent, QEvent.Type.MouseMove: view.mouseMoveEvent,
             QEvent.Type.MouseButtonRelease: view.mouseReleaseEvent}[kind](ev)  # fmt: skip

        send(QEvent.Type.MouseButtonPress, width * 0.5, Qt.MouseButton.LeftButton)
        send(QEvent.Type.MouseMove, width * 0.25, Qt.MouseButton.LeftButton)
        send(QEvent.Type.MouseButtonRelease, width * 0.25, Qt.MouseButton.NoButton)
        assert moved and abs(moved[-1] - 0.25) < 0.05 and abs(view.split - 0.25) < 0.05, type(view).__name__
    w.toggle_compare_split(False)
    assert w.view.split is None and not w.split_act.isChecked()
    assert np.isfinite(w._preview["channels"]).all()


def test_buttons_take_fewer_columns_when_the_names_do_not_fit(app):
    from vexel.ui.shared.prep_panel import PrepPanel

    ops = [("a", "Smooth & denoise", ""), ("b", "Flatten / background", ""), ("c", "Deconvolution", ""), ("d", "x", "")]
    panel = PrepPanel(ops)
    assert panel.buttons["a"].text() == "Smooth && denoise"  # shown as '&', not an underline
    need = max(b.fontMetrics().horizontalAdvance(b.text()) for b in panel.buttons.values()) + 28
    panel.resize(3 * need + 20, 300)
    panel.show()
    app.processEvents()
    assert panel._cols == 3
    panel.resize(2 * need + 10, 300)
    app.processEvents()
    assert panel._cols == 2 and panel.minimumSizeHint().width() <= 2 * need + 10  # the names never widen the panel
    pos = panel.grid.getItemPosition(panel.grid.indexOf(panel.buttons["c"]))
    assert pos[:2] == (1, 0)
    panel.close()


def test_auto_background_radius_is_measured_on_a_reduced_copy_once_per_file(app, tmp_path):
    """② 背景 自动 before a workflow: measured on a copy at most ``AUTO_RADIUS_SIDE`` pixels long
    (a 1 GB picture took 71 s in full on the main thread), the same as the workflow's rule on a
    small picture, and not measured again for another time point of the same file."""
    import time

    from vexel.packs.fluo import analysis as an
    from vexel.synthetic.fluo import dividing_series
    from vexel.ui.fluo_window import FluoWindow

    arr, _ = dividing_series(size=192, frames=2, n_cells=6, seed=3)
    p = tmp_path / "s.ome.tif"
    tifffile.imwrite(p, arr, ome=True, metadata={"axes": "TCYX", "Channel": {"Name": ["DAPI", "Actin"]}})
    w = FluoWindow()
    w.open_path(p, offer=False)
    nuc, cyto, _m = an.guess_roles(w.img)
    assert w._auto_background_radius() == an.adapt(an.Settings(nuclear=nuc, cytoplasm=cyto), w.img)[0].background_radius
    calls = []
    real = an.adapt
    an.adapt = lambda *a, **k: calls.append(a[1].channels.shape) or real(*a, **k)
    try:
        w.go_to_timepoint(1)
        w._auto_background_radius()
        assert calls == []  # the same file and size: kept
        w._preview["auto_radius"].clear()
        big = np.tile(w.img.channels, (1, 30, 30))  # 5760 × 5760
        w.img = type(w.img)(**{**w.img.__dict__, "channels": big})
        t = time.perf_counter()
        r = w._auto_background_radius()
        assert calls and max(calls[-1][-2:]) <= FluoWindow.AUTO_RADIUS_SIDE and r is not None and r >= 15
        assert time.perf_counter() - t < 10
    finally:
        an.adapt = real
        w.close()
