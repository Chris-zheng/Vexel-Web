"""The 2026-12-24 UI pass, the same in every module window (SEM, 荧光, 液滴):

- 叠加层 on the image: an eye (the toolbar's 标注, H) and an opacity slider;
- the segmentation overlay stays on the picture after ③ 分析 (SEM's preview, 液滴's run);
- another workflow takes the old segmentation overlay off;
- 载入上次分析结果 / 从头开始 when an image processed before, fully or in part, is opened again;
- the step panel: one border where it meets the image, nothing wider than the panel, text and
  controls at one inset; the layer panel's buttons look like buttons.
"""

from __future__ import annotations

import time

import pytest

MODULES = ["sem", "fluo", "droplet"]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))


_REAL: dict = {}


@pytest.fixture(autouse=True)
def _earlier_runs_start_fresh(monkeypatch):
    """conftest's: answer 从头开始 instead of a modal box; the real question is kept for the test of it."""
    from vexel.ui.shell.window import ShellMixin

    _REAL.setdefault("ask", ShellMixin.__dict__["_ask_load_earlier"])
    monkeypatch.setattr(ShellMixin, "_ask_load_earlier", lambda self, text: False)


@pytest.fixture(scope="module")
def app():
    from qtpy.QtCore import QCoreApplication
    from qtpy.QtWidgets import QApplication

    from vexel.ui.theme import apply

    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    apply(application, dark=False)
    return application


def _settle(app, n: int = 5) -> None:
    for _ in range(n):
        app.processEvents()
        time.sleep(0.01)


def _sem_image(tmp_path):
    from vexel.synthetic.sem import write_sem

    path = tmp_path / "s.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    return path


def _fluo_image(tmp_path, name: str = "c.tif"):
    import tifffile

    from vexel.synthetic.fluo import cells_image

    img, _ = cells_image(128, 6, seed=2)
    path = tmp_path / name
    tifffile.imwrite(path, img, imagej=True, metadata={"axes": "CYX"})
    return path


def _window(app, module: str, tmp_path, *, size=(1280, 800)):
    """The module's window, shown, with an image open."""
    if module == "sem":
        from vexel.ui.sem_window import SemWindow

        w = SemWindow()
        w.resize(*size)
        w.show()
        assert w.open_path(_sem_image(tmp_path), wait=True)
        w._sync = True
    elif module == "fluo":
        from vexel.ui.fluo_window import FluoWindow

        w = FluoWindow()
        w.resize(*size)
        w.show()
        assert w.open_path(_fluo_image(tmp_path))
    else:
        from vexel.ui.droplet.window import DropletWindow

        w = DropletWindow()
        w.warn = lambda title, text: None
        w.resize(*size)
        w.show()
        assert w.open_sample()
    _settle(app)
    return w


def _view(w):
    return getattr(w, "frame_view", None) or w.view


def _toolbar_act(w):
    return getattr(w, "overlay_act", None) or w.outline_act


def _run(app, w, module: str) -> None:
    """One segmentation, the module's first workflow."""
    if module == "sem":
        w.recipe_tile["particles"].click()  # the workflow tile, then 运行
        w.run_analysis()
    elif module == "fluo":
        assert w.choose_workflow("cells") and w.run(wait=True)
    else:
        w.choose_workflow("size")
        w.open_step("analysis")
        assert w.start()
        end = time.monotonic() + 120
        while w.is_running() and time.monotonic() < end:
            _settle(app, 2)
        assert not w.is_running()
    _settle(app)


def _overlay_shown(w, module: str) -> bool:
    """Is a segmentation drawn (and visible) on the picture?"""
    if module == "sem":
        return any(it.isVisible() for it in w.view._auto)
    if module == "fluo":
        return w.view.cells_item.isVisible() and not w.view.cells_item.pixmap().isNull()
    return w.frame_view.rows is not None and w.frame_view.outlines_in_frame() > 0 and w.frame_view.show_outlines


def _overlay_opacity(w, module: str) -> float:
    if module == "sem":
        return min(it.opacity() for it in w.view._auto)
    if module == "fluo":
        return w.view.cells_item.opacity()
    return min(m.opacity() for m in w.frame_view._marks)


# -- 2: 叠加层 on the image ------------------------------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
def test_overlay_control_shows_hides_and_sets_opacity(app, tmp_path, module):
    from vexel.ui.shared.overlay_control import OverlayControl

    w = _window(app, module, tmp_path)
    ctl = w.overlay_control
    view = _view(w)
    assert isinstance(ctl, OverlayControl) and ctl.parent() is view and ctl.isVisible()
    assert ctl.eye.text() == "叠加层" and ctl.eye.toolTip() and not ctl.eye.icon().isNull()
    vp = view.viewport().geometry()  # top right of the picture, inside it
    assert vp.right() - ctl.geometry().right() < 20 and ctl.y() - vp.top() < 20 and ctl.x() > vp.left()
    _run(app, w, module)
    if module == "droplet":
        w.show_page("image")
    assert _overlay_shown(w, module)
    # the eye is the toolbar's 标注 (H), both ways
    ctl.eye.click()
    assert not _toolbar_act(w).isChecked() and not _overlay_shown(w, module) and not ctl.slider.isEnabled()
    _toolbar_act(w).trigger()
    assert ctl.overlays_on() and _overlay_shown(w, module) and ctl.slider.isEnabled()
    # the slider: everything drawn over the picture together
    ctl.slider.setValue(40)
    assert ctl.value.text() == "40%" and abs(_overlay_opacity(w, module) - 0.4) < 0.02
    ctl.slider.setValue(ctl.slider.minimum() - 5)  # never fully transparent: hiding is the eye's job
    assert ctl.opacity() >= 0.1
    w.resize(1100, 760)  # it keeps its corner
    _settle(app)
    vp = view.viewport().geometry()
    assert vp.right() - ctl.geometry().right() < 20
    w.close()


def test_sem_overlay_control_follows_shift_wheel_opacity(app, tmp_path):
    w = _window(app, "sem", tmp_path)
    w.overlay_control.set_opacity(1.0)
    w._set_overlay_opacity(0.5)  # Shift+wheel and the 图层 panel's slider go through here
    assert w.overlay_control.slider.value() == 50 and abs(w.view.overlay_opacity - 0.5) < 1e-6
    w.close()


# -- 3: the overlay stays after ③ 分析 -------------------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
def test_segmentation_overlay_stays_after_leaving_the_analysis_step(app, tmp_path, module):
    w = _window(app, module, tmp_path)
    _run(app, w, module)
    for step in ("results", "report", "prep", "results"):
        if module == "sem":
            from vexel.ui.workflow import TAB_CALIBRATION, TAB_REPORT, TAB_RESULTS

            w.tabs.setCurrentIndex({"results": TAB_RESULTS, "report": TAB_REPORT, "prep": TAB_CALIBRATION}[step])
        else:
            w.open_step(step)
        _settle(app)
        if module == "droplet":
            assert w.stack.currentIndex() == 0  # the frames stay in sight (图表 is a click away)
        assert _overlay_shown(w, module), step
    w.close()


def test_sem_preview_stays_on_the_picture_after_the_analysis_step(app, tmp_path):
    from vexel.ui.workflow import TAB_AUTO, TAB_RESULTS

    w = _window(app, "sem", tmp_path)
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.live_on.setChecked(True)
    w.recipe_tile["particles"].click()
    assert w.live_preview() is not None and w._preview_shapes and not w.ms.analyses
    shown = sum(it.isVisible() for it in w.view._auto)
    w.tabs.setCurrentIndex(TAB_RESULTS)  # ④ 结果: the preview stays, it is not computed again
    _settle(app)
    assert w._preview_shapes and sum(it.isVisible() for it in w.view._auto) == shown and not w._live_timer.isActive()
    w.overlay_control.eye.click()  # under the 叠加层 switch like everything else
    assert not any(it.isVisible() for it in w.view._auto)
    w.overlay_control.eye.click()
    w.set_seg_page("train")  # 标注与训练 still starts from an empty picture
    assert not w._preview_shapes
    w.close()


# -- 4: another workflow takes the old overlay off -------------------------------------------------------


@pytest.mark.parametrize("module", MODULES)
def test_switching_workflow_clears_the_segmentation_overlay(app, tmp_path, monkeypatch, module):
    w = _window(app, module, tmp_path)
    _run(app, w, module)
    if module == "droplet":
        w.show_page("image")
    assert _overlay_shown(w, module)
    if module == "sem":
        monkeypatch.setattr(w, "_ask", lambda title, text: True)  # 切换到…会移除…的结果：继续吗？
        assert w.choose_method("pores")
        assert not w.ms.analyses and not any(it.isVisible() for it in w.view._auto)
    elif module == "fluo":
        monkeypatch.setattr(w, "_ask", lambda title, text: True)
        assert w.choose_workflow("nuclei")
        assert w.result is None and w.view.cells_item.pixmap().isNull()
    else:
        saved = w.run_dir
        w.open_step("analysis")  # where the tiles are
        w.choose_workflow("cells")
        assert w.frame_view.rows is None and w.frame_view.outlines_in_frame() == 0 and not w.frame_view._marks
        assert not w._has_results and w.run_dir is None and w.steps.is_locked("results") and w.steps.is_locked("report")
        assert saved.is_dir() and "换了工作流" in w.statusBar().currentMessage()  # the run itself stays saved
        w.choose_workflow("cells")  # the same one again: nothing to clear, nothing said
    w.close()


def test_droplet_same_workflow_keeps_its_results(app, tmp_path):
    w = _window(app, "droplet", tmp_path)
    _run(app, w, "droplet")
    w.choose_workflow("size")
    assert w._has_results and w.frame_view.rows is not None
    w.close()


# -- 6: 载入上次分析结果 / 从头开始 -------------------------------------------------------------------------


def test_the_question_box_is_the_same_in_every_module(app, monkeypatch):
    from qtpy.QtWidgets import QMessageBox

    from vexel.ui.shell.window import ShellMixin

    seen = {}

    def fake_exec(box):
        seen["title"] = box.windowTitle()
        seen["buttons"] = [b.text() for b in box.buttons()]
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    from qtpy.QtWidgets import QMainWindow

    class W(ShellMixin, QMainWindow):
        pass

    w = W()
    assert _REAL["ask"](w, "这张图以前分析过。") is True  # nothing clicked (Esc): load, nothing is lost
    assert seen["buttons"] == ["载入上次分析结果", "从头开始"]  # (macOS shows no title on a message box)
    w.close()


@pytest.mark.parametrize("load", [True, False])
def test_fluo_offers_a_result_that_was_never_exported(app, tmp_path, monkeypatch, load):
    """An image analysed (or only partly: no table exported) is offered when opened again."""
    from vexel.ui.fluo_window import FluoWindow

    path = _fluo_image(tmp_path)
    w = FluoWindow()
    monkeypatch.setattr(w, "_ask_load_earlier", lambda text: pytest.fail("never analysed"))
    assert w.open_path(path) and w.choose_workflow("cells") and w.run(wait=True)
    n = w.result.summary["cells"]
    assert not path.with_suffix(".cells.summary.json").exists()  # nothing exported
    w.close()
    w2 = FluoWindow()
    asked: list[str] = []
    monkeypatch.setattr(w2, "_ask_load_earlier", lambda text: asked.append(text) or load)
    assert w2.open_path(path)
    assert len(asked) == 1 and f"{n} 个细胞" in asked[0] and "载入上次分析结果，还是从头开始" in asked[0]
    if load:
        assert w2.result is not None and w2.result.summary["cells"] == n and w2.workflow == "cells" and w2.steps.current() == "results"
    else:
        assert w2.result is None and w2.workflow is None
    w2.close()
    other = _fluo_image(tmp_path, "other.tif")  # the same pixels under another name are the same image;
    import tifffile  # different pixels are not

    tifffile.imwrite(other, tifffile.imread(path)[:, ::-1].copy(), imagej=True, metadata={"axes": "CYX"})
    w3 = FluoWindow()
    monkeypatch.setattr(w3, "_ask_load_earlier", lambda text: pytest.fail("another image"))
    assert w3.open_path(other)
    w3.close()


@pytest.mark.parametrize("load", [True, False])
def test_droplet_offers_the_saved_run_when_the_recording_is_opened_again(app, tmp_path, monkeypatch, load):
    w = _window(app, "droplet", tmp_path)
    _run(app, w, "droplet")
    run, path = w.run_dir, w.path
    w.close()
    from vexel.ui.droplet.window import DropletWindow

    w2 = DropletWindow()
    w2.warn = lambda title, text: None
    asked: list[str] = []
    monkeypatch.setattr(w2, "_ask_load_earlier", lambda text: asked.append(text) or load)
    assert w2.open_path(path)
    _settle(app)
    assert len(asked) == 1 and "载入上次分析结果，还是从头开始" in asked[0]
    if load:
        assert w2.run_dir == run and w2._has_results and w2.frame_view.rows is not None
    else:
        assert w2.run_dir is None and not w2._has_results
    w2.close()


# -- 1, 5, 7: the panels ------------------------------------------------------------------------------------


def _report_squeezed_rows(side, module: str, step: str) -> None:
    """A page whose rows need more width than the panel has is squeezed to fit (``page_scroll``);
    name those rows in the warnings summary, so a platform with wider fonts (Windows CI) shows which."""
    import warnings

    from qtpy.QtWidgets import QScrollArea

    for scroll in side.findChildren(QScrollArea):
        page = scroll.widget()
        if not scroll.isVisible() or page is None or page.layout() is None:
            continue
        need = page.layout().minimumSize().width()
        if need > page.width():
            rows = sorted(((c.minimumSizeHint().width(), type(c).__name__, c.objectName())
                           for c in page.children() if hasattr(c, "isVisible") and c.isVisible()), reverse=True)[:4]  # fmt: skip
            warnings.warn(f"{module} {step}: page needs {need} px, has {page.width()}; widest rows {rows}", stacklevel=2)


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("width", [1440, 1100])
def test_step_panel_meets_the_image_and_keeps_everything_inside(app, tmp_path, module, width):
    from qtpy.QtWidgets import QAbstractButton, QDockWidget, QLabel, QLineEdit

    from vexel.ui.shared.side_panel import INSET, side_width

    w = _window(app, module, tmp_path, size=(width, 820))
    _run(app, w, module)
    side = w.nav_bar.parentWidget()
    assert side.objectName() == "sidePanel" and side.width() == side_width()

    def x0(widget):
        return widget.mapTo(w, widget.rect().topLeft()).x()

    image = w.image_area
    assert x0(image) + image.width() == x0(side)  # no strip of window between the image and the panel
    dock = next(d for d in w.findChildren(QDockWidget) if d.isVisible())
    assert x0(image) - (x0(dock) + dock.width()) <= 1  # the layer panel and the image: one 1 px line
    for step in ("analysis", "results", "report"):
        if module == "sem":
            from vexel.ui.workflow import TAB_AUTO, TAB_REPORT, TAB_RESULTS

            w.tabs.setCurrentIndex({"analysis": TAB_AUTO, "results": TAB_RESULTS, "report": TAB_REPORT}[step])
        else:
            w.open_step(step)
        _settle(app)
        _report_squeezed_rows(side, module, step)
        right = x0(side) + side.width()
        for c in [c for kind in (QLabel, QAbstractButton, QLineEdit) for c in side.findChildren(kind)]:
            if c.isVisible() and c.width() > 0 and c.window() is w:
                assert x0(c) + c.width() <= right - INSET + 1, (step, type(c).__name__, c.objectName(), getattr(c, "text", str)())
    w.close()


def test_page_text_and_step_names_start_at_one_inset(app, tmp_path):
    """Labels with padding (headings, ① 导入, notes) are not indented by Qt's 4 px."""
    from vexel.ui.widgets import heading

    w = _window(app, "fluo", tmp_path)
    for lab in (heading("结果"), w.steps.import_link, w.layer_dock.props_title):
        lab.ensurePolished()
        assert lab.indent() == 0, lab.objectName()
    w.close()


@pytest.mark.parametrize("module", MODULES)
def test_layer_panel_buttons_look_like_buttons(app, tmp_path, module):
    from qtpy.QtWidgets import QApplication, QToolButton

    w = _window(app, module, tmp_path)
    sheet = QApplication.instance().styleSheet()
    assert "QWidget#layerPanel QToolButton {" in sheet and "QWidget#layerPanel QToolButton:hover" in sheet
    eyes = [r.eye for r in w.layer_dock.rows.values() if not r.eye.isHidden()]
    assert eyes and all(isinstance(e, QToolButton) and not e.icon().isNull() and not e.text() for e in eyes)
    on = eyes[0]
    on.click()
    assert not on.isChecked() and on.accessibleName() == "○"
    on.click()
    assert on.isChecked() and on.accessibleName() == "◉"
    w.close()
