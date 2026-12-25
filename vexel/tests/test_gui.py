"""Desktop UI, driven headlessly (Qt offscreen platform)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

from vexel.engine import Recipe  # noqa: E402


@pytest.fixture(scope="module")
def app():
    QCoreApplication.setOrganizationName("VexelTests")  # keep test settings apart from the user's
    application = QApplication.instance() or QApplication([])
    from vexel.ui.theme import apply

    apply(application, dark=False)  # the real look: layout checks (panel width, controls) see the theme's padding
    yield application
    _flush_deletes()


def _flush_deletes() -> None:
    """Run pending deleteLater calls now, so no widget outlives the test that made it
    (otherwise it is destroyed during interpreter shutdown, in no particular order)."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _dispose(window) -> None:
    window.close()
    window.deleteLater()
    _flush_deletes()


@pytest.fixture
def window(app):
    from vexel.ui.main_window import MainWindow

    w = MainWindow()
    w.warnings = []
    w.warn = lambda title, text: w.warnings.append((title, text))  # no modal dialogs in tests
    yield w
    _dispose(w)


def wait_until_idle(window, timeout_s: float = 180) -> None:
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: None if window.is_running() else loop.quit())
    poll.start(20)
    deadline = QTimer()  # an owned timer, stopped below: nothing stays queued after the test
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    deadline.start(int(timeout_s * 1000))
    loop.exec()
    poll.stop()
    deadline.stop()
    _flush_deletes()  # worker and thread are released with deleteLater
    assert not window.is_running(), "run did not finish in time"


def test_default_settings_reproduce_the_builtin_recipe(window):
    assert window.overrides() == {}
    window.flow_combo.setCurrentIndex(1)
    window.spins["droplets.count_line"][0].setValue(40)
    window.spins["seg.min_score"][0].setValue(0.5)
    window.spins["seg.min_diameter_px"][0].setValue(20)
    assert window.overrides() == {
        "droplets.flow_axis": "y", "droplets.count_line": 0.4, "seg.min_score": 0.5, "seg.min_diameter_px": 20.0
    }  # fmt: skip
    window.reset_advanced()
    window.flow_combo.setCurrentIndex(0)
    assert window.overrides() == {}


def test_open_reads_metadata_and_calibration(window, droplet_dataset):
    assert not window.run_btn.isEnabled()
    assert window.open_path(droplet_dataset / "droplets.ome.tif")
    assert window.run_btn.isEnabled()
    assert "200 帧" in window.info_label.text() and "768×256" in window.info_label.text()
    assert window.pixel_edit.text() == "2" and window.interval_edit.text() == "1"


def test_unreadable_input_is_reported(window, tmp_path):
    (tmp_path / "x.xyz").write_text("no", encoding="utf-8")
    assert not window.open_path(tmp_path / "x.xyz")
    assert window.warnings and window.path is None


def test_invalid_calibration_blocks_the_run(window, droplet_dataset):
    window.open_path(droplet_dataset / "droplets.ome.tif")
    window.pixel_edit.setText("-1")
    assert not window.start()
    assert window.warnings[-1][0] == "标定有误"


def test_full_run_matches_cli_and_is_saved_next_to_data(window, droplet_dataset):
    window.open_path(droplet_dataset / "droplets.ome.tif")
    assert window.start(preview=False)
    assert window.is_running() and not window.run_btn.isEnabled() or window.run_btn.isHidden()
    wait_until_idle(window)
    assert window.warnings == []
    run_dir = window.run_dir
    assert run_dir.parent.parent == droplet_dataset and run_dir.parent.name == "droplets_vexel"
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["recipe"]["sha256"] == Recipe.load("droplet_basic").resolve().digest()
    assert provenance["input"]["space_unit"] == "um" and len(provenance["input"]["sha256"]) == 64
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))["droplets.summary"]
    assert window.card_n.value.text() == str(summary["n_droplets"])
    assert window.card_d.value.text().endswith("µm")
    assert window.hist.values.size == summary["n_droplets"]
    assert len(window.viewer.paths) == 4
    assert window.stack.currentIndex() == 0 and not window.notes.isVisible()  # the frames with the outlines; 图表 a click away


def test_preview_is_partial_temporary_and_cleaned_up(app, droplet_dataset):
    from vexel.ui.main_window import PREVIEW_FRAMES, MainWindow

    w = MainWindow()
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    w.open_path(droplet_dataset / "droplets.ome.tif")
    w.interval_edit.clear()  # uncalibrated time: frequency per frame
    assert w.start(preview=True)
    wait_until_idle(w)
    run_dir = w.run_dir
    assert droplet_dataset not in run_dir.parents
    provenance = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["input"]["frames_used"] == min(200, PREVIEW_FRAMES)
    assert "sha256" not in provenance["input"]
    assert "预览" in w.notes.text() and w.result_title.text() == "预览结果"
    assert "次/帧" in w.card_f.value.text()
    _dispose(w)
    assert not run_dir.exists()


def test_cancel_removes_partial_output(window, droplet_dataset):
    window.open_path(droplet_dataset / "droplets.ome.tif")
    assert window.start()
    out_dir = window._worker.out_dir
    window.cancel()
    wait_until_idle(window)
    assert window.run_state() == "stopped" and "已取消" in window._run_row.status.text()
    assert not out_dir.exists()
    assert window.run_btn.isEnabled()


def test_previous_results_can_be_reopened(window, droplet_dataset):
    runs = sorted((droplet_dataset / "droplets_vexel").iterdir())
    assert runs, "depends on test_full_run_matches_cli_and_is_saved_next_to_data"
    assert window.load_results(runs[-1])
    assert window.result_path.text() == f"{runs[-1].parent.name}/{runs[-1].name}" and window.result_path.toolTip() == str(runs[-1])


def test_cell_counting_switches_recipe_and_shows_encapsulation(window, cells_dataset):
    assert window.recipe_name() == "droplet_basic"
    window.cells_check.setChecked(True)
    assert window.recipe_name() == "droplet_encapsulation" and window.overrides() == {}
    window.polarity_combo.setCurrentIndex(1)
    window.spins["inclusions.min_contrast"][0].setValue(20)
    assert window.overrides() == {"inclusions.polarity": "bright", "inclusions.min_contrast": 20.0}
    window.polarity_combo.setCurrentIndex(0)
    window.reset_advanced()
    assert window.overrides() == {}

    window.open_path(cells_dataset / "droplets.ome.tif")
    assert window.start()
    wait_until_idle(window)
    assert window.warnings == []
    provenance = json.loads((window.run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["recipe"]["sha256"] == Recipe.load("droplet_encapsulation").resolve().digest()
    summary = json.loads((window.run_dir / "summary.json").read_text(encoding="utf-8"))["encapsulation.summary"]
    assert window.stack.currentIndex() == 0  # a run keeps the image with its outlines in view
    window.show_page("charts")
    assert window.enc_cards.isVisibleTo(window) and window.count_box.isVisibleTo(window)
    assert window.card_empty.value.text() == f"{100 * summary['frac_empty']:.1f} %"
    assert window.count_chart.k.size >= 3
    assert "黄圈" in window.viewer.caption.text()

    window.cells_check.setChecked(False)
    window.load_results(window.run_dir)  # still shows encapsulation for a run that has it
    window.show_page("charts")
    assert window.enc_cards.isVisibleTo(window)


def test_fluorescence_option_channels_and_results(window, fluo_dataset):
    window.open_path(fluo_dataset / "droplets.ome.tif")
    assert window.channel_combo.count() == 2 and "fluorescence" in window.fluo_channel_combo.itemText(1)
    window.fluo_check.setChecked(True)
    assert window.recipe_name() == "droplet_fluorescence" and window.overrides() == {}
    window.spins["positivity.threshold"][0].setValue(50)
    assert window.overrides() == {"positivity.threshold": 50.0, "positivity.method": "fixed"}
    window.reset_advanced()
    window.cells_check.setChecked(True)
    window.cells_channel_combo.setCurrentIndex(1)
    assert window.recipe_name() == "droplet_fluorescence_encapsulation"
    assert window.overrides() == {"input.channels.cells": 1}
    window.cells_check.setChecked(False)

    assert window.start()
    wait_until_idle(window)
    assert window.warnings == []
    summary = json.loads((window.run_dir / "summary.json").read_text(encoding="utf-8"))["positivity.summary"]
    window.show_page("charts")
    assert window.fluo_cards.isVisibleTo(window) and window.scatter_box.isVisibleTo(window)
    assert not window.enc_cards.isVisibleTo(window)
    assert window.card_pos.detail.text().startswith(f"{summary['n_positive']} / {summary['n_droplets']}")
    assert window.card_conc.value.text() not in ("", "–")
    assert window.scatter.x.size == summary["n_droplets"] and window.scatter.threshold == pytest.approx(summary["threshold"])


def test_flags_volume_and_report_in_results(window, hard_run, monkeypatch):
    opened = []
    monkeypatch.setattr("vexel.ui.main_window.QDesktopServices.openUrl", lambda url: opened.append(url.toLocalFile()))
    assert window.load_results(hard_run)
    window.show_page("charts")
    assert window.flag_box.isVisibleTo(window) and window.flag_strip.count() > 0
    window._show_flag(window.flag_strip.item(0))
    assert "轨迹" in window.viewer.caption.text() and window.viewer._extra is not None
    window.viewer.show_index(0)
    assert window.viewer._extra is None and "轨迹" not in window.viewer.caption.text()
    assert "pL" in window.card_d.detail.text()
    window._open_report()
    assert opened and opened[-1].endswith("report.html")


def test_channel_height_override(window, droplet_dataset):
    window.open_path(droplet_dataset / "droplets.ome.tif")
    window.height_edit.setText("40")
    assert window.overrides() == {"droplets.channel_height_um": 40.0}
    window.height_edit.setText("-3")
    assert not window.start() and window.warnings[-1][0] == "标定有误"
    window.height_edit.clear()


def test_worker_and_thread_are_released_by_qt(window, droplet_dataset):
    from qtpy.QtCore import QThread

    from vexel.ui.worker import RunWorker

    window.open_path(droplet_dataset / "droplets.ome.tif")
    assert window.start(preview=True)
    wait_until_idle(window)
    # nothing left behind: no parked worker or thread objects under the window
    assert not window.findChildren(RunWorker) and not window.findChildren(QThread)
    assert window._worker is None and window._thread is None


# -- live dashboard -------------------------------------------------------------------------


@pytest.fixture
def live(app):
    from vexel.ui.live import LiveWindow

    w = LiveWindow()
    w.warnings = []
    w.warn = lambda title, text: w.warnings.append((title, text))
    yield w
    _dispose(w)


def _speed_index(window, speed) -> int:
    return next(i for i in range(window.speed_combo.count()) if window.speed_combo.itemData(i) == speed)


def test_live_replay_fills_the_dashboard(live, droplet_dataset):
    assert not live.start_btn.isEnabled()
    assert live.set_replay(droplet_dataset / "droplets.ome.tif")
    assert live.pixel_edit.text() == "2" and live.interval_edit.text() == "1"
    live.speed_combo.setCurrentIndex(_speed_index(live, None))
    assert live.start()
    wait_until_idle(live)
    assert live.warnings == []
    assert live.snapshots and live.snapshots[-1]["final"]
    assert live.card_n.value.text() == str(int(live.snapshots[-1]["droplets.n_droplets"]))
    assert live.card_d.value.text().endswith("µm") and "帧/秒" in live.card_fps.value.text()
    assert live.chart_d.x.size == len(live.snapshots) and live.chart_f.x.size > 0
    assert live.frame_view.pixmap() is not None and not live.frame_view.pixmap().isNull()
    p = json.loads((live.run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert p["mode"] == "stream" and live.run_dir.parent.name == "droplets_vexel"
    assert live.report_btn.isVisibleTo(live)


def test_live_watch_runs_a_final_pass(live, tmp_path):
    import tifffile

    from vexel.synthetic.droplets import DropletSynthConfig, generate

    folder = tmp_path / "acq"
    folder.mkdir()
    video, _, _ = generate(DropletSynthConfig(n_frames=150, seed=3))
    for i, f in enumerate(video):
        tifffile.imwrite(folder / f"img_{i}.tif", f)
    (folder / "vexel.json").write_text(json.dumps({"pixel_size": 2.0, "frame_interval": 0.001}), encoding="utf-8")
    assert live.set_watch(folder) and not live.speed_combo.isEnabled()
    live.idle_edit.setText("0.5")
    assert live.start()
    wait_until_idle(live)
    assert live.warnings == []
    assert "全量分析" in live.status.text()
    online = json.loads((live.run_dir / "summary.json").read_text(encoding="utf-8"))["droplets.summary"]["n_droplets"]
    final = json.loads((live.run_dir / "final" / "summary.json").read_text(encoding="utf-8"))["droplets.summary"]["n_droplets"]
    assert online == final > 5
    assert (live.run_dir / "frames.zarr").is_dir()


def test_live_stop_keeps_partial_results(live, droplet_dataset):
    live.set_replay(droplet_dataset / "droplets.ome.tif")
    live.speed_combo.setCurrentIndex(_speed_index(live, 0.02))  # 20 frames/s: 10 s for the whole video
    assert live.start()
    loop = QEventLoop()
    QTimer.singleShot(3500, loop.quit)
    loop.exec()
    live.stop()
    wait_until_idle(live)
    p = json.loads((live.run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert p["status"] == "stopped" and p["stream"]["frames_processed"] < 200
    assert live.status.text().startswith("已停止")


def test_main_window_opens_the_dashboard(window):
    window.open_live()
    assert window.live_window.isVisible()
    window.live_window.close()


# -- review and correction ---------------------------------------------------------------------


def test_review_window_records_edits_and_reruns(app, hard_run):
    from vexel.ui.review import ReviewWindow

    (hard_run / "corrections.json").unlink(missing_ok=True)
    w = ReviewWindow(hard_run)
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    assert w.queue.count() > 0 and w.filter_combo.currentData() == "flagged"
    w.queue.setCurrentRow(0)
    assert w.selected is not None and w.selected["row"] is not None
    assert w.canvas.view is not None  # zoomed on the selected droplet
    w.field_widgets["n_inclusions"].setValue(7)
    w.set_fields()
    w.verify()
    w.queue.setCurrentRow(1)
    if w.selected is not None:
        w.exclude()
    w.tool_buttons["delete"].setChecked(True)
    y, x = w.selected["y"], w.selected["x"]
    w.selected = None
    w._on_click(y, x)  # deletes the outline in this frame
    kinds = [e.kind for e in w.corrections.edits]
    assert kinds[0] == "table.set" and "labels.delete" in kinds
    _, labels, _ = w.inspector.view(w.frame)
    assert labels[int(round(y)), int(round(x))] == 0
    w.undo()
    assert w.corrections.edits[-1].kind != "labels.delete" or len(w.corrections.edits) < len(kinds)
    saved = json.loads((hard_run / "corrections.json").read_text(encoding="utf-8"))
    assert len(saved["edits"]) == len(w.corrections.edits)
    assert w.apply()
    wait_until_idle(w)
    assert w.status.text().startswith("已按") and w.report_btn.isVisibleTo(w)
    corrected = json.loads((hard_run / "corrected" / "provenance.json").read_text(encoding="utf-8"))
    assert corrected["corrections"]["n_edits"] == len(w.corrections.edits)
    _dispose(w)


def test_review_rerun_updates_the_window_only_from_the_main_thread(app, hard_run, monkeypatch):
    """The rerun runs in a worker thread; its progress messages reach the window on the main thread."""
    from qtpy.QtCore import QThread

    import vexel.ui.review as review

    real = review.rerun_with_corrections
    seen: list[bool] = []

    def rerun(run_dir, corrections, progress):
        progress("step 1")
        return real(run_dir, corrections, progress=progress)

    shown = review.ReviewWindow._on_progress

    def on_progress(self, message):
        seen.append(QThread.currentThread() is self.thread())
        shown(self, message)

    monkeypatch.setattr(review, "rerun_with_corrections", rerun)
    monkeypatch.setattr(review.ReviewWindow, "_on_progress", on_progress)
    (hard_run / "corrections.json").unlink(missing_ok=True)
    w = review.ReviewWindow(hard_run)
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    w.queue.setCurrentRow(0)
    w.verify()
    assert w.apply()
    wait_until_idle(w)
    assert seen and all(seen)
    assert w.status.text().startswith("已按")
    _dispose(w)


def test_review_window_trains_a_droplet_model_from_corrected_frames(app, hard_run, tmp_path, monkeypatch):
    """训练模型 in the review window: no corrected frame, no training; after a correction it shows
    the estimate, trains (synthetic plus the corrected frame) and offers the model to the main window."""
    pytest.importorskip("torch")
    import shutil

    from vexel.ui import train_panel
    from vexel.ui.review import ReviewWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(train_panel.QUALITY, "quick", (16, 1, 1))
    run = tmp_path / "run"
    shutil.copytree(hard_run, run)
    (run / "corrections.json").unlink(missing_ok=True)
    w = ReviewWindow(run)
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    assert w.train_box.isVisibleTo(w) and not w.train_btn.isEnabled() and "先在几帧里修正" in w.train_info.text()
    w.queue.setCurrentRow(0)
    w.tool_buttons["delete"].setChecked(True)
    y, x = w.selected["y"], w.selected["x"]
    w.selected = None
    w._on_click(y, x)  # one corrected frame
    assert w.corrected_frames() == [w.frame]
    assert w.train_btn.isEnabled() and w.train_info.text().startswith("可以训练：1 帧修正过") and "本机（" in w.train_info.text()
    trained: list[str] = []
    w.model_trained.connect(trained.append)
    res = w.train_model(license="test video", customer=False, quality="quick", wait=True)
    assert res is not None and res["ref"].startswith("vexel-droplet-cells@") and res["samples"] == 1
    assert trained == [res["ref"]] and w.train_result.text().startswith("新模型")
    assert train_panel.history()[-1]["task"] == "droplet_cells"
    from vexel.runtime.model_store import with_head

    assert res["ref"] in {c.ref for c in with_head("droplets")}  # installed: the main window lists it
    _dispose(w)


def test_review_window_without_a_training_task_hides_training(app, hard_run, monkeypatch):
    from vexel.engine.review import ReviewAdapter
    from vexel.ui import review

    monkeypatch.setattr(review, "review_adapter", lambda recipe: ReviewAdapter(objects="", labels="seg.labels", exclude=""))
    w = review.ReviewWindow(hard_run)
    assert not w.train_box.isVisibleTo(w) and w.train_model(license="x", customer=False, wait=True) is None
    _dispose(w)


def test_review_window_edits_cell_positions_and_their_count(app, hard_run, tmp_path):
    """Cell positions can be corrected; the droplet's cell count follows, and the frame's cells
    go into a training bundle (0.8 step C)."""
    import shutil

    from vexel.train.bundle import from_run
    from vexel.ui.review import ReviewWindow

    run = tmp_path / "run"
    shutil.copytree(hard_run, run)
    (run / "corrections.json").unlink(missing_ok=True)
    w = ReviewWindow(run)
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    assert w.edit_target.isVisibleTo(w) and w.edit_target.count() == 2
    w.queue.setCurrentRow(0)
    y, x = w.selected["y"], w.selected["x"]
    _, labels, marks = w.inspector.view(w.frame)
    d = int(labels[int(round(y)), int(round(x))])
    w.edit_target.setCurrentIndex(1)  # cells
    w.tool_buttons["paint"].setChecked(True)
    w._on_circle(y, x, 2.5)  # a cell in the middle of the droplet
    kinds = [(e.kind, e.target) for e in w.corrections.edits]
    assert kinds[0] == ("labels.paint", w.inspector.review.marks) and kinds[1][0] == "table.set"
    _, labels, marks = w.inspector.view(w.frame)
    from scipy import ndimage as ndi

    n = int(marks.max())
    in_drop = sum(int(labels[int(round(cy)), int(round(cx))]) == d for cy, cx in ndi.center_of_mass(np.ones_like(marks), marks, range(1, n + 1)))
    assert w.corrections.edits[1].values == {"n_inclusions": in_drop}
    w.edit_target.setCurrentIndex(0)
    w.tool_buttons["delete"].setChecked(True)
    w._on_click(y, x)  # the droplet outline
    b = from_run(run, license="test", customer=False)
    assert len(b.samples) == 1 and set(b.samples[0].labels) == {"droplets", "cells"}
    _dispose(w)


def test_review_button_on_results(window, hard_run):
    window.load_results(hard_run)
    assert window.review_btn.isVisibleTo(window)
    window.open_review()  # UI4: a page of the image area (图像 | 图表 | 复核), not a window of its own
    assert window.stack.currentWidget() is window.review_page and window.review_window.isVisibleTo(window)
    assert window.page_buttons["review"].isChecked()
    window.show_page("charts")
    assert window.stack.currentIndex() == 1 and not window.page_buttons["review"].isChecked()


# -- brush training and the guide ---------------------------------------------------------------


def test_brush_training_on_the_annotate_page(window, droplet_dataset, tmp_path):
    """UI5: brush training is ③ 分析 → 标注与训练 in the window (no window of its own): strokes on the
    frame in the image area train the classifier, the preview is drawn over the frame, and 用于分析
    saves the training file, chooses 画笔训练 and goes back to 分析."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_brush import strokes_from_truth

    from vexel.ops.classify import train
    from vexel.ui.shell.annotate import ANALYZE, ANNOTATE

    window.open_path(droplet_dataset / "droplets.ome.tif")
    window.seg_combo.setCurrentIndex(window.seg_combo.findData("brush"))  # not trained yet: the page opens
    assert window.page_switch.page() == ANNOTATE and window.annotate_page.isVisibleTo(window) and not window.analyze_page.isVisibleTo(window)
    assert window.frame_view.painting and window.brush_tools.current() == "object" and not window.brush_use_btn.isEnabled()
    assert window.annotate_page.titles == ["帧", "标注", "训练"]
    window.frame_bar.slider.setValue(20)
    _, strokes = strokes_from_truth(droplet_dataset, frames=(20,))
    window.brush_session.strokes[20] = strokes[20].copy()
    window._brush_stroke_done()
    s = window.brush_session
    assert s.model is not None and window.brush_use_btn.isEnabled() and "已在 1 帧上画" in window.brush_frames_label.text()
    assert window.frame_view._overlay_data is not None and window.frame_view._overlay_data[..., 3].any()
    _prob, labels = s.segment(20)
    assert labels.max() >= 3
    path, sha = window.use_brush()
    assert Path(path).exists() and window.brush == (path, sha) and window.seg_combo.currentData() == "brush"
    assert window.page_switch.page() == ANALYZE and not window.frame_view.painting and window.frame_view._overlay_data is None
    # the preview the person saw is exactly what the saved file gives
    np.testing.assert_array_equal(train(path).probabilities(s.image(20)), s.model.probabilities(s.image(20)))
    window.open_path(droplet_dataset / "droplets.ome.tif")  # another recording: the strokes go
    assert window.brush_session is None and window.brush is None


def test_brush_strokes_undo_and_redo(window, droplet_dataset):
    """编辑 → 撤销 / 重做 on 标注与训练 take back one brush stroke at a time (or 清除本帧笔画), on
    the frame it was drawn on; elsewhere they stay greyed out."""
    window.open_path(droplet_dataset / "droplets.ome.tif")
    assert not window.undo_act.isEnabled()
    window.seg_combo.setCurrentIndex(window.seg_combo.findData("brush"))
    v = window.frame_view
    v.show_frame(3)
    for y in (40.0, 60.0):  # two strokes, each two segments
        v.stroke.emit(y, 30.0, y, 50.0)
        v.stroke.emit(y, 50.0, y, 70.0)
        v.stroke_done.emit()
    s = window.brush_session
    assert window.undo_act.isEnabled() and not window.redo_act.isEnabled()
    second = s.strokes[3].copy()
    v.show_frame(5)
    window.clear_brush_frame()  # nothing on frame 5: no step
    window.undo_act.trigger()  # the second stroke goes, and the view goes back to frame 3
    assert v.frame == 3 and s.strokes[3][60, 40] == 0 and s.strokes[3][40, 40] > 0 and window.redo_act.isEnabled()
    window.redo_act.trigger()
    np.testing.assert_array_equal(s.strokes[3], second)
    window.clear_brush_frame()
    assert 3 not in s.strokes
    window.undo_act.trigger()
    np.testing.assert_array_equal(s.strokes[3], second)
    window.show_analysis_page("analyze")
    assert not window.undo_act.isEnabled() and not window.redo_act.isEnabled()


def test_main_window_uses_brush_training(window, droplet_dataset, tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from test_brush import strokes_from_truth

    from vexel.ops.classify import save_training

    window.open_path(droplet_dataset / "droplets.ome.tif")
    window.seg_combo.blockSignals(True)
    window.seg_combo.setCurrentIndex(window.seg_combo.findData("brush"))
    window.seg_combo.blockSignals(False)
    assert not window.start()  # not trained yet
    assert window.warnings[-1][0] == "还没有训练"
    images, strokes = strokes_from_truth(droplet_dataset)
    path = tmp_path / "b.npz"
    sha = save_training(path, images, strokes, ["液滴", "背景"])
    window._on_brush_trained(str(path), sha, 2)
    recipe = window.build_recipe()
    assert next(s for s in recipe.steps if s.id == "seg").op == "segment.pixel_classifier"
    assert window.start(preview=True)
    wait_until_idle(window)
    assert window.warnings[1:] == []
    p = json.loads((window.run_dir / "provenance.json").read_text(encoding="utf-8"))
    assert next(s for s in p["steps"] if s["id"] == "seg")["op"] == "segment.pixel_classifier"
    window.seg_combo.setCurrentIndex(0)


def test_steps_lead_a_new_user_through_an_analysis(app, tmp_path, monkeypatch):
    """UI4: the guide bar is gone; the five steps lead instead. Empty window → 示例数据 → ② 预处理 →
    ③ 分析 (下一步 waits for a tile and a run; 运行 runs every frame) → ④ 结果 → ⑤ 报告."""
    from vexel.ui.main_window import MainWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    w = MainWindow()
    w.warn = lambda *a: pytest.fail(f"unexpected warning {a}")
    w.show()
    app.processEvents()
    assert w.empty_state.isVisible() and not w.nav_bar.isVisible()
    assert w.steps.is_locked("analysis") and "先打开" in w.steps.button("analysis").toolTip()
    assert w.open_sample()
    assert w.path is not None and w.path.exists() and w.path.parent == tmp_path / "home" / "samples"
    assert w.steps.current() == "prep" and w.nav_bar.isVisible() and w.frame_view.n_frames == 40
    w.go_step(1)
    assert w.steps.current() == "analysis"
    assert not w.next_btn.isEnabled() and "图标" in w.next_btn.toolTip()  # nothing chosen yet
    w.workflow_tiles.tiles["size"].click()
    assert not w.next_btn.isEnabled() and w.next_btn.text() == "下一步 ›" and "运行" in w.next_btn.toolTip()
    assert w.steps.is_locked("results") and w.steps.is_locked("report")
    w.go_step(1)  # 下一步 does not run: the panel's 运行 does
    assert not w.is_running() and w.steps.current() == "analysis"
    w.run_btn.click()  # every frame
    assert w.is_running() and w.steps.is_locked("prep")
    wait_until_idle(w)
    assert w.steps.current() == "results" and w.run_dir is not None and not w._preview
    assert not w.steps.is_locked("report") and w.stack.currentIndex() == 0  # the frames, outlines on them (图表: a click)
    assert w.frame_view.outlines_in_frame() >= 0
    w.go_step(1)
    assert w.steps.current() == "report" and w.report_step.preview_btn.isEnabled()
    out = w.export_table(tmp_path / "droplets.csv")
    assert out is not None and out.read_text().startswith("track_id")
    assert w._reported and w._step_status()["report"] == "done"
    _dispose(w)


def test_auto_plan_fills_the_settings(window, cells_dataset, monkeypatch):
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    monkeypatch.setenv("VEXEL_HOME", str(cells_dataset.parent / "vexel-home-gui"))
    window.open_path(cells_dataset / "droplets.ome.tif")
    window.cells_check.setChecked(False)
    window.goal_edit.setText("数每个液滴里的细胞")
    shown = []
    window.confirm_plan = lambda dialog: shown.append(dialog) or True
    assert window.auto_plan()
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: None if window.planning() else loop.quit())
    poll.start(30)
    loop.exec()
    poll.stop()
    assert window.warnings == []
    plan = window.last_plan
    assert plan.status == "ready" and plan.planner == "rules"
    assert shown and shown[0].accept_btn.isEnabled()
    assert window.cells_check.isChecked() and window.recipe_name() == "droplet_encapsulation"
    assert "自动规划" in window.status.text()
    window.cells_check.setChecked(False)


def test_model_settings_dialog_saves_the_choice(app, tmp_path, monkeypatch):
    from vexel.agent import models
    from vexel.ui.model_settings import ModelSettingsDialog

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    monkeypatch.setenv("VEXEL_PREVIEW", "1")  # 0.8: the settings dialog and cloud tiers are a preview
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("VEXEL_OFFLINE", raising=False)
    dialog = ModelSettingsDialog()
    dialog.provider.setCurrentIndex(dialog.provider.findData("gemini"))
    assert "GEMINI_API_KEY" in dialog.key_label.text() and "未设置" in dialog.key_label.text()
    assert dialog.model_edit.text() == models.COMPATIBLE["gemini"]["model"]
    assert dialog.test() is False and "不可用" in dialog.result.text()
    dialog.model_edit.setText("gemini-2.5-pro")
    dialog.save()
    cfg = models.load_config()
    assert cfg["order"] == ["gemini", "rules"] and cfg["gemini"]["model"] == "gemini-2.5-pro"
    dialog.provider.setCurrentIndex(dialog.provider.findData("rules"))
    assert not dialog.model_edit.isEnabled()
    _dispose(dialog)


def test_export_bugreport_from_the_window(window, tmp_path):
    import zipfile

    out = window.export_bugreport(tmp_path / "bug.zip")
    assert out.exists() and "environment.json" in zipfile.ZipFile(out).namelist()
    assert "诊断包已保存" in window.status.text()


def test_batch_window_runs_a_folder(window, tmp_path):
    import pandas as pd

    from vexel.synthetic.droplets import DropletSynthConfig, write_dataset

    for g, d in (("A", 50.0), ("B", 64.0)):
        for k in range(2):
            write_dataset(tmp_path / "data" / g / f"chip{k}", DropletSynthConfig(n_frames=100, height=128, width=384, diameter_mean_um=d, seed=k))
    window.pixel_edit.setText("2.0")
    assert window.open_batch()
    bw = window.batch_window
    bw.warnings = []
    bw.warn = lambda title, text: bw.warnings.append((title, text))
    assert bw.load_folder(tmp_path / "data") == 4
    assert [bw._cell(i, 1) for i in range(4)] == ["A", "A", "B", "B"]
    bw.table.item(3, 2).setText("chip0")  # B's two files are one chip: averaged into one replicate
    design = bw.save_design(tmp_path / "design.csv")
    saved = pd.read_csv(design, encoding="utf-8-sig")
    assert list(saved["replicate"]) == ["chip0", "chip1", "chip0", "chip0"] and set(saved["pixel_size_um"]) == {2.0}
    bw.out_edit.setText(str(tmp_path / "out"))
    assert bw.start()
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: None if bw.is_running() else loop.quit())
    poll.start(30)
    loop.exec()
    poll.stop()
    assert bw.warnings == [] and bw.result is not None and bw.result.n_ok == 4
    assert [bw._cell(i, 5) for i in range(4)] == ["完成"] * 4
    assert bw.report_btn.isEnabled() and "完成：4 / 4" in bw.status.text()
    units = pd.read_csv(tmp_path / "out" / "replicates.csv")
    assert len(units) == 3  # A: two chips; B: one chip
    window.batch_window = None
    _dispose(bw)


# -- module launcher ------------------------------------------------------------------------------


def test_launcher_routes_files_and_switches_modules(app, droplet_dataset, tmp_path, monkeypatch):
    import tifffile
    from qtpy.QtCore import QSettings

    from vexel.ui import launcher
    from vexel.ui.main_window import MainWindow
    from vexel.ui.sem_window import SemWindow

    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    QSettings().setValue("skip_launcher", "false")
    w = launcher.Launcher()
    assert all(w.buttons[m].isEnabled() for m in ("droplet", "sem", "fluo"))  # all ready (SEM since 0.8.0b1, fluorescence since 2026-12-08)
    _dispose(w)

    # a recording opens the droplet module directly, with the module menu added
    win = launcher.start(droplet_dataset / "droplets.ome.tif")
    assert isinstance(win, MainWindow) and win.path is not None and win._module_menu is not None
    titles = [a.text() for a in win._module_menu.actions()]
    assert "微流控液滴" in titles and "SEM 扫描电镜" in titles
    assert "荧光细胞" in titles and not [t for t in titles if "开发中" in t]  # every module ready (fluorescence since 2026-12-08)
    assert QSettings().value("last_module") == "droplet"

    # a module that does not exist: the launcher explains, no error
    shown = launcher.start(module_id="nothing")
    assert isinstance(shown, launcher.Launcher)
    _dispose(shown)

    # an SEM image opens the SEM window without any preview switch, and it recognises the vendor
    sem = tmp_path / "s.tif"
    tifffile.imwrite(sem, np.zeros((64, 80), np.uint8), extratags=[(34682, "s", 0, "[Scan]\r\nPixelWidth=2e-09\r\n", True)])
    sw = launcher.start(sem)
    assert isinstance(sw, SemWindow) and "开发中" not in sw.windowTitle()
    sw._thread.wait(30000)  # calibration runs off the UI thread
    QCoreApplication.processEvents()
    assert "Thermo Fisher" in sw.meta.text() and "2 nm" in sw.pixel.text()

    # "skip the launcher" opens the last module
    QSettings().setValue("skip_launcher", "true")
    again = launcher.start()
    assert isinstance(again, SemWindow)
    QSettings().setValue("skip_launcher", "false")
    for x in (win, sw, again):
        _dispose(x)
    launcher._open_windows.clear()


def test_sem_window_calibrates_confirms_and_takes_manual_input(app, tmp_path, monkeypatch):
    from vexel.packs.sem import calibrate as semcal
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    meta = tmp_path / "hitachi.tif"
    write_sem(meta, "hitachi", pixel_size=4.96e-9, rows=300, cols=400)
    w = SemWindow()
    assert w.open_path(meta, wait=True)
    assert "4.96 nm" in w.pixel.text() and "已确认" in w.state.text() and not w.banner.button.isVisibleTo(w)
    assert "Hitachi" in w.meta.text() and "信息栏" in w.detail_info.info_text()  # the full checks behind the ⓘ
    assert len(w.view.overlay) >= 1  # the shaded data bar

    plain = tmp_path / "plain.tif"
    truth = write_sem(plain, "plain", pixel_size=2e-9, rows=300, cols=600)
    w.open_path(plain, wait=True)
    if w.cal.ok:  # OCR installed: read from the bar, to be confirmed by the person
        assert w.cal.pixel_size == pytest.approx(truth.pixel_size, rel=0.01) and w.banner.button.isVisibleTo(w) and not w.confirm_btn.isVisibleTo(w)
        w._confirm()
        assert w.cal.confirmed and semcal.load(w.cal.sha256).confirmed and not w.banner.button.isVisibleTo(w)
    else:
        assert "未标定" in w.pixel.text()

    # manual: two clicks on the scale bar's ends, then its length
    assert w.apply_manual(bar_length="200nm", bar_px=100.0)
    assert w.cal.source == "manual" and "2 nm" in w.pixel.text()
    assert w.apply_manual(pixel_size="3 nm") and semcal.load(w.cal.sha256).pixel_size == pytest.approx(3e-9)
    monkeypatch.setattr("vexel.ui.sem_window.QMessageBox.warning", lambda *a: None)
    assert not w.apply_manual(pixel_size="3")  # no unit: refused
    _dispose(w)


def test_sem_window_measures_edits_undoes_exports_and_restores(app, tmp_path, monkeypatch):
    from qtpy.QtCore import QPointF

    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    path = tmp_path / "t.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    w = SemWindow()
    w.open_path(path, wait=True)
    assert w.ms is not None and not w.ms.items and all(a.isEnabled() for a in w.tool_actions.values())

    # draw with the canvas the way a person does: a two-click line
    w.set_tool("line")
    w.view._add_point(QPointF(10, 10))
    w.view._add_point(QPointF(110, 10))
    assert [i.kind for i in w.ms.items] == ["line"] and "250 nm" in w.table.item(0, 2).text()
    # a polygon closed with Enter, a count, a profile with the panel's settings
    w.set_tool("polygon")
    for x, y in [(200, 50), (260, 50), (260, 90)]:
        w.view._add_point(QPointF(x, y))
    w.view.finish()
    w.category.setCurrentText("缺陷")
    w.set_tool("point")
    for x, y in [(30, 200), (40, 210)]:
        w.view._add_point(QPointF(x, y))
    w.set_tool("pan")  # leaving the count tool ends the count
    w.edge_method.setCurrentIndex(1)
    w.add_measurement("profile", [[10, 250], [390, 250]])
    assert [i.kind for i in w.ms.items] == ["line", "polygon", "point", "profile"]
    assert w.ms.items[2].category == "缺陷" and w.ms.items[3].params["method"] == "gradient"
    assert w.profile_plot.isVisibleTo(w)  # the new profile is selected and plotted

    # edit: drag the line's end, rename it, delete the polygon; undo and redo
    w._point_moved(1, 1, 210.0, 10.0)
    assert "500 nm" in w.table.item(0, 2).text()
    w.table.item(0, 3).setText("gate")
    assert w.ms.get(1).name == "gate"
    w._select(2)
    w.delete_selected()
    assert [i.id for i in w.ms.items] == [1, 3, 4]
    w.undo()
    assert [i.id for i in w.ms.items] == [1, 2, 3, 4]
    w.redo()
    assert [i.id for i in w.ms.items] == [1, 3, 4]
    w.tilt_on.setChecked(True)
    w.tilt.setValue(60)
    assert w.ms.scale.tilt == 60

    # exports
    for name in ("m.xlsx", "m.csv", "m.png", "m.svg", "m.json"):
        assert w.export(tmp_path / name)[0].is_file()
    _dispose(w)

    # reopening the image restores its measurements (kept by the file's SHA-256)
    w2 = SemWindow()
    w2.open_path(path, wait=True)
    assert [i.id for i in w2.ms.items] == [1, 3, 4] and w2.ms.get(1).name == "gate" and w2.tilt_on.isChecked()
    assert w2.table.rowCount() == 3
    _dispose(w2)


def test_sem_window_processes_compares_averages_and_restores(app, tmp_path, monkeypatch):
    import tifffile
    from qtpy.QtCore import Qt

    from vexel.packs.sem.calibrate import load_image
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    path = tmp_path / "t.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    w = SemWindow()
    w.open_path(path, wait=True)
    assert w.result is not None and w.add_step_btn.isEnabled() and not w.export_proc_btn.isEnabled()
    before = w.result.analysis.copy()
    crop = w.cal.crop_rows

    # steps: corrections go before display steps whatever the order of adding
    w.add_step("contrast", gamma=0.8)
    w.add_step("line_level")
    w.add_step("background", method="gaussian")
    assert [s.op for s in w.ms.processing.steps] == ["line_level", "background", "contrast"]
    assert w.steps.count() == 3 and w.steps.currentRow() == 1 and "高斯" in w.params_box.findChildren(type(w.edge_method))[0].currentText()
    assert not np.allclose(w.result.analysis[:crop], before[:crop])
    assert np.array_equal(w.result.analysis[crop:], before[crop:])  # the data bar is untouched
    w.move_step(1, 1)  # a correction cannot move after a display step
    assert [s.op for s in w.ms.processing.steps] == ["line_level", "background", "contrast"]
    w.move_step(1, -1)
    assert [s.op for s in w.ms.processing.steps] == ["background", "line_level", "contrast"]
    w.set_step_params(1, direction="columns")
    assert w.ms.processing.steps[1].params["direction"] == "columns"
    w.steps.item(2).setCheckState(Qt.CheckState.Unchecked)
    assert not w.ms.processing.steps[2].enabled
    w.undo()
    assert w.ms.processing.steps[2].enabled and w.steps.item(2).checkState() == Qt.CheckState.Checked
    w.remove_step(2)
    assert [s.op for s in w.ms.processing.steps] == ["background", "line_level"]
    assert w.export_proc_btn.isEnabled()
    # the parameter form edits the selected step
    w.steps.setCurrentRow(1)
    w._param_widgets["keep"][1].setValue(25.0)
    w._apply_params()
    assert w.ms.processing.steps[1].params["keep"] == 25.0

    # the before/after view and the saturation mask
    w.set_compare(True, 0.3)
    assert w.view.curtain.active() and w.view.curtain._items[0].pixmap().width() == 120  # the original left of 0.3
    w.set_compare(False)
    assert not w.view.curtain.active() and not w.view.curtain._items
    w.set_saturation(enabled=False)
    assert w.result.mask is None and "未标记" in w.sat_info.text()
    w.set_saturation(enabled=True)
    assert w.result.mask is not None

    # measurements use the corrected image; the record keeps the chain
    w.add_measurement("profile", [[10, 150], [390, 150]])
    sheets = __import__("openpyxl").load_workbook(w.export(tmp_path / "m.xlsx")[0]).sheetnames
    assert "图像处理" in sheets

    # the processed image opens calibrated
    out = w.export_processed(tmp_path / "p.tif")
    assert out.is_file() and "vexel" in tifffile.TiffFile(out).pages[0].description
    _dispose(w)
    w3 = SemWindow()
    w3.open_path(out, wait=True)
    assert w3.cal.ok and w3.cal.pixel_size == pytest.approx(2.5e-9) and w3.cal.crop_rows == crop
    _dispose(w3)

    # reopening the original restores the chain
    w2 = SemWindow()
    w2.open_path(path, wait=True)
    assert [s.op for s in w2.ms.processing.steps] == ["background", "line_level"] and w2.steps.count() == 2
    # multi-frame averaging: a second frame shifted by 2 pixels
    img = load_image(path)
    frame2 = tmp_path / "t2.tif"
    shifted = img.copy()
    shifted[:crop] = np.roll(img[:crop], 2, axis=1)
    tifffile.imwrite(frame2, shifted)
    info = w2.average_with([frame2], tmp_path / "avg.tif")
    assert info is not None and info["frames"] == 2
    assert abs(info["shifts"][1][1] + 2) < 0.1 and abs(info["shifts"][1][0]) < 0.1
    assert w2.path.name == "avg.tif" and w2.cal.ok and w2.cal.pixel_size == pytest.approx(2.5e-9)
    _dispose(w2)


def test_sem_window_runs_slow_processing_in_the_background(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    path = tmp_path / "t.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    w = SemWindow()
    w.open_path(path, wait=True)
    w._sync = False  # as when a person opens the image
    before = w.result
    w.add_step("denoise")  # non-local means: slow, runs in the background
    assert w._proc_thread is not None and w.result is before and "处理中" in w.sat_info.text()
    w.add_step("contrast")  # changed meanwhile: the chain then in force runs next
    assert w.wait_processing() and w.wait_processing()
    assert w.result is not before and w._result_key == w.ms.processing.model_dump_json()
    assert not __import__("numpy").array_equal(w.result.analysis, before.analysis)
    # exports wait for the current chain
    w.set_step_params(0, strength=2.0)
    out = w.export(tmp_path / "m.xlsx")
    assert out[0].is_file() and w._result_key == w.ms.processing.model_dump_json()
    w.wait_processing()
    _dispose(w)


def test_sem_window_automatic_measurements(app, tmp_path, monkeypatch):
    import tifffile

    from vexel.packs.sem import calibrate as C
    from vexel.synthetic.sem import rough_lines
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    img, truth = rough_lines(rows=300, cols=400, seed=1)
    path = tmp_path / "lines.tif"
    tifffile.imwrite(path, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
    C.save(C.manual(path, pixel_size=1.5e-9).confirm())
    w = SemWindow()
    w.open_path(path, wait=True)
    assert not w.run_btn.isEnabled() and w.auto_list.count() == 0  # nothing to run before a method is picked
    w.choose_method("lines")
    assert w.run_btn.isEnabled()

    # a region drawn the way a person does: two clicks with the region tool
    w.set_tool("region")
    assert w.tabs.currentIndex() == TAB_AUTO
    from qtpy.QtCore import QPointF

    w.view._add_point(QPointF(5, 10))
    w.view._add_point(QPointF(390, 290))
    assert w._pending_region == [5, 10, 390, 290] and w.view._region_item is not None
    an = w.run_analysis("lines")
    assert an is not None and an.error is None and w.ms.analyses[0].region == [5, 10, 390, 290]
    assert an.value("cd_mean") == pytest.approx(truth["width"] * 1.5e-9, rel=0.02)
    assert w.auto_list.count() == 1 and w.auto_list.currentRow() == 0 and w.auto_table.rowCount() == an.value("lines")
    assert "线宽 CD" in w.auto_summary.text() and len(w.view._auto) > 10 and w._pending_region is None
    # a second one on the whole image, with a setting; undo and redo
    w.run_analysis("lines", None, average=3)
    assert [a.params for a in w.ms.analyses] == [{}, {"average": 3}] and w.auto_list.currentRow() == 1
    w.undo()
    assert len(w.ms.analyses) == 1 and w.auto_list.count() == 1
    w.redo()
    assert len(w.ms.analyses) == 2
    w.auto_list.setCurrentRow(0)
    w._delete_analysis()
    assert [a.id for a in w.ms.analyses] == [2]
    # selecting a measurement shows its method and settings; a changed setting re-runs it at once
    w.auto_list.setCurrentRow(0)
    assert w.recipe.currentData() == "lines" and w._auto_widgets["average"][1].value() == 3
    w._auto_widgets["average"][1].setValue(2)
    assert "1" in w.advanced_btn.text() and w._auto_labels["average"].text().startswith("●")
    w._live_timer.stop()
    w._live_apply()
    assert w.ms.analyses[0].params == {"average": 2}
    w.reset_params()
    assert w.ms.analyses[0].params == {} and not w.reset_params_btn.isEnabled()
    w.undo()
    assert w.ms.analyses[0].params == {"average": 2}
    # exports and reopening
    sheets = __import__("openpyxl").load_workbook(w.export(tmp_path / "m.xlsx")[0]).sheetnames
    assert "自动测量" in sheets and "自动测量对象" in sheets
    assert w.export(tmp_path / "m.png")[0].is_file()
    _dispose(w)
    w2 = SemWindow()
    w2.open_path(path, wait=True)
    assert [a.id for a in w2.ms.analyses] == [2] and w2.auto_list.count() == 1 and w2.analyses[0].value("lines") >= 8
    _dispose(w2)


def test_sem_window_materials_chart_pooling_and_report(app, tmp_path, monkeypatch):
    import openpyxl
    import tifffile

    from vexel.packs.sem import calibrate as C
    from vexel.synthetic.sem import fibre_mat, particle_field
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    paths = []
    for k in range(3):
        img, _ = particle_field(rows=250, cols=300, n=20, seed=k, touching=0.0)
        p = tmp_path / f"p{k}.tif"
        tifffile.imwrite(p, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
        C.save(C.manual(p, pixel_size=2e-9).confirm())
        paths.append(p)
    w = SemWindow()
    w.open_path(paths[0], wait=True)
    an = w.run_analysis("particles")
    assert an.error is None and "class" in an.objects.columns
    from vexel.ui.workflow import TAB_RESULTS
    w.tabs.setCurrentIndex(TAB_RESULTS)  # the results are on ④ 结果 (12-21)
    w.details_section.set_open(True)  # the table and the distribution are under 详细结果
    w.show_page("charts")  # the chart is in the image area's 图表 (UI8)
    assert w.auto_chart.isVisibleTo(w) and w.auto_chart.xq.currentData().startswith("eq_diameter")
    for i in range(w.auto_chart.scale.count()):  # linear, log, log-log draw without errors
        w.auto_chart.scale.setCurrentIndex(i)
    w.auto_chart.weight.setCurrentIndex(1)
    w.auto_chart.yq.setCurrentIndex(w.auto_chart.yq.findData("circularity"))
    w.auto_chart.grab()
    assert w.pool_btn.isEnabled()
    table, per = w.pool_files(paths[1:])
    assert len(per) == 3 and table.iloc[0]["images"] == 3 and table.iloc[0]["objects"] == sum(len(a.objects) for _, a, _ in per)
    assert "合并统计" in openpyxl.load_workbook(w.save_pool(tmp_path / "pool.xlsx", table, per)).sheetnames
    out = w.export(tmp_path / "r.html")[0]
    assert out.suffix == ".html" and "<svg" in out.read_text(encoding="utf-8")
    # fibres: the chart shows the centre-line samples
    img, _ = fibre_mat((300, 300), n=6, seed=1)
    fp = tmp_path / "f.tif"
    tifffile.imwrite(fp, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
    C.save(C.manual(fp, pixel_size=2e-9).confirm())
    w.open_path(fp, wait=True)
    an = w.run_analysis("fibres")
    assert an.error is None and an.value("segments") > 3 and w.auto_chart.weights is not None
    assert "angle (°)" in w.auto_chart.columns
    _dispose(w)


def test_sem_window_auto_plan(app, tmp_path, monkeypatch):
    import tifffile

    from vexel.packs.sem import calibrate as C
    from vexel.synthetic.sem import hole_array
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    img, _ = hole_array(seed=1)
    path = tmp_path / "holes.tif"
    tifffile.imwrite(path, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
    C.save(C.manual(path, pixel_size=2e-9).confirm())
    w = SemWindow()
    w.open_path(path, wait=True)
    assert w.plan_btn.isEnabled()
    # declined: nothing enters the record
    plan = w.auto_plan(accept=False)
    assert plan.recipe == "holes" and plan.status == "ready" and not w.ms.analyses and "接触孔" in w.plan_card.title.text()
    # accepted: the measurement is added, selected and shown; one undo removes it
    w.goal.setText("孔径")
    plan = w.auto_plan(accept=True)
    assert [a.recipe for a in w.ms.analyses] == ["holes"] and w.ms.analyses[0].name == "自动规划"
    assert w.tabs.currentIndex() == TAB_AUTO and w.auto_list.currentRow() == 0 and w.analyses[0].value("holes") == 77
    w.undo()
    assert not w.ms.analyses
    # in the background, as a person uses it
    w._sync = False
    w.auto_plan(accept=True)
    assert w._plan_thread is not None and not w.plan_btn.isEnabled()
    from qtpy.QtCore import QCoreApplication, QElapsedTimer, QThread

    t = QElapsedTimer()
    t.start()
    while w._plan_thread is not None and t.elapsed() < 60000:
        QCoreApplication.processEvents()
        QThread.msleep(10)
    assert w._plan_thread is None and len(w.ms.analyses) == 1 and w.plan_btn.isEnabled()
    _dispose(w)


def test_gui_preview_flag_opens_preview_modules(app, monkeypatch):
    from vexel.ui import app as gui_app
    from vexel.ui import launcher

    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    seen = {}
    monkeypatch.setattr(launcher, "start", lambda path, module: seen.update(path=path, module=module, preview=launcher.preview_enabled()))
    monkeypatch.setattr(type(app), "exec", lambda self: 0)
    assert gui_app.main(["--module", "sem", "--preview"]) == 0
    assert seen == {"path": None, "module": "sem", "preview": True}


def test_sem_window_writes_a_diagnostics_bundle(app, tmp_path, monkeypatch):
    import zipfile

    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    path = tmp_path / "s.tif"
    write_sem(path, "thermo", pixel_size=2.5e-9, rows=300, cols=400)
    w = SemWindow()
    assert not w.bug_act.isEnabled()
    w.open_path(path, wait=True)
    assert w.bug_act.isEnabled()
    w.add_measurement("line", [[20, 20], [200, 40]])
    out = w.bugreport(tmp_path / "d.zip", "test")
    with zipfile.ZipFile(out) as zf:
        assert any(n.endswith("measurements.json") for n in zf.namelist()) and not any(n.endswith(".tif") for n in zf.namelist())
    _dispose(w)


def test_sem_window_examples_methods_and_batch(app, tmp_path, monkeypatch):
    import tifffile
    from scipy import ndimage as ndi

    from vexel.packs.sem import calibrate as C
    from vexel.packs.sem import methods
    from vexel.synthetic import sem as S
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    rng = np.random.default_rng(1)
    big = [(float(x), float(y), 30.0) for x, y in [(100, 100), (250, 120), (420, 100), (580, 140), (150, 330), (380, 350), (560, 360)]]
    paths = []
    for k in range(3):
        specks = [(float(rng.uniform(0, 700)), float(rng.uniform(0, 500)), float(rng.uniform(2.0, 3.5))) for _ in range(250)]
        cov = np.clip(S._disks(500, 700, big) + S._disks(500, 700, specks), 0, 1)
        img = ndi.gaussian_filter(0.25 + 0.55 * cov, 1.0) + rng.normal(0, 0.03, cov.shape)
        p = tmp_path / f"m{k}.tif"
        tifffile.imwrite(p, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
        C.save(C.manual(p, pixel_size=1e-9).confirm())
        paths.append(p)
    w = SemWindow()
    w.open_path(paths[0], wait=True)
    an = w.run_analysis("particles")
    assert an.value("particles") > 20 and w.example_btn.isEnabled() and not w.tune_btn.isEnabled()
    # examples: two particles, three specks the default settings count
    from vexel.packs.sem.examples import inside

    w.example_btn.setChecked(True)
    assert w.tabs.currentIndex() == TAB_AUTO and w.view.tool == "example"
    w._shape_done("example_yes", [[100, 100]])
    w._shape_done("example_yes", [[150, 330]])
    specks_in = [(x, y) for x, y in zip(an.objects["x"] / 1e-9, an.objects["y"] / 1e-9) if all(np.hypot(x - bx, y - by) > 40 for bx, by, _ in big)][:3]
    assert all(inside(an, specks_in))
    for x, y in specks_in:
        w._shape_done("example_no", [[x, y]])
    assert "这个 2" in w.example_info.text() and "不是这个 3" in w.example_info.text() and w.tune_btn.isEnabled()
    cands = w.tune_examples(choose=0)
    assert cands and cands[0].agrees
    best = w.analyses[0]
    assert best.value("d50_n") == pytest.approx(60e-9, rel=0.03) and w.ms.analyses[0].params and not w.example_btn.isChecked()
    assert w.example_info.text() == ""
    w.undo()
    assert w.ms.analyses[0].params == {}
    w.redo()
    # the candidates dialog draws thumbnails without error
    w._shape_done("example_yes", [[100, 100]])
    res = w._processed(block=True)
    assert not w._thumbnail(cands[0], res).isNull()
    w.clear_examples()
    # a saved method, applied automatically to the next image, and a batch
    m = w.save_method("大颗粒")
    assert m.params == w.ms.analyses[0].params and w.method_box.currentData() == "大颗粒"
    w.method_auto.setChecked(True)
    assert methods.auto().name == "大颗粒" and "自动套用" in w.method_box.currentText()
    w.open_path(paths[1], wait=True, plan=True)
    assert w.ms.analyses == [] and not w.plan_card.isVisibleTo(w)  # opening never runs a method (2026-12-07)
    w.apply_method("大颗粒")  # the person applies it
    assert [a.name for a in w.ms.analyses] == ["大颗粒"]
    assert w.analyses[0].value("d50_n") == pytest.approx(60e-9, rel=0.03)
    results = w.batch_files(paths)
    assert len(results) == 3 and all(r.status == "ok" for r in results)
    w.method_auto.setChecked(False)
    assert methods.auto() is None
    _dispose(w)


def test_sem_window_plan_card_banner_and_panel(app, tmp_path, monkeypatch):
    import tifffile
    from qtpy.QtWidgets import QScrollArea

    from vexel.packs.sem import calibrate as C
    from vexel.synthetic.sem import hole_array, write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    img, _ = hole_array(seed=1)
    path = tmp_path / "holes.tif"
    tifffile.imwrite(path, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
    C.save(C.manual(path, pixel_size=2e-9).confirm())
    w = SemWindow()
    w.show()
    # opening recommends a method (offline recognition): its tile is tagged 推荐 but nothing is selected
    # or previewed until the person picks a method; the language-model planning side is no longer in the window
    w.open_path(path, wait=True)
    w.recommend()
    app.processEvents()
    assert not w.seg_ai.isVisible() and not w.seg_ai_btn.isVisible() and not w.plan_card.isVisibleTo(w)
    assert w.recommended == "holes" and w.recipe_tile["holes"].property("recommended") and not w.recipe_tile["holes"].isChecked() and not w._method_chosen
    assert "推荐" in w.recipe_tile["holes"].toolTip() and not w.recipe_tile["particles"].property("recommended")
    # in the window (not synchronous) the recognition runs on a worker thread: the call returns at once,
    # the tile is tagged when it is done; a result for an image no longer shown is dropped
    import time

    w._sync = False
    assert w.recommend() is None and w.recommended is None
    t0 = time.monotonic()
    while w.recommended is None and time.monotonic() - t0 < 30:
        app.processEvents()
    assert w.recommended == "holes" and w.recipe_tile["holes"].property("recommended")
    assert w.recommend() is None
    w._rec_token += 1  # as opening another image does
    t0 = time.monotonic()
    while any(t.isRunning() for t, _ in w._rec_jobs) and time.monotonic() - t0 < 30:
        app.processEvents()
    for _ in range(5):
        app.processEvents()
    assert w.recommended is None and not w.recipe_tile["holes"].property("recommended")
    w._sync = True
    w.recommend()
    # planning still works from code (the command line and scripts): accepting records the measurement
    w.auto_plan(wait=True)
    w._decide_plan("accept")
    assert [a.recipe for a in w.ms.analyses] == ["holes"]
    # a record with measurements keeps its method
    w.open_path(path, wait=True)
    assert len(w.ms.analyses) == 1
    # the switch is remembered
    w.autoplan_on.setChecked(False)
    from vexel.ui.sem_window import _config

    assert _config()["sem_autoplan"] is False
    # calibration banner: confirmed, waiting for a person, none
    assert w.banner.isVisibleTo(w) and "nm" in w.banner.text.text() and not w.banner.button.isVisibleTo(w)
    bar = tmp_path / "bar.tif"
    write_sem(bar, "plain", pixel_size=2e-9, rows=300, cols=600)
    w.open_path(bar, wait=True)
    if w.cal.ok:  # OCR installed: read from the data bar, to be confirmed by a person
        assert w.cal.needs_confirmation and w.banner.button.isVisibleTo(w) and "待确认" in w.banner.text.text()
        w.banner.button.click()
        assert w.cal.confirmed and not w.banner.button.isVisibleTo(w)
    plain = tmp_path / "plain.tif"
    tifffile.imwrite(plain, np.zeros((64, 80), np.uint8))
    w.open_path(plain, wait=True)
    assert not w.cal.ok and w.banner.button.isVisibleTo(w)
    w.banner.button.click()
    assert w.tabs.currentIndex() == TAB_CALIBRATION
    # no page is wider than the side bar (a hidden page keeps its old size: show each one, then look)
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        for _ in range(3):
            app.processEvents()
        sc = w.tabs.widget(i)
        assert isinstance(sc, QScrollArea) and sc.viewport().width() <= sc._most
        assert sc.widget().minimumSizeHint().width() <= sc.viewport().width() + 1, sc
    _dispose(w)


def test_sem_window_3d_tab_is_a_preview(app, tmp_path, monkeypatch):
    """0.8: tilt 3D is deferred to the next phase - its tab only shows in preview mode."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_3D, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=200, cols=300)
    w = SemWindow()
    assert w.open_path(p, wait=True)
    assert not w.tabs.isTabVisible(TAB_3D)
    _dispose(w)
    monkeypatch.setenv("VEXEL_PREVIEW", "1")
    w = SemWindow()
    assert w.tabs.isTabVisible(TAB_3D)
    _dispose(w)


def test_sem_window_tilt_3d(app, tmp_path, monkeypatch):
    import tifffile

    from vexel.packs.sem import calibrate as C
    from vexel.synthetic import sem as S
    from vexel.ui.sem_window import TAB_3D, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    z = S.height_map("steps", seed=1)
    tex = S.surface_texture(*z.shape, seed=2)
    paths = []
    for i, t in enumerate((-5, 5)):
        p = tmp_path / f"v{i}.tif"
        tifffile.imwrite(p, (np.clip(S.tilt_view(z, tex, t, seed=i), 0, 1) * 65535).astype(np.uint16))
        C.save(C.manual(p, pixel_size=2e-9).confirm())
        paths.append(p)
    w = SemWindow()
    w.open_path(paths[0], wait=True)
    assert not w.tilt_run_btn.isEnabled() and w.tilt_table.rowCount() == 0
    w.add_tilt_views([paths[1]], tilts=[5.0])
    assert w.tabs.currentIndex() == TAB_3D and w.tilt_table.rowCount() == 2 and w.tilt_run_btn.isEnabled()
    assert w.ms.tilt3d.views[0].file == "v1.tif"  # kept relative to the reference image
    w.tilt_table.cellWidget(0, 1).setValue(-5.0)  # the reference's tilt, typed in the table
    assert w.ms.tilt3d.reference_tilt == -5.0
    res = w.run_tilt3d(wait=True)
    assert res is not None and res.hm.valid.mean() > 0.9 and res.hm.pixel_size == pytest.approx(2e-9)
    assert w.tilt_show.currentData() == "height" and "高度范围" in w.tilt_info.text()
    # a step (two terraces 20 px = 40 nm apart) and a height profile
    rows, cols = z.shape
    w.add_step_height([5, 20, 57, rows - 20], [288, 20, cols - 5, rows - 20])
    w.add_height_profile([10, rows / 2], [cols - 10, rows / 2])
    st = w.tilt_result.steps[0]
    assert st["step"] == pytest.approx(40e-9, rel=0.05) and "台阶 1" in w.tilt_info.text() and w.height_plot.isVisibleTo(w)
    assert w.tilt_result.profiles[0]["roughness"]["Ra"] > 0 and "Ra" in w.tilt_info.text()
    w.tilt_cutoff.setValue(100.0)  # λc 100 nm
    assert w.ms.tilt3d.cutoff == pytest.approx(100e-9) and w.tilt_result.profiles[0]["roughness"]["cutoff"] == pytest.approx(100e-9)
    # the drawing tools: a profile by two clicks, a step by two boxes
    from qtpy.QtCore import QPointF

    w.set_tool("hprofile")
    w.view._add_point(QPointF(20, 30))
    w.view._add_point(QPointF(300, 30))
    assert len(w.ms.tilt3d.profiles) == 2
    w._start_step()
    for x, y in [(5, 20), (57, 200), (288, 20), (370, 200)]:
        w.view._add_point(QPointF(x, y))
    assert len(w.ms.tilt3d.steps) == 2 and w.tilt_result.steps[1]["step"] == pytest.approx(40e-9, rel=0.05)
    # display modes and exports
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("confidence"))
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("image"))
    for name in ("h.tif", "h.stl", "h.obj", "h.png", "h.csv"):
        assert w.export_tilt(tmp_path / name).is_file()
    assert "三维" in __import__("openpyxl").load_workbook(w.export(tmp_path / "m.xlsx")[0]).sheetnames
    # 3D and red-cyan stereo in the image area (2026-12-19), only on the 三维 page
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("surface"))
    assert w.image_stack.currentWidget() is w.surface_view and w.tilt3d_row.isVisibleTo(w) and not w.tilt_swap.isVisibleTo(w)
    sv = w.surface_view
    a0 = sv.azimuth
    sv.turn(30, 10, fine=True)
    sv.stretch(2.0)
    assert sv.azimuth == pytest.approx((a0 + 30) % 360) and sv.exaggeration == 2.0 and sv._picture is not None
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("stereo_tilt"))
    left, right = sv.stereo_pair()
    assert left.shape == right.shape and left.ndim == 2 and sv._picture.shape[2] == 3
    w.tilt_swap.setChecked(True)
    assert sv.stereo_pair()[0] is right
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("stereo_height"))
    assert sv._picture is not None and sv._picture.ndim == 3
    for name, kind in (("v.png", "view"), ("a.png", "anaglyph"), ("p.png", "pair"), ("w.gif", None), ("m.glb", None)):
        out = w.export_tilt(tmp_path / name, kind)
        assert out.is_file() and out.stat().st_size > 1000, name
    assert (tmp_path / "m.glb").read_bytes()[:4] == b"glTF"
    w.jump_workflow(__import__("vexel.ui.workflow", fromlist=["WorkflowStep"]).WorkflowStep.MEASURE)
    assert w.image_stack.currentWidget() is w.view  # other steps show the micrograph
    w.tabs.setCurrentIndex(TAB_3D)
    assert w.image_stack.currentWidget() is w.surface_view
    w.tilt_show.setCurrentIndex(w.tilt_show.findData("image"))
    assert w.image_stack.currentWidget() is w.view
    # changed settings are flagged until rebuilt; undo restores
    w.tilt_table.cellWidget(1, 1).setValue(6.0)
    assert "已改变" in w.tilt_info.text()
    w.undo()
    assert w.ms.tilt3d.views[0].tilt == 5.0
    _dispose(w)
    # the record keeps the reconstruction's recipe; reopening rebuilds it on request
    w2 = SemWindow()
    w2.open_path(paths[0], wait=True)
    assert w2.ms.tilt3d is not None and len(w2.ms.tilt3d.steps) == 2 and w2.tilt_result is None
    assert w2.run_tilt3d(wait=True).steps[0]["step"] == pytest.approx(40e-9, rel=0.05)
    _dispose(w2)


def test_sem_window_in_english(tmp_path):
    """Every visible text of the SEM window, used on every tab, is English (none left in Chinese)."""
    import subprocess
    import sys

    helper = Path(__file__).parent / "helpers" / "sem_english_ui.py"
    r = subprocess.run([sys.executable, "-W", "ignore", str(helper), str(tmp_path)], capture_output=True, text=True, timeout=900)
    left = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert r.returncode == 0, r.stderr[-2000:]
    assert not left, "\n".join(left[:30])


def test_droplet_window_in_english(tmp_path):
    """Every visible text of the droplet window — preview and run, charts, the review page, the
    live monitor, batch analysis and brush training — is English (UI4)."""
    import os
    import subprocess
    import sys

    helper = Path(__file__).parent / "helpers" / "droplet_english_ui.py"
    env = dict(os.environ, VEXEL_HOME=str(tmp_path / "home"))
    r = subprocess.run([sys.executable, "-W", "ignore", str(helper), str(tmp_path)], capture_output=True, text=True, timeout=900, env=env)
    left = [ln for ln in r.stdout.splitlines() if ln.strip()]
    assert r.returncode == 0, r.stderr[-2000:]
    assert not left, "\n".join(left[:30])


def test_language_setting(tmp_path, monkeypatch):
    from vexel import i18n

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path))
    monkeypatch.delenv("VEXEL_LANG", raising=False)
    i18n.language.cache_clear()
    assert i18n.language() == "zh" and i18n.tr("标定") == "标定"
    i18n.set_language("en")
    assert i18n.language() == "en"
    assert i18n.tr("标定") == "Calibration"
    assert i18n.tr("找到的完整线条少于 2 条") == "Fewer than 2 complete lines found"
    assert i18n.tr("图像识别为“线条与间隔”（把握 0.97）") == 'Image recognised as "lines and spaces" (confidence 0.97)'
    assert i18n.tr("2.5 nm/像素 · 仪器元数据 · 已确认") == "2.5 nm/px · instrument metadata · confirmed"
    assert i18n.tr("Plain English") == "Plain English"
    with pytest.raises(ValueError):
        i18n.set_language("fr")
    i18n.set_language("zh")
    assert i18n.tr("标定") == "标定"


# -- 0.8 phase 1: a simple first screen ---------------------------------------------------


def _visible_controls(w) -> int:
    """Interactive controls a person sees: buttons (toolbar ones too), inputs, visible tabs. The ⓘ
    buttons are not counted: they only show an explanation and change nothing. Nor is the 图层
    panel (decided 2026-12-19): a display panel beside the steps, folded by default in SEM."""
    from qtpy.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QDockWidget, QLineEdit, QSlider, QTabBar, QToolButton

    docks = [d for d in w.findChildren(QDockWidget) if d.objectName() == "layerDock"]

    def in_dock(c) -> bool:  # noqa: ANN001
        return any(d.isAncestorOf(c) or c is d for d in docks)

    n = sum(c.isVisible() and not (isinstance(c, QToolButton) and isinstance(c.parent(), QTabBar)) and c.objectName() != "infoButton"
            and not in_dock(c) for cls in (QAbstractButton, QComboBox, QLineEdit, QAbstractSpinBox, QSlider) for c in w.findChildren(cls))  # fmt: skip
    return n + sum(tb.isTabVisible(i) for tb in w.findChildren(QTabBar) if tb.isVisible() for i in range(tb.count()))


def test_sem_window_shows_what_the_step_needs(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import CORE_TOOLS, TAB_3D, TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_PROCESSING, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    app.processEvents()
    # before an image: only "open"
    assert w.empty_state.isVisible() and not w.tabs.isVisible() and not w.more_btn.isEnabled()  # the drop zone (UI2)
    from qtpy.QtWidgets import QToolBar

    bar_tools = [t for t, a in w.tool_actions.items() if any(a in tb.actions() for tb in w.findChildren(QToolBar))]
    assert set(bar_tools) == set(CORE_TOOLS)
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    assert w.open_path(p, wait=True)
    app.processEvents()
    assert not w.empty_state.isVisible() and w.tabs.isVisible()
    # was 26 before 0.8 (gate 1: at least half fewer); 14 since the five workflow steps replaced the three tabs,
    # 16 with 上一步 / 下一步, 17 with the show/hide-annotations button on the image (asked for in the on-screen trial, 2026-11-30)
    assert _visible_controls(w) <= 23  # 19 with 重做 and 适应窗口 on the toolbar (UI2, 12-22); 20 with 标注 (H), as in every module (UI6);
    # 19 without the 标注 button on the image (UI7); 21 with 图像 | 图表 above the image, as in every module (UI8, decision 2);
    # 23 with the overlay eye and opacity slider on the image, as in every module (12-24)
    # every image opens on ② 预处理 → 标定 (2026-12-07); the data bar is the next page to check
    assert w.tabs.currentIndex() == TAB_CALIBRATION
    w.tabs.setCurrentIndex(TAB_DATABAR)
    assert w.bar_confirm_btn.isVisible() and not w.bar_none_btn.isVisible()
    w.tabs.setCurrentIndex(TAB_CALIBRATION)
    # calibration settled: one "change" button instead of the two ways to calibrate
    assert w.cal_change_btn.isVisible() and not w.pick_btn.isVisible()
    w.cal_change_btn.click()
    assert w.pick_btn.isVisible() and w.size_btn.isVisible()
    # image processing and 3D: only when asked for
    assert not w.tabs.isTabVisible(TAB_PROCESSING) and not w.tabs.isTabVisible(TAB_3D)
    w.processing_act.setChecked(True)
    assert w.tabs.isTabVisible(TAB_PROCESSING) and w.tabs.currentIndex() == TAB_PROCESSING
    w.processing_act.setChecked(False)
    assert not w.tabs.isTabVisible(TAB_PROCESSING)
    # a tool from "更多工具" names itself on the button; tool settings follow the tool
    w.set_tool("profile")
    assert "线剖面" in w.more_btn.text() and w.profile_width.isVisible() and not w.category.isVisible()
    w.set_tool("point")
    assert w.more_btn.text() == "更多工具" and w.category.isVisible() and not w.profile_width.isVisible()
    # automatic measurement: correction, methods and batch appear with a result
    w.tabs.setCurrentIndex(TAB_AUTO)
    app.processEvents()
    assert not w.example_btn.isVisible() and not w.method_save_btn.isVisible() and not w.auto_list.isVisible()
    w.recipe.setCurrentIndex(w.recipe.findData("particles"))
    w.run_analysis()
    app.processEvents()
    # 2026-12-07: the result's details are folded under 详细结果; correcting it is expert mode;
    # both are on ④ 结果 (12-21)
    assert w.improve_btn.isVisible()
    from vexel.ui.workflow import TAB_RESULTS
    w.tabs.setCurrentIndex(TAB_RESULTS)
    app.processEvents()
    assert w.details_section.isVisible() and not w.fix_section.isVisible() and not w.results_empty.isVisible()
    w.details_section.set_open(True)
    assert w.analyses and w.auto_list.isVisible() and w.method_save_btn.isVisible()
    w.advanced_act.setChecked(True)
    w._update_fix_box()
    assert w.fix_section.isVisible() and not w.example_btn.isVisible()  # the correction tools are folded away at first
    w.fix_section.set_open(True)
    assert w.example_btn.isVisible()
    assert not w.batch_btn.isVisible()  # no saved method yet
    _dispose(w)


def test_sem_saturation_is_a_warning_not_a_red_overlay(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=600, cols=800)  # its brightest particles clip
    w = SemWindow()
    w._sync = True
    w.show()
    assert w.open_path(p, wait=True)
    app.processEvents()
    assert not w.sat_show.isChecked() and w.sat_badge.isVisible() and "⚠ 过曝" in w.sat_badge.text()
    w.sat_badge.linkActivated.emit("show")
    assert w.sat_show.isChecked() and not w.sat_badge.isVisible()
    _dispose(w)


def test_droplet_window_asks_only_for_data_first(window, droplet_dataset, app):
    """Before data only the empty image area (打开… · 示例数据) and the greyed steps show (UI4)."""
    window.show()
    app.processEvents()
    assert window.empty_state.isVisible() and not window.step_pages.isVisible() and not window.nav_bar.isVisible()
    assert all(window.steps.is_locked(k) for k in ("prep", "analysis", "results", "report"))
    from qtpy.QtWidgets import QMenu

    menu_items = [a.text() for m in window.menuBar().findChildren(QMenu) for a in m.actions()]
    assert any(t.startswith("在线监控") for t in menu_items) and any(t.startswith("批量分析") for t in menu_items)
    assert _visible_controls(window) <= 11  # the shell's toolbar, 打开…, the four greyed step rows and (UI9) the toolbar's 选择 · 量液滴 · 标记帧, shown before data as in SEM and 荧光 (荧光: 13)
    assert window.open_path(droplet_dataset / "droplets.ome.tif")
    app.processEvents()
    assert window.step_pages.isVisible() and window.steps.current() == "prep" and window.pixel_edit.isVisible()
    window.open_step("analysis")
    app.processEvents()
    assert window.workflow_tiles.isVisible() and window.run_btn.isVisible() and window.seg_combo.isVisible()


def test_sem_large_image_measures_in_the_background_and_reuses_results(app, tmp_path, monkeypatch):
    """0.8 phase 2: adding a measurement does not redo the others; on a large image they are
    computed off the window's thread (the list says "计算中…" meanwhile)."""
    from qtpy.QtCore import QEventLoop, QTimer

    from vexel.packs.sem import analysis as A
    from vexel.synthetic.sem import write_sem
    from vexel.ui import sem_window
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(sem_window, "BACKGROUND_PIXELS", 100_000)  # a small image counts as large here
    calls = []
    real = A.run
    monkeypatch.setattr(A, "run", lambda spec, *a, **k: calls.append(spec.recipe) or real(spec, *a, **k))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=400, cols=500)
    w = SemWindow()
    assert w.open_path(p, wait=True)
    w._sync = False
    w.run_analysis(recipe="particles", region=None)
    assert w.analyses[0].extra.get("pending") and "计算中" in w.auto_list.item(0).text()
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: loop.quit() if w._auto_thread is None else None)
    poll.start(20)
    QTimer.singleShot(60000, loop.quit)
    loop.exec()
    poll.stop()
    assert not w.analyses[0].extra.get("pending") and w.analyses[0].value("particles") > 0
    w._sync = True
    w.run_analysis(recipe="holes", region=None)
    assert calls.count("particles") == 1 and calls.count("holes") == 1  # the first one was not redone
    _dispose(w)


def test_feature_audit_previews_are_hidden(app, tmp_path, monkeypatch):
    """0.8 feature audit (confirmed): fluorescence calling, the nested and traces measurements and
    the planning-model settings show only with VEXEL_PREVIEW=1 (fluorescence also when a plan
    turned it on); results of synthetic-only measurements say so."""
    from qtpy.QtWidgets import QMenu

    from vexel.synthetic.sem import write_sem
    from vexel.ui.main_window import MainWindow
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    w = MainWindow()
    items = [a.text() for m in w.menuBar().findChildren(QMenu) for a in m.actions()]
    assert not any("规划模型设置" in t for t in items)
    w.path = tmp_path  # data loaded: the settings show
    w._set_ready(True)
    w.show()
    app.processEvents()
    fluo_tiles = [b for k, b in w.workflow_tiles.tiles.items() if k.startswith("fluo")]
    assert fluo_tiles and all(b.isHidden() for b in fluo_tiles)  # 阴阳性判读 is a preview
    w.fluo_check.setChecked(True)  # e.g. a plan for two-channel data
    app.processEvents()
    tile = w.workflow_tiles.tiles["fluo"]
    assert not tile.isHidden() and "预览" in tile.toolTip() and "预览" in w.fluo_check.text()
    _dispose(w)
    s = SemWindow()
    listed = [s.recipe.itemData(i) for i in range(s.recipe.count())]
    assert "nested" not in listed and "traces" not in listed and "particles" in listed
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    assert s.open_path(p, wait=True)
    s.run_analysis(recipe="holes", region=None)
    assert "合成图像" in s.auto_summary.text()
    s.run_analysis(recipe="particles", region=None)
    assert "合成图像" not in s.auto_summary.text()
    _dispose(s)
    monkeypatch.setenv("VEXEL_PREVIEW", "1")
    s = SemWindow()
    assert "nested" in [s.recipe.itemData(i) for i in range(s.recipe.count())]
    _dispose(s)


def test_sem_outline_tool_wheel_and_particle_corrections(app, tmp_path, monkeypatch):
    """Click-to-outline without Segment Anything falls back to the magic wand; the wheel widens or
    narrows it; corrections change the automatic particle count and export as training data."""
    import tifffile
    from scipy import ndimage as ndi

    from vexel.synthetic.particles import sample
    from vexel.train.bundle import read
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))  # no models imported: no SAM
    img, lab, spec = sample(320, seed=900_000_021, layout="isolated")
    tifffile.imwrite(tmp_path / "p.tif", np.clip((img - img.min()) / np.ptp(img) * 255, 0, 255).astype(np.uint8))
    w = SemWindow()
    assert w.open_path(tmp_path / "p.tif", wait=True)
    pid = max((i for i in np.unique(lab)[1:]), key=lambda i: ((lab == i).sum() if 80 < ndi.center_of_mass(lab == i)[0] < 240 else 0))
    d = ndi.distance_transform_edt(lab == pid)
    y, x = (float(v) for v in np.unravel_index(d.argmax(), d.shape))
    w.set_tool("outline")
    w.prompt_click(x, y)
    assert w._prompt is not None and not w._prompt["sam"] and w.view.prompt_active
    a0 = w._prompt_mask().sum()
    w.prompt_wheel(-3)
    assert w._prompt["tolerance"] == pytest.approx(0.35) and w._prompt_mask().sum() <= a0
    w.prompt_click(x, y, 0, True)  # "not this" needs SAM: refused, the outline stays
    assert len(w._prompt["points"]) == 1
    item = w._prompt_confirm()
    assert item.kind == "polygon" and item.params["source"].startswith("wand") and not w.view.prompt_active
    w.set_tool("wand")
    w.prompt_click(x, y)
    w.prompt_wheel(2)
    item = w._prompt_confirm()
    assert item.kind == "wand" and item.params["tolerance"] == pytest.approx(0.6)  # recomputable from seed and tolerance
    w.run_analysis("particles", None, feature="dark" if spec.dark else "bright")
    count = lambda: dict((k, v) for k, _, v, _ in w.analyses[0].summary)["particles"]  # noqa: E731
    n0 = count()
    w.advanced_act.setChecked(True)  # correcting a result particle by particle: expert mode
    w._update_fix_box()
    from vexel.ui.workflow import TAB_RESULTS
    w.tabs.setCurrentIndex(TAB_RESULTS)  # 修正与纠错 is on ④ 结果 (12-21)
    w.fix_section.set_open(True)  # folded by default
    assert w.fix_box.isVisibleTo(w)
    w.set_tool("fix_delete")
    assert w.fix_buttons["fix_delete"].isChecked()
    w._shape_done("fix_delete", [[x, y]])
    assert count() == n0 - 1 and w.ms.analyses[0].edits[-1]["kind"] == "delete"
    w.set_tool("fix_outline")
    w.prompt_click(x, y)
    while w._prompt_mask().sum() > 1.3 * (lab == pid).sum() and w._prompt["tolerance"] > 0.1:  # narrow the wand until it holds the particle
        w.prompt_wheel(-1)
    w._prompt_key("confirm")
    assert count() == n0 and w.ms.analyses[0].edits[-1]["kind"] == "add"
    w.undo()
    assert count() == n0 - 1
    w.fix_checked.setChecked(True)
    sha, n = w.export_training(tmp_path / "b.zip", license="own", customer=False)
    assert n == 1 and read(tmp_path / "b.zip", sha, "sem_particles").samples[0].labels["particles"].max() >= n0 - 1
    _dispose(w)


def test_sem_workflow_steps_data_bar_brush_and_report(app, tmp_path, monkeypatch):
    """The SEM workflow: calibrate → confirm or move the data bar line → measure (SAM or brush)
    → segment (AI or a predefined workflow) → report."""
    from vexel.packs.sem import calibrate as semcal
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, TAB_REPORT, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    app.processEvents()
    # every image opens on 标定; the data bar was found but not yet confirmed, the bar stays on screen
    assert w.tabs.currentIndex() == TAB_CALIBRATION and w.cal.crop_rows == 300 and not w.cal.crop_confirmed
    w.tabs.setCurrentIndex(TAB_DATABAR)
    assert w.step_buttons[TAB_DATABAR].isChecked() and not w.step_buttons[TAB_DATABAR].property("done")
    w.tabs.setCurrentIndex(TAB_MEASURE)
    assert w.view.crop_rows is None  # unconfirmed: nothing hidden
    w.tabs.setCurrentIndex(TAB_DATABAR)
    w.confirm_databar()
    assert w.cal.crop_confirmed and semcal.load(w.cal.sha256).crop_confirmed and w.step_buttons[TAB_DATABAR].property("done")
    w.tabs.setCurrentIndex(TAB_MEASURE)
    assert w.view.crop_rows == 300 and w.view.sceneRect().height() == 300  # confirmed: the bar is hidden while measuring
    # moving the line: the adjust button turns on the crop tool, a click on the image sets the row
    w.tabs.setCurrentIndex(TAB_DATABAR)
    assert w.view.crop_rows is None  # shown again while checking it
    w.bar_adjust_btn.click()
    assert w.view.tool == "crop" and w.bar_adjust_btn.isChecked() and w.bar_none_btn.isVisible()
    w._shape_done("crop", [[10.0, 290.4]])
    assert w.cal.crop_rows == 290 and w.cal.crop_source == "manual" and w.ms.image["crop_rows"] == 290 and not w.bar_adjust_btn.isChecked()
    assert not w.set_databar(20)  # not in the lower half: refused
    w.open_path(p, wait=True)  # the person's line is remembered for this file
    assert w.cal.crop_rows == 290 and w.cal.crop_confirmed and w.tabs.currentIndex() == TAB_CALIBRATION
    # area and perimeter with the brush: paint, the wheel sizes the brush, Backspace undoes a stroke, Enter measures
    w.area_brush_btn.click()
    assert w.view.tool == "brush" and w.area_brush_btn.isChecked() and not w.area_sam_btn.isChecked()
    r0 = w._brush_radius()
    w.prompt_wheel(2)
    assert w._brush_radius() == pytest.approx(r0 * 1.44) and w.view.brush_radius == w._brush_radius()
    w._brush_size = 10.0
    w.brush_paint(100, 100, False, True)
    w.brush_paint(100, 100, False, False)
    w.brush_paint(250, 200, False, True)  # a second stroke
    w._prompt_key("undo")
    assert w._brush["mask"][200, 250] == 0 and w._brush["mask"][100, 100]
    w.brush_paint(112, 100, True, True)  # erase a little of it
    w._prompt_key("confirm")
    item = w.ms.items[-1]
    assert item.kind == "polygon" and item.params["source"] == "brush" and w._brush is None
    area_px = w.values[item.id]["area"] / (4e-9) ** 2
    assert 0.5 * np.pi * 100 < area_px < np.pi * 100  # a disc of radius 10, partly erased
    assert w.step_buttons[TAB_MEASURE].property("done")
    w.area_sam_btn.click()
    assert w.view.tool == "outline" and not w.area_brush_btn.isChecked()
    # segmentation: AI or a predefined workflow
    w.set_seg_mode("preset")
    w.tabs.setCurrentIndex(TAB_AUTO)
    app.processEvents()
    assert w.seg_preset.isVisible() and not w.seg_ai.isVisible() and not w.method_hint.isVisible()  # nothing saved: no text
    w.set_seg_mode("ai")
    assert not w.seg_ai.isVisible() and not w.model_run_btn.isEnabled() and w.run_model_particles() is None  # no particle model imported
    # report: from the report step, also with automatic measurements only
    w.ms.items.clear()
    w.recipe.setCurrentIndex(w.recipe.findData("particles"))
    w.run_analysis()
    w._set_buttons()
    assert w.export_act.isEnabled() and w.report_preview_btn.isEnabled()
    out = w.preview_report(open_it=False)
    assert out.exists() and "<html" in out.read_text(encoding="utf-8").lower()
    w.tabs.setCurrentIndex(TAB_REPORT)
    assert w.step_buttons[TAB_REPORT].isChecked()
    _dispose(w)


def test_sem_scale_bar_ends_step_buttons_and_method_tiles(app, tmp_path, monkeypatch):
    """The scale bar runs between its end lines' centres and its ends can be dragged; 下一步
    confirms what the step waits for; the methods are tiles with icons, their parameters open."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "plain.tif"
    write_sem(p, "plain", pixel_size=5e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    app.processEvents()
    # read from the data bar: to be checked, the bar's ends shown as draggable markers
    assert w.tabs.currentIndex() == TAB_CALIBRATION and w.cal.needs_confirmation
    sb = w.cal.scale_bar
    assert w.view.bar_ends() == (sb["x0"], sb["x1"], sb["y"]) and w.bar_box.isVisible() and w.view.bar_editable
    assert not w.prev_btn.isEnabled() and w.next_btn.text() == "确认，下一步 ›"
    end = w.view._bar_ends[1]
    end.setPos(sb["x1"] - 10, 0)  # sideways only
    w.view._bar_released()
    x0, x1, y = w.view.bar_ends()
    assert (x1, y) == (sb["x1"] - 10, sb["y"]) and f"{x1 - x0:.1f}" in w.bar_px_label.text() and w._bar_edited()
    w.bar_len.setText("1 µm")
    w.go_step(1)  # applies the bar as placed, then the next step
    assert w.cal.source == "manual" and w.cal.pixel_size == pytest.approx(1e-6 / (x1 - x0)) and w.cal.scale_bar["ends"] == "placed"
    assert w.tabs.currentIndex() == TAB_DATABAR and not w.view.bar_editable and w.next_btn.text() == "确认，下一步 ›"
    w.go_step(1)
    assert w.cal.crop_confirmed and w.tabs.currentIndex() == TAB_AUTO and not w.next_btn.isEnabled()  # ③ 分析: choose a method first
    w.go_step(-1)
    assert w.tabs.currentIndex() == TAB_DATABAR
    # a new length for the same bar keeps the confirmed data bar
    w.tabs.setCurrentIndex(TAB_CALIBRATION)
    w.cal_change_btn.click()
    w.bar_len.setText("2 µm")
    assert w.apply_bar() and w.cal.pixel_size == pytest.approx(2e-6 / (x1 - x0)) and w.cal.crop_confirmed
    w.bar_len.clear()
    assert not w.apply_bar()  # no length: asks for one
    # predefined workflows: methods as tiles with icons, parameters shown at their defaults (专家模式)
    w.advanced_act.setChecked(True)
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    app.processEvents()
    assert w.recipe_tiles.isVisible() and not w.recipe.isVisible() and not w.recipe_tile["lines"].icon().isNull()
    w.recipe_tile["pores"].click()
    assert w.recipe.currentData() == "pores" and w.recipe_tile["pores"].isChecked() and not w.recipe_tile["particles"].isChecked()
    assert w.auto_box.isVisible() and "参数" in w.advanced_btn.text() and "min_diameter" in w._auto_widgets
    w.recipe.setCurrentIndex(w.recipe.findData("holes"))
    assert w.recipe_tile["holes"].isChecked()
    w.close()


def test_sem_live_preview_overlay_toggle_and_panel_width(app, tmp_path, monkeypatch):
    """Changing the method or a parameter draws the result at once (not recorded); one switch
    hides every annotation; a result never makes the side panel wider than it is."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_MEASURE, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.live_on.setChecked(True)
    app.processEvents()
    w.recipe_tile["particles"].click()
    res = w.live_preview()
    assert res is not None and w.live_result is res and not w.ms.analyses and w._preview_shapes
    assert w.preview_info.isVisible() and "预览" in w.preview_info.text()
    n_auto = len(w.view._auto)
    assert n_auto >= len(w._preview_shapes)
    # a parameter change: the timer recomputes the preview (nothing selected to recompute)
    prm, box = w._auto_widgets["min_diameter"]
    box.setValue(box.value() + 5)
    assert w._live_timer.isActive()
    w._live_timer.stop()
    w._live_update()
    assert w.live_result is not None and not w.ms.analyses
    # 运行 records it and takes the preview off
    w.run_analysis()
    assert len(w.ms.analyses) == 1 and w.live_result is None and not w._preview_shapes and not w.preview_info.isVisible()
    # the side panel keeps its width with a result and its chart
    page = w.tabs.currentWidget()
    app.processEvents()
    assert page.widget().minimumSizeHint().width() <= page.viewport().width()
    # wider contents (Windows fonts) widen the side panel instead of being cut off, up to a limit
    from qtpy.QtWidgets import QLabel

    side, before = page._side, page._side.width()
    wide = QLabel("")
    page.widget().layout().addWidget(wide)
    for extra, grown in ((8, None), (500, page._most)):
        wide.setMinimumWidth(page.viewport().width() + extra)
        app.processEvents()
        app.processEvents()
        assert side.width() > before
        if grown is None:  # it grows until the page fits, unless the limit comes first (wider fonts use part of it already)
            fits = page.widget().minimumSizeHint().width() <= page.viewport().width()
            assert (fits and side.width() <= page._most) or side.width() == page._most, (side.width(), page._most)
        else:
            assert side.width() == grown
    wide.setParent(None)
    # leaving the page keeps the preview on the picture (2026-12-24), not computed again
    w.auto_list.setCurrentRow(-1)
    w.recipe_tile["pores"].click()
    w.live_preview()
    assert w._preview_shapes
    w.tabs.setCurrentIndex(TAB_MEASURE)
    assert w._preview_shapes and not w._live_timer.isActive()
    # one switch (H, the button on the image) hides every annotation, and new ones stay hidden
    w.add_measurement("line", [[10, 10], [100, 10]])
    assert w.overlay_act.isChecked() and not w.view.overlay_btn.isVisible()  # 标注 ▾ in the toolbar (UI7)
    w.overlay_act.trigger()
    assert not w.view.overlays_on and not w.view.overlay_btn.isChecked() and "隐藏" in w.view.overlay_btn.text()
    assert not any(it.isVisible() for its in w.view._drawn.values() for it in its) and not any(it.isVisible() for it in w.view._auto)
    w.add_measurement("line", [[10, 40], [100, 40]])
    assert not any(it.isVisible() for its in w.view._drawn.values() for it in its)
    w.annotate_button.click()
    assert w.overlay_act.isChecked() and all(it.isVisible() for its in w.view._drawn.values() for it in its)
    w.close()


def test_sem_layers_object_values_delete_and_highlight(app, tmp_path, monkeypatch):
    """Each kind of annotation hides on its own; an outline shows its area, perimeter and
    circularity at once; rows delete one by one or all; a picked result lights up on the image."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_MEASURE, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_MEASURE)
    # a square outline, 40 px a side: its values appear as soon as it is added (it is selected)
    item = w.add_measurement("polygon", [[100, 100], [140, 100], [140, 140], [100, 140]])
    v = w.values[item.id]
    assert v["circularity"] == pytest.approx(math.pi / 4) and v["perimeter"] == pytest.approx(160 * 4e-9)
    text = w.item_detail.text()
    assert w.item_detail.isVisible() and "面积" in text and "周长" in text and "圆形度" in text and "0.785" in text
    assert "圆度 0.79" in w.table.item(0, 2).text()
    assert w.view._highlight and w.view._highlight_layer == "measure"  # the selected one lights up
    w.add_measurement("line", [[10, 10], [100, 10]])
    w.add_measurement("circle", [[200, 50], [220, 70], [200, 90]])
    assert "直径" in w.item_detail.text() and w.values[w.ms.items[-1].id]["circularity"] == 1.0
    # ✕ on a row deletes that one; 全部删除 deletes the rest; undo brings them back
    w.table.cellWidget(1, 4).click()
    assert [i.kind for i in w.ms.items] == ["polygon", "circle"] and w.delete_all_btn.isVisible()
    w.delete_all_btn.click()
    assert not w.ms.items and not w.item_detail.isVisible() and not w.view._highlight
    w.undo()
    assert len(w.ms.items) == 2
    # layers: hiding the manual measurements leaves the rest
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.recipe.setCurrentIndex(w.recipe.findData("particles"))
    an = w.run_analysis()
    assert an is not None and len(an.objects) > 2
    w.view.layer_actions["measure"].trigger()
    assert not any(it.isVisible() for its in w.view._drawn.values() for it in its) and any(it.isVisible() for it in w.view._auto)
    assert "部分隐藏" in w.view.overlay_btn.text() and w.view.overlays_on and "部分隐藏" in w.overlay_act.toolTip()
    w.view.set_layer("auto", False)
    assert not any(it.isVisible() for it in w.view._auto)
    w.view.show_all_layers(True)
    assert all(it.isVisible() for it in w.view._auto) and w.view.overlay_btn.text() == "◉ 标注"
    # a particle's row lights it up; a click on a particle selects its row; ✕ deletes it as a correction
    w.auto_table.selectRow(1)
    assert w.view._highlight and w.view._highlight_layer == "auto"
    shape = w._object_shape(an, 1)
    assert shape is not None
    xs, ys = zip(*shape[1])
    cx, cy = w._object_pixel(an, 1)
    from vexel.ui.sem_window import _inside

    w.auto_table.clearSelection()
    w._pick_object_at(*_inside(shape[1], (cx, cy)))
    assert w.auto_table.selectionModel().selectedRows()[0].row() == 1
    n = len(an.objects)
    col = w.auto_table.columnCount() - 1
    w.auto_table.cellWidget(1, col).click()
    spec = w.ms.analyses[-1]
    assert len(spec.edits) == 1 and spec.edits[0]["kind"] == "delete"
    after = w.analyses[-1]
    assert len(after.objects) == n - 1 and after.extra["edit_status"] == ["applied"]
    w.close()


def test_sem_presets_show_and_record_their_preprocessing(app, tmp_path, monkeypatch):
    """A preset tile shows its preprocessing steps with their settings above the method's;
    the steps can be switched off, changed, removed and added; 运行 records them with the
    measurement, and selecting that measurement shows its own steps again."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_PREVIEW", "1")  # 细胞与核 is a preview method
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.advanced_act.setChecked(True)  # the parameters are shown in 专家模式
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.live_on.setChecked(False)
    app.processEvents()
    from vexel.packs.sem.analysis import tiles

    assert set(w.recipe_tile) <= set(tiles()) and "particles_edge" not in w.recipe_tile  # one tile per workflow; methods in 方法
    w._ask = lambda *_a: True  # a method of the 颗粒 tile: the tile, then 方法
    w.recipe_tile["particles"].click()
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles_edge"))
    assert w._cur_recipe() == "particles" and w._auto_widgets["separation"][1].currentData() == "edge"
    assert [r[0] for r in w._prep_rows] == ["denoise"] and w.prep_title.isVisible()
    assert "已改" not in w.advanced_btn.text()  # the preset's own values count as defaults
    # change the step's strength: marked as changed; switch it off; add a step; remove it again
    prm, box = w._prep_rows[0][2]["strength"]
    box.setValue(1.5)
    assert "已改" in w.prep_title.text() and "1 项已改" in w.advanced_btn.text()
    w._prep_rows[0][1].setChecked(False)
    assert not box.isEnabled() and w._prep_steps()[0].enabled is False
    w.prep_add.setCurrentIndex(w.prep_add.findData("background"))
    w._prep_add_chosen(w.prep_add.findData("background"))
    assert [r[0] for r in w._prep_rows] == ["denoise", "background"]
    w._remove_prep(1)
    assert [r[0] for r in w._prep_rows] == ["denoise"]
    w._prep_rows[0][1].setChecked(True)
    an = w.run_analysis()
    spec = w.ms.analyses[-1]
    assert an is not None and spec.preset == "particles_edge" and spec.params["separation"] == "edge"
    assert [(s.op, s.params.get("strength"), s.enabled) for s in spec.prep] == [("denoise", 1.5, True)]
    # another preset: switching removes the old workflow's results (asked first; undo brings them back),
    # then the recorded measurement again: the panel shows its own steps
    w.auto_list.setCurrentRow(-1)
    w.recipe_tile["holes"].click()
    assert [r[0] for r in w._prep_rows] == ["background"] and not [a for a in w.ms.analyses if a.preset == "particles_edge"]
    w.undo()
    w.auto_list.setCurrentRow(0)
    w._show_auto_detail()
    assert w.recipe.currentData() == "particles_edge" and w._prep_steps()[0].params.get("strength") == 1.5
    # 恢复默认设置 brings back the preset's steps and settings, as adjusted to this image
    w.reset_params()
    adjusted = w._preset().prep[0]["params"].get("strength", 0.75)
    assert w._prep_steps()[0].params.get("strength", 0.75) == adjusted and "已改" not in w.advanced_btn.text()
    w.close()


def test_sem_explanations_behind_info_buttons(app, tmp_path, monkeypatch):
    """Explanations sit behind ⓘ buttons: hovering shows the card, a click pins it, Esc closes it;
    视图 → 显示说明文字 shows every text in place instead. No long explanation paragraph is
    visible in the panels by default (status lines stay)."""
    from qtpy.QtCore import QEvent, Qt
    from qtpy.QtGui import QKeyEvent
    from qtpy.QtWidgets import QLabel

    from vexel.synthetic.sem import write_sem
    from vexel.ui import info
    from vexel.ui.info import InfoButton
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    info._INLINE.clear()
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.advanced_act.setChecked(True)  # parameters (and their ⓘ) are shown in 专家模式
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w._ask = lambda *_a: True  # a method of the 颗粒 tile: the tile, then 方法
    w.recipe_tile["particles"].click()
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles_edge"))
    app.processEvents()

    def visible_buttons() -> list[InfoButton]:
        return [b for b in w.findChildren(InfoButton) if b.isVisible()]

    def long_texts() -> list[str]:
        page = w.tabs.currentWidget()
        status = {w.preview_info, w.auto_summary, w.train_info, w.my_model_info}  # what is going on now, not explanations
        return [lab.text() for lab in page.findChildren(QLabel) if lab.isVisible() and lab.objectName() == "muted" and len(lab.text()) > 60 and lab not in status]

    btns = visible_buttons()
    assert len(btns) >= 5 and all(b.info_text() for b in btns)
    assert "亮边" in w.recipe_info.info_text()  # the method's description (on its tile's tooltip; the line is hidden)
    assert not long_texts(), long_texts()
    # hover shows, leaving hides; a click pins until Esc
    b = w.workflow_info
    b.show_card(pinned=False)
    assert b.card_visible() and not b.is_pinned()
    b.hide_card()
    assert not b.card_visible()
    b.click()
    app.processEvents()
    assert b.is_pinned()
    b.hide_card()  # moving the mouse away does not close a pinned card
    assert b.card_visible()
    b._card.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert not b.card_visible() and not b.is_pinned()
    # parameters with a note have their own ⓘ
    assert any("亮边屏障" in x.info_text() for x in btns)
    # inline mode: the texts show in place, the buttons go; and back
    ib = next(x for x in btns if x.inline_label is not None)  # e.g. the ① 工作流 step's ⓘ
    w.inline_help_act.setChecked(True)
    app.processEvents()
    assert not ib.isVisible() and ib.inline_label.isVisible()
    assert long_texts()
    w.inline_help_act.setChecked(False)
    app.processEvents()
    assert ib.isVisible() and not ib.inline_label.isVisible()
    w.close()


def test_sem_live_preview_in_a_thread_finishes_without_aborting(app, tmp_path, monkeypatch):
    """The live preview computed in its worker thread hands the result back to the window's
    thread (a slot run in the worker would wait for itself and abort the program), and a newer
    preview replaces an older one."""
    import time

    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.recipe_tile["particles"].click()
    w._live_timer.stop()
    w._sync = False
    for _ in range(2):  # the second request arrives while the first is computing
        w.live_preview()
    t0 = time.time()
    while (w._preview_thread is not None or w.live_result is None) and time.time() - t0 < 30:
        app.processEvents()
        time.sleep(0.02)
    assert w._preview_thread is None and w.live_result is not None and w._preview_shapes
    w.close()


def test_sem_panels_fold_away_and_3d_toggles_back(app, tmp_path, monkeypatch):
    """三维 opens the 3D page and a second click goes back; 更改标定… closes again; the correction
    tools and the training section fold away and keep their state."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_3D, TAB_AUTO, TAB_MEASURE, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_PREVIEW", "1")
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_MEASURE)
    app.processEvents()
    b3d = w.step_buttons[TAB_3D]
    b3d.click()
    assert w.tabs.currentIndex() == TAB_3D and b3d.isChecked()
    b3d.click()
    assert w.tabs.currentIndex() == TAB_MEASURE and not b3d.isChecked()
    # calibration editing opens and closes
    w.cal.confirmed = True
    w._set_buttons()
    if w.cal_change_btn.isVisible():
        w.cal_change_btn.click()
        assert w._cal_edit and w.cal_change_btn.isVisible() and "收起" in w.cal_change_btn.text()
        w.cal_change_btn.click()
        assert not w._cal_edit
    # a particle measurement: the correction tools sit in a section that folds away
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.recipe_tile["particles"].click()
    w.run_analysis()
    app.processEvents()
    # 2026-12-07: no correction tools or model card on 分割; the way on is 标注与训练 (expert mode shows the corrections)
    assert w.fix_section.isHidden() and not w.my_model_card.isVisible() and w.improve_btn.isVisible() and not w.train_page.isVisible()
    w.advanced_act.setChecked(True)
    w._update_fix_box()
    from vexel.ui.workflow import TAB_RESULTS
    w.tabs.setCurrentIndex(TAB_RESULTS)  # 修正与纠错 is on ④ 结果 (12-21)
    app.processEvents()
    assert w.fix_section.isVisible()
    was = w.fix_section.is_open()
    w.fix_section.head.click()
    assert w.fix_section.is_open() != was and w.fix_section.content.isVisible() == (not was)
    w.fix_section.head.click()
    assert w.fix_section.is_open() == was
    w.delete_object(0)
    app.processEvents()
    assert "1 处修正" in w.fix_section.badge.text()
    w.close()


def test_sem_train_from_training_regions(app, tmp_path, monkeypatch):
    """用颗粒训练模型: two training regions, pre-filled and marked complete, train a model on this
    computer; part of each is held back and the new model is compared with the classical method
    there; the model is imported and 用我的模型分割 uses it when it is at least as good. (Needs the
    training extra; a tiny run.)"""
    pytest.importorskip("torch")
    from vexel.synthetic.sem import write_sem
    from vexel.ui import train_panel
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(train_panel.QUALITY, "quick", (16, 1, 1))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    assert "还没有模型" in w.my_model_info.text() and not w.my_model_btn.isEnabled()
    w.improve_btn.click()  # 结果不满意？→ 标注与训练
    assert w.view.tool == "train_roi" and w.train_page.isVisible() and w.train_section.is_open()

    def outline(box):  # what the person does with SAM clicks: every particle in the (empty) region
        from skimage import filters, measure

        x0, y0, x1, y1 = box
        a = np.asarray(w.image, np.float32)[y0:y1, x0:x1]
        lab = measure.label(a > filters.threshold_otsu(a))
        for r in measure.regionprops(lab):
            if r.area >= 12 and min(r.bbox[:2]) > 0 and r.bbox[2] < lab.shape[0] and r.bbox[3] < lab.shape[1]:
                c = max(measure.find_contours((lab == r.label).astype(float), 0.5), key=len)
                w.add_particle_edit({"kind": "add", "polygon": [(float(x + x0), float(y + y0)) for y, x in c[:: max(1, len(c) // 24)]], "source": "drawn"})

    r1 = w.add_training_roi([10, 10, 210, 140])
    assert r1.purpose == "train" and w.view.tool == "fix_outline" and w.roi_list.count() == 1 and not w.train_btn.isEnabled()
    outline([10, 10, 210, 140])
    w.roi_done_btn.setChecked(True)
    assert r1.checked and "再框选" in w.train_info.text()
    r2 = w.add_training_roi([200, 140, 390, 280])
    outline([200, 140, 390, 280])
    w.check_roi()  # the completeness check runs (whatever it finds on this image)
    w.roi_done_btn.setChecked(True)
    assert r2.checked and not w.train_btn.isEnabled()  # three regions are needed
    w.add_training_roi([10, 150, 190, 280])
    outline([10, 150, 190, 280])
    w.roi_done_btn.setChecked(True)
    assert w.train_btn.isEnabled() and "可以训练" in w.train_info.text()
    res = w.train_model(license="test images", customer=False, quality="quick", wait=True)
    assert res is not None and res["test"] is not None and {"model", "classical"} <= set(res["test"])
    assert res["test"]["model"]["objects"] > 0 and "经典方法" in w.train_result.text()
    assert w.seg_page.isVisible() and w.train_outcome.isVisible()  # the new model's result is shown on 分割
    hist = train_panel.history()
    assert hist[-1]["ref"] == res["ref"] and hist[-1]["enabled"] == res["enabled"]
    if res["enabled"]:  # a one-epoch model is rarely better; when it is, it becomes 我的模型
        assert w._particle_model() == res["ref"] and w.my_model_btn.isEnabled()
    else:
        assert "没有启用" in w.train_result.text() and train_panel.my_model() != res["ref"]  # shown, but not switched in
        assert hist[-1]["gate"]["verdict"] in ("worse_classical", "worse_current", "unverified")
    assert res.get("engine") != "roi_finetune"  # no checkpoint to start from: synthetic images and the regions
    # again: the model just trained kept its checkpoint, so this run fine-tunes it on the regions only
    monkeypatch.setitem(train_panel.FINETUNE, "quick", (1, 2, 5.0))
    w._pmodel = res["ref"]
    res2 = w.train_model(license="test images", customer=False, quality="quick", wait=True)
    assert res2 is not None and res2["engine"] == "roi_finetune" and res2["test"] is not None, res2
    assert train_panel.history()[-1]["ref"] == res2["ref"] != res["ref"]
    # Q3: the regions went into the training set; Q4: the card says where the model came from
    assert "训练集：1 张图、3 个区域" in w.trainset_info.text() and "在训练集里" in w.trainset_info.text()
    lin = w.show_model_lineage(res2["ref"], show=False)
    assert f"从 {res['ref']} 继续训练" in lin and "训练集 default 第" in lin, lin
    from vexel.runtime.model_store import card_raw

    assert card_raw(res2["ref"])["lineage"]["parent"] == res["ref"]
    train_panel.enable(res2["ref"])
    w._pmodel = False
    assert w.disable_my_model(ask=False) in (res["ref"] if res["enabled"] else None, None)  # back to the one before (or the classical method)
    assert train_panel.status(res2["ref"]) == "已停用"
    w.close()


def test_sem_training_set_and_suggested_regions(app, tmp_path, monkeypatch):
    """加入训练集 without training (Q3), and 建议标哪里 (Q5): dashed boxes where two methods disagree,
    away from the regions drawn; one becomes a training region."""
    from vexel.synthetic.sem import write_sem
    from vexel.train.trainset import TrainSet
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    for i, name in enumerate(("a.tif", "b.tif")):
        p = tmp_path / name
        write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400, seed=i)
        assert w.open_path(p, wait=True)
        w.confirm_databar()
        w._sync = True
        w.tabs.setCurrentIndex(TAB_AUTO)
        w.recipe_tile["particles"].click()
        w.run_analysis()
        w.improve_btn.click()
        r = w.add_training_roi([10, 10, 210, 140])
        w.roi_done_btn.setChecked(True)
        assert r.checked
        got = w.add_to_trainset(license="test images", customer=False)
        assert got is not None and got["split"] == ("train" if i == 0 else "test")
    s = TrainSet.open().summary()
    assert s["images"] == 2 and s["test_images"] == 1 and "这张图是测试图" in w.trainset_info.text()
    boxes = w.suggest_regions()
    for b in boxes:  # away from the region drawn
        ov = max(0, min(b[2], 210) - max(b[0], 10)) * max(0, min(b[3], 140) - max(b[1], 10))
        assert ov * 4 <= (b[2] - b[0]) * (b[3] - b[1])
    if boxes:
        n = len(w._rois())
        assert w.roi_suggest_add_btn.isVisibleTo(w)
        spec = w.add_suggested_region(0)
        assert spec is not None and spec.purpose == "train" and len(w._rois()) == n + 1
    w.close()

def test_theme_light_and_dark_contrast_and_icons(app):
    """Both themes: Fusion style, palette and stylesheet from the tokens; body text and muted text
    readable on their backgrounds (WCAG contrast); every toolbar icon draws."""
    from vexel.ui import theme
    from vexel.ui.icons import PAINTERS, icon

    def lum(hex_: str) -> float:
        rgb = [int(hex_[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

    def ratio(a: str, b: str) -> float:
        la, lb = sorted((lum(a), lum(b)), reverse=True)
        return (la + 0.05) / (lb + 0.05)

    for dark in (False, True):
        c = theme.apply(app, dark=dark)
        assert c["accent"] in app.styleSheet() and app.palette().highlight().color().name() == c["accent"]
        for bg in (c["bg"], c["surface"]):
            assert ratio(c["text"], bg) >= 7, (dark, bg)
            assert ratio(c["muted"], bg) >= 4.5, (dark, bg)
        assert ratio(c["on_accent"], c["accent"]) >= 3.5
        for name in PAINTERS:
            assert not icon(name).isNull()
    theme.apply(app, dark=False)


def test_sem_ai_result_leads_to_correcting_with_sam_and_brush(app, tmp_path, monkeypatch):
    """采用并修正 records the plan and opens the correction tools with click-to-add ready; the
    correction brushes add a painted particle and erase a painted part, each a recorded
    correction (undoable, training data); training is offered next."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True, plan=False)
    w.confirm_databar()
    w._sync = True
    w.advanced_act.setChecked(True)  # correcting a result particle by particle: expert mode (2026-12-07)
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("ai")
    assert w.plan_card.accept_btn.text() == "采用并修正" and w.plan_card.adjust_btn.text() == "改参数"
    plan = w.auto_plan(wait=True)
    if plan is None or plan.recipe != "particles":  # the synthetic image is planned as particles; if not, record particles directly
        w.set_seg_mode("preset")
        w.recipe_tile["particles"].click()
        an = w.run_analysis()
        w.start_correcting(an.spec.id)
    else:
        w._decide_plan("accept")
    app.processEvents()
    spec = w._shown_analysis()
    assert spec is not None and spec.recipe == "particles"
    assert w.fix_section.is_open() and w.view.tool == "fix_outline" and w.fix_buttons["fix_outline"].isChecked()
    assert not w.train_btn.isEnabled()
    # brush in: a painted disc in empty background becomes an added particle
    w.set_tool("fix_brush")
    w._brush_size = 6.0
    for k, (x, y) in enumerate([(30, 30), (36, 30), (36, 36), (30, 36)]):
        w.brush_paint(x, y, start=k == 0)
    w._prompt_key("confirm")
    assert spec.edits and spec.edits[-1]["kind"] == "add" and spec.edits[-1]["source"] == "brush"
    # brush out: painting over part of a particle erases it there
    w.set_tool("fix_brush_erase")
    w.brush_paint(33, 33, start=True)
    w._prompt_key("confirm")
    assert spec.edits[-1]["kind"] == "erase"
    assert "2 处修正" in w.fix_section.badge.text() and not w.train_btn.isEnabled()  # training needs complete regions
    w.undo()
    assert len(w._shown_analysis().edits) == 1
    w.close()


def test_sem_advanced_mode_and_workflow_adjusted_to_the_image(app, tmp_path, monkeypatch):
    """Without 专家模式 the settings stay hidden: the workflow line says which steps run and how
    many settings were adjusted to the image (the changes behind its ⓘ); 专家模式 shows every
    setting. Whole-image fusion and deconvolution reach segmentation and the picture."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, TAB_PROCESSING, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    assert not w.advanced_act.isChecked()  # users by default: models, adjusted workflows, corrections
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w._ask = lambda *_a: True  # a method of the 颗粒 tile: the tile, then 方法
    w.recipe_tile["particles"].click()
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles_edge"))
    app.processEvents()
    assert not w.auto_box.isVisible() and not w.advanced_btn.isVisible()
    assert w.workflow_label.isVisible() and "→" in w.workflow_label.text()
    assert "分割在“预处理”这一步处理后的图上进行" in w.workflow_info.info_text()
    w.processing_act.setChecked(True)  # the 图像增强 page
    w.tabs.setCurrentIndex(TAB_PROCESSING)
    app.processEvents()
    assert w.quick_prep.isVisible() and not w.steps.isVisible() and {"multiscale_fusion", "deconvolve"} <= set(w.quick_prep.buttons)
    w.advanced_act.setChecked(True)
    app.processEvents()
    assert w.steps.isVisible()
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.advanced_btn.setChecked(True)
    app.processEvents()
    assert w.advanced_btn.isVisible() and w.auto_box.isVisible()
    # whole-image fusion: segmentation and the picture get it, manual tools keep the corrected image
    before = w._processed(block=True)
    w._toggle_quick_prep("multiscale_fusion", True)
    after = w._processed(block=True)
    assert after.segment is not None and np.allclose(after.analysis, before.analysis) and not np.array_equal(after.display, before.display)
    assert w._prompt_image() is after.seg
    _dispose(w)


def test_sem_no_method_until_chosen_and_switching_removes_old_results(app, tmp_path, monkeypatch, _sem_window_answers_yes):
    """Opening an image selects and previews nothing (the recommendation only tags a tile); a
    preview appears once a method is picked; switching to another method asks first and removes
    the old method's preview and measurements (undo brings them back); "no" keeps the old method.
    The strip under the image names what is being computed."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_AUTO, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    w.confirm_databar()
    w._sync = True
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_mode("preset")
    w.recommend()
    app.processEvents()
    assert not any(b.isChecked() for b in w.recipe_tile.values()) and not w._method_chosen
    assert w.live_result is None and not w._preview_shapes and not w.run_btn.isEnabled()
    assert "选择一种方法" in w.workflow_label.text()
    assert w.choose_method("particles")
    w.live_preview(wait=True)
    assert w.recipe_tile["particles"].isChecked() and w.live_result is not None and w.run_btn.isEnabled()
    an = w.run_analysis()
    assert an is not None and w.ms.analyses[-1].preset == "particles"
    w.live_preview(wait=True)
    asked = _sem_window_answers_yes
    assert w.choose_method("holes")
    assert asked and "颗粒与缺陷" in asked[-1][1] and not [a for a in w.ms.analyses if a.preset == "particles"]
    w.undo()
    assert [a for a in w.ms.analyses if a.preset == "particles"]
    monkeypatch.setattr(SemWindow, "_ask", lambda self, title, text: False)
    w.recipe.setCurrentIndex(w.recipe.findData("particles"))
    assert not w.choose_method("holes") and w.recipe.currentData() == "particles" and w.recipe_tile["particles"].isChecked()
    # the strip under the image
    w.task_bar.begin("x", "正在分割：A1 颗粒与缺陷", 3)
    w.task_bar.progress("x", 1, 3)
    assert w.task_bar.isVisible() and "颗粒" in w.task_bar.text.text() and w.task_bar.bar.maximum() == 3
    w.task_bar.end("x")
    assert not w.task_bar.isVisible()
    # a newly opened image: nothing chosen again
    assert w.open_path(p, wait=True)
    assert not w._method_chosen and not any(b.isChecked() for b in w.recipe_tile.values())
    _dispose(w)


def test_sem_next_goes_one_page_at_a_time_and_segments_before_the_report(app, tmp_path, monkeypatch, _sem_window_answers_yes):
    """下一步 moves one page per click: the second click of a double-click is ignored (it used
    to move 测量 → 报告). On the segmentation page it stays until a method is chosen, then runs
    that method and stays so the result can be checked; only then does it go on to the report."""
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import TAB_3D, TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    path = tmp_path / "t.tif"
    write_sem(path, "thermo", pixel_size=3e-9, rows=400, cols=600)
    w = SemWindow()
    w.show()
    w.open_path(path, wait=True)

    def pause() -> None:
        QTest.qWait(QApplication.doubleClickInterval() + 30)

    w.tabs.setCurrentIndex(TAB_CALIBRATION)
    pause()
    QTest.mouseClick(w.next_btn, Qt.MouseButton.LeftButton)  # a double-click: click, then the second press
    QTest.mouseDClick(w.next_btn, Qt.MouseButton.LeftButton)
    QTest.mouseRelease(w.next_btn, Qt.MouseButton.LeftButton)
    assert w.tabs.currentIndex() == TAB_DATABAR
    w.tabs.setCurrentIndex(TAB_AUTO)

    pause()
    w.next_btn.click()  # no method chosen: stays
    assert w.tabs.currentIndex() == TAB_AUTO and not w.ms.analyses
    w.choose_method("particles")
    assert w.next_btn.text() == "下一步 ›" and not w.next_btn.isEnabled()  # one 运行: the panel's
    pause()
    w.run_btn.click()  # runs the method, stays to check the result
    assert w.tabs.currentIndex() == TAB_AUTO and w._results_of("particles") and w.next_btn.isEnabled()
    assert w.run_row.state == "ok"
    pause()
    w.next_btn.click()  # the 3D page (a preview) comes between when it is shown, then ④ 结果
    assert w.tabs.currentIndex() == (TAB_3D if w.tabs.isTabVisible(TAB_3D) else TAB_MEASURE)

    w.tabs.setCurrentIndex(TAB_AUTO)  # skipping segmentation still leaves without running anything
    w.clear_live_preview()
    pause()
    assert w.skip_step() is not None and w.tabs.currentIndex() == TAB_MEASURE
    _dispose(w)


def test_sem_layer_panel_follows_the_annotations_and_folds_away(app, tmp_path, monkeypatch):
    """图层 on the left: the image and each kind of annotation; an eye hides its kind, H or the
    menu changes the eyes too; the result's style and opacity are under it; folding is remembered.
    Dark is the default appearance; the choice is kept."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui import theme
    from vexel.ui.sem_canvas import LAYERS
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_THEME", raising=False)
    assert theme.choice() == "dark"
    theme.set_choice("light")
    assert theme.choice() == "light" and not theme.is_dark()
    monkeypatch.setenv("VEXEL_THEME", "dark")
    assert theme.is_dark()
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    dock = w.layer_dock
    assert dock.isVisible()  # open by default in every module (12-21)
    assert list(dock.rows) == ["image"] + [k for k, _ in LAYERS] and not dock.rows["image"].eye.isVisibleTo(dock)
    assert "a.tif" in dock.rows["image"].note.text() and "4 nm" in dock.rows["image"].note.text()
    dock.rows["auto"].eye.setChecked(False)
    assert not w.view.layers["auto"] and w.view.layers["measure"]
    w.view.layer_actions["auto"].setChecked(True)
    assert dock.is_visible("auto")
    w.overlay_act.trigger()  # H: everything hidden, every eye closed
    assert not any(dock.is_visible(k) for k, _ in LAYERS)
    dock.rows["measure"].eye.setChecked(True)  # one kind back shows the annotations again
    assert w.view.overlays_on and dock.is_visible("measure")
    dock.pick("auto")
    w.layer_style.setCurrentIndex(w.layer_style.findData("outline"))
    assert w.view.auto_style == "outline"
    w.layer_fill.setValue(30)
    assert w.view.mask_fill_opacity == pytest.approx(0.30)
    w.view.set_fill_opacity(0.5, emit=True)
    assert w.layer_fill.value() == 50
    # one place for each thing (2026-12-19): the style is kept, 过曝 has one switch, the curtain one button
    from vexel.ui.preferences import load_prefs

    assert load_prefs()["overlay_style"] == "outline"
    w.cycle_segmentation_style()  # Shift+C moves the panel's choice too
    assert w.layer_style.currentData() == w.view.auto_style == load_prefs()["overlay_style"]
    assert not dock.is_visible("saturation") and not w.sat_show.isChecked()
    dock.rows["saturation"].eye.setChecked(True)
    assert w.sat_show.isChecked()
    w.sat_show.setChecked(False)  # e.g. from the warning
    assert not dock.is_visible("saturation")
    assert not w.quick_prep.compare_btn.isVisibleTo(w) and not w.compare_on.isVisibleTo(w)
    assert [a.text() for a in w.annotate_button.menu().actions()] == [dock.toggle_action.text()]  # 标注 ▾ (UI7)
    assert not w.view.overlay_btn.isVisible()  # the old second button on the image is gone
    dock.toggle_action.trigger()
    assert not dock.isVisible()
    w.close()
    w2 = SemWindow()
    w2.show()
    assert not w2.layer_dock.isVisible()  # folded stays folded
    assert w2.view.auto_style == load_prefs()["overlay_style"]
    w2.close()


def test_appearance_changes_at_once_icons_tones_and_banner(app, tmp_path, monkeypatch):
    """视图 → 外观 re-themes open windows at once (U7): toolbar icons are drawn in the new theme's
    colours, labels coloured by meaning (set_tone) follow the stylesheet, and the calibration banner
    re-colours its dot."""
    from qtpy.QtCore import QSize
    from qtpy.QtGui import QPalette

    from vexel.synthetic.sem import write_sem
    from vexel.ui import theme
    from vexel.ui.icons import icon
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_THEME", raising=False)
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.show()
    assert w.open_path(p, wait=True)
    ic = icon("open")

    def ink() -> set[str]:
        img = ic.pixmap(QSize(24, 24)).toImage()
        return {img.pixelColor(x, y).name() for x in range(24) for y in range(24) if img.pixelColor(x, y).alpha() == 255}

    try:
        for choice, tokens in (("dark", theme.DARK), ("light", theme.LIGHT), ("dark", theme.DARK)):
            theme.apply_live(choice, app)
            app.processEvents()
            assert tokens["muted"] in ink(), (choice, ink())
            tone = w.state.property("tone")  # the calibration state line, coloured by set_tone
            assert tone in ("good", "warn", "bad")
            assert w.state.palette().color(QPalette.ColorRole.WindowText).name() == tokens[tone]
            if w.banner._mode:
                tone = {"confirmed": "good", "pending": "warn", "none": "bad"}[w.banner._mode]
                assert tokens[tone] in w.banner.text.text()
    finally:
        theme.apply(app, dark=False)
        _dispose(w)


def test_scale_bar_fit_button_and_sem_grey_value(app, tmp_path, monkeypatch):
    """U5: a round scale bar follows the zoom (1, 2 or 5 × 10^k, about 100 screen pixels);
    回到原始视图 shows only away from the whole picture and fits it again; 视图 → 显示比例尺 hides
    the bar and is remembered; the SEM status bar gives the grey value under the pointer."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.view_extras import length_text, nice_length

    assert [nice_length(v / 100) for v in (1e-6, 1.6e-7, 3.4e-7, 6.5e-9)] == pytest.approx([1e-6, 2e-7, 5e-7, 5e-9])
    assert (length_text(2e-7), length_text(5e-6), length_text(1e-3)) == ("200 nm", "5 µm", "1 mm")
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1300, 860)
    w.show()
    assert w.open_path(p, wait=True)
    app.processEvents()
    ex = w.view.extras
    length, px = ex.bar()
    assert ex.pixel_m == pytest.approx(4e-9) and 50 <= px <= 200
    assert not ex.fit_btn.isVisible()
    w.view.scale(4.0, 4.0)  # far enough that a shorter round length fits whatever the view's width
    ex.changed()
    length2, px2 = ex.bar()
    assert length2 < length and 50 <= px2 <= 200 and ex.fit_btn.isVisible()
    ex.fit_btn.click()
    app.processEvents()
    assert not ex.fit_btn.isVisible() and ex.bar()[0] == length
    w.scale_bar_act.setChecked(False)
    assert ex.bar() is None
    w2 = SemWindow()
    assert not w2.scale_bar_act.isChecked() and not w2.view.extras.show_scale_bar  # remembered
    w.scale_bar_act.setChecked(True)
    w._hover(10.0, 20.0)
    g = w.image[20, 10]
    assert f"灰度 {float(g):.0f}" in w.pointer_label.text() and w.pointer_label.text().startswith("x 10, y 20")  # bottom right (UI7)
    _dispose(w2)
    _dispose(w)


def test_sem_side_panel_is_an_accordion_with_counts(app, tmp_path, monkeypatch):
    """U4: one row per step; only the current step's page is open, under its row (rows after it
    follow the page); a folded row shows one line: the file, the calibration, the object counts."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.workflow import TAB_AUTO, TAB_REPORT, WorkflowStep

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1300, 860)
    w.show()
    w._sync = True
    assert w.open_path(p, wait=True)
    bar, lay = w.workflow_bar, w.workflow_bar.layout()

    def order() -> list[str]:
        names = {id(r): s.name for s, r in bar.rows.items()}
        names[id(w.tabs)] = "PAGE"
        names[id(w.task_bar)] = "PROGRESS"  # what is running: right under the current step's page
        return [names[id(lay.itemAt(i).widget())] for i in range(lay.count()) if lay.itemAt(i).widget() is not None]

    assert order()[:3] == ["IMPORT", "PREPROCESS", "PAGE"]
    assert "a.tif" in bar.summaries[WorkflowStep.IMPORT].text() and "400 × 360" in bar.summaries[WorkflowStep.IMPORT].text()  # with its data bar
    assert not bar.summaries[WorkflowStep.PREPROCESS].isVisible()  # the open step shows its page, not a line
    w.tabs.setCurrentIndex(TAB_AUTO)
    w._update_steps()
    assert order() == ["IMPORT", "PREPROCESS", "ANALYZE", "PAGE", "PROGRESS", "RESULTS", "REPORT"]
    assert "nm/" in bar.summaries[WorkflowStep.PREPROCESS].text() and bar.summaries[WorkflowStep.PREPROCESS].isVisible()
    assert w.choose_method("particles")
    w.run_analysis()
    for _ in range(200):
        app.processEvents()
        if w.analyses:
            break
    w.tabs.setCurrentIndex(TAB_REPORT)
    w._update_steps()
    seg = bar.summaries[WorkflowStep.SEGMENT].toolTip()
    assert seg.startswith("检测到 ") and order()[-2:] == ["PAGE", "PROGRESS"]
    _dispose(w)


def test_number_boxes_have_units_inside_and_minus_plus(app, tmp_path, monkeypatch):
    """U4: a parameter's unit is written in its box, not in its label ("最小直径" with "4 像素");
    every number box has − on the left and + on the right (style sheet)."""
    from qtpy.QtWidgets import QStyle, QStyleOptionSpinBox

    from vexel.synthetic.sem import write_sem
    from vexel.ui import theme
    from vexel.ui.sem.common import param_label
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.workflow import TAB_AUTO

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.show()
    assert w.open_path(p, wait=True)
    w.tabs.setCurrentIndex(TAB_AUTO)
    assert w.choose_method("particles")
    prm, box = w._auto_widgets["min_diameter"]
    assert param_label(prm) == ("最小直径", " 像素") and box.suffix() == " 像素"
    assert w._auto_labels["min_diameter"].text() == "最小直径"
    prm, box = w._auto_widgets["solidity_min"]  # no plain unit: the label stays whole
    assert param_label(prm)[1] == "" and box.suffix() == ""
    assert "subcontrol-position: top left" in theme.stylesheet()
    opt = QStyleOptionSpinBox()
    box.initStyleOption(opt)
    st = box.style()
    down = st.subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxDown, box)
    up = st.subControlRect(QStyle.ComplexControl.CC_SpinBox, opt, QStyle.SubControl.SC_SpinBoxUp, box)
    assert down.center().x() < box.width() / 3 < 2 * box.width() / 3 < up.center().x()  # − left, + right
    assert down.height() == up.height() == box.height()  # full height, not two half buttons
    _dispose(w)


def test_each_segmentation_run_is_a_layer_of_its_own(app, tmp_path, monkeypatch):
    """U6: every run (A1, A2 …) has its own row under 分割结果 in the 图层 panel with an eye that
    hides only its shapes; training regions and 建议标哪里 are layers of their own."""
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_canvas import LAYERS
    from vexel.ui.sem_window import SemWindow
    from vexel.ui.workflow import TAB_AUTO

    assert {"train", "suggest"} <= {k for k, _ in LAYERS}
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.show()
    w._sync = True
    assert w.open_path(p, wait=True)
    w.tabs.setCurrentIndex(TAB_AUTO)
    for _ in range(2):
        assert w.choose_method("particles")
        w.run_analysis()
        for _ in range(300):
            app.processEvents()
            if len([a for a in w.analyses if not a.error]) >= _ + 1:
                break
    runs = [k for k in w.layer_dock.rows if k.startswith("run:")]
    assert len(runs) >= 1 and all(w.layer_dock.rows[k].indent for k in runs)
    order = [w.layer_dock.rows_box.indexOf(w.layer_dock.rows[k]) for k in ("auto", *runs, "train")]
    assert order == sorted(order)  # the runs sit right under 分割结果
    gid = runs[0][4:]
    mine = [it for it in w.view._auto if it.data(1) == gid]
    assert mine and all(it.isVisible() for it in mine)
    w.layer_dock.rows[runs[0]].eye.setChecked(False)
    assert not any(it.isVisible() for it in mine) and gid in w.view.hidden_groups
    others = [it for it in w.view._auto if it.data(1) not in (gid, "train")]
    assert all(it.isVisible() for it in others)
    w.layer_dock.rows[runs[0]].eye.setChecked(True)
    assert all(it.isVisible() for it in mine)
    w.view.show_suggestions([[10, 10, 60, 60]])
    w.view.set_layer("suggest", False)
    assert not any(it.isVisible() for it in w.view._suggested)
    w.view.set_layer("suggest", True)
    assert all(it.isVisible() for it in w.view._suggested)
    _dispose(w)


def test_sem_and_fluo_open_shared_batch_window_and_brush_undo_hardening(app, tmp_path, monkeypatch):
    """SEM opens the shared BatchWindow from a measurement or saved method; Fluo opens BatchWindow
    for a z-stack with renamed channels; BrushSession.clear ignores empty frames and tool changes
    reset mid-stroke state."""
    from vexel.synthetic.fluo import NAMES, cells_volume
    from vexel.synthetic.sem import write_sem
    from vexel.ui.batch import BatchWindow
    from vexel.ui.brush import ERASE, OBJECT, BrushSession
    from vexel.ui.fluo_window import FluoWindow
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))

    # 1. BrushSession.clear() on an already-erased frame must not push a no-op undo entry
    bs = BrushSession(lambda _t: np.zeros((32, 32), np.float32), tmp_path / "brush")
    bs.stroke(0, OBJECT, [(10, 10), (14, 14)], size=4)
    bs.stroke(0, ERASE, [(10, 10), (14, 14)], size=20)
    assert not (bs.strokes[0] > 0).any()
    depth_before = len(bs._undo)
    bs.clear(0)
    assert len(bs._undo) == depth_before  # no extra no-op undo step

    # 2. SEM window opens shared BatchWindow from current measurement (without needing a saved method)
    sem_p = tmp_path / "s.tif"
    write_sem(sem_p, "thermo", pixel_size=4e-9, rows=260, cols=320)
    sw = SemWindow()
    sw._sync = True
    assert sw.open_path(sem_p, wait=True)
    assert sw.choose_method("particles")
    sw.run_analysis()
    app.processEvents()
    assert sw.open_batch() is True
    assert isinstance(sw._batch_window, BatchWindow)
    assert sw._batch_window.kind == "image" and sw._batch_window.pixel_um is None
    assert sw._batch_window.recipe.steps[-1].op == "sem.particles"
    _dispose(sw._batch_window)
    _dispose(sw)

    # 3. Fluo window opens shared BatchWindow for a z-stack and carries renamed channel names
    import tifffile

    stack, _ = cells_volume(size=96, n_cells=6, planes=16, seed=3)
    zp = tmp_path / "z.ome.tif"
    tifffile.imwrite(
        zp,
        stack.astype(np.float32),
        ome=True,
        metadata={
            "axes": "CZYX",
            "Channel": {"Name": list(NAMES[: stack.shape[0]])},
            "PhysicalSizeX": 0.5,
            "PhysicalSizeY": 0.5,
            "PhysicalSizeZ": 1.0,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
            "PhysicalSizeZUnit": "µm",
        },
    )
    fw = FluoWindow()
    fw.open_path(zp)
    fw.img.names[2] = "MyMarker"
    fw.choose_workflow("cells")
    # Default max projection
    assert fw.open_batch() is True
    assert isinstance(fw.batch_window, BatchWindow)
    assert fw.batch_window.recipe.input.z == "max"
    assert fw.batch_window.recipe.steps[0].params["names"][2] == "MyMarker"
    _dispose(fw.batch_window)
    # 3D mode
    idx_3d = fw.analyse_combo.findData("3d")
    if idx_3d >= 0:
        fw.analyse_combo.setCurrentIndex(idx_3d)
        assert fw.open_batch() is True
        assert fw.batch_window.recipe.steps[0].op == "fluo.analyze_3d"
        _dispose(fw.batch_window)
    _dispose(fw)


def test_droplet_suggestions_fill_in_a_recipe_and_are_logged(window, cells_dataset, monkeypatch, tmp_path):
    """✦ 用文字描述 without a sentence: the probe's suggestions (at most 3, reasons, no fluorescence
    without a fluorescence channel); a click fills in the recipe without running; the log keeps the
    suggestion and the choice, then a later switch; the 建议记录 switch turns it off."""
    from vexel.core import suggestion_log
    from vexel.core.config import set_config
    from vexel.packs.droplet.suggest import WORKFLOWS
    from vexel.ui.droplet.common import RECIPE, RECIPE_CELLS, RECIPE_FLUO, RECIPE_FLUO_CELLS
    from vexel.ui.droplet.common import WORKFLOWS as TILES

    assert [(k, n, f) for k, n, f, _t in TILES] == [(k, v[0], v[2]) for k, v in WORKFLOWS.items()]  # the rule layer's names are the tiles'
    assert [v[1] for v in WORKFLOWS.values()] == [RECIPE, RECIPE_CELLS, RECIPE_FLUO, RECIPE_FLUO_CELLS]
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    window._ask_load_earlier = lambda text: False
    window.open_path(cells_dataset / "droplets.ome.tif")
    window.cells_check.setChecked(False)
    window.workflow_tiles.describe.click()
    card = window.suggest_card
    assert window.probing() and "正在看一遍数据" in card.facts.text()
    loop = QEventLoop()
    poll = QTimer()
    poll.timeout.connect(lambda: None if window.probing() else loop.quit())
    poll.start(20)
    loop.exec()
    poll.stop()
    _flush_deletes()
    assert list(card.buttons) == ["cells", "size"] and "200 帧" in card.facts.text()
    assert "斑点" in card.buttons["cells"].text() and "阴阳性判读" in card.excluded.text()
    assert not window.is_running()
    card.buttons["cells"].click()
    assert window.recipe_name() == "droplet_encapsulation" and "还没有运行" in window.status.text() and not window.is_running()
    assert card.buttons["cells"].isChecked()
    (line,) = suggestion_log.read("droplet")
    assert (line["chosen"], line["via"], line["rank"]) == ("cells", "suggestion", 1) and line["probe"]["spots_per_object"] > 0.15
    assert str(cells_dataset) not in json.dumps(line)
    window.choose_workflow("size")
    assert suggestion_log.read("droplet")[-1]["event"] == "changed"
    set_config(suggestion_log.CONFIG_KEY, False)  # 偏好设置 → 工作流 → 建议记录 off
    window.suggest_workflows()
    card.buttons["cells"].click()
    assert len(suggestion_log.read()) == 2
    set_config(suggestion_log.CONFIG_KEY, True)
    window.cells_check.setChecked(False)


def test_sem_suggestions_fill_in_a_workflow_and_are_logged(app, tmp_path, monkeypatch):
    """✦ 用文字描述 without a sentence: suggestions from the 推荐 tag's recognition with its evidence
    and the metadata; a click picks the workflow as its tile would (nothing measured); the log keeps
    the suggestion and the choice; a sentence through the planner logs the choice as from words."""
    import tifffile

    from vexel.core import suggestion_log
    from vexel.packs.sem import calibrate as C
    from vexel.synthetic.sem import hole_array
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_OFFLINE", "1")
    img, _ = hole_array(seed=1)
    path = tmp_path / "holes.tif"
    tifffile.imwrite(path, (np.clip(img, 0, 1) * 65535).astype(np.uint16))
    C.save(C.manual(path, pixel_size=2e-9).confirm())
    w = SemWindow()
    w.open_path(path, wait=True)
    w.ai_tile.click()
    card = w.suggest_card
    assert not w.ai_box.isHidden() and not card.isHidden()
    assert list(card.buttons) == ["holes", "particles"] and card.question.isHidden()
    assert "2 nm/像素" in card.facts.text() and "接触孔阵列" in card.facts.text() and "等距排列" in card.buttons["holes"].text()
    assert not w._method_chosen and not w.ms.analyses
    card.buttons["holes"].click()
    assert w._method_chosen and w.recipe.currentData() == "holes" and not w.ms.analyses and "还没有运行" in w.ai_status.text()
    (line,) = suggestion_log.read("sem")
    assert (line["chosen"], line["via"], line["rank"], line["kind"]) == ("holes", "suggestion", 1, "holes")
    assert str(tmp_path) not in json.dumps(line)
    # a sentence: the card follows it and the planner's workflow is logged as chosen from the words
    w.ai_tile.click()
    w.ai_tile.click()
    w.generate_workflow("统计颗粒粒径", wait=True)
    assert next(iter(card.buttons)) == "particles" and "接触孔阵列" in card.conflict.text()
    last = suggestion_log.read("sem")[-1]
    assert (last["via"], last["words_workflow"], last["chosen"]) == ("words", "particles", w.recipe.currentData())
    # another image: the old suggestions go
    w.open_path(path, wait=True)
    assert w.suggestion is None and card.isHidden()
    _dispose(w)
