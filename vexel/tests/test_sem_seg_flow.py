"""The SEM window's 分割 step as a flow (2026-12-07):

① 工作流 (tiles, or a description turned into a workflow; 分割模型 under it) → ② 区域 → ③ 运行; when
the result is not good enough, 标注与训练: the results are hidden, at least three empty training
regions are outlined (SAM / brush), trained here or online, and the new model's result comes back
on 分割 with 继续微调 / 保存模型. Every image opens on ② 预处理 → 标定.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtCore import QCoreApplication  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def app():
    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    yield application


@pytest.fixture
def sem(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_TRAIN_WORKER_URL", raising=False)
    monkeypatch.delenv("VEXEL_TRAIN_WORKER_TOKEN", raising=False)
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w.resize(1440, 900)
    w.show()
    w._sync = True
    assert w.open_path(p, wait=True)
    yield w
    w.close()


def _outline_particles(w, box):
    """What a person does with SAM clicks: add an outline for every particle in ``box``."""
    from skimage import filters, measure

    x0, y0, x1, y1 = (int(v) for v in box)
    a = np.asarray(w.image, np.float32)[y0:y1, x0:x1]
    lab = measure.label(a > filters.threshold_otsu(a))
    for r in measure.regionprops(lab):
        if r.area < 12 or r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == lab.shape[0] or r.bbox[3] == lab.shape[1]:
            continue
        c = max(measure.find_contours((lab == r.label).astype(float), 0.5), key=len)
        poly = [(float(x + x0), float(y + y0)) for y, x in c[:: max(1, len(c) // 24)]]
        if len(poly) >= 3:
            w.add_particle_edit({"kind": "add", "polygon": poly, "source": "drawn"})


def test_every_image_opens_on_calibration(sem):
    from vexel.ui.preferences import DEFAULT_PREFS as DEFAULTS
    from vexel.ui.sem_window import TAB_CALIBRATION

    assert sem.tabs.currentIndex() == TAB_CALIBRATION
    assert DEFAULTS["open_default_step"] == "preprocess"
    sem._prefs["open_default_step"] = "auto"  # an older saved preference reads the same way
    sem._fresh = True
    sem.open_path(sem.path, wait=True)
    assert sem.tabs.currentIndex() == TAB_CALIBRATION


def test_segment_page_steps_in_order(sem, app):
    from vexel.ui.sem_window import TAB_AUTO
    from vexel.ui.workflow import TAB_RESULTS

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    app.processEvents()
    assert w.seg_page.isVisible() and not w.train_page.isVisible() and w.seg_page_btn.isChecked()
    # nothing chosen: no model step, no run, no results, no training prompt
    assert not w.model_step.isVisible() and not w.run_btn.isEnabled() and not w.improve_btn.isVisible()
    assert not w.details_section.isVisible() and not w.method_hint.isVisible() and not w.method_row.isVisible()
    assert not w.my_model_card.isVisible() and not w.fix_section.isVisible()
    # a particle workflow: its steps on one line, ② offers the classical method or a model
    w.recipe_tile["particles"].click()
    app.processEvents()
    assert w.model_step.isVisible() and w.seg_model.itemText(0) == "经典方法" and w.seg_model.currentData() == ""
    assert w.workflow_label.text().startswith("工作流：") and "→" in w.workflow_label.text()
    assert not w.auto_box.isVisible()  # settings: expert mode only
    # a workflow that cannot use a model: no ② step
    w.recipe_tile["lines"].click()
    app.processEvents()
    assert not w.model_step.isVisible()
    w.recipe_tile["particles"].click()
    # ③ run: one line of numbers, details folded, and the way to training
    an = w.run_analysis()
    app.processEvents()
    assert an is not None and not an.error
    assert w.improve_btn.isVisible() and "·" in w.auto_summary.text() and w.auto_summary.text().count("<br>") == 0
    w.tabs.setCurrentIndex(TAB_RESULTS)  # the details are on ④ 结果 (12-21)
    app.processEvents()
    assert w.details_section.isVisible() and not w.details_section.is_open()
    assert "<br>" in w.auto_summary_full.text()  # every number under 详细结果


def test_describe_the_workflow_in_words(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.ai_tile.setChecked(True)
    app.processEvents()
    assert w.ai_box.isVisible()
    # no sentence: nothing generated, the suggestions from the image instead (sem/suggest_panel)
    assert w.generate_workflow("", wait=True) is None and not w.suggest_card.isHidden()
    assert w.ai_status.text() in (w.suggestion.question.text if w.suggestion.question else "", "按这张图给出的建议：点一个填入设置，不会运行；或写一句话再点“生成”")
    plan = w.generate_workflow("统计颗粒的粒径分布", wait=True)
    app.processEvents()
    assert plan is not None and plan.recipe == "particles"
    assert w._method_chosen and w._cur_recipe() == "particles" and w.recipe_tile[w.recipe.currentData()].isChecked()
    assert "已生成" in w.ai_status.text() and not w.plan_card.isVisibleTo(w) and w.run_btn.isEnabled()
    assert not w.ms.analyses  # generated, not yet run: the person runs it


def _assert_no_large_fill(w) -> None:
    """No filled overlay covers a large part of the image (a measurement or training region's frame used
    to be filled with the mask colour, tinting the whole background)."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QGraphicsPathItem, QGraphicsRectItem

    sr = w.view.scene().sceneRect()
    for style in ("outline", "fill", "pseudocolor"):
        w.view.set_auto_style(style)
        for it in w.view._auto:
            if isinstance(it, (QGraphicsPathItem, QGraphicsRectItem)) and it.brush().style() != Qt.BrushStyle.NoBrush:
                br = it.boundingRect()
                assert br.width() * br.height() < 0.2 * sr.width() * sr.height(), (style, br)


def test_segmentation_frame_is_not_filled(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    assert [sh[0] for sh in w._auto_shapes()][:1] == ["frame"]
    _assert_no_large_fill(w)


def test_training_page_hides_results_and_needs_three_complete_regions(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    shown = len(w._auto_shapes())
    assert shown > 0
    w.improve_btn.click()
    app.processEvents()
    assert w.train_page.isVisible() and not w.seg_page.isVisible() and w.train_page_btn.isChecked()
    assert w._auto_shapes() == [] and w.view.tool == "train_roi"  # the segmentation is hidden, a region is asked for
    from vexel.ui.train_panel import cloud_possible

    assert w.train_online_btn.isEnabled() == cloud_possible() and w.train_local_btn.isChecked() and w._train_quality_choice() == "quick"
    boxes = [[10, 10, 200, 130], [200, 130, 390, 250], [10, 130, 200, 250]]
    for k, box in enumerate(boxes, start=1):
        r = w.add_training_roi(box)
        assert r.purpose == "train" and r.outlines and w.view.tool == "fix_outline" and w.annot_buttons["fix_outline"].isChecked()
        an = next(a for a in w.analyses if a.spec.id == r.id)
        assert int(an.value("particles") or 0) == 0  # empty: nothing pre-filled
        assert not w.train_btn.isEnabled()
        _outline_particles(w, box)
        w.roi_done_btn.setChecked(True)
        assert f"{k} / 3" in w.roi_count.text()
    assert w.train_btn.isEnabled() and w.train_info.text().startswith("可以训练 · 本机（") and "分钟" in w.train_info.text()
    if w.train_online_btn.isEnabled():  # the estimate follows the choice, before training starts
        w.train_online_btn.setChecked(True)
        assert "在线" in w.train_info.text()
        w.train_local_btn.setChecked(True)
        assert "本机（" in w.train_info.text()
    assert all(sh for sh in w._auto_shapes())  # only the training regions are drawn
    # region frames are bold outlines, never filled (any display style): the image inside a training region stays visible
    frames = [sh for sh in w._auto_shapes() if sh[0] == "frame"]
    assert len(frames) == 3 and not any(sh[0] == "polygon" and len(sh[1]) == 4 and sh[4].startswith("A") for sh in w._auto_shapes())
    _assert_no_large_fill(w)
    w.set_seg_page("segment")
    assert len(w._auto_shapes()) == shown and w.view.tool == "pan"


def test_online_training_when_a_server_is_set_up(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("VEXEL_TRAIN_WORKER_URL", "https://gpu.example.test")
    monkeypatch.setenv("VEXEL_TRAIN_WORKER_TOKEN", "t")
    p = tmp_path / "a.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=200, cols=300)
    w = SemWindow()
    try:
        assert w.train_online_btn.isEnabled()
        w.train_online_btn.setChecked(True)
        assert w._train_quality_choice() == "cloud"
        w.train_local_btn.setChecked(True)
        assert w._train_quality_choice() == "quick"
    finally:
        w.close()


def test_train_then_new_result_continue_or_keep(sem, app, monkeypatch):
    """The whole loop with a tiny training: three outlined regions → train here → the new model
    segments the image on 分割 (the old particle result replaced) → 保存模型 makes it 我的模型."""
    pytest.importorskip("torch")
    from vexel.ui import train_panel
    from vexel.ui.sem_window import TAB_AUTO

    monkeypatch.setitem(train_panel.QUALITY, "quick", (16, 1, 1))
    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    first = w.run_analysis()
    w.set_seg_page("train")
    for box in ([10, 10, 200, 130], [200, 130, 390, 250], [10, 130, 200, 250]):
        w.add_training_roi(box)
        _outline_particles(w, box)
        w.roi_done_btn.setChecked(True)
    res = w.train_model(license="test images", customer=False, wait=True)
    app.processEvents()
    assert res is not None
    # back on 分割 with the new model chosen in ② and its result instead of the classical one
    assert w.seg_page.isVisible() and w.train_outcome.isVisible() and not w.improve_btn.isVisible()
    assert w.seg_model.currentData() == res["ref"]
    results = [a for a in w.ms.analyses if a.recipe == "particles" and a.purpose != "train"]
    assert len(results) == 1 and results[0].id != first.spec.id and results[0].params.get("model") == res["ref"]
    assert "新模型" in w.train_outcome_text.text()
    # 继续微调 goes back to the regions; the next training starts from this model
    w.finetune_btn.click()
    assert w.train_page.isVisible() and len(w._rois()) == 3
    w.set_seg_page("segment")
    # saved as the person's own model; the window goes on starting with the standard one until they say otherwise
    assert res["ref"].startswith("user-") and not res["enabled"] and train_panel.my_model() is None
    assert w.keep_model_btn.isEnabled()
    w.keep_model_btn.click()
    assert train_panel.my_model() == res["ref"] == w._particle_model() and not w.keep_model_btn.isEnabled()


# -- opening never processes the image (2026-12-07) ----------------------------------------------------


def _nothing_runs(w):
    """Nothing chosen, previewed or switched on."""
    return (not w._method_chosen and not any(b.isChecked() for b in w.recipe_tile.values()) and not w.run_btn.isEnabled()
            and w.live_result is None and not w._preview_shapes and not w._live_timer.isActive())  # fmt: skip


def test_new_image_opens_on_calibration_with_nothing_switched_on(sem, app):
    from vexel.ui.sem_window import TAB_CALIBRATION

    w = sem
    app.processEvents()
    assert w.tabs.currentIndex() == TAB_CALIBRATION
    assert not w.ms.analyses and not w.ms.processing.steps and not w.ms.items  # no workflow, no preprocessing
    assert _nothing_runs(w)
    assert not any(w.workflow.is_skipped(s) for s in w.workflow.skipped)  # no step advanced or skipped


def test_a_saved_auto_method_is_not_applied_on_open(sem, app, tmp_path):
    from vexel.packs.sem import methods

    w = sem
    w.recipe_tile["particles"].click()
    an = w.run_analysis()
    methods.save(methods.from_record(w.ms, an.spec, "颗粒"))
    methods.set_auto("颗粒")  # an older setting: apply to every image opened
    other = tmp_path / "b.tif"
    from vexel.synthetic.sem import write_sem

    write_sem(other, "thermo", pixel_size=4e-9, rows=300, cols=400, seed=3)
    assert w.open_path(other, wait=True)
    app.processEvents()
    assert not w.ms.analyses and _nothing_runs(w) and not w.method_auto.isVisible()


def test_opening_in_the_background_and_from_the_launcher(app, tmp_path, monkeypatch):
    from vexel.synthetic.sem import write_sem
    from vexel.ui import launcher
    from vexel.ui.sem_window import TAB_CALIBRATION

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    p = tmp_path / "c.tif"
    write_sem(p, "thermo", pixel_size=4e-9, rows=300, cols=400)
    w = launcher.open_module("sem", p)  # the launcher / a file given on the command line; calibrates in a thread
    try:
        for _ in range(400):
            app.processEvents()
            if w.cal is not None and w._thread is None or (w.cal is not None and not w._thread.isRunning()):
                break
            w._thread.wait(20) if w._thread is not None else None
        app.processEvents()
        assert w.cal is not None and w.tabs.currentIndex() == TAB_CALIBRATION
        assert not w.ms.analyses and not w.ms.processing.steps and _nothing_runs(w)
    finally:
        w.close()


def test_earlier_results_are_shown_but_the_steps_start_again(sem, app):
    """A processed (or half-processed) image shows what was done, opens on 标定, and nothing is
    rerun, previewed or chosen until the person picks a method on ④."""
    from vexel.packs.sem.process import Step
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    w._push_undo()
    w.ms.processing.steps.append(Step(op="denoise"))
    w._changed()
    n_shapes = len(w._auto_shapes())
    assert n_shapes > 0
    w.open_path(w.path, wait=True)  # open it again later
    app.processEvents()
    assert w.tabs.currentIndex() == TAB_CALIBRATION
    assert len(w.ms.analyses) == 1 and [s.op for s in w.ms.processing.steps] == ["denoise"]  # the earlier work is kept
    assert len(w._auto_shapes()) == n_shapes  # and shown on the image
    assert _nothing_runs(w)
    w.tabs.setCurrentIndex(TAB_AUTO)  # the person walks to ④ later: still nothing previews by itself
    app.processEvents()
    assert _nothing_runs(w) and len(w.ms.analyses) == 1
    w.recipe_tile["particles"].click()  # until a method is chosen
    assert w._method_chosen and w.run_btn.isEnabled()


# -- 标注与训练: selecting and deleting a training region (2026-12-07) --------------------------------------


def _three_regions(w):
    from vexel.ui.sem_window import TAB_AUTO

    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_page("train")
    boxes = ([10, 10, 200, 130], [200, 130, 390, 250], [10, 130, 200, 250])
    for box in boxes:
        w.add_training_roi(box)
        _outline_particles(w, box)
        w.roi_done_btn.setChecked(True)
    return boxes


def _colours_of(w, spec_id):
    an = next(a for a in w.analyses if a.spec.id == spec_id)
    n = len(an.shapes)
    start = 0
    for a in w.analyses:  # the drawn shapes are the training regions' shapes, in record order
        if a.spec.purpose != "train" or a.error:
            continue
        if a.spec.id == spec_id:
            break
        start += len(a.shapes)
    return {sh[2] for sh in w.view._auto_shapes[start : start + n]}, n


def test_selecting_a_region_highlights_its_frame_and_particles(sem, app):
    from vexel.ui.sem_window import ROI_OTHER, ROI_SELECTED

    w = sem
    _three_regions(w)
    rois = w._rois()
    sel = w.select_training_roi(1)
    app.processEvents()
    assert sel.id == rois[1].id and w.roi_list.currentRow() == 1
    colours, n = _colours_of(w, rois[1].id)
    assert colours == {ROI_SELECTED} and n > 1  # the frame and every outlined particle
    for other in (rois[0], rois[2]):
        assert _colours_of(w, other.id)[0] == {ROI_OTHER}
    w.select_training_roi(0)
    assert _colours_of(w, rois[0].id)[0] == {ROI_SELECTED} and _colours_of(w, rois[1].id)[0] == {ROI_OTHER}


def test_deleting_a_region_removes_its_particles_everywhere_and_undo_restores(sem, app, tmp_path):
    from vexel.packs.sem.annotate import split_samples

    w = sem
    _three_regions(w)
    rois = w._rois()
    import json

    norm = lambda e: json.loads(json.dumps(e))  # noqa: E731  (tuples and lists alike, as saved)
    keep_edits = {r.id: norm(r.edits) for r in rois}
    gone = rois[1]
    notes = lambda: [smp.note for part in split_samples(w.ms, w.image, "a.tif")[:2] for smp in part]  # noqa: E731
    assert any(f"A{gone.id} " in n for n in notes())
    shapes_before = len(w._auto_shapes())
    w.select_training_roi(1)
    assert w.roi_delete_btn.isEnabled()
    w.roi_delete_btn.click()
    app.processEvents()
    # the region and its outlined particles are gone: record, list, picture, training data
    assert gone.id not in {a.id for a in w.ms.analyses} and len(w._rois()) == 2 and w.roi_list.count() == 2
    assert len(w._auto_shapes()) < shapes_before and all(a.spec.id != gone.id for a in w.analyses)
    assert notes() and not any(f"A{gone.id} " in n for n in notes())  # nothing of it is trained on or held back
    assert not w.train_btn.isEnabled() and "1 个" in w.train_info.text()  # three are needed again
    # the other regions and their particles are untouched
    for r in w._rois():
        assert norm(r.edits) == keep_edits[r.id] and r.checked
    # saved: opening the image again shows the same two regions
    w.open_path(w.path, wait=True)
    assert len(w._rois()) == 2
    # undo brings a deleted region back with its particles
    w.set_seg_page("train")
    w.select_training_roi(0)
    first = w._rois()[0]
    w.delete_training_roi()
    assert len(w._rois()) == 1
    w.undo()
    back = next(r for r in w._rois() if r.id == first.id)
    assert norm(back.edits) == keep_edits[first.id] and len(w._rois()) == 2


def test_delete_key_on_the_region_list(sem, app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    w = sem
    _three_regions(w)
    w.select_training_roi(2)
    w.roi_list.setFocus()
    app.processEvents()
    QTest.keyClick(w.roi_list, Qt.Key.Key_Delete)
    app.processEvents()
    assert len(w._rois()) == 2
    w.select_training_roi(0)
    w.roi_list.setFocus()
    QTest.keyClick(w.roi_list, Qt.Key.Key_Backspace)
    app.processEvents()
    assert len(w._rois()) == 1


# -- 2026-12-07 (2): 标注与训练 from scratch, 微调 from the automatic result, the curtain everywhere ----------


def test_annotate_tab_starts_from_scratch(sem, app):
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    assert w._auto_shapes()  # the automatic result on 分割
    w.train_page_btn.click()  # the tab next to 分割
    app.processEvents()
    assert w.train_page.isVisible() and w.train_mode == "scratch"
    assert w._auto_shapes() == [] and w.view._auto_shapes == []  # no automatic segmentation shown
    r = w.add_training_roi([10, 10, 200, 130])
    an = next(a for a in w.analyses if a.spec.id == r.id)
    assert int(an.value("particles") or 0) == 0 and "自动" not in r.name  # nothing pre-filled
    assert [sh for sh in w._auto_shapes() if sh[0] == "polygon" and not sh[4]] == []  # only the region's (labelled) frame


def test_finetune_keeps_the_automatic_result_and_trains_on_kept_deleted_and_added(sem, app):
    from vexel.packs.sem.annotate import split_samples
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w._ask = lambda *_a: True
    w.recipe_tile["particles"].click()  # 颗粒 picks the method the image's appearance points to; this test is about 灰度阈值
    w.variant_combo.setCurrentIndex(w.variant_combo.findData("particles"))
    auto = w.run_analysis()
    n_auto_shapes = sum(1 for sh in auto.shapes if sh[0] == "polygon")
    assert w.improve_row.isVisible() and w.finetune_result_btn.isVisible()
    w.finetune_result_btn.click()  # 微调这个结果
    app.processEvents()
    assert w.train_page.isVisible() and w.train_mode == "finetune"
    assert sum(1 for sh in w._auto_shapes() if sh[0] in ("polygon", "frame")) == n_auto_shapes  # the automatic overlay stays (its frame drawn as "frame")
    boxes = ([10, 10, 200, 130], [200, 130, 390, 250], [10, 130, 200, 250])
    rois = []
    for box in boxes:
        r = w.add_training_roi(box)
        an = next(a for a in w.analyses if a.spec.id == r.id)
        assert int(an.value("particles") or 0) > 0 and "自动结果" in r.name  # starts from the automatic result
        rois.append(r)
    # inside the regions the region's own particles show, not the automatic ones twice
    shown = sum(1 for sh in w._auto_shapes() if sh[0] in ("polygon", "frame"))
    in_rois = sum(sum(1 for sh in a.shapes if sh[0] == "polygon") for a in w.analyses if a.spec.purpose == "train")
    assert shown < n_auto_shapes + in_rois
    # in the first region: delete one automatic particle, add one by hand, leave the rest
    first = rois[0]
    w.select_training_roi(0)
    an = next(a for a in w.analyses if a.spec.id == first.id)
    particles = [sh for sh in an.shapes if sh[0] == "polygon" and not sh[4]]  # (the frame carries the label)
    n_before = len(particles)
    x, y = particles[0][3]  # a particle's centre, image pixels
    w.add_particle_edit({"kind": "delete", "at": (float(x), float(y))})
    w.add_particle_edit({"kind": "add", "polygon": [(150, 100), (158, 100), (158, 108), (150, 108)], "source": "drawn"})
    for k in range(3):
        w.select_training_roi(k)
        w.roi_done_btn.setChecked(True)
    assert w.train_btn.isEnabled()
    samples = [s for part in split_samples(w.ms, w.image, "a.tif")[:2] for s in part]
    mine = [s for s in samples if f"A{first.id} " in s.note]
    assert mine and all("automatic" in s.note and "2 corrections" in s.note for s in mine)  # traceable
    n_labels = sum(len(np.unique(s.labels["particles"])) - 1 for s in mine)
    after = next(a for a in w.analyses if a.spec.id == first.id)
    assert after.extra.get("edit_status") == ["applied", "applied"]
    assert n_labels == n_before  # one deleted, one added, the untouched automatic ones kept
    lab = next(s for s in mine).labels["particles"]
    assert lab.max() > 0


def test_confirming_automatic_particles_in_a_region(sem, app):
    """逐个确认: amber dots on the automatic particles nobody reviewed, one click confirms one,
    确认本区域全部自动颗粒 confirms the rest; only reviewed particles are ground truth."""
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.run_analysis()
    w.finetune_result_btn.click()
    app.processEvents()
    roi = w.add_training_roi([10, 10, 390, 290])  # several particles: one confirmed is a part of them
    w.select_training_roi(0)
    n, rev, pts = w.review_state()
    assert n > 0 and rev == 0 and len(pts) == n  # all found automatically, none looked at
    w.roi_confirm_btn.setChecked(True)
    assert w.view.tool == "fix_confirm" and len(w.view._examples) == n  # one dot each
    w._shape_done("fix_confirm", [pts[0]])
    assert w.review_state()[1] == 1 and len(w.view._examples) == n - 1
    assert "已看过 1/" in w.roi_list.item(0).text()
    assert w.confirm_roi_all(ask=False) == n - 1
    assert w.review_state()[1] == n and not w.view._examples
    w.undo()
    assert w.review_state(next(r for r in w._rois() if r.id == roi.id))[1] == 1  # undoable
    w.roi_confirm_btn.setChecked(False)
    assert w.view.tool != "fix_confirm" and not w.view._examples


def test_finetune_needs_a_particle_result(sem, app):
    w = sem
    assert w.start_finetune() is None and w.train_mode == "scratch"


def test_curtain_is_one_switch_on_every_page(sem, app):
    from vexel.packs.sem.process import Step
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, TAB_PROCESSING, TAB_REPORT

    w = sem
    w.ms.processing.steps.append(Step(op="denoise"))  # something to compare with
    w._changed()
    toolbar = [a for tb in w.findChildren(__import__("qtpy.QtWidgets", fromlist=["QToolBar"]).QToolBar) for a in tb.actions()]
    assert w.split_act in toolbar and w.split_act.isEnabled() and w.split_act.iconText() == "卷帘"
    for tab in (TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, TAB_AUTO, TAB_REPORT, TAB_PROCESSING):
        w.tabs.setCurrentIndex(tab)
        app.processEvents()
        w.split_act.trigger()  # on
        assert w.split_act.isChecked() and w.compare_on.isChecked() and w.view.split is not None, tab
        w.tabs.setCurrentIndex(TAB_MEASURE if tab != TAB_MEASURE else TAB_AUTO)  # kept when the page changes
        assert w.view.split is not None and w.split_act.isChecked()
        w.tabs.setCurrentIndex(tab)
        w.split_act.trigger()  # off
        assert not w.split_act.isChecked() and w.view.split is None, tab
    # switching the curtain on the 分割 page does not touch the segmentation preview
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.recipe_tile["particles"].click()
    w.live_preview(wait=True)
    assert w.live_result is not None
    w.split_act.trigger()
    w.split_act.trigger()
    assert w.live_result is not None


def test_classes_background_and_partial_regions(sem, app):
    """标注与训练 with classes: a second class added, particles outlined in either class or moved to
    another, background painted in a region that is not complete (the rest of it unknown), the
    samples carry class maps, and deleting a class gives its particles to the first one."""
    from vexel.packs.sem import annotate
    from vexel.packs.sem.classes import colour, shared
    from vexel.ui.sem_window import TAB_AUTO

    w = sem
    w.tabs.setCurrentIndex(TAB_AUTO)
    w.set_seg_page("train")
    assert w.class_pick.count() == 1 and w.current_class() == 1
    assert w.add_class("团聚体") == 2
    assert w.ms.classes == ["颗粒", "团聚体"] and shared() == ["颗粒", "团聚体"] and w.current_class() == 2
    w.select_class(1)
    boxes = ([10, 10, 200, 130], [200, 130, 390, 250], [10, 130, 200, 250])
    for box in boxes[:2]:
        w.add_training_roi(box)
        _outline_particles(w, box)
        w.roi_done_btn.setChecked(True)
    roi = w._rois()[0]
    an = next(a for a in w.analyses if a.spec.id == roi.id)
    x, y = (an.objects["x"].iloc[0], an.objects["y"].iloc[0])  # image pixels (no scale on a px image) of the first particle
    sx = w.ms.scale.pixel_size or 1.0
    w.select_training_roi(0)
    w.select_class(2)
    w._shape_done("fix_classify", [[x / sx, y / sx]])
    assert roi.edits[-1] == {"kind": "classify", "at": (x / sx, y / sx), "cls": 2}
    an = next(a for a in w.analyses if a.spec.id == roi.id)
    assert set(an.objects["category"]) == {"颗粒", "团聚体"} and an.value("category_2") == 1
    kinds = {(sh[0], sh[2]) for sh in w._auto_shapes()}
    assert ("classed", colour(2)) in kinds and ("classed", colour(1)) in kinds  # the selected region keeps its class colours
    _assert_no_large_fill(w)
    # a third region, partial: a few particles (class 2) and some background painted with the brush
    third = w.add_training_roi(boxes[2])
    w.add_particle_edit({"kind": "add", "polygon": [(30, 150), (50, 150), (50, 170), (30, 170)], "source": "drawn"})
    assert third.edits[-1]["cls"] == 2  # an added particle has the chosen class
    assert not w._has_training_data()
    w.set_tool("fix_background")
    w.brush_paint(120, 220, start=True)
    w.brush_paint(180, 220)
    w._brush_confirm()
    assert third.edits[-1]["kind"] == "background" and annotate.usable(third) == "partial"
    assert "部分标注" in w.roi_list.item(2).text() and w._has_training_data() and w.train_btn.isEnabled()
    train, test, notes = annotate.split_samples(w.ms, w.image)
    assert all("particles" in s.classes for s in train + test)
    part = next(s for s in train if "partial" in s.note)
    assert (part.classes["particles"] == annotate.UNKNOWN).any() and (part.classes["particles"] == 2).any()
    assert all("partial" not in s.note for s in test)
    # deleting the class: its particles go to the first, undo brings it back
    assert w.remove_class(2, ask=False)
    assert w.ms.classes == [] and all((e.get("cls") or 1) == 1 for e in roi.edits + third.edits) and w.class_pick.count() == 1
    w.undo()
    assert w.ms.classes == ["颗粒", "团聚体"] and w._rois()[0].edits[-1]["cls"] == 2
