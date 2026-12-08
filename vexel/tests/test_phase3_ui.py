"""Phase 3 UI tests: 5-step skippable workflow, quick preprocessing, wheel threshold/opacity,
three-tier one-click clear + undo toast, spotlight click-highlighting, and preferences/shortcuts."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")

from qtpy.QtCore import QCoreApplication, QEvent  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def app():
    QCoreApplication.setOrganizationName("VexelTests")
    application = QApplication.instance() or QApplication([])
    from vexel.ui.theme import apply

    apply(application, dark=False)
    yield application
    _flush_deletes()


def _flush_deletes() -> None:
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _dispose(window) -> None:
    window.close()
    window.deleteLater()
    _flush_deletes()


def _visible_controls(w) -> int:
    from qtpy.QtWidgets import QAbstractButton, QAbstractSpinBox, QComboBox, QLineEdit, QSlider, QTabBar, QToolButton

    n = sum(
        c.isVisible() and not (isinstance(c, QToolButton) and isinstance(c.parent(), QTabBar)) and c.objectName() != "infoButton"  # ⓘ: help only
        for cls in (QAbstractButton, QComboBox, QLineEdit, QAbstractSpinBox, QSlider)
        for c in w.findChildren(cls)
    )
    return n + sum(tb.isTabVisible(i) for tb in w.findChildren(QTabBar) if tb.isVisible() for i in range(tb.count()))


def _open_sample(tmp_path: Path, monkeypatch, app, *, style: str = "thermo"):
    from vexel.synthetic.sem import write_sem
    from vexel.ui.sem_window import SemWindow

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("VEXEL_PREVIEW", raising=False)
    p = tmp_path / f"sample_{style}.tif"
    write_sem(p, style, pixel_size=4e-9, rows=300, cols=400)
    w = SemWindow()
    w._sync = True
    w.resize(1440, 900)
    w.show()
    assert w.open_path(p, wait=True)
    app.processEvents()
    return w


def test_workflow_state_and_skip_transitions():
    from vexel.ui.workflow import (
        SKIPPABLE_STEPS,
        TAB_AUTO,
        TAB_CALIBRATION,
        TAB_DATABAR,
        TAB_MEASURE,
        TAB_PROCESSING,
        TAB_REPORT,
        WorkflowState,
        WorkflowStep,
        tab_to_workflow,
    )

    assert SKIPPABLE_STEPS == frozenset(
        {WorkflowStep.PREPROCESS, WorkflowStep.MEASURE, WorkflowStep.SEGMENT, WorkflowStep.REPORT}
    )
    assert tab_to_workflow(TAB_CALIBRATION) == WorkflowStep.PREPROCESS
    assert tab_to_workflow(TAB_DATABAR) == WorkflowStep.PREPROCESS
    assert tab_to_workflow(TAB_PROCESSING) == WorkflowStep.PREPROCESS
    assert tab_to_workflow(TAB_MEASURE) == WorkflowStep.MEASURE
    assert tab_to_workflow(TAB_AUTO) == WorkflowStep.SEGMENT
    assert tab_to_workflow(TAB_REPORT) == WorkflowStep.REPORT

    st = WorkflowState()
    assert not st.mark_skipped(WorkflowStep.IMPORT)
    for step in (WorkflowStep.PREPROCESS, WorkflowStep.MEASURE, WorkflowStep.SEGMENT, WorkflowStep.REPORT):
        assert st.mark_skipped(step)
        assert st.is_skipped(step)
        assert st.status_of(step) == "skipped"
        st.clear_skipped(step)
        assert not st.is_skipped(step)
        assert st.status_of(step) == "idle"


def test_preferences_presets_persistence_and_conflict_detection(tmp_path, monkeypatch):
    from vexel.ui.preferences import (
        detect_shortcut_conflicts,
        load_prefs,
        resolved_shortcuts,
        save_prefs,
    )

    monkeypatch.setenv("VEXEL_HOME", str(tmp_path / "home"))
    prefs = load_prefs()
    assert prefs["shortcut_preset"] == "vexel"
    assert prefs["live_debounce_ms"] == 120

    # Vexel and ImageJ presets must have zero default conflicts
    assert detect_shortcut_conflicts(resolved_shortcuts(prefs)) == {}
    ij_prefs = {**prefs, "shortcut_preset": "imagej", "shortcut_overrides": {}}
    assert detect_shortcut_conflicts(resolved_shortcuts(ij_prefs)) == {}

    # Custom conflict detection
    bad = resolved_shortcuts(prefs)
    bad["toggle_split"] = bad["toggle_overlay"]
    conflicts = detect_shortcut_conflicts(bad)
    assert bad["toggle_overlay"].lower() in conflicts
    assert {"toggle_split", "toggle_overlay"}.issubset(set(conflicts[bad["toggle_overlay"].lower()]))

    # Persistence roundtrip
    saved = save_prefs({**prefs, "live_debounce_ms": 80, "wheel_sensitivity": "fine"})
    assert saved["live_debounce_ms"] == 80
    reloaded = load_prefs()
    assert reloaded["live_debounce_ms"] == 80
    assert reloaded["wheel_sensitivity"] == "fine"


def test_sem_workflow_five_steps_skippable_and_first_screen_budget(app, tmp_path, monkeypatch):
    from vexel.ui.sem_window import TAB_AUTO, TAB_CALIBRATION, TAB_DATABAR, TAB_MEASURE, TAB_REPORT
    from vexel.ui.workflow import WorkflowStep

    w = _open_sample(tmp_path, monkeypatch, app)
    try:
        # First-screen control budget discipline preserved; every image opens on 标定 (2026-12-07)
        assert w.tabs.currentIndex() == TAB_CALIBRATION
        assert _visible_controls(w) <= 17
        assert w.skip_btn.isVisible()

        # Skip Preprocess without confirming databar -> jumps directly to Measure
        nxt = w.skip_step()
        app.processEvents()
        assert nxt == WorkflowStep.MEASURE
        assert w.tabs.currentIndex() == TAB_MEASURE
        assert w.workflow.is_skipped(WorkflowStep.PREPROCESS)
        assert not w.cal.crop_confirmed

        # Skip Measure -> jumps to Segment
        assert w.skip_step() == WorkflowStep.SEGMENT
        assert w.tabs.currentIndex() == TAB_AUTO
        assert w.workflow.is_skipped(WorkflowStep.MEASURE)

        # Skip Segment -> jumps to Report
        assert w.skip_step() == WorkflowStep.REPORT
        assert w.tabs.currentIndex() == TAB_REPORT
        assert w.workflow.is_skipped(WorkflowStep.SEGMENT)

        # Skip Report -> stays non-blocking and marks Report skipped
        assert w.skip_step() is None
        assert w.workflow.is_skipped(WorkflowStep.REPORT)

        # Jump back to Preprocess -> clears skipped flag and lets user confirm databar later
        w.jump_workflow(WorkflowStep.PREPROCESS)
        app.processEvents()
        assert not w.workflow.is_skipped(WorkflowStep.PREPROCESS)
        assert w.tabs.currentIndex() == TAB_DATABAR
        w.confirm_databar()
        assert w.cal.crop_confirmed
        assert w.workflow.done[WorkflowStep.PREPROCESS]
    finally:
        _dispose(w)


def test_sem_quick_prep_strip_and_preprocessing_summary(app, tmp_path, monkeypatch):
    """The quick switches turn whole-image corrections on and off (they really change the image);
    the 分割 page's summary names the whole-image steps and its workflow line the method's own steps."""
    import numpy as np

    from vexel.ui.sem_window import TAB_AUTO, TAB_PROCESSING

    w = _open_sample(tmp_path, monkeypatch, app)
    try:
        w._open_prep_subtab(TAB_PROCESSING)
        app.processEvents()
        assert w.tabs.currentIndex() == TAB_PROCESSING
        assert w.quick_prep.isVisible()
        # whole-image corrections, plus the two segmentation preprocessing steps (they feed segmentation only)
        assert set(w.quick_prep.buttons) == {"destripe", "background", "denoise", "multiscale_fusion", "deconvolve"}

        before = np.array(w.result.analysis, copy=True) if getattr(w, "result", None) is not None else None
        w.quick_prep.buttons["denoise"].click()
        app.processEvents()
        assert "denoise" in [s.op for s in w.ms.processing.active()]
        if before is not None and getattr(w, "result", None) is not None:
            assert not np.array_equal(before, w.result.analysis)

        w.tabs.setCurrentIndex(TAB_AUTO)
        w.set_seg_mode("preset")
        w.recipe_tile["particles_edge"].click()
        app.processEvents()
        text = w.prep_summary.text.text()
        assert "全图" in text and "去噪" in text
        assert "去噪" in w.workflow_label.text() and "颗粒与缺陷" in w.workflow_label.text()  # the method's own steps, in order

        w.prep_summary.edit_btn.click()
        app.processEvents()
        assert w.tabs.currentIndex() in (TAB_PROCESSING, 0, 1)
    finally:
        _dispose(w)


def test_sem_three_tier_clear_and_undo_toast(app, tmp_path, monkeypatch):
    from vexel.ui.sem_window import TAB_AUTO

    w = _open_sample(tmp_path, monkeypatch, app)
    try:
        # Add two manual line measurements
        w._shape_done("line", [[20.0, 20.0], [120.0, 20.0]])
        w._shape_done("line", [[20.0, 60.0], [140.0, 60.0]])
        assert len(w.ms.items) == 2

        # Run a particle segmentation
        w.tabs.setCurrentIndex(TAB_AUTO)
        w.set_seg_mode("preset")
        w.recipe.setCurrentIndex(w.recipe.findData("particles"))
        w.run_analysis()
        app.processEvents()
        assert len(w.ms.analyses) == 1
        assert w.clear_all_act.isVisible() and w.clear_all_act.isEnabled()

        # Tier 1: Clear measurements only (keeps segmentation) + Undo restores
        w.delete_all()
        app.processEvents()
        assert len(w.ms.items) == 0 and len(w.ms.analyses) == 1
        assert w.view.toast.isVisible() and w.view.toast.undo_btn.isVisible()
        w.undo()
        app.processEvents()
        assert len(w.ms.items) == 2 and len(w.ms.analyses) == 1

        # Tier 2: Clear segmentations only (keeps measurements) + Undo restores
        w.clear_analyses()
        app.processEvents()
        assert len(w.ms.items) == 2 and len(w.ms.analyses) == 0
        assert w.view.toast.isVisible()
        w.undo()
        app.processEvents()
        assert len(w.ms.items) == 2 and len(w.ms.analyses) == 1

        # Tier 3: Clear ALL results & overlays in one click + single Undo restores everything
        w.clear_all_results()
        app.processEvents()
        assert len(w.ms.items) == 0 and len(w.ms.analyses) == 0
        assert not w.clear_all_act.isVisible()
        assert w.view.toast.isVisible() and w.view.toast.undo_btn.isVisible()
        w.undo()
        app.processEvents()
        assert len(w.ms.items) == 2 and len(w.ms.analyses) == 1
    finally:
        _dispose(w)


def test_sem_wheel_threshold_opacity_style_and_peek(app, tmp_path, monkeypatch):
    from vexel.ui.sem_window import TAB_AUTO

    w = _open_sample(tmp_path, monkeypatch, app)
    try:
        w.tabs.setCurrentIndex(TAB_AUTO)
        w.set_seg_mode("preset")
        w.recipe.setCurrentIndex(w.recipe.findData("particles"))
        app.processEvents()

        # Wheel threshold adjustment (coarse and fine) updates active numeric parameter + HUD
        found = w._active_wheel_param()
        assert found is not None
        _prm, widget, _label = found
        v0 = float(widget.value())
        v1 = w.adjust_threshold_by_wheel(1, fine=False)
        assert v1 is not None and v1 != v0
        assert w.view.hud.isVisible()
        v2 = w.adjust_threshold_by_wheel(-1, fine=True)
        assert v2 is not None and v2 != v1

        # Overlay opacity adjustment
        a0 = w.view.overlay_opacity
        a1 = w.adjust_overlay_opacity(-2)
        assert a1 < a0 and w.view.overlay_opacity == a1

        # Wheel threshold mode toggle
        assert not w.view.wheel_threshold_mode
        assert w.toggle_wheel_threshold_mode() is True
        assert w.view.wheel_threshold_mode and w.view.wheel_mode_btn.isVisible()
        assert w.toggle_wheel_threshold_mode() is False
        assert not w.view.wheel_threshold_mode and not w.view.wheel_mode_btn.isVisible()

        # default is pseudocolor (shared visual tokens); cycle pseudocolor -> outline -> fill -> pseudocolor
        assert w.view.auto_style == "pseudocolor"
        assert w.cycle_segmentation_style() == "outline"
        assert w.cycle_segmentation_style() == "fill"
        assert w.cycle_segmentation_style() == "pseudocolor"

        # Peek original temporarily hides overlays and restores them on release
        assert w.view.overlays_on
        w.view.set_peek_original(True)
        assert not w.view.overlays_on
        w.view.set_peek_original(False)
        assert w.view.overlays_on
    finally:
        _dispose(w)


def test_sem_spotlight_click_multiselect_escape_and_delete(app, tmp_path, monkeypatch):
    from vexel.ui.sem_window import TAB_AUTO

    w = _open_sample(tmp_path, monkeypatch, app)
    try:
        w.tabs.setCurrentIndex(TAB_AUTO)
        w.set_seg_mode("preset")
        w.recipe.setCurrentIndex(w.recipe.findData("particles"))
        w.run_analysis()
        app.processEvents()

        an = w._shown_result()
        assert an is not None and len(an.objects) >= 2
        n_initial = len(an.objects)

        p0 = w._object_pixel(an, 0)
        p1 = w._object_pixel(an, 1)
        assert p0 is not None and p1 is not None

        # Single click spotlights object 0 and dims all other segmentation shapes
        w._pick_object_at(p0[0], p0[1], multi=False)
        app.processEvents()
        assert 0 in w._selected_objects
        assert w.view._spotlight_active
        assert w.view._auto and all(it.opacity() < 0.35 for it in w.view._auto)

        # Shift+Click adds object 1 to multi-selection
        w._pick_object_at(p1[0], p1[1], multi=True)
        app.processEvents()
        assert {0, 1}.issubset(w._selected_objects)
        assert w.merge_sel_act.isEnabled()

        # Escape clears spotlight and restores normal auto overlay opacity
        w._on_canvas_escape()
        app.processEvents()
        assert not w._selected_objects
        assert not w.view._spotlight_active
        assert all(it.opacity() > 0.5 for it in w.view._auto)

        # Click object 0 again and press Delete -> removes false positive + Undo restores it
        w._pick_object_at(p0[0], p0[1], multi=False)
        w._on_canvas_delete()
        app.processEvents()
        an_after = w._shown_result()
        assert an_after is not None and len(an_after.objects) < n_initial
        assert w.view.toast.isVisible()
        w.undo()
        app.processEvents()
        an_restored = w._shown_result()
        assert an_restored is not None and len(an_restored.objects) == n_initial
    finally:
        _dispose(w)
