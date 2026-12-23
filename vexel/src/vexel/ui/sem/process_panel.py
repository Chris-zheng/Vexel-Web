"""SEM image processing chain, background auto-run, quick-prep, shortcuts and preferences (M1.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread, QTimer
from qtpy.QtGui import QAction, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QLineEdit,
    QListWidgetItem,
    QMessageBox,
    QSlider,
    QSpinBox,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.theme import colors
from vexel.ui.preferences import (
    SENSITIVITY_FACTOR,
    PreferencesDialog,
    ShortcutCheatSheetDialog,
    resolved_shortcuts,
)
from vexel.ui.sem.common import _AutoJob, _inside, _ProcessJob, _set_config, _slow, param_label
from vexel.ui.workflow import TAB_AUTO, TAB_PROCESSING, WorkflowStep


class SemProcessMixin:
    """Image processing chain, Phase 3 quick preprocessing, shortcuts & preferences for SemWindow."""

    _proc_thread: Any = None  # QThread running the processing chain (this panel's own)
    _proc_job: Any = None  # common._ProcessJob on it

    # -- image processing ---------------------------------------------------------------------

    def _processed(self, block: bool = False) -> Any:
        """The processing result for the chain in force (recomputed only when the chain changed).

        A chain with a slow step runs in the background: until it is done, the previous
        result stands in (values and picture update when it arrives). ``block`` (exports)
        waits for the current result instead."""
        if self.ms is None or self.processor is None:
            return None
        key = self.ms.processing.model_dump_json()
        if key != self._result_key and not (block or self._sync) and _slow(self.ms.processing):
            self._start_processing(key)
            return self.result
        if key != self._result_key:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.result = self.processor.run(self.ms.processing)
            except (ValueError, MemoryError) as e:
                self.say(tr(f"图像处理失败：{e}"))
                self.result = None
            finally:
                QGuiApplication.restoreOverrideCursor()
            self._result_key = key
            self._show_result()
        return self.result

    def _start_processing(self, key: str) -> None:
        if self._proc_thread is not None:
            return  # one at a time: when it is done, the chain then in force is run
        self._proc_thread = QThread()
        self._proc_job = _ProcessJob(self.processor, self.ms.processing.model_copy(deep=True), key)
        self._proc_job.moveToThread(self._proc_thread)
        self._proc_thread.started.connect(self._proc_job.run)
        self._proc_job.done.connect(self._processing_done)
        self._proc_job.failed.connect(self._processing_failed)
        self._proc_thread.start()
        from vexel.packs.sem.process import OPS

        names = [tr(OPS[st.op].label) for st in self.ms.processing.active() if st.op in OPS]
        self.task_bar.begin("process", tr("正在处理图像：") + " + ".join(names))
        self.sat_info.setText(tr("图像处理中…"))
        self.say(tr("图像处理中…（完成后数值和图像自动更新）"))

    _auto_thread: QThread | None = None
    _auto_job: _AutoJob | None = None

    def _start_auto(self, todo: list[tuple[str, Any]], img: Any, mask: Any, crop: Any) -> None:
        if self._auto_thread is not None:
            return  # one at a time: when it is done, what is still missing runs next
        self._auto_thread = QThread()
        self._auto_job = _AutoJob(todo, img, self.ms.scale.model_copy(deep=True), mask, crop)
        self._auto_job.moveToThread(self._auto_thread)
        self._auto_thread.started.connect(self._auto_job.run)
        self._auto_job.done.connect(self._auto_done)
        self._auto_job.step.connect(self._auto_step)
        self.task_bar.begin("auto", tr(f"正在分割：{len(todo)} 项"), len(todo))
        self._auto_thread.start()
        self.say(tr("自动测量计算中…（大图需要一些时间，窗口可以继续使用）"))

    def _auto_step(self, i: int, n: int, name: str) -> None:
        self.task_bar.progress("auto", i, n, tr("正在分割：") + name)

    def _end_auto(self) -> None:
        self.task_bar.end("auto")
        if self._auto_thread is not None:
            self._auto_thread.quit()
            self._auto_thread.wait()
            self._auto_thread, self._auto_job = None, None

    def _auto_done(self, results: dict[str, Any]) -> None:
        self._end_auto()
        if self.ms is None:
            return
        cache = getattr(self, "_an_cache", {})
        cache.update(results)
        self._an_cache = cache
        self._auto_key = None
        self._refresh()

    def _end_processing(self, wait_ms: int | None = None) -> None:
        """Stop the processing thread (waiting for it: ``wait_ms``, or until it ends)."""
        if self._proc_thread is not None:
            self._proc_thread.quit()
            self._proc_thread.wait() if wait_ms is None else self._proc_thread.wait(wait_ms)
            self._proc_thread, self._proc_job = None, None

    def _processing_done(self, result: Any, key: str, processor: Any) -> None:
        self.task_bar.end("process")
        self._end_processing()
        if processor is not self.processor or self.ms is None:
            return
        if key == self.ms.processing.model_dump_json():
            self.result, self._result_key = result, key
            self._show_result()
            self.say(tr("图像处理完成"))
        self._refresh()  # also starts the chain in force if it changed meanwhile

    def _processing_failed(self, msg: str, key: str, processor: Any) -> None:
        self.task_bar.end("process")
        self._end_processing()
        if processor is self.processor:
            self._result_key = key  # do not retry the same chain
            self.say(tr(f"图像处理失败：{msg}"))

    def wait_processing(self, timeout_ms: int = 60000) -> bool:
        """Wait for background processing to finish (tests and scripts)."""
        from qtpy.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while self._proc_thread is not None and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            QThread.msleep(10)
        return self._proc_thread is None

    def _show_result(self) -> None:
        res = self.result
        if res is None:
            return
        self.view.set_picture(res.display, res.original)
        sat_high = res.saturation.get("high") if isinstance(res.saturation, dict) else None
        self._refresh_histogram(res.display, saturation=sat_high)
        self._show_mask()
        if getattr(self, "_auto_widgets", None) and not getattr(self, "_params_changed", 0) and self._auto_adapt():
            shown = getattr(self, "_shown_preset", None)
            now = self._preset() if self.recipe.currentData() else None
            if shown is not None and now is not None and (shown.params, shown.prep) != (now.params, now.prep):
                QTimer.singleShot(0, self, self._show_recipe)  # re-adjusted to the new image (nothing was edited by hand)
        sat = res.saturation
        if not self.ms.processing.saturation.enabled:
            self.sat_info.setText(tr("未标记饱和区"))
        elif sat.get("pixels"):
            self.sat_info.setText(tr(f"饱和像素 {sat['pixels']:,}（{sat['fraction']:.2%}），{sat['regions']} 处；阈值 {sat['high']:g}")
                                  + (tr(f"；暗端 {sat['low']:g}") if sat.get("low") is not None else ""))  # fmt: skip
        else:
            self.sat_info.setText(tr("没有发现饱和区"))
        self._show_sat_badge()
        notes = [n for n in res.notes if not n.startswith("饱和区")]  # pack notes, still untranslated here
        self.proc_notes.setText("\n".join(f"• {tr(n)}" for n in notes))
        self.proc_notes.setVisible(bool(notes))

    def _show_sat_badge(self) -> None:
        """A warning above the panel when part of the image is saturated (0.05 % or more) and
        the red marking is not shown."""
        res = self.result
        sat = res.saturation if res is not None else {}
        frac = float(sat.get("fraction") or 0.0) if self.ms is not None and self.ms.processing.saturation.enabled else 0.0
        show = frac >= 5e-4 and not self.sat_show.isChecked()
        if show:
            self.sat_badge.setText(f"<a href='show' style='color: {colors()['warn']}; text-decoration: none; font-weight: 600;'>⚠ {tr('过曝')} {frac:.2%}</a>")
        self.sat_badge.setVisible(show)

    def _show_mask(self) -> None:
        res = self.result
        self.view.set_mask(res.mask if res is not None else None, self.sat_show.isChecked())

    def _apply_split(self) -> None:
        on = self.compare_on.isChecked()
        self.view.set_split(self.compare_pos.value() / 100 if on else None)
        if hasattr(self, "split_act") and self.split_act.isChecked() != on:
            self.split_act.blockSignals(True)
            self.split_act.setChecked(on)
            self.split_act.blockSignals(False)
        if hasattr(self, "quick_prep"):
            active = {st.op for st in self.ms.processing.steps if st.enabled} if self.ms is not None else set()
            self.quick_prep.sync(active, on)

    def set_compare(self, on: bool, position: float = 0.5) -> None:
        self.compare_pos.setValue(int(round(position * 100)))
        self.compare_on.setChecked(on)

    _filling_steps = False

    _steps_sig: str | None = None
    _params_key: Any = None

    def _fill_steps(self) -> None:
        from vexel.packs.sem.process import OPS

        if self.ms is None:
            return
        sig = json.dumps([[st.op, st.enabled] for st in self.ms.processing.steps] + [self.ms.processing.saturation.enabled])
        if sig == self._steps_sig and self.steps.count() == len(self.ms.processing.steps):
            self._show_params()
            self._sync_quick_prep()
            return
        self._steps_sig = sig
        self._filling_steps = True
        row = self.steps.currentRow()
        self.steps.clear()
        for i, st in enumerate(self.ms.processing.steps, start=1):
            op = OPS.get(st.op)
            label = f"{i}. {tr(op.label) if op else st.op}" + (tr("（仅显示）") if op and op.role == "display" else "")
            it = QListWidgetItem(label)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(Qt.CheckState.Checked if st.enabled else Qt.CheckState.Unchecked)
            if op:
                it.setToolTip(tr(op.help))
            self.steps.addItem(it)
        self.steps.setCurrentRow(min(row, self.steps.count() - 1) if row >= 0 else -1)
        self.sat_on.blockSignals(True)
        self.sat_on.setChecked(self.ms.processing.saturation.enabled)
        self.sat_on.blockSignals(False)
        self._filling_steps = False
        self._show_params()
        self._sync_quick_prep()

    # -- Phase 3: quick preprocessing, wheel threshold, shortcuts & preferences ------------------

    def _sync_quick_prep(self) -> None:
        if hasattr(self, "quick_prep") and self.ms is not None:
            active = {st.op for st in self.ms.processing.steps if st.enabled}
            self.quick_prep.sync(active, self.compare_on.isChecked())
        self._update_prep_summary()

    def _toggle_quick_prep(self, op: str, enabled: bool) -> None:
        """One-click toggle for everyday preprocessing ops (destripe / background / denoise / multiscale_fusion)."""
        if self.ms is None:
            return
        existing = next((i for i, st in enumerate(self.ms.processing.steps) if st.op == op), None)
        if enabled:
            if existing is None:
                self.add_step(op)
            elif not self.ms.processing.steps[existing].enabled:
                self._edit_processing(lambda p, idx=existing: setattr(p.steps[idx], "enabled", True), select=existing)
        elif existing is not None and self.ms.processing.steps[existing].enabled:
            self._edit_processing(lambda p, idx=existing: setattr(p.steps[idx], "enabled", False), select=existing)

    def _update_prep_summary(self) -> None:
        """Update the one-line calibration + preprocessing summary bar in Segmentation."""
        if not hasattr(self, "prep_summary"):
            return
        from vexel.packs.sem.calibrate import format_length
        from vexel.packs.sem.process import OPS

        parts: list[str] = []
        if self.cal is not None and self.cal.ok:
            parts.append(f"{format_length(self.cal.pixel_size)}/px")
        else:
            parts.append(tr("未标定 (px)"))
        if self.cal is not None and self.cal.crop_rows:
            parts.append(tr("已裁信息栏") if self.cal.crop_confirmed else tr("信息栏待确认"))
        if self.ms is not None:
            active = [tr(OPS[s.op].label) if s.op in OPS else s.op for s in self.ms.processing.active()]
            parts.append(tr("全图：") + (" + ".join(active) if active else tr("原图（无增强）")))
        self.prep_summary.set_summary(tr("预处理：") + " · ".join(parts))

    def _sync_live_toggle(self, on: bool) -> None:
        on = bool(on)
        _set_config("sem_live_preview", on)
        if hasattr(self, "live_on") and self.live_on.isChecked() != on:
            self.live_on.blockSignals(True)
            self.live_on.setChecked(on)
            self.live_on.blockSignals(False)
        if hasattr(self, "live_toolbar_act") and self.live_toolbar_act.isChecked() != on:
            self.live_toolbar_act.blockSignals(True)
            self.live_toolbar_act.setChecked(on)
            self.live_toolbar_act.blockSignals(False)
        if self.tabs.currentIndex() == TAB_PROCESSING:  # the processing page previews with the curtain
            if on:
                self._live_update()
            else:
                self.clear_live_preview()

    def toggle_compare_split(self, checked: bool | None = None) -> None:
        if self.ms is None:
            return
        on = (not self.compare_on.isChecked()) if checked is None else bool(checked)
        self.compare_on.setChecked(on)
        self.view.hud.flash(tr("左右对比卷帘：开启（拖动黄线调节）") if on else tr("左右对比卷帘：关闭"))

    def _on_split_moved(self, pos: float) -> None:
        val = int(round(pos * 100))
        if self.compare_pos.value() != val:
            self.compare_pos.blockSignals(True)
            self.compare_pos.setValue(val)
            self.compare_pos.blockSignals(False)

    def cycle_segmentation_style(self) -> str:
        style = self.view.cycle_auto_style()
        names = {"outline": tr("仅轮廓线"), "fill": tr("半透明填充"), "pseudocolor": tr("随机实例伪彩")}
        self._set_auto_style(style)
        self.view.hud.flash(tr("分割显示样式：") + names.get(style, style))
        return style

    def toggle_wheel_threshold_mode(self, checked: bool | None = None) -> bool:
        on = (not self.view.wheel_threshold_mode) if checked is None else bool(checked)
        self.view.set_wheel_threshold_mode(on)
        if self.wheel_mode_act.isChecked() != on:
            self.wheel_mode_act.blockSignals(True)
            self.wheel_mode_act.setChecked(on)
            self.wheel_mode_act.blockSignals(False)
        self.view.hud.flash(tr("滚轮模式：增减阈值（Ctrl+滚轮缩放，T 切回）") if on else tr("滚轮模式：画布缩放（Alt+滚轮调阈值）"))
        return on

    def adjust_overlay_opacity(self, steps: int) -> float:
        new_alpha = round(max(0.1, min(1.0, self.view.overlay_opacity + steps * 0.08)), 2)
        self._set_overlay_opacity(new_alpha)
        self.view.hud.flash(tr(f"标注透明度：{int(round(new_alpha * 100))}%"))
        return new_alpha

    def _on_fill_opacity_changed(self, opacity: float) -> None:
        from vexel.ui.preferences import save_prefs

        self._prefs["mask_fill_opacity"] = round(max(0.0, min(0.95, float(opacity))), 2)
        save_prefs(self._prefs)
        self.view.hud.flash(tr(f"掩膜填充透明度：{int(round(self._prefs['mask_fill_opacity'] * 100))}%"))

    _THRESHOLD_PARAM_ORDER: tuple[str, ...] = (
        "threshold",
        "sensitivity",
        "offset",
        "min_contrast",
        "ring_sensitivity",
        "fusion_strength",
        "blend",
        "strength",
        "sigma",
        "radius",
        "min_diameter",
    )

    def _active_wheel_param(self) -> tuple[Any, Any, str] | None:
        """Find the best numeric parameter widget to adjust with the mouse wheel on the current step."""
        tab = self.tabs.currentIndex()
        candidates: list[tuple[str, Any, Any]] = []
        if tab == TAB_AUTO:
            for name, (prm, w) in self._auto_widgets.items():
                if prm.kind in ("float", "int") and w.isEnabled():
                    candidates.append((name, prm, w))
            for _op, cb, widgets in getattr(self, "_prep_rows", []):
                if not cb.isChecked():
                    continue
                for name, (prm, w) in widgets.items():
                    if prm.kind in ("float", "int") and w.isEnabled():
                        candidates.append((name, prm, w))
        elif tab == TAB_PROCESSING:
            for name, (prm, w) in self._param_widgets.items():
                if prm.kind in ("float", "int") and w.isEnabled():
                    candidates.append((name, prm, w))
        if not candidates:
            return None
        by_name = {name: (prm, w) for name, prm, w in candidates}
        for key in self._THRESHOLD_PARAM_ORDER:
            if key in by_name:
                prm, w = by_name[key]
                return prm, w, tr(prm.label)
        name, prm, w = candidates[0]
        return prm, w, tr(prm.label)

    def adjust_threshold_by_wheel(self, steps: int, fine: bool = False) -> float | None:
        """Adjust the active segmentation threshold (or preprocessing strength) with the mouse wheel."""
        if self.ms is None or not steps:
            return None
        if self._prompt is not None:
            self.prompt_wheel(steps)
            return None
        found = self._active_wheel_param()
        if found is None:
            self.view.hud.flash(tr("当前步骤没有可滚轮调节的数值阈值（请先切换到“预处理”或“分割 · 预设流程”）"))
            return None
        prm, w, label = found
        sens = SENSITIVITY_FACTOR.get(self._prefs.get("wheel_sensitivity", "medium"), 1.0)
        mult = sens * (0.25 if fine else 1.0)
        base_step = float(getattr(prm, "step", 1) or 1)
        delta = steps * base_step * mult
        if prm.kind == "int":
            step_int = max(1, int(round(abs(delta)))) * (1 if steps > 0 else -1)
            new_val = max(int(w.minimum()), min(int(w.maximum()), int(w.value()) + step_int))
            w.setValue(new_val)
            txt = f"{label}：{new_val} {'↑' if steps > 0 else '↓'}"
        else:
            min_inc = 10.0 ** (-int(w.decimals()))
            if abs(delta) < min_inc:
                delta = min_inc * (1.0 if steps > 0 else -1.0)
            new_val = max(float(w.minimum()), min(float(w.maximum()), float(w.value()) + delta))
            w.setValue(new_val)
            txt = f"{label}：{new_val:.3g} {'↑' if steps > 0 else '↓'}"
        self.view.hud.flash(txt)
        return float(new_val)

    def _on_canvas_escape(self) -> None:
        if self._selected_objects or self.view._highlight_layer == "auto":
            self._clear_object_selection()
            self._set_buttons()
            self.view.hud.flash(tr("已取消高亮选中"), duration_ms=900)

    def _on_canvas_delete(self) -> None:
        if self.view.selected is not None:
            self.delete_selected()
            return
        if self._selected_objects:
            an = self._shown_result()
            if an is None or an.spec.recipe != "particles":
                return
            coords: list[tuple[float, float]] = []
            for r in sorted(self._selected_objects):
                if not 0 <= r < len(an.objects):
                    continue
                at = self._object_pixel(an, r)
                shape = self._object_shape(an, r)
                if at is not None and shape is not None and shape[0] == "polygon":
                    at = _inside(shape[1], at)
                if at is not None:
                    coords.append((float(at[0]), float(at[1])))
            self._selected_objects.clear()
            deleted = 0
            for pt in coords:
                if self.add_particle_edit({"kind": "delete", "at": pt}) is not None:
                    deleted += 1
            if deleted:
                self.view.toast.show_message(
                    tr(f"已删除 {deleted} 个选中分割目标"),
                    action_text=tr("撤销 (Ctrl+Z)"),
                    on_action=self.undo,
                )

    def _install_wheel_guards(self, root: QWidget) -> None:
        for cls in (QComboBox, QSpinBox, QDoubleSpinBox, QSlider):
            for w in root.findChildren(cls):
                w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                w.installEventFilter(self._wheel_guard)

    def _bind_phase3_shortcuts(self) -> None:
        """Register workflow-step and convenience actions whose shortcuts update from preferences."""
        self._shortcut_actions: dict[str, QAction] = {
            "toggle_overlay": self.overlay_act,
            "toggle_split": self.split_act,
            "cycle_style": self.style_act,
            "toggle_wheel_mode": self.wheel_mode_act,
            "fit_window": self.fit_act,
            "clear_measurements": self.clear_meas_act,
            "clear_analyses": self.clear_seg_act,
            "clear_all": self.clear_all_act,
            "merge_selected": self.merge_sel_act,
            "open_preferences": self.prefs_act,
            "show_shortcuts": self.shortcuts_act,
        }
        workflow_slots = [
            ("step_import", lambda: self._safe_workflow_shortcut(WorkflowStep.IMPORT)),
            ("step_preprocess", lambda: self._safe_workflow_shortcut(WorkflowStep.PREPROCESS)),
            ("step_measure", lambda: self._safe_workflow_shortcut(WorkflowStep.ANALYZE)),  # key 3: ③ 分析
            ("step_segment", lambda: self._safe_workflow_shortcut(WorkflowStep.RESULTS)),  # key 4: ④ 结果
            ("step_report", lambda: self._safe_workflow_shortcut(WorkflowStep.REPORT)),
            ("skip_step", lambda: self.skip_step()),
            ("next_step", lambda: self.go_step(1)),
            ("prev_step", lambda: self.go_step(-1)),
        ]
        for aid, slot in workflow_slots:
            act = QAction(aid, self)
            act.triggered.connect(slot)
            self.addAction(act)
            self._shortcut_actions[aid] = act

    def _safe_workflow_shortcut(self, step: WorkflowStep) -> None:
        """Ignore single-digit workflow shortcuts while typing or choosing in a field, list,
        table or slider (a 5 typed there used to open the report)."""
        from qtpy.QtWidgets import QPlainTextEdit, QTextEdit

        fw = self.focusWidget()
        if isinstance(fw, (QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QAbstractItemView, QTextEdit, QPlainTextEdit, QSlider)):
            return
        self.jump_workflow(step)

    def _apply_preferences(self, prefs: dict[str, Any], *, save: bool = True) -> None:
        from vexel.ui.preferences import save_prefs
        from vexel.ui.sem_overlay_controls import apply_display_prefs

        self._prefs = save_prefs(prefs) if save else dict(prefs)
        debounce = int(self._prefs.get("live_debounce_ms", 120))
        self._live_timer.setInterval(debounce)
        self._param_timer.setInterval(debounce)
        apply_display_prefs(self.view, self._prefs)
        if self._prefs.get("live_preview_mode") == "manual":
            self._sync_live_toggle(False)
        keys = resolved_shortcuts(self._prefs)
        for aid, act in getattr(self, "_shortcut_actions", {}).items():
            key = keys.get(aid, "")
            act.setShortcut(QKeySequence(key) if key else QKeySequence())

    def open_preferences(self) -> None:
        dlg = PreferencesDialog(self._prefs, self)
        dlg.applied.connect(lambda p: self._apply_preferences(p, save=False))
        dlg.exec()

    def open_shortcuts(self) -> None:
        dlg = ShortcutCheatSheetDialog(self._prefs, self)
        dlg.exec()

    def _edit_processing(self, change: Any, select: int | None = None) -> None:
        if self.ms is None:
            return
        self._push_undo()
        try:
            change(self.ms.processing)
        except ValueError as e:
            self._pop_undo()
            QMessageBox.warning(self, tr("无法处理"), str(e))
            return
        if select is not None:
            self._filling_steps = True
            self._fill_steps()
            self.steps.setCurrentRow(select)
            self._filling_steps = False
        self._changed()

    def add_step(self, op: str, **params: Any) -> None:
        """Add a processing step (corrections go before the display steps)."""
        from vexel.packs.sem.process import OPS, step

        self.processing_act.setChecked(True)
        self.tabs.setCurrentIndex(TAB_PROCESSING)
        if not params:
            params = self._adapted_step_params(op)
        new = step(op, **params)
        steps = self.ms.processing.steps if self.ms is not None else []
        index = len(steps)
        if OPS[op].role in ("correct", "prep"):
            index = next((i for i, s in enumerate(steps) if OPS.get(s.op) and OPS[s.op].role == "display"), len(steps))
        self._edit_processing(lambda p: p.steps.insert(index, new), select=index)
        self._audit("processing_add_step", reason=f"add {op}", after={"op": op, "params": params})
        if tr((OPS[op].caution)):
            self.say(tr(f"{tr((OPS[op].label))}：{tr((OPS[op].caution))}"))

    def _adapted_step_params(self, op: str) -> dict[str, Any]:
        """A new whole-image step's settings, adjusted to this image (``adapt``)."""
        from vexel.packs.sem.adapt import adapt
        from vexel.packs.sem.analysis import Preset

        res = self.result
        if res is None or not self._auto_adapt():
            return {}
        crop = self.ms.image.get("crop_rows") if self.ms is not None else None
        try:
            ad = adapt(Preset("_", "", "particles", prep=[{"op": op, "params": {}, "enabled": True}]), res.analysis[:crop] if crop else res.analysis,
                       prof=self._image_profile())  # fmt: skip
        except ValueError:
            return {}
        if ad.changes:
            self.say(tr("已按这张图调整：") + "；".join(tr(c.text()) for c in ad.changes))
        return dict(ad.preset.prep[0]["params"])

    def remove_step(self, index: int) -> None:
        if self.ms is None or not 0 <= index < len(self.ms.processing.steps):
            return
        self._edit_processing(lambda p: p.steps.pop(index), select=min(index, len(self.ms.processing.steps) - 2))

    def move_step(self, index: int, delta: int) -> None:
        from vexel.packs.sem.process import OPS

        if self.ms is None:
            return
        steps = self.ms.processing.steps
        j = index + delta
        if not (0 <= index < len(steps) and 0 <= j < len(steps)):
            return
        if OPS[steps[index].op].role != OPS[steps[j].op].role:
            self.say(tr("“仅显示”的步骤总在校正步骤之后运行"))
            return

        def swap(p: Any) -> None:
            p.steps[index], p.steps[j] = p.steps[j], p.steps[index]

        self._edit_processing(swap, select=j)

    def set_step_params(self, index: int, **params: Any) -> None:
        from vexel.packs.sem.process import OPS

        if self.ms is None or not 0 <= index < len(self.ms.processing.steps):
            return
        st = self.ms.processing.steps[index]
        merged = {**st.params, **params}
        OPS[st.op].resolve(merged)
        if merged != st.params:
            self._edit_processing(lambda p: setattr(p.steps[index], "params", merged))

    def set_saturation(self, **kw: Any) -> None:
        if self.ms is None or self._filling_steps:
            return
        sat = self.ms.processing.saturation
        if any(getattr(sat, k) != v for k, v in kw.items()):
            self._edit_processing(lambda p: [setattr(p.saturation, k, v) for k, v in kw.items()])

    def _step_toggled(self, it: QListWidgetItem) -> None:
        if self._filling_steps or self.ms is None:
            return
        i = self.steps.row(it)
        on = it.checkState() == Qt.CheckState.Checked
        if 0 <= i < len(self.ms.processing.steps) and self.ms.processing.steps[i].enabled != on:
            self._edit_processing(lambda p: setattr(p.steps[i], "enabled", on))

    def _show_params(self) -> None:
        from vexel.packs.sem.process import OPS

        if self._filling_steps:
            return
        row = self.steps.currentRow()
        steps = self.ms.processing.steps if self.ms is not None else []
        key = (row, steps[row].op, json.dumps(steps[row].params, sort_keys=True)) if 0 <= row < len(steps) else (row,)
        if key == self._params_key and (self._param_widgets or len(key) == 1):
            return  # the form already shows this step (and is perhaps being edited)
        self._params_key = key
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self._param_widgets = {}
        if self.ms is None or not 0 <= row < len(self.ms.processing.steps):
            self.step_help.setText("")
            self._set_buttons()
            return
        st = self.ms.processing.steps[row]
        op = OPS.get(st.op)
        if op is None:
            self.step_help.setText(tr(f"未知的处理步骤：{st.op}"))
            return
        vals = op.resolve(st.params)
        for prm in op.params:
            if prm.hidden:
                continue  # kept in the step's settings (set_step_params merges), not edited here
            if prm.kind == "choice":
                w: Any = QComboBox()
                for value, label in prm.choices:
                    w.addItem(tr(label), value)
                w.setCurrentIndex(max(0, [c[0] for c in prm.choices].index(vals[prm.name])))
                w.currentIndexChanged.connect(lambda _i: self._param_timer.start())
            elif prm.kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(vals[prm.name]))
                w.toggled.connect(lambda _b: self._param_timer.start())
            elif prm.kind == "int":
                w = QSpinBox()
                w.setRange(int(prm.lo), int(min(prm.hi, 2**31 - 1)))
                w.setValue(int(vals[prm.name]))
                w.valueChanged.connect(lambda _x: self._param_timer.start())
            else:
                w = QDoubleSpinBox()
                w.setDecimals(3 if prm.step < 0.1 else 2 if prm.step < 1 else 1)
                w.setRange(prm.lo, prm.hi)
                w.setSingleStep(prm.step)
                w.setValue(float(vals[prm.name]))
                w.valueChanged.connect(lambda _x: self._param_timer.start())
            label, unit = param_label(prm)
            if unit:
                w.setSuffix(unit)
            if tr(prm.help):
                w.setToolTip(tr(prm.help))
            self._param_widgets[prm.name] = (prm, w)
            self.params_form.addRow(label, w)
        self.step_help.setText(tr(op.help))  # its caution is in the notes below
        self._set_buttons()

    def _apply_params(self) -> None:
        row = self.steps.currentRow()
        if self.ms is None or not 0 <= row < len(self.ms.processing.steps) or not self._param_widgets:
            return
        params: dict[str, Any] = {}
        for name, (prm, w) in self._param_widgets.items():
            if prm.kind == "choice":
                params[name] = w.currentData()
            elif prm.kind == "bool":
                params[name] = w.isChecked()
            else:
                params[name] = w.value()
        st = self.ms.processing.steps[row]
        self._params_key = (row, st.op, json.dumps({**st.params, **params}, sort_keys=True))  # keep the form being edited
        self.set_step_params(row, **params)

    def _choose_frames(self) -> None:
        if self.path is None:
            return
        paths, _ = QFileDialog.getOpenFileNames(self, tr("选择同一位置的其他帧（本图为第 1 帧）"), str(self.path.parent), tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"))
        paths = [p for p in paths if Path(p) != self.path]
        if not paths:
            return
        out, _ = QFileDialog.getSaveFileName(self, tr("保存平均后的图"), str(self.path.with_name(f"{self.path.stem}_avg{len(paths) + 1}.tif")), "TIFF (*.tif)")
        if out:
            self.average_with(paths, out)

    def average_with(self, others: list[str | Path], out: str | Path) -> dict[str, Any] | None:
        """Average this image with ``others`` (same place) into ``out`` and open the result."""
        from vexel.packs.sem.process import average_files

        if self.path is None:
            return None
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            info = average_files([self.path, *others], out, use_ocr=False)
        except (ValueError, OSError) as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, tr("无法平均"), str(e))
            return None
        QGuiApplication.restoreOverrideCursor()
        drift = max(float(np.hypot(*s)) for s in info["shifts"])
        self.open_path(out, wait=True)
        self.say(tr(f"{info['frames']} 帧平均：噪声 {info['noise_single']:.3g} → {info['noise_mean']:.3g}；最大漂移 {drift:.2f} 像素"))
        return info

    def _export_processed(self) -> None:
        if self.path is None:
            return
        out, _ = QFileDialog.getSaveFileName(self, tr("导出处理后的图"), str(self.path.with_name(self.path.stem + "_processed.tif")), "TIFF (*.tif)")
        if out:
            self.export_processed(out)

    def export_processed(self, path: str | Path) -> Path | None:
        from vexel.packs.sem.process import describe, write_derived

        res = self._processed(block=True)
        if res is None or self.path is None:
            return None
        out = write_derived(path, res.analysis, self.cal, {"operation": tr("图像处理"), "source": self.path.name, "steps": describe(self.ms.processing)})
        self.say(tr(f"已导出：{Path(out).name}"))
        return Path(out)


__all__ = ["SemWindow", "json"]
