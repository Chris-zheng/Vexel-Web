"""SEM image opening, calibration, databar crop, and confirmation controller (M1.1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread, QTimer
from qtpy.QtWidgets import QFileDialog, QInputDialog, QMessageBox

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.ui.theme import set_tone
from vexel.ui.sem.common import (
    EXTRA_STEPS,
    SOURCES,
    STATE_COLOURS,
    STATE_TONES,
    VENDORS,
    _CalibrateJob,
    _RecommendJob,
)
from vexel.ui.sem_canvas import TOOL_HINTS
from vexel.ui.workflow import (
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_MEASURE,
    TAB_PROCESSING,
    WorkflowStep,
)


class SemCalibrationMixin:
    """Opening, calibration display, manual calibration, and databar crop for SemWindow."""

    _thread: Any = None  # QThread calibrating the image being opened (this panel's own)
    _job: Any = None  # common._CalibrateJob on it
    _rec_jobs: Any = ()  # [(QThread, _RecommendJob)] recommendations still running (a newer image ignores their result)
    _rec_token = 0  # counts recommendation requests: only the newest one's answer is used

    # -- opening and calibrating --------------------------------------------------------

    def _choose(self) -> None:
        if self.busy():  # the running training or segmentation belongs to this image
            self.say(tr(f"{self.busy()}还在进行：完成或取消后再打开别的图片"))
            return
        path, _ = QFileDialog.getOpenFileName(self, tr("打开 SEM 图片"), "", tr("图像 (*.tif *.tiff *.png *.jpg *.jpeg *.bmp)"))
        if path:
            self.open_path(path)

    def open_path(self, path: str | Path, *, wait: bool = False, plan: bool | None = None) -> bool:
        """Open an image: calibrate it and load its record. ``plan``: recognise and plan it
        right away when the record has no automatic measurement (None: the panel's switch;
        with ``wait``, only when asked)."""
        self._cal_edit = False
        from vexel.packs.sem.calibrate import load_image

        self._plan_on_open = plan
        self._fresh = True
        self._opening = True
        self._rec_token += 1  # a recommendation still running belongs to the previous image
        self._reported = False
        self._brush = None
        self.plan_card.hide()
        self._examples = {"yes": [], "no": []}
        self.example_info.setText("")
        if self.example_btn.isChecked():
            self.example_btn.setChecked(False)

        path = Path(path)
        from vexel.ui.shared.pyramid_canvas import PYRAMID_PIXEL_THRESHOLD

        # Auto-route OME-Zarr directories or ultra-large (>40 MP) TIFFs into lazy pyramid viewport mode
        use_pyramid = path.is_dir() and (path.name.endswith(".zarr") or (path / "zarr.json").is_file() or (path / ".zgroup").is_file())
        if not use_pyramid and path.is_file() and path.suffix.lower() in (".tif", ".tiff"):
            try:
                import tifffile

                with tifffile.TiffFile(path) as tf:
                    if tf.series and len(tf.series[0].shape) >= 2:
                        s_shape = tf.series[0].shape
                        if int(s_shape[-2]) * int(s_shape[-1]) > PYRAMID_PIXEL_THRESHOLD:
                            use_pyramid = True
            except Exception:  # noqa: BLE001 - fall back to normal loader
                pass
        if use_pyramid:
            try:
                ctrl = self.open_pyramid(path)
                h0, w0 = ctrl.source.base_shape
                self.file_label.setText(tr(f"{path.name}：{w0}×{h0} 像素 · 金字塔模式"))
                self.file_label.show()
                self.say(tr(f"已以多分辨率金字塔模式打开 {path.name}"))
                self._shell_remember(path)
                return True
            except Exception as e:  # noqa: BLE001
                self.file_label.setText(tr(f"无法读取：{e}"))
                self.file_label.show()
                QMessageBox.warning(self, tr("无法打开"), tr(f"无法读取这个文件：\n{e}"))
                return False

        try:
            img = load_image(path)
        except Exception as e:  # noqa: BLE001 - shown to the person
            why = str(e) if isinstance(e, ValueError) and str(e) else f"{type(e).__name__}: {e}"  # our refusals say it all
            self.file_label.setText(tr(f"无法读取：{why}"))
            self.file_label.show()
            self.say(tr(f"无法打开 {path.name}"))
            QMessageBox.warning(self, tr("无法打开"), tr(f"无法读取这个文件：\n{why}"))
            return False
        self.path, self.image, self.cal, self.ms, self.values = path, img, None, None, {}
        self._shell_remember(path)
        self.processor, self.result, self._result_key = None, None, None
        self.analyses, self._auto_key, self._pending_region = [], None, None
        self._unchoose_method()
        self._suggest_new_image()
        self.tilt_result, self._tilt_key, self._box_first = None, None, None
        self._cmd_stack.clear()
        self.view.set_image(img)
        self._refresh_histogram(img)
        self.file_label.setText(tr(f"{path.name}：{img.shape[1]}×{img.shape[0]} 像素"))
        self.file_label.hide()  # the ① 导入 line shows the name and size
        self.pixel.setText("…")
        self.state.setText(tr("正在读取元数据与信息栏…"))
        self.detail.setText("")
        self.notes.hide()
        self.meta.setText("")
        self._refresh()
        self._sync = wait
        if wait:  # tests and scripts: calibrate on this thread
            from vexel.packs.sem.calibrate import for_file

            self._show(for_file(path))
            return True
        self._stop_thread()
        self._thread = QThread()
        self._job = _CalibrateJob(path)
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.done.connect(self._show)
        self._job.failed.connect(self._calibration_failed)  # a method: runs on the window's thread, not the worker's
        self._job.done.connect(self._thread.quit)
        self._job.failed.connect(self._thread.quit)
        threads.start(self._thread, self._job)
        return True

    def _stop_thread(self) -> None:
        """Another image was opened: the text recognition of the last one ends by itself."""
        from vexel.ui.shared.threads import retire

        retire(self._thread, self._job)
        self._thread = self._job = None

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt
        from vexel.ui.shared.threads import retire_all

        for _t, job in getattr(self, "_cons_jobs", ()):
            job.stop = True
        if getattr(self, "_train_job", None) is not None:
            self._train_job.cancelled = True  # it stops at the next epoch
        if getattr(self, "_batch_queue", None) is not None:  # its thread is inside the queue
            self._batch_queue.stop()
        retire_all(self)
        super().closeEvent(event)

    # -- calibration display -----------------------------------------------------------------

    def _show(self, cal: Any) -> None:
        from vexel.packs.sem import measure_io
        from vexel.packs.sem.calibrate import format_length

        if self.path is None or cal.file != self.path.name:
            return
        self.cal = cal
        if getattr(self, "_opening", False):
            self._audit(
                "open_image",
                after={"shape": list(cal.image_shape), "pixel_size": cal.pixel_size, "source": cal.source, "sha256": cal.sha256},
            )
        self.view.show_calibration(cal)
        if cal.ok:
            self.pixel.setText(tr(f"{format_length(cal.pixel_size)} / 像素"))
            key = "confirmed" if cal.confirmed else "pending"
            text = tr(f"来源：{SOURCES.get(cal.source, cal.source)}，") + (tr("已确认") if cal.confirmed else tr("待确认：请核对后点击“确认标定”"))
            if cal.confirmed and cal.confirmed_by == "person":
                text += tr(f"（{cal.confirmed_at[:10]}）")
        else:
            self.pixel.setText(tr("未标定"))
            key, text = "none", tr(cal.reason) + tr("。在未标定前，测量以像素为单位。")
        self.state.setText(text)
        self.state.setStyleSheet("font-weight: 600;")
        set_tone(self.state, STATE_TONES[key])
        lines = []
        self.bar_len.setText(cal.label.replace("μ", "µ") if cal.label else "")
        self._show_bar_length()
        if cal.scale_bar and "x0" not in cal.scale_bar:  # clicked or typed: no bar to drag
            lines.append(tr(f"比例尺：{cal.scale_bar['length_px']:.1f} 像素") + (f" = {cal.label}" if cal.label else ""))
        for chk in cal.checks:
            name = {"scale bar": tr("信息栏比例尺"), "field width": tr("视场宽度"), "metadata": tr("仪器元数据")}.get(chk["check"], chk["check"])
            lines.append(tr(f"核对 {name}：{format_length(chk['pixel_size'])}/像素，相差 {chk['difference'] * 100:+.2f}%") + ("" if chk["agree"] else tr("，不一致")))
        if cal.crop_rows:
            how = {"metadata": tr("元数据给出"), "detected": tr("自动识别"), "manual": tr("手动")}.get(cal.crop_source, cal.crop_source)
            lines.append(tr(f"分析区域：第 0–{cal.crop_rows - 1} 行；下方 {cal.image_shape[0] - cal.crop_rows} 行是信息栏 · {how}"))
        bad = [c for c in cal.checks if not c["agree"]]
        short = (tr("核对：") + (tr("不一致，见 ⓘ") if bad else tr(f"{len(cal.checks)} 项一致"))) if cal.checks else (lines[0] if lines else "")
        self.detail.setText(short)
        self.detail_info.set_text("\n".join(lines))
        if cal.warnings:
            self.notes.setText("\n".join(f"• {tr(w)}" for w in cal.warnings))
            self.notes.show()
        else:
            self.notes.hide()
        md = cal.metadata or {}
        info = []
        if md:
            info.append(tr(f"厂商：{VENDORS.get(md.get('vendor'), md.get('vendor'))}") + (tr(f"（{md['instrument']}）") if md.get("instrument") else ""))
            for k, label, fmt in (("voltage", tr("加速电压"), lambda x: f"{x / 1e3:.3g} kV"), ("magnification", tr("放大倍数"), lambda x: f"{x:,.0f}×"),
                                  ("hfw", tr("视场宽度"), format_length), ("working_distance", tr("工作距离"), format_length),
                                  ("tilt", tr("样品台倾角"), lambda x: f"{x:.2f}°"), ("detector", tr("探测器"), str), ("date", tr("时间"), str)):  # fmt: skip
                if md.get(k) not in (None, ""):
                    info.append(tr(f"{label}：{fmt(md[k])}"))
        else:
            info.append(tr("文件中没有仪器元数据"))
        self.meta.setText(tr("仪器信息") + (tr(f"：{VENDORS.get(md.get('vendor'), md.get('vendor'))}") if md else tr("：无")))
        self.meta.setToolTip("\n".join(info))
        self.meta_info.set_text("\n".join(info))
        if md.get("tilt") and abs(md["tilt"]) >= 0.5 and not self.tilt_on.isChecked():
            self.tilt.setValue(abs(float(md["tilt"])))
        # measurements: the record of this image, or a new one, under the calibration in force
        if self.processor is None or self.processor.crop_rows != (cal.crop_rows or None):
            from vexel.packs.sem.process import Processor

            self.processor, self.result, self._result_key = Processor(self.image, cal.crop_rows), None, None
        if self.ms is None or self.ms.image.get("sha256") != cal.sha256:
            self.ms = self._earlier_record(cal, ask=not self._sync) or measure_io.new_set(self.path, cal)
            self.suggestions = []
            self._suggest_add_btn_update()
            if self.ms.scale.tilt:
                self.tilt_on.setChecked(True)
                self.tilt.setValue(self.ms.scale.tilt)
        if self.ms.image.get("crop_rows") != cal.crop_rows and cal.crop_confirmed:
            self.ms.image["crop_rows"] = cal.crop_rows  # the record follows the person's data bar
        self._apply_scale(record=False)
        self.say(tr(cal.describe()))
        self._show_banner()
        self._sync_crop_view()
        self._update_databar_panel()
        fresh = self._fresh
        if self._fresh:
            self._fresh = False
            self.workflow.reset()
            self._selected_objects.clear()
            pref_step = self._prefs.get("open_default_step", "preprocess")
            if pref_step in ("segment", "measure"):  # straight to ③ 分析 (an older "measure" too: ④ 结果 comes after it now)
                if not cal.ok or cal.needs_confirmation or not cal.crop_confirmed:
                    self.workflow.mark_skipped(WorkflowStep.PREPROCESS)
                self.tabs.setCurrentIndex(TAB_AUTO)
            else:  # every image opens on ② 预处理 → 标定 (also an older "auto" preference)
                self.tabs.setCurrentIndex(TAB_CALIBRATION)
            self._update_steps()
        self._plan_on_open = False
        self._opening = False
        # Opening never processes the image (2026-12-07): no saved method is applied, nothing is
        # planned, previewed or segmented, no preprocessing is switched on. A record made earlier
        # is shown as it was if the person chose to load it (12-21: asked on open, see
        # _earlier_record); the person goes through the steps from 标定 and runs each one.
        # Only the 推荐 tag is computed (offline recognition, nothing applied or drawn).
        empty = not self.ms.analyses and not self.ms.items and self.ms.tilt3d is None
        if empty and fresh:
            self._picked = False
            QTimer.singleShot(0, self, self.recommend)  # after the first paint; tied to the window, so a closed window cancels it
        after, self._after_open = self._after_open, None
        if after is not None:  # e.g. import this image's draft outlines (open_next_for_outlines)
            QTimer.singleShot(0, self, after)

    def _earlier_record(self, cal: Any, *, ask: bool = True) -> Any:
        """This image's earlier record, if any. When it holds work (measurements, automatic
        results, a height map) and ``ask``, the person chooses: load it, or start from scratch
        (None; the old record is set aside under ``earlier/``, not deleted). Without ``ask``
        (scripts, tests, ``wait=True``) it is loaded as before."""
        from vexel.packs.sem import measure_io

        rec = measure_io.load_record(cal.sha256)
        if not ask or not measure_io.has_work(rec):
            return rec
        done = []
        if rec.analyses:
            done.append(tr(f"{len(rec.analyses)} 次自动测量"))
        if rec.items:
            done.append(tr(f"{len(rec.items)} 个手动测量或标注"))
        if rec.tilt3d is not None:
            done.append(tr("倾转高度图"))
        when = rec.modified[:16].replace("T", " ") if rec.modified else ""
        summary = "，".join(done) + (tr(f"（最后保存 {when} UTC）") if when else "")
        text = tr(f"这张图片以前处理过：{summary}。") + "\n\n" + tr("载入上次分析结果，还是从头开始？从头开始时，上次的结果会另存，不会删除。")
        if self._ask_load_earlier(text):
            return rec
        moved = measure_io.set_aside_record(cal.sha256)
        self._audit("start_from_scratch", before={"analyses": len(rec.analyses), "items": len(rec.items)},
                    after={"set_aside": str(moved) if moved else None})  # fmt: skip
        if moved is not None:
            self.say(tr(f"从头开始：上次的结果已另存到 {moved.parent}"))
        return None

    recommended: str | None = None  # the method recommended for this image (offline recognition), if any

    def recommend(self, wait: bool | None = None) -> str | None:
        """Recognise the image offline (no language model, no trial run) and tag the recommended
        method's tile 推荐. In the window this runs on a worker thread (the image is already shown
        and the window stays usable); ``wait`` (or a synchronous window): here, returning the key."""
        self.recommended = None
        self._rec_token += 1
        if self.image is None or self.cal is None:
            return self._show_recommendation(None)
        kwargs = {"image": self.image, "cal": self.cal, "crop_rows": self.cal.crop_rows, "trial_run": False, "models": False}
        if wait if wait is not None else self._sync:
            from vexel.packs.sem.plan import make_plan

            try:
                plan = make_plan(**kwargs)
            except Exception:  # noqa: BLE001 - a recommendation is optional
                plan = None
            return self._show_recommendation(plan)
        self._show_recommendation(None)  # the previous tag does not stay on while this image is recognised
        self._rec_jobs = [(t, j) for t, j in self._rec_jobs if t.isRunning()]
        thread = QThread()
        job = _RecommendJob(self._rec_token, kwargs)
        job.moveToThread(thread)
        thread.started.connect(job.run)
        job.done.connect(self._recommend_ready, Qt.ConnectionType.QueuedConnection)  # a method: runs on the window's thread
        job.done.connect(thread.quit)
        self._rec_jobs.append((thread, job))
        threads.start(thread, job)
        return None

    def _recommend_ready(self, result: Any) -> None:
        token, plan = result
        self._rec_jobs = [(t, j) for t, j in self._rec_jobs if j.token != token or t.isRunning()]
        if token == self._rec_token:  # still the same image (and no newer request)
            self._show_recommendation(plan)

    def _show_recommendation(self, plan: Any) -> str | None:
        from vexel.packs.sem.analysis import PRESETS

        self.recommended = None
        why: list[str] = []
        if plan is not None:
            fp = getattr(plan, "fingerprint", None)
            sure = fp is not None and fp.kind != "unknown" and fp.confidence >= 0.7  # (no trial run here: its status says nothing)
            if plan.preset in PRESETS:  # the particles' appearance chose the workflow
                self.recommended = plan.preset
                why = plan.reasons[-1:]
            elif plan.recipe in PRESETS and sure:
                self.recommended = plan.recipe
                why = plan.reasons[:2]
        from vexel.packs.sem.analysis import tile_of

        tile = tile_of(self.recommended) if self.recommended else None  # 环形 is tagged on the 颗粒 tile
        self.recipe_tiles.set_recommended(tile, tr("；").join(tr(r) for r in why))  # each reason translated on its own
        self._recognised(plan)  # the suggestions under 用文字描述 use the same recognition (sem/suggest_panel)
        # only tagged: nothing is selected or previewed until the person picks a method
        return self.recommended

    _plan_on_open: bool | None = None
    _fresh = False  # an image was just opened: show the first step it needs

    def _show_banner(self) -> None:
        from vexel.packs.sem.calibrate import format_length

        cal = self.cal
        if cal is None:
            self.banner.hide()
            return
        if not cal.ok:
            self.banner.set_state("none", tr("未标定：长度以像素为单位"))
            return
        src = tr(SOURCES.get(cal.source, cal.source))
        size = tr(f"{format_length(cal.pixel_size)} / 像素")
        if cal.needs_confirmation:
            self.banner.set_state("pending", f"<b>{size}</b> · {src} · " + tr("待确认"))
        else:
            self.banner.set_state("confirmed", f"<b>{size}</b> · {src}")

    def _apply_scale(self, record: bool = True) -> None:
        from vexel.packs.sem.measure import scale_from

        if self.ms is None:
            return
        tilt = float(self.tilt.value()) if self.tilt_on.isChecked() else 0.0
        new = scale_from(self.cal, tilt)
        if new != self.ms.scale:
            if record:
                self._push_undo()
            self.ms.scale = new
            self._changed()
        else:
            self._refresh()

    def _set_buttons(self) -> None:
        has = self.path is not None
        self._shell_show_image(has)  # before an image: the drop zone with 打开… and 示例数据
        self.tabs.setVisible(has)
        self.confirm_btn.setVisible(False)  # the calibration bar's 确认 and 确认，下一步 confirm: one place on screen, not three
        self.pick_btn.setEnabled(has)
        self.size_btn.setEnabled(has)
        settled = self.cal is not None and self.cal.ok and not self.cal.needs_confirmation
        editing = not settled or self._cal_edit
        self.pick_btn.setVisible(editing)
        self.size_btn.setVisible(editing)
        has_bar = self.view.bar_ends() is not None
        self.bar_box.setVisible(has and editing and has_bar)
        self.view.set_bar_editable(has and editing and has_bar and self.tabs.currentIndex() == TAB_CALIBRATION)
        self.bar_apply_btn.setEnabled(bool(self.bar_len.text().strip()))
        if self.cal is not None and self.cal.ok and self._bar_edited():
            pass  # an edited scale bar is applied by 确认，下一步 (or 按比例尺标定)
        self.tilt_row.setVisible(editing or self.tilt_on.isChecked())
        self.cal_change_btn.setVisible(not editing or (settled and self._cal_edit))
        self.cal_change_btn.setText(tr("收起更改") if self._cal_edit else tr("更改标定…"))
        for act in self.tool_actions.values():
            act.setEnabled(has)
        self.more_btn.setEnabled(has)
        self.undo_act.setEnabled(bool(self._undo))
        self.redo_act.setEnabled(bool(self._redo))
        self.export_act.setEnabled(bool(self.ms and (self.ms.items or self.ms.analyses)))
        self.load_act.setEnabled(self.ms is not None)
        self.bug_act.setEnabled(self.path is not None)
        self.delete_btn.setEnabled(self.view.selected is not None)
        self.delete_btn.setVisible(self.table.rowCount() > 0)
        self.delete_all_btn.setVisible(self.table.rowCount() > 0)
        has_meas = bool(self.ms and self.ms.items)
        has_seg = bool(self.ms and self.ms.analyses)
        has_any_overlay = has_meas or has_seg or bool(self._preview_shapes) or bool(self._pending_region) or bool(self._examples.get("yes") or self._examples.get("no"))
        if hasattr(self, "clear_meas_act"):
            cur_tab = self.tabs.currentIndex()
            self.clear_meas_act.setEnabled(has_meas)
            self.clear_seg_act.setEnabled(has_seg or bool(self._preview_shapes))
            self.clear_all_act.setEnabled(has and has_any_overlay)
            self.clear_all_act.setVisible(has and has_any_overlay)
            self.merge_sel_act.setEnabled(len(self._selected_objects) >= 2)
            self.split_act.setEnabled(has)
            self.style_act.setEnabled(has)
            self.wheel_mode_act.setEnabled(has)
            self.live_toolbar_act.setEnabled(has)
            self.live_toolbar_act.setVisible(has and cur_tab in (TAB_AUTO, TAB_PROCESSING))
        if hasattr(self, "auto_clear_all"):
            self.auto_clear_all.setEnabled(has_seg or bool(self._preview_shapes))
        ready = self.ms is not None and self.processor is not None
        row = self.steps.currentRow()
        n = len(self.ms.processing.steps) if self.ms is not None else 0
        for w in (self.add_step_btn, self.op_choice, self.sat_on, self.compare_on, self.average_btn):
            w.setEnabled(ready)
        if hasattr(self, "quick_prep"):
            self.quick_prep.setEnabled(ready)
        self.export_proc_btn.setEnabled(ready and bool(self.ms.processing.active()))
        self.up_btn.setEnabled(ready and row > 0)
        self.down_btn.setEnabled(ready and 0 <= row < n - 1)
        self.remove_step_btn.setEnabled(ready and 0 <= row < n)
        arow = self.auto_list.currentRow()
        for w in (self.region_btn, self.whole_btn, self.recipe):
            w.setEnabled(ready)
        self.run_btn.setEnabled(ready and self._method_chosen)  # nothing to run before a method is picked
        self.plan_btn.setEnabled(ready and getattr(self, "_plan_thread", None) is None)
        self.plan_card.setEnabled(ready)
        has_tilt = ready and self.ms.tilt3d is not None and bool(self.ms.tilt3d.views)
        self._update_tabs()
        done = self.tilt_result is not None
        for w in (self.tilt_add_btn, self.tilt_axis, self.tilt_level, self.tilt_smooth, self.tilt_conf):
            w.setEnabled(ready)
        self.tilt_cutoff.setEnabled(ready and self.ms.tilt3d is not None)
        self.tilt_remove_btn.setEnabled(has_tilt and self.tilt_table.currentRow() > 0)
        self.tilt_run_btn.setEnabled(has_tilt and not self._tilt_running())
        for w in (self.tilt_show, self.hprofile_btn, self.step_btn, self.tilt_export_btn):
            w.setEnabled(done)
        self.tilt_clear_btn.setEnabled(ready and self.ms.tilt3d is not None)
        self.rerun_btn.setEnabled(ready and arow >= 0)
        self.pool_btn.setEnabled(ready and 0 <= arow < len(self.analyses) and self.analyses[arow].spec.recipe in ("particles", "pores", "holes", "fibres"))
        self.auto_delete.setEnabled(ready and arow >= 0)
        from vexel.packs.sem.examples import OBJECT_RECIPES

        objects_ok = ready and 0 <= arow < len(self.analyses) and self.analyses[arow].spec.recipe in OBJECT_RECIPES
        self.example_btn.setEnabled(objects_ok or self.example_btn.isChecked())
        n_ex = len(self._examples["yes"]) + len(self._examples["no"])
        self.tune_btn.setEnabled(objects_ok and n_ex > 0)
        self.clear_examples_btn.setEnabled(n_ex > 0)
        has_method = self.method_box.currentData() is not None
        self.method_apply_btn.setEnabled(ready and has_method)
        self.method_save_btn.setEnabled(ready and arow >= 0)
        self.method_auto.setEnabled(has_method)
        self.batch_btn.setEnabled(has_method)
        # what shows: only what can be used now (0.8: controls appear when they have something to act on)
        any_auto = bool(self.analyses)
        saved = any(self.method_box.itemData(i) is not None for i in range(self.method_box.count()))
        self.rerun_btn.setVisible(arow >= 0 and self._advanced())  # changing settings of a result: expert mode
        for w in (self.auto_list, self.auto_delete, self.auto_clear_all, self.auto_show):
            w.setVisible(any_auto)
        examples = objects_ok or n_ex > 0 or self.example_btn.isChecked()
        for w in (self.example_btn, self.tune_btn, self.clear_examples_btn):
            w.setVisible(examples)
        self.example_info.setVisible(examples and bool(self.example_info.text()))
        self.method_row.setVisible(saved)
        self.method_box.setVisible(saved)
        self.method_apply_btn.setVisible(saved)
        self.method_hint.setVisible(False)  # nothing saved: no row, no text
        self.method_save_btn.setVisible(any_auto)
        self.method_auto.setVisible(False)  # opening never runs a method
        self.batch_btn.setVisible(saved)
        results = [a for a in self.analyses if a.spec.purpose != "train"]
        self.details_section.setVisible(bool(results))
        self.results_empty.setVisible(not results and not (self.ms is not None and self.ms.items))  # ④ 结果 with nothing yet
        self.improve_row.setVisible(any(a.spec.recipe == "particles" and not a.error for a in results) and not self.train_outcome.isVisible())
        self.pool_btn.setVisible(self.pool_btn.isEnabled())
        self.model_run_btn.setEnabled(ready and self._particle_model() is not None)
        self.model_info.setText("" if self._particle_model() else tr("还没有导入颗粒模型：文件 → 模型"))
        self._update_databar_panel()
        self._update_report_panel()
        self._update_steps()

    def switch_language(self, lang: str) -> None:
        """Remember the interface language; it applies when the window is opened again."""
        from vexel.i18n import set_language

        set_language(lang)
        QMessageBox.information(self, "Vexel", "The SEM window will be in English the next time it is opened." if lang == "en"
                                else "下次打开 SEM 窗口时将使用中文界面。")  # fmt: skip

    def say(self, text: str, seconds: int = 10) -> None:
        """A message in the status bar that goes away by itself."""
        self.statusBar().showMessage(text, seconds * 1000)

    def _hover(self, x: float, y: float) -> None:
        if self.image is None or not (0 <= x < self.image.shape[1] and 0 <= y < self.image.shape[0]):
            if self._hover_row is not None:
                self._hover_row = None
                self.view.show_hover_shape(None)
            self.show_pointer(None, clear=True)
            return
        text = ""
        g = self.image[int(y), int(x)]
        g = float(np.mean(g)) if np.ndim(g) else float(g)
        gray = f"{g:.0f}" if g == int(g) or abs(g) >= 100 else f"{g:.3g}"
        if self.cal is not None and self.cal.ok:
            from vexel.packs.sem.calibrate import format_length

            text = f"{format_length(x * self.cal.pixel_size)}, {format_length(y * (self.cal.pixel_size_y or self.cal.pixel_size))} · "
        text += tr(f"灰度 {gray}")
        self.show_pointer((x, y), text)  # bottom right, as in every module (UI7)
        if self.view.tool == "pan" and self.view.layer_shown("auto"):
            hit = self._object_at(x, y, max_shapes=200)
            if hit != self._hover_row:
                self._hover_row = hit
                if hit is not None:
                    an = self._shown_result()
                    shape = self._object_shape(an, hit) if an is not None else None
                    badge = self._object_badge(an, hit) if an is not None else ""
                    self.view.show_hover_shape(shape, badge)
                else:
                    self.view.show_hover_shape(None)
        elif self._hover_row is not None:
            self._hover_row = None
            self.view.show_hover_shape(None)
        if self.view.tool != "pan" or self._prompt is not None:  # the tool's hint on the left; the pointer is on the right
            hint = self._prompt_text() if self._prompt is not None else TOOL_HINTS.get(self.view.tool, "")
            if hint and self.statusBar().currentMessage() != hint:
                self.statusBar().showMessage(hint)

    # -- confirming and manual calibration ------------------------------------------------

    def _bar_edited(self) -> bool:
        """The scale bar's ends were moved, or its length changed, and not applied yet."""
        cal, ends = self.cal, self.view.bar_ends()
        if cal is None or ends is None or not self.bar_box.isVisible():
            return False
        sb = cal.scale_bar or {}
        moved = abs(ends[0] - sb.get("x0", ends[0])) > 0.25 or abs(ends[1] - sb.get("x1", ends[1])) > 0.25
        typed = self.bar_len.text().strip()
        from vexel.packs.sem.calibrate import parse_quantity

        try:
            retyped = bool(typed) and (not cal.label or abs(parse_quantity(typed) - parse_quantity(cal.label)) > 1e-15)
        except ValueError:
            retyped = bool(typed)
        return moved or retyped

    def _show_bar_length(self) -> None:
        ends = self.view.bar_ends()
        self.bar_px_label.setText(tr(f"比例尺 {ends[1] - ends[0]:.1f} 像素 =") if ends else "")
        self._set_buttons()

    def apply_bar(self) -> bool:
        """Calibrate from the scale bar as shown (its ends, maybe dragged) and the length typed."""
        ends, text = self.view.bar_ends(), self.bar_len.text().strip()
        if ends is None:
            return False
        if not text:
            self.say(tr("请输入比例尺代表的长度，例如 15 µm"))
            self.bar_len.setFocus()
            return False
        return self.apply_manual(bar_length=text, bar_ends=ends)

    def _confirm(self) -> None:
        from vexel.packs.sem.calibrate import save

        if self._bar_edited():  # confirming what is shown: the bar as placed and the length as typed
            self.apply_bar()
            return
        if self.cal is None or not self.cal.ok:
            return
        self.cal.confirm("person")
        save(self.cal)
        self._audit(
            "confirm_calibration",
            reason="person confirmed calibration",
            after={"pixel_size": self.cal.pixel_size, "source": self.cal.source},
        )
        self._show(self.cal)

    def _enter_size(self) -> None:
        text, ok = QInputDialog.getText(self, tr("像素尺寸"), tr("每个像素的尺寸（例如 2.5 nm、0.82 µm）："))
        if ok and text.strip():
            self.apply_manual(pixel_size=text)

    def apply_manual(self, *, pixel_size: str | None = None, bar_length: str | None = None, bar_px: float | None = None,
                     bar_ends: tuple[float, float, float] | None = None) -> bool:  # fmt: skip
        from vexel.packs.sem.calibrate import manual, parse_quantity, save

        if self.path is None:
            return False
        try:
            cal = manual(self.path, pixel_size=parse_quantity(pixel_size) if pixel_size else None,
                         bar_length=parse_quantity(bar_length) if bar_length else None, bar_px=bar_px, bar_ends=bar_ends)  # fmt: skip
        except ValueError as e:
            QMessageBox.warning(self, tr("无法标定"), str(e))
            return False
        old = self.cal
        if old is not None and old.crop_confirmed:  # a new pixel size does not change where the data bar is
            cal.crop_rows, cal.crop_source, cal.crop_confirmed = old.crop_rows, old.crop_source, True
        save(cal)
        self._audit(
            "manual_calibration",
            reason="manual pixel size or scale bar calibration",
            before={"pixel_size": old.pixel_size if old is not None else None, "source": old.source if old is not None else None},
            after={"pixel_size": cal.pixel_size, "source": cal.source},
        )
        self._show(cal)
        return True

    def _update_3d_tab(self) -> None:
        """The 3D tab (tilt 2.5D) is a preview in 0.8: shown with VEXEL_PREVIEW=1, or when the
        open record already has tilt views (made with an earlier version), so they stay reachable."""
        from vexel.ui.launcher import preview_enabled

        ms = getattr(self, "ms", None)
        show = preview_enabled() or (ms is not None and ms.tilt3d is not None)
        self.tabs.setTabVisible(TAB_3D, show)
        if not show and self.tabs.currentIndex() == TAB_3D:
            self.tabs.setCurrentIndex(TAB_MEASURE)
        if hasattr(self, "step_buttons"):
            for tab, _label in EXTRA_STEPS:
                if tab == TAB_PROCESSING:
                    continue  # 图像增强 is a sub-item of ② 预处理, whose button always shows
                self.step_buttons[tab].setVisible(self.tabs.isTabVisible(tab))

