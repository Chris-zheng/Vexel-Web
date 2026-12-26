"""Fluorescence workflows, settings adaptation, crosstalk mixing, execution, and CSV/HTML export mixin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import Qt, QThread
from qtpy.QtGui import QColor
from qtpy.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from vexel.ui.shared import threads
from vexel.i18n import tr
from vexel.packs.fluo import analysis as an
from vexel.packs.fluo import models
from vexel.packs.fluo.io import SUFFIXES, FluoImage, read
from vexel.packs.fluo.prep import channel_qc
from vexel.ui.fluo.common import (
    MAX_TABLE_ROWS,
    METHODS,
    ROLES,
    STATE_LABELS,
    CellSamDialog,
    _config,
    _Job,
    _set_config,
    column_label,
)
from vexel.ui.fluo_canvas import FluoView, auto_range, composite
from vexel.ui.theme import colors, set_tone
from vexel.ui.visual_tokens import DEFAULT_MASK_FILL_OPACITY
from vexel.ui.widgets import heading, muted


class FluoWorkflowMixin:
    _thread: Any = None  # QThread of the analysis running now (this panel's own: it starts and ends it)
    _job: Any = None  # common._Job on that thread

    def _stop_run(self, wait_ms: int = 5000) -> None:
        """Stop waiting for whatever is still running (closing the window)."""
        from vexel.ui.shared.threads import retire_all

        for _t, job in getattr(self, "_cmp_jobs", ()):
            job.stop = True
        retire_all(self, wait_ms)
    def roles(self) -> tuple[int | None, int | None, list[int]]:
        keys = [r["role"].currentData() for r in self.channel_rows]
        nuc = next((i for i, k in enumerate(keys) if k == "nuclear"), None)
        cyto = next((i for i, k in enumerate(keys) if k == "cytoplasm"), None)
        return nuc, cyto, [i for i, k in enumerate(keys) if k == "marker"]
    def set_role(self, channel: int, role: str) -> None:
        self.channel_rows[channel]["role"].setCurrentIndex([r[0] for r in ROLES].index(role))
    def _roles_changed(self) -> None:
        if self.workflow is not None:
            self._refresh_workflow()
            if self.result is not None:
                self._stale = True
                self._update_step_summaries()
                self.notes_label.setText(tr("通道用途已改变：点“运行”更新结果"))
    def _unchoose_workflow(self) -> None:
        self.workflow = None
        self._method_chosen = False
        self.settings = None
        self.changes = []
        for b in self.workflow_buttons.values():
            b.setChecked(False)
        self.workflow_label.setText(tr("先选择一个工作流程"))
        self.workflow_info.set_text("")
        self.run_button.setEnabled(False)
        self.choice_box.hide()
        self._compare_forget()
    def choose_workflow(self, key: str) -> bool:
        """Choose a workflow; switching from another one with results asks before removing them."""
        if self.img is None:
            self.workflow_buttons[key].setChecked(False)
            return False
        if key == self.workflow:
            self.workflow_buttons[key].setChecked(True)
            self._suggestion_followed(key)
            return True
        had_result = self.result is not None
        if self.result is not None and self.workflow is not None:
            old, new = tr(an.WORKFLOWS[self.workflow].name), tr(an.WORKFLOWS[key].name)
            if not self._ask(tr("切换工作流程"), tr(f"切换到“{new}”会移除“{old}”的结果。继续吗？")):
                for k, b in self.workflow_buttons.items():
                    b.setChecked(k == self.workflow)
                return False
            self._clear_results()
        self.workflow = key
        self._method_chosen = True
        self._update_step_summaries()
        self.open_step("analysis")
        for k, b in self.workflow_buttons.items():
            b.setChecked(k == key)
        try:
            self._refresh_workflow()
        except ValueError as e:  # e.g. colocalisation with one marker channel
            msg = str(e)
            self._tell(tr("共定位需要细胞核以外的两个通道") if "colocalisation" in msg else tr("斑点计数需要细胞核以外的标记通道") if "spot" in msg
                       else tr("活/死染色需要细胞核以外的活细胞染料和死细胞染料两个通道") if "live/dead" in msg else msg)  # fmt: skip
            self._unchoose_workflow()
            return False
        self._suggestion_followed(key, had_result)  # the suggestion log (suggest_panel)
        return True
    def _refresh_workflow(self) -> None:
        if self.workflow is None or self.img is None:
            return
        self._compare_forget()  # another workflow or other channels: the comparison no longer applies
        nuc, cyto, markers = self.roles()
        s = an.workflow_settings(self.workflow, self.img, nuclear=nuc, cytoplasm=cyto, markers=markers)
        if self.workflow == "spots" and self.spot_choice in self.img.names:
            s.spots = {self.spot_choice: 1.5}
        if self.workflow == "coloc" and self.coloc_choice and all(c in self.img.names for c in self.coloc_choice):
            s.coloc = [self.coloc_choice]  # kept even when both are the same channel: Run says why it cannot
        if self.workflow == "viability" and self.viability_choice and all(c in self.img.names for c in self.viability_choice):
            s.viability = {"live": self.viability_choice[0], "dead": self.viability_choice[1]}
        self.changes = []
        if self.adapt_act.isChecked():
            s, self.changes = an.adapt(s, self.img)
        self.settings = s
        self._settings_to_widgets(s)
        w = an.WORKFLOWS[self.workflow]
        self.workflow_label.setText(tr(f"工作流程：{w.name}") + ("" if not self.changes else " · " + tr("已按图像调整")))
        info = tr(w.description)
        if self.changes:
            info += "\n\n" + tr("按这张图调整：") + "\n" + "\n".join("· " + tr(c.text()) for c in self.changes)
        if nuc is None and cyto is None:
            info += "\n\n" + tr("没有细胞核或胞质通道：请在“通道”里指定用途")
        self.workflow_info.set_text(info)
        self.choice_box.setVisible(self.workflow in ("spots", "coloc", "viability"))
        self.viability_row.setVisible(self.workflow == "viability")
        self.choice_box.layout().labelForField(self.viability_row).setVisible(self.workflow == "viability")
        self.coloc_row.setVisible(self.workflow == "coloc")
        self.choice_box.layout().labelForField(self.coloc_row).setVisible(self.workflow == "coloc")
        self.spot_combo.setVisible(self.workflow == "spots")
        self.choice_box.layout().labelForField(self.spot_combo).setVisible(self.workflow == "spots")
        self.run_button.setEnabled(self._method_chosen and (nuc is not None or cyto is not None))
    def _settings_to_widgets(self, s: an.Settings) -> None:
        assert self.img is not None
        self.method_combo.setCurrentIndex(max(0, [m[0] for m in METHODS].index(s.method)))
        self.diameter_spin.setValue(s.diameter or 0)
        self.expand_spin.setValue(s.expand)
        self.offset_box.setChecked(s.offset_auto)
        self.gate_edit.setText(", ".join(k if v == "otsu" else f"{k}={v}" for k, v in s.gates.items()))
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo, self.live_combo, self.dead_combo):
            combo.blockSignals(True)
        if s.viability:
            self.live_combo.setCurrentText(s.viability["live"])
            self.dead_combo.setCurrentText(s.viability["dead"])
        if s.coloc:
            self.coloc_a.setCurrentText(s.coloc[0][0])
            self.coloc_b.setCurrentText(s.coloc[0][1])
        self.random_spin.setValue(s.coloc_random)
        self.ring_spin.setValue(s.ring_um or 0)
        self.mad_spin.setValue(s.mad_k)
        if s.bit_depth_override and self.bit_combo.findData(s.bit_depth_override) >= 0:  # a recipe that names the camera
            self.bit_combo.setCurrentIndex(self.bit_combo.findData(s.bit_depth_override))
        if s.spots:
            name, sigma = next(iter(s.spots.items()))
            self.spot_combo.setCurrentText(name)
            self.spot_spin.setValue(sigma)
        else:
            self.spot_spin.setValue(1.5)
        for combo in (self.coloc_a, self.coloc_b, self.spot_combo, self.live_combo, self.dead_combo):
            combo.blockSignals(False)
    def _channel_choice_changed(self, what: str) -> None:
        if what == "spots":
            self.spot_choice = self.spot_combo.currentText() or None
        elif what == "viability":
            self.viability_choice = (self.live_combo.currentText(), self.dead_combo.currentText())
        else:
            self.coloc_choice = (self.coloc_a.currentText(), self.coloc_b.currentText())
        if self.workflow is not None:
            self._refresh_workflow()
            if self.result is not None:
                self._stale = True
                self._update_step_summaries()
                self.notes_label.setText(tr("通道用途已改变：点“运行”更新结果"))
    def current_settings(self) -> an.Settings:
        """The workflow's settings with the expert fields applied (they show the adapted values)."""
        assert self.img is not None and self.settings is not None and self.workflow is not None
        nuc, cyto, _ = self.roles()
        s = an.Settings.from_dict(self.settings.to_dict())
        s.nuclear, s.cytoplasm = nuc, (None if self.workflow == "nuclei" else cyto)
        s.method = self.method_combo.currentData()
        s.diameter = self.diameter_spin.value() or None
        s.expand = self.expand_spin.value()
        s.offset_auto = self.offset_box.isChecked()
        if self.workflow == "positivity":
            gates: dict[str, Any] = {}
            for part in self.gate_edit.text().split(","):
                name, _, val = part.strip().partition("=")
                if name:
                    gates[self.img.names[self.img.index(name)]] = float(val) if val.strip() else "otsu"
            s.gates = gates
        if self.workflow == "coloc":
            s.coloc = [(self.coloc_a.currentText(), self.coloc_b.currentText())]
        if self.workflow == "viability":
            s.viability = {**(s.viability or {}), "live": self.live_combo.currentText(), "dead": self.dead_combo.currentText()}
            stains = {self.img.index(s.viability["live"]), self.img.index(s.viability["dead"])}
            if s.nuclear in stains or (self.settings.nuclear is None and s.nuclear is not None and self.img.n_channels == 2):
                s.nuclear = None  # a two-colour kit: cells from the live stain, dead cells from the dead stain's nuclei
                s.cytoplasm = self.img.index(s.viability["live"])
        s.coloc_random = self.random_spin.value()
        s.ring_um = self.ring_spin.value() or None
        s.mad_k = self.mad_spin.value()
        s.bit_depth_override = self.bit_combo.currentData() if not self.bit_row.isHidden() else None
        if self.workflow == "spots":
            s.spots = {self.spot_combo.currentText(): self.spot_spin.value()}
        m = self._mixing()
        s.mixing = None if np.allclose(m, np.eye(len(m))) else m.tolist()
        return s
    def open_mixing_dialog(self, controls: dict[int, str] | None = None, *, accept: bool | None = None) -> Any:
        """串扰校正 → 用单染对照计算…. For tests and scripts: ``controls`` pre-fills the images;
        ``accept=True`` computes and applies without showing the dialog, ``accept=False`` returns
        the dialog without showing it; None (the menu) shows it and waits."""
        from vexel.ui.fluo_mixing import MixingDialog

        if self.img is None:
            return None
        dlg = MixingDialog(self.img.names, self)
        for i, p in (controls or {}).items():
            dlg.set_control(i, p)
        if accept:
            if dlg.compute() is not None:
                self.set_mixing(dlg.matrix, tr("单染对照"))
            return dlg
        if accept is False:
            return dlg
        if dlg.exec() and dlg.matrix is not None:
            self.set_mixing(dlg.matrix, tr("单染对照"))
        return dlg
    def set_mixing(self, m: Any, source: str = "") -> None:
        """Put a mixing matrix (channels × dyes) into the settings; the identity means none."""
        m = np.asarray(m, np.float64)
        n = self.mixing_table.rowCount()
        if m.shape != (n, n):
            return
        for r in range(n):
            for c in range(n):
                self.mixing_table.setItem(r, c, QTableWidgetItem(f"{m[r, c]:.4g}"))
        self._mixing_source = source
        self._show_mixing_status()
        if self.result is not None:
            self._stale = True
            self.notes_label.setText(tr("串扰校正已改变：点“运行”更新结果"))
        self._update_step_summaries()
    def _show_mixing_status(self) -> None:
        if self.img is None:
            return
        m = self._mixing()
        if np.allclose(m, np.eye(len(m))):
            self.mixing_status.setText(tr("未校正"))
            return
        off = m - np.eye(len(m))
        r, c = np.unravel_index(int(np.argmax(off)), off.shape)
        src = self._mixing_source or tr("手填")
        self.mixing_status.setText(tr(f"已校正（{src}）：最大 {self.img.names[c]} → {self.img.names[r]} {off[r, c]:.1%}"))
    def _mixing(self) -> np.ndarray:
        n = self.mixing_table.rowCount()
        m = np.eye(n)
        for r in range(n):
            for c in range(n):
                it = self.mixing_table.item(r, c)
                try:
                    m[r, c] = float(it.text()) if it else (1.0 if r == c else 0.0)
                except ValueError:
                    pass
        return m
    def _show_models(self) -> None:
        ok, why = models.available("cellsam")
        if ok:
            text, tip = tr("CellSAM 已启用"), tr("CellSAM：仅限非商业学术使用")
        else:
            others = [m for m in ("stardist", "instanseg") if models.available(m)[0]]
            fallback = " + ".join(models.MODELS[m].name for m in others) if others else tr("经典方法")
            text, tip = tr(f"{fallback} · CellSAM 未启用"), tr(f"CellSAM 未启用：{why}")  # the why on hover, not in the panel
        self.model_label.setText(text)
        self.model_label.setToolTip(tip)
    def cellsam_dialog(self) -> None:
        d = CellSamDialog(self)
        if d.exec():
            d.apply()
        self._show_models()
    def _refuse_run(self, why: str) -> bool:
        """运行 did not start: why, under 运行 and in the status bar."""
        self.run_status("refused", why)
        self._tell(why)
        return False
    def run(self, wait: bool = False) -> bool:
        if self.img is None or not self._method_chosen or self.workflow is None:
            return self._refuse_run(tr("先选择一个工作流程") if self.img is not None else tr("先打开一张图像"))
        if self._thread is not None:
            return self._refuse_run(tr("上一次运行还没结束"))
        try:
            s = self.current_settings()
        except (KeyError, IndexError, ValueError) as e:
            return self._refuse_run(tr("参数") + f": {e}")
        if s.coloc and s.coloc[0][0] == s.coloc[0][1]:
            return self._refuse_run(tr("共定位需要两个不同的通道"))
        in_3d = self._analyse_3d()
        if in_3d and (s.spots or s.coloc):
            return self._refuse_run(tr(an.NOT_IN_3D))
        runner = an.run_3d if in_3d else an.run
        name = tr(an.WORKFLOWS[self.workflow].name)
        step = lambda t: self.task_bar.progress("analyze", 0, text=tr(t) if tr(t).startswith(name) else f"{name} · {tr(t)}")  # noqa: E731
        self.task_bar.begin("analyze", f"{name} · {tr('开始')}", repaint=wait)
        self.run_button.setEnabled(False)
        self.run_status("running", tr("运行中…"))
        if wait:
            try:
                res = runner(self._analysis_image(), s, adapt_to_image=False, progress=step)
            except Exception as e:  # noqa: BLE001
                self._failed(f"{type(e).__name__}: {e}")
                return False
            self._done(res)
            return True
        self._job = _Job(self._analysis_image(), s, runner)
        self._thread = QThread()
        self._job.moveToThread(self._thread)
        self._thread.started.connect(self._job.run)
        self._job.step.connect(step)
        self._job.done.connect(self._done)
        self._job.failed.connect(self._failed)
        self._job.done.connect(self._thread.quit)
        self._job.failed.connect(self._thread.quit)
        self._thread.finished.connect(self._thread_finished)
        threads.start(self._thread, self._job)
        return True
    def _thread_finished(self) -> None:
        if self._thread is not None:
            self._thread.deleteLater()
        if self._job is not None:
            self._job.deleteLater()
        self._thread = None
        self._job = None
    def wait_for_job(self, timeout_ms: int = 120000) -> None:
        """Tests: wait until a background run has finished and its signals were handled."""
        from qtpy.QtCore import QCoreApplication, QElapsedTimer

        t = QElapsedTimer()
        t.start()
        while self._thread is not None and t.elapsed() < timeout_ms:
            QCoreApplication.processEvents()
            QThread.msleep(10)
        QCoreApplication.processEvents()
    def _failed(self, message: str) -> None:
        self.task_bar.end("analyze")
        self.run_button.setEnabled(self._method_chosen)
        self.run_status("failed", tr("失败：") + f"{message.splitlines()[0][:160]}", message)
        self._tell(tr("分析失败") + f": {message}")
    def _done(self, res: an.Result) -> None:
        self.task_bar.end("analyze")
        self.run_button.setEnabled(self._method_chosen)
        self.result = res
        self._result_serial += 1
        self._stale = False
        seg = res.segmentation
        self._show_result_labels()
        spots = np.concatenate(list(res.spots.values())) if res.spots else None
        self.view.set_spots(spots)
        self._show_summary(res)
        self._show_cells(res)
        self.export_act.setEnabled(True)
        if hasattr(self, 'export_html_act'):
            self.export_html_act.setEnabled(True)
        self.report_step.set_ready(True, self._report_line())
        self._audit(
            "run_analysis",
            reason=str(self.workflow or "custom"),
            after={"cells": res.summary.get("cells"), "dims": res.dims, "segmentation": seg.used},
        )
        self.statusBar().showMessage(tr(f"{res.summary['cells']} 个细胞") + " · " + self._method_name(seg.used))
        self.run_status("ok", tr("完成") + " · " + tr(f"{res.summary['cells']} 个细胞"))
        if self.edit_btn.isChecked():
            self.edit_btn.setChecked(False)
        self.edit_box.setVisible(res.dims == 2)
        self._edit_scope()
        self._update_step_summaries()
        self.open_step("results")
        self._keep_last_result()  # offered when this image is opened again (载入上次分析结果)
    def _method_name(self, used: str) -> str:
        parts = []
        for p in used.split("+"):
            p = p.strip()
            parts.append(models.MODELS[p].name if p in models.MODELS else tr({"classical": "经典方法", "classical nuclei": "经典方法（细胞核）"}.get(p, p)))
        return " + ".join(parts)
    def _show_summary(self, res: an.Result) -> None:
        rows: list[tuple[str, str]] = [(tr("细胞数"), str(res.summary["cells"])), (tr("分割方法"), self._method_name(res.segmentation.used))]
        if res.dims == 3:
            route = tr("三维分割") if res.summary.get("route") == "3d" else tr("逐层分割，跨层连接")
            rows[1] = (tr("分割方法"), f"{self._method_name(res.segmentation.used)}（{route}）")
            if "median_volume_um3" in res.summary:
                rows.append((tr("细胞体积中位数"), f"{res.summary['median_volume_um3']:.0f} µm³"))
            else:
                rows.append((tr("细胞体积中位数"), tr(f"{res.summary.get('median_volume_vox', 0):.0f} 体素")))
        elif "median_area_um2" in res.summary:
            rows.append((tr("细胞面积中位数"), f"{res.summary['median_area_um2']:.1f} µm²"))
        else:
            rows.append((tr("细胞面积中位数"), tr(f"{res.summary.get('median_area_px', 0):.0f} 像素")))
        via = res.summary.get("viability")
        if via:
            rows.append((tr("存活率"), f"{via['viability']:.1%}" if via["viability"] == via["viability"] else "—"))
            rows += [(tr("活细胞"), f"{via['live']:.0f}"), (tr("死细胞"), f"{via['dead']:.0f}")]
            if via["double"]:
                rows.append((tr("两种染料都有 · 算死"), f"{via['double']:.0f}"))
            if via["unstained"]:
                rows.append((tr("两种染料都没有 · 不计入"), f"{via['unstained']:.0f}"))
        pos = res.summary.get("positivity", {})
        for k, v in pos.items():
            if k.endswith("fraction"):
                rows.append((k.replace(" fraction", ""), f"{v:.1%}"))
        for k, v in res.summary.items():
            if k.endswith("_median_nc_ratio") and self.workflow == "translocation":
                rows.append((tr(f"{k.replace('_median_nc_ratio', '')} 核质比（中位数）"), f"{v:.2f}"))
            if k.endswith("_spots_per_cell"):
                rows.append((tr(f"{k.replace('_spots_per_cell', '')} 每个细胞的斑点"), f"{v:.2f}"))
        notes = []
        model_reasons = ""
        for key, co in res.coloc.items():
            a, b = key.split("|")
            rows += [(f"Pearson {a}/{b}", f"{co.pearson:.3f}"), (f"Manders M1 ({a})", f"{co.m1:.3f}"), (f"Manders M2 ({b})", f"{co.m2:.3f}")]
            if co.p_value is not None:
                rows.append((tr("Costes 随机化 p"), f"{co.p_value:.3g}"))
            if not co.costes:
                notes.append(tr(an.COSTES_NOTE))
        if res.summary.get("z_note"):
            notes.append(tr(res.summary["z_note"]))
        if res.summary.get("cells_note"):
            notes.append(tr(res.summary["cells_note"]))
        if res.summary.get("saturated_cells"):
            notes.append(tr(f"{res.summary['saturated_cells']} 个细胞含饱和像素：它们的强度偏低"))
        if res.segmentation.note and res.segmentation.used == "classical":
            reasons = "\n".join(tr(r) for r in res.segmentation.note.split("；") if r)
            notes.append(tr("用经典方法分割：没有可用的分割模型 ⓘ"))
            model_reasons = reasons
        self.chart_page.set_cards(self._summary_cards(res, rows))
        self.summary_table.setRowCount(len(rows))
        for r, (k, v) in enumerate(rows):
            self.summary_table.setItem(r, 0, QTableWidgetItem(k))
            self.summary_table.setItem(r, 1, QTableWidgetItem(v))
        self.notes_label.setText("\n".join(notes))
        self.notes_label.setToolTip(tr("模型没有用上的原因：") + "\n" + model_reasons if model_reasons else "")
    @staticmethod
    def _summary_cards(res: an.Result, rows: list[tuple[str, str]]) -> list[tuple[str, str, str]]:
        """图表's cards (UI8): the cell count, then what the workflow is about, then the size."""
        at_border = res.summary.get("at_border")
        count = (rows[0][0], rows[0][1], tr(f"{at_border} 个在图像边缘") if at_border else "")
        size = (rows[2][0], rows[2][1], "") if len(rows) > 2 else None
        own = [(k, v, "") for k, v in rows[3:]]
        return [count, *own[:2], *([size] if size else []), *own[2:]][:4]

    def _show_cells(self, res: an.Result) -> None:
        self._chart_cells(res)
        df = res.cells
        cols = [c for c in df.columns if c not in ("perimeter_px", "major_px", "minor_px")]
        n = min(len(df), MAX_TABLE_ROWS)
        self.cell_table.setColumnCount(len(cols))
        self.cell_table.setRowCount(n)
        self.cell_table.setHorizontalHeaderLabels([column_label(c) for c in cols])
        for c, name in enumerate(cols):
            self.cell_table.horizontalHeaderItem(c).setToolTip(tr("导出的 CSV 中的列名：") + name)
        values = df[cols].head(n).to_numpy()
        for r in range(n):
            for c, v in enumerate(values[r]):
                text = f"{v:.4g}" if isinstance(v, (float, np.floating)) else tr(STATE_LABELS[v]) if cols[c] == "state" and v in STATE_LABELS else str(v)
                self.cell_table.setItem(r, c, QTableWidgetItem(text))
        self._cells_listed(df["cell"].head(n).to_numpy() if "cell" in df else np.zeros(0, int))
    def _clear_results(self) -> None:
        if self.edit_btn.isChecked():
            self.edit_btn.setChecked(False)
        self.edit_box.hide()
        self.result = None
        self._stale = False
        self._edit_scope()
        self.view.clear_results()
        self.volume_view.set_labels(None)
        self._labels_in_3d = 0
        self.summary_table.setRowCount(0)
        self._chart_cells(None)
        self.cell_table.setRowCount(0)
        self.cell_table.setColumnCount(0)
        self._cells_listed(np.zeros(0, int))
        self.notes_label.setText("")
        self.export_act.setEnabled(False)
        if hasattr(self, 'export_html_act'):
            self.export_html_act.setEnabled(False)
        self.report_step.set_ready(False)
        self._update_step_summaries()
    def _export_dialog(self) -> None:
        if self.result is None:
            return
        default = str(Path(self.path).with_suffix(".cells.csv")) if self.path else "cells.csv"
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 CSV"), default, "CSV (*.csv)")
        if path:
            self.export_csv(path)
    def export_csv(self, path: str | Path) -> Path:
        """The per-cell table, plus ``<name>.summary.json``: the run record (image digest, settings,
        models, edited outlines) that ``vexel fluo rerun`` runs again."""
        from vexel.packs.fluo import record

        assert self.result is not None
        p = Path(path)
        record.save(self.result, p, image_path=self.path or None, workflow=self.workflow, changes=[c.text() for c in self.changes])
        self.statusBar().showMessage(tr(f"已导出 {p.name}"))
        self._mark_reported()
        return p

    def _export_html_dialog(self) -> None:
        if self.result is None or self.img is None:
            return
        default = str(Path(self.path).with_suffix(".report.html")) if self.path else "fluo_report.html"
        path, _ = QFileDialog.getSaveFileName(self, tr("导出 HTML 报告"), default, "HTML (*.html)")
        if path:
            self.export_html_report(path)

    def export_html_report(self, path: str | Path, mark: bool = True) -> Path:
        """Write a self-contained HTML report with channel preview, QC warnings, summary, and Audit Trail badge."""
        from vexel.packs.fluo import report as fluo_report

        assert self.result is not None and self.img is not None
        trail = self.audit_trail()
        out = fluo_report.write_report(
            self.img,
            self.result,
            path,
            path=self.path or "",
            workflow=self.workflow or "",
            audit_path=trail.path if trail is not None else None,
            changes=self.changes,
        )
        self._audit("export_html_report", after={"path": str(out)})
        if mark:  # (a preview is not a report handed in)
            self.statusBar().showMessage(tr(f"已导出报告 {out.name}"))
            self._mark_reported()
        return out

    def _image_sha(self, path: str | Path | None = None) -> str | None:
        """The contents digest of the open image (worked out once per file)."""
        from vexel.engine.provenance import content_sha256

        p = str(path or self.path or "")
        if not p:
            return None
        cached = getattr(self, "_sha_cache", None)
        if cached is None or cached[0] != p:
            try:
                self._sha_cache = cached = (p, content_sha256(Path(p)))
            except OSError:
                return None
        return cached[1]

    @staticmethod
    def _last_record_path(sha: str) -> Path:
        """Where every result of an image is kept, exported or not: ``~/.vexel/fluo/last/``."""
        from vexel.core.config import vexel_home

        return vexel_home() / "fluo" / "last" / f"{sha[:16]}.cells.summary.json"

    def _keep_last_result(self) -> None:
        """Keep this result's record (2026-12-24): opening the image again offers it even when
        nothing was exported (an image analysed only in part, or not exported yet)."""
        from vexel.packs.fluo import record

        sha = self._image_sha() if self.result is not None else None
        if sha is None:
            return
        rp = self._last_record_path(sha)
        try:
            rp.parent.mkdir(parents=True, exist_ok=True)
            record.save(self.result, rp.with_suffix("").with_suffix(".csv"), image_path=self.path, workflow=self.workflow or "",
                        changes=[c.text() for c in self.changes])  # fmt: skip
        except (OSError, ValueError):
            pass  # keeping it is a convenience: the result on screen is not affected

    def _offer_earlier(self, path: Path) -> None:
        """A result of this very image (same file contents): exported beside it
        (``x.cells.summary.json``) or kept from the last analysis (``_keep_last_result``), the newer
        of the two. 载入上次分析结果 runs its record again (settings and edited outlines as saved),
        从头开始 leaves it. The records stay where they are either way."""
        from vexel.packs.fluo import record

        sha = self._image_sha(path)
        found = []
        for rec_path in (path.with_suffix(".cells.csv").with_suffix(".summary.json"), self._last_record_path(sha) if sha else None):
            try:
                rec = record.load(rec_path) if rec_path is not None and rec_path.is_file() else None
                if rec is not None and rec["inputs"][0].get("sha256") == sha:
                    found.append((str(rec.get("created") or ""), rec_path, rec))
            except (OSError, ValueError, KeyError, IndexError):
                continue
        if not found:
            return
        _, rec_path, rec = max(found, key=lambda f: f[0])
        n = (rec.get("summary") or {}).get("cells")
        when = str(rec.get("created") or "")[:16].replace("T", " ")
        text = tr(f"这张图以前分析过（{when}，{n} 个细胞）。载入上次分析结果，还是从头开始？") if n is not None else tr("这张图以前分析过。载入上次分析结果，还是从头开始？")
        if not self._ask_load_earlier(text):
            return
        self._replay_record(rec_path, path, rec)

    def _replay_record(self, rec_path: Path, path: Path, rec: dict) -> bool:
        from vexel.packs.fluo import record

        self.statusBar().showMessage(tr("正在按上次的记录重新计算…"))
        try:
            rep = record.replay(rec_path, image=path)
        except Exception as e:  # noqa: BLE001
            self._tell(tr(f"无法加载上次结果：{e}"))
            return False
        wf = rec.get("workflow") or ""
        if wf in an.WORKFLOWS:
            self.choose_workflow(wf)
        self._settings_to_widgets(an.Settings.from_dict(rec["settings"]))
        self._prep_from_settings(an.Settings.from_dict(rec["settings"]))
        self._done(rep.result)
        return True

    def open_batch(self) -> bool:
        """文件 → 批量分析: the shared batch window (``vexel.ui.batch``, as 液滴's) with this
        window's settings on every image of a folder, group statistics by replicate.
        Supports both 2D images and z-stacks (max/mean projection, single plane, or 3D)."""
        from vexel.packs.fluo.record import batch_recipe
        from vexel.ui.batch import BatchWindow

        if getattr(self, "batch_window", None) is not None and self.batch_window.is_running():
            self.batch_window.show()
            self.batch_window.raise_()
            return True
        if self.img is None or self.workflow is None:
            self._tell(tr("批量分析用这张图上选好的工作流程和设置分析每张图：先打开一张图并选择工作流程。"))
            return False
        settings = self.current_settings()
        z_mode: int | str = 0
        z_note = ""
        if self.img.z_planes > 1:
            choice = self.analyse_combo.currentData() if hasattr(self, "analyse_combo") else "max"
            if choice == "3d":
                if settings.viability:
                    self._tell(tr(an.VIABILITY_NOT_IN_3D))
                    return False
                if settings.spots or settings.coloc:
                    self._tell(tr(an.NOT_IN_3D))
                    return False
                z_mode, z_note = "3d", tr("，三维 z-stack")
            elif choice == "mean":
                z_mode, z_note = "mean", tr("，Z 平均投影")
            elif choice == "plane":
                plane = int(self.z_slider.value()) if hasattr(self, "z_slider") else 0
                z_mode, z_note = plane, tr(f"，第 {plane + 1} 层")
            else:
                z_mode, z_note = "max", tr("，Z 最大投影")
        recipe = batch_recipe(settings.to_dict(), len(self.img.names), self.workflow, names=self.img.names, z=z_mode)
        label = tr(f"工作流程“{tr(an.WORKFLOWS[self.workflow].name)}”") + z_note + tr("，通道按这张图的顺序（来自主窗口当前的选择）")
        self.batch_window = BatchWindow(recipe, label, self.img.pixel_size, None, kind="image")
        self.batch_window.show()
        return True

    def _load_record_file(self) -> None:
        start = str(Path(self.path).parent) if self.path else ""
        path, _ = QFileDialog.getOpenFileName(self, tr("载入记录"), start, tr("记录") + " (*.summary.json)")
        if path:
            self.load_record(path)

    def load_record(self, rec_path: str | Path) -> bool:
        """文件 → 载入记录…: open the record's image and run the record again (settings and edited
        outlines as saved), as 载入上次分析结果 does when the image itself is opened."""
        from vexel.packs.fluo import record

        rp = Path(rec_path)
        try:
            rec = record.load(rp)
            image = Path(rec["inputs"][0]["file"])
        except (OSError, ValueError, KeyError, IndexError) as e:
            self._tell(tr(f"无法读取这份记录：{e}"))
            return False
        if not image.is_absolute() and not image.exists():
            image = rp.parent / image
        if not image.exists():
            self._tell(tr(f"找不到这份记录的图像：{image.name}"))
            return False
        if not self.open_path(image, offer=False):
            return False
        return self._replay_record(rp, image, rec)

    def _export_any(self) -> None:
        """文件 → 导出…: the per-cell table (with its record), the HTML report or the view, by the file type."""
        if self.result is None:
            return
        default = Path(self.path).with_suffix(".cells.csv") if self.path else Path("cells.csv")

        def png(p: Path) -> None:
            ok = self.view.render_png(str(p))
            self.statusBar().showMessage(self.view.saved_note(p.name) if ok else tr("保存失败"))

        self._shell_export(default, [
            ("每个细胞的结果 CSV", ".csv", self.export_csv),
            ("报告 HTML", ".html", self.export_html_report),
            ("当前显示的图 PNG", ".png", png),
        ])  # fmt: skip

    def _report_line(self) -> str:
        """What ⑤ 报告 will hold, in one line: the workflow and how many cells."""
        if self.result is None:
            return ""
        name = tr(an.WORKFLOWS[self.workflow].name) if self.workflow in an.WORKFLOWS else ""
        n = len(self.result.cells) if getattr(self.result, "cells", None) is not None else None
        return " · ".join(t for t in (name, tr(f"{n} 个细胞") if n is not None else "") if t)

    def preview_report(self, open_it: bool = True) -> Path | None:
        """Write the HTML report to a temporary file and open it in the browser."""
        import tempfile

        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        if self.result is None or self.img is None:
            return None
        folder = Path(tempfile.gettempdir()) / "vexel-report"
        folder.mkdir(exist_ok=True)
        stem = Path(self.path).with_suffix("").name if self.path else "fluo"
        out = self.export_html_report(folder / f"{stem}_report.html", mark=False)
        if open_it:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
        return out

    def describe_workflow(self, text: str) -> str | None:
        """用文字描述: suggestions from the channels (``suggest_panel``), and with a sentence the
        workflow it asks for (offline keyword rules), chosen and filled in, not run."""
        from vexel.packs.fluo.goal import workflow_from_words

        box = self.describe_box
        if self.img is None:
            box.say(tr("先打开一张图"))
            return None
        s = self.suggest_workflows(text)
        if not text:
            box.say(tr(s.question.text) if s and s.question else tr("按通道给出的建议：点一个填入设置，不会运行；或写一句话"))
            return None
        names = list(self.img.names)
        c = workflow_from_words(text, names)
        why = "\n".join(tr(r) for r in c.reasons)
        if c.workflow is None:
            box.say(tr("没能从描述选出工作流程：换一种说法，或直接点一个图标"), why)
            return None
        if s is not None and s.conflict:
            box.say(tr(s.conflict), why)
            return None
        if c.channel and c.workflow == "spots":
            self.spot_choice = c.channel
        if not self._choose_via(c.workflow, "words"):  # suggest_panel: logged as chosen from the sentence
            box.say(tr("选不了这个工作流程：见状态栏"), why)
            return None
        box.say(tr("已选择：") + tr(an.WORKFLOWS[c.workflow].name) + " · " + tr("离线规则"), why)
        return c.workflow

    def _mark_reported(self) -> None:
        """⑤ 报告 ✓ once something was exported."""
        self._reported = True
        self._update_step_summaries()

