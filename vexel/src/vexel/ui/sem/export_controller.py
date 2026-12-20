"""SEM data bar, report preview, record load, and export controller mixin (extracted in P2 M2.1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from qtpy.QtCore import QEvent, QObject, Qt, QThread, QTimer, Signal
from qtpy.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from qtpy.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from vexel.i18n import tr
from vexel.ui.theme import set_tone
from vexel.ui.info import InfoButton, with_info
from vexel.ui.quick_prep import PreprocessSummaryBar, QuickPrepStrip
from vexel.ui.sem.common import (
    BACKGROUND_PIXELS,
    BRUSH_STEP,
    CORE_TOOLS,
    EDGE_METHODS,
    EXTRA_STEPS,
    FIX_TOOLS,
    PREVIEW_RECIPES,
    ROI_OTHER,
    ROI_SELECTED,
    SAM_STEP,
    SLOW,
    SOURCES,
    STATE_COLOURS,
    STATE_TONES,
    STEPS,
    SYNTHETIC_ONLY,
    TOOLS,
    VENDORS,
    WAND_STEP,
    _area,
    _AutoJob,
    _CalibrateJob,
    _config,
    _framed,
    _hide_when_empty,
    _inside,
    _PanelScroll,
    _param_value,
    _param_widget,
    _PlanJob,
    _PreviewJob,
    _ProcessJob,
    _RecommendJob,
    _set_config,
    _slow,
    _spec_name,
    _TiltJob,
    background_pixels,
    plan_preview,
)
from vexel.ui.sem_canvas import BRUSH_TOOLS, TOOL_HINTS
from vexel.ui.widgets import heading, muted
from vexel.ui.workflow import (
    PREP_SUBTABS,
    SKIPPABLE_STEPS,
    TAB_3D,
    TAB_AUTO,
    TAB_CALIBRATION,
    TAB_DATABAR,
    TAB_MEASURE,
    TAB_PROCESSING,
    TAB_REPORT,
    WorkflowBar,
    WorkflowState,
    WorkflowStep,
    tab_to_workflow,
)


class SemExportMixin:
    def _update_databar_panel(self) -> None:
        cal = self.cal
        if cal is None:
            self.bar_state.setText("")
            return
        h = cal.image_shape[0]
        how = {"metadata": tr("元数据给出"), "detected": tr("自动识别"), "manual": tr("手动"), "none": tr("未找到")}.get(cal.crop_source, cal.crop_source)
        if cal.crop_rows:
            text = tr(f"信息栏从第 {cal.crop_rows} 行开始，高 {h - cal.crop_rows} 像素（{how}）")
        else:
            text = tr("没有信息栏：整张图参与测量") if cal.crop_confirmed else tr("没有找到信息栏：如果图片底部有信息栏，请点“调整分界线”后在它的上边缘点击")
        key = "confirmed" if cal.crop_confirmed else "pending"
        text += " · " + (tr("已确认") if cal.crop_confirmed else tr("待确认"))
        self.bar_state.setText(text)
        self.bar_state.setStyleSheet("font-weight: 600;")
        set_tone(self.bar_state, STATE_TONES[key])
        self.bar_confirm_btn.setVisible(not cal.crop_confirmed)
        self.bar_confirm_btn.setText(tr("确认分界线") if cal.crop_rows else tr("确认没有信息栏"))
        adjusting = self.bar_adjust_btn.isChecked()
        self.bar_none_btn.setVisible(adjusting and bool(cal.crop_rows))  # the other answers, while adjusting
        self.bar_detect_btn.setVisible(adjusting)

    def _sync_crop_view(self) -> None:
        """A confirmed data bar is hidden from the picture, except while calibrating or checking it."""
        cal = self.cal
        hide = cal is not None and cal.crop_confirmed and bool(cal.crop_rows) and self.tabs.currentIndex() not in (TAB_CALIBRATION, TAB_DATABAR)
        self.view.set_view_crop(cal.crop_rows if hide else None)

    def _store_databar(self, rows: int | None, source: str, confirmed: bool) -> None:
        from vexel.packs.sem.calibrate import save

        cal = self.cal
        if cal is None:
            return
        cal.crop_rows, cal.crop_source, cal.crop_confirmed = rows, source, confirmed
        save(cal)
        if self.ms is not None and self.ms.image.get("crop_rows") != rows:
            self.ms.image["crop_rows"] = rows
            self._auto_key = None
        self._show(cal)
        self._set_buttons()

    def confirm_databar(self) -> None:
        if self.cal is not None:
            self._store_databar(self.cal.crop_rows, self.cal.crop_source, True)
            self.say(tr("信息栏已确认"))

    def set_databar(self, rows: int | None) -> bool:
        """The data bar starts at row ``rows`` (None: there is none); a person's choice, so confirmed."""
        if self.cal is None or self.image is None:
            return False
        h = self.image.shape[0]
        if rows is not None:
            rows = int(round(rows))
            if not h // 2 <= rows <= h - 4:
                self.say(tr("信息栏的上边缘应在图片下半部分"))
                return False
        if self.bar_adjust_btn.isChecked():
            self.bar_adjust_btn.setChecked(False)
        self._store_databar(rows, "manual" if rows else "none", True)
        self.say(tr(f"信息栏从第 {rows} 行开始") if rows else tr("没有信息栏"))
        return True

    def detect_databar(self) -> None:
        from vexel.packs.sem.databar import find_databar

        if self.cal is None or self.image is None:
            return
        bar = find_databar(self.image)
        self._store_databar(bar.top if bar else None, "detected" if bar else "none", False)
        self.say(tr(f"找到信息栏：从第 {bar.top} 行开始，请核对") if bar else tr("没有找到信息栏"))

    def _update_report_panel(self) -> None:
        ms, cal = self.ms, self.cal
        if ms is None:
            self.report_info.setText("")
            return
        lines = []
        if cal is None or not cal.ok:
            lines.append(tr("⚠ 未标定（已跳过标定）：长度以像素为单位"))
        elif cal.needs_confirmation:
            lines.append(tr("⚠ 标定待确认"))
        if cal is not None and not cal.crop_confirmed:
            lines.append(tr("⚠ 信息栏待确认"))
        included = []
        if ms.processing.active():
            included.append(tr(f"预处理 {len(ms.processing.active())} 步"))
        if ms.items:
            included.append(tr(f"手动测量 {len(ms.items)} 项"))
        elif self.workflow.is_skipped(WorkflowStep.MEASURE):
            lines.append(tr("↷ 已跳过手动测量（报告自动省略该章节）"))
        if ms.analyses:
            included.append(tr(f"分割结果 {len(ms.analyses)} 项"))
        elif self.workflow.is_skipped(WorkflowStep.SEGMENT):
            lines.append(tr("↷ 已跳过分割（报告自动省略该章节）"))
        lines.append(tr("报告包含：") + (" · ".join(included) if included else tr("暂无测量或分割结果（可跳过报告）")))
        self.report_info.setText("\n".join(lines))
        has = bool(ms.items or ms.analyses)
        for b in (self.report_preview_btn, self.report_html_btn, self.report_xlsx_btn, self.report_png_btn):
            b.setEnabled(has)

    def preview_report(self, open_it: bool = True) -> Path | None:
        """Write the report to a temporary file and open it in the browser."""
        import tempfile

        from qtpy.QtCore import QUrl
        from qtpy.QtGui import QDesktopServices

        if self.ms is None or self.path is None:
            return None
        folder = Path(tempfile.gettempdir()) / "vexel-report"
        folder.mkdir(exist_ok=True)
        out = self.export(folder / (self.path.with_suffix("").name + "_report.html"))[0]
        if open_it:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out)))
        return out

    def _export_as(self, suffix: str) -> None:
        if self.ms is None or self.path is None:
            return
        names = {".html": (tr("导出报告"), "_report", tr("报告 HTML (*.html)")), ".xlsx": (tr("导出表格"), "_measurements", "Excel (*.xlsx)"),
                 ".png": (tr("导出标注图"), "_annotated", tr("标注图 PNG (*.png)"))}  # fmt: skip
        title, tail, filt = names[suffix]
        path, _ = QFileDialog.getSaveFileName(self, title, str(self.path.parent / (self.path.with_suffix("").name + tail + suffix)), filt)
        if path:
            self.export(path)
            self._reported = True
            self._update_steps()

    def _export(self) -> None:
        if self.ms is None or self.path is None:
            return
        stem = self.path.with_suffix("").name + "_measurements"
        path, chosen = QFileDialog.getSaveFileName(self, tr("导出测量"), str(self.path.parent / stem),
                                                   tr("Excel (*.xlsx);;CSV (*.csv);;报告 HTML (*.html);;标注图 PNG (*.png);;标注图 SVG (*.svg);;测量记录 (*.json)"))  # fmt: skip
        if path:
            self.export(path)

    def export(self, path: str | Path) -> list[Path]:
        from vexel.packs.sem import measure_io

        path = Path(path)
        crop = self.cal.crop_rows if self.cal is not None else None
        suffix = path.suffix.lower()
        res = self._processed(block=True)
        if suffix == ".xlsx":
            out = [measure_io.export_xlsx(self.ms, self.image, path, result=res)]
            if self.tilt_result is not None:
                self._tilt_sheet(path)
        elif suffix == ".csv":
            out = measure_io.export_csv(self.ms, self.image, path, result=res)
        elif suffix == ".png":
            out = [measure_io.export_png(self.image, self.ms, path, crop_rows=crop, result=res)]
        elif suffix == ".svg":
            out = [measure_io.export_svg(self.image, self.ms, path, crop_rows=crop, result=res)]
        elif suffix == ".json":
            out = [self.ms.save(path)]
        elif suffix in (".html", ".htm"):
            from vexel.packs.sem.report import write_report

            out = [write_report(self.ms, self.image, path, tilt=self.tilt_result, result=res)]
        else:
            raise ValueError(f"unknown export type: {suffix}")
        self._audit(
            "export",
            reason=f"export {suffix}",
            after={"files": [p.name for p in out], "digest": self.ms.digest()},
        )
        self.say(tr("已导出：") + tr("、").join(p.name for p in out))
        return out

    def _bugreport(self) -> None:
        from qtpy.QtWidgets import QInputDialog

        if self.path is None:
            return
        note, ok = QInputDialog.getMultiLineText(self, tr("诊断包"), tr("发生了什么？（可以不填）"))
        if not ok:
            return
        path, _ = QFileDialog.getSaveFileName(self, tr("保存诊断包"), str(self.path.with_name(self.path.stem + tr("_诊断包.zip"))), "Zip (*.zip)")
        if path:
            out = self.bugreport(path, note)
            self.say(tr(f"已保存诊断包：{out.name}（发送前可以解压查看）"))

    def bugreport(self, path: str | Path, note: str = "") -> Path:
        from vexel.bugreport import write_bundle

        if self.ms is not None:
            from vexel.packs.sem import measure_io

            measure_io.autosave(self.ms)
        return write_bundle(path, note=note, sem_images=[self.path] if self.path else [])

    def _load_record_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("载入测量记录"), str(self.path.parent if self.path else ""), tr("测量记录 (*.json)"))
        if path:
            self.load_record(path)

    def load_record(self, path: str | Path) -> bool:
        from vexel.packs.sem.measure import MeasurementSet

        try:
            ms = MeasurementSet.load(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, tr("无法载入"), str(e))
            return False
        if self.cal is not None and ms.image.get("sha256") and ms.image["sha256"] != self.cal.sha256:
            answer = QMessageBox.question(self, tr("不是同一张图"), tr(f"这份记录属于 {ms.image.get('file', '另一张图')}，不是当前图片。仍要载入它的测量吗？"))
            if answer != QMessageBox.StandardButton.Yes:
                return False
            ms.image = self.ms.image if self.ms is not None else ms.image
        self._push_undo()
        keep_scale = self.ms.scale if self.ms is not None else ms.scale
        self.ms = ms
        self.ms.scale = keep_scale  # values follow the calibration in force for this image
        self._changed(select=None)
        return True

